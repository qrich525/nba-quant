"""Possession-based team projection model.

Pipeline
--------
1. :func:`build_team_pregame_features` turns ``team_games_featured.parquet``
   (one row per team-game) into strictly pre-game team-strength features.
   Every rolling / exponentially weighted statistic is computed on the team's
   history *shifted by one game*, and league baselines use only games on
   earlier dates, so nothing from the current game (or any later game) leaks
   into its own features.
2. :func:`build_game_frame` pairs home and away rows into one row per game,
   adds possession-based expectations (expected pace x expected efficiency)
   and the game targets (PACE, HOME_PTS, AWAY_PTS, SPREAD_MARGIN, TOTAL_PTS).
3. :class:`TeamModel` fits a Ridge + HistGradientBoosting ensemble per target,
   picks ensemble weights and residual dispersion from inner time-ordered
   out-of-fold predictions, and calibrates P_HOME_WIN with a Platt
   (logistic) layer on the out-of-fold spread.

Cover / total probabilities are evaluated against *candidate lines* supplied
by the caller (the dataset carries no sportsbook lines).

    python -m nba_quant.models.team_model            # fit on all data, save models/team_model.joblib
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from nba_quant import PROCESSED_DIR
from nba_quant.models import MODELS_DIR

logger = logging.getLogger(__name__)

PROB_EPS = 1e-4

# Approximate court elevation (feet) of each home arena, plus Las Vegas for
# NBA Cup knockout games played at a neutral site.
ARENA_ALTITUDE_FT: dict[str, float] = {
    "ATL": 1050, "BOS": 20, "BKN": 30, "CHA": 750, "CHI": 595, "CLE": 650,
    "DAL": 430, "DEN": 5280, "DET": 600, "GSW": 10, "HOU": 50, "IND": 715,
    "LAC": 100, "LAL": 270, "MEM": 260, "MIA": 5, "MIL": 620, "MIN": 830,
    "NOP": 5, "NYK": 35, "OKC": 1200, "ORL": 95, "PHI": 40, "PHX": 1085,
    "POR": 50, "SAC": 30, "SAS": 650, "TOR": 250, "UTA": 4265, "WAS": 70,
}
LAS_VEGAS_ALTITUDE_FT = 2030.0

# Fallback league baselines used only before any game has been played.
LEAGUE_PRIOR = {"RTG": 114.0, "PACE": 99.0}

OFF_STATS = ["EFG_PCT", "TOV_PCT", "ORB_PCT", "FT_RATE"]
DEF_STATS = ["OPP_EFG_PCT", "OPP_TOV_PCT", "OPP_ORB_PCT", "OPP_FT_RATE"]
STRENGTH_STATS = ["ADJ_ORTG", "ADJ_DRTG", "ADJ_PACE", "ORTG", "DRTG", "PACE", "NET_RTG", *OFF_STATS, *DEF_STATS]
SCHEDULE_COLS = ["REST_DAYS", "IS_B2B", "IS_3_IN_4", "IS_4_IN_6", "TRAVEL_MILES", "IS_ALTITUDE_AWAY"]
TARGETS = ["PACE", "HOME_PTS", "AWAY_PTS", "SPREAD_MARGIN", "TOTAL_PTS"]


# --------------------------------------------------------------------------- #
# Feature construction
# --------------------------------------------------------------------------- #
def add_altitude(team_df: pd.DataFrame) -> pd.DataFrame:
    """Add ALTITUDE_FT: elevation of the arena the game is played in.

    Venue is the home team's arena; NBA Cup neutral-site games map to Las Vegas.
    """
    df = team_df.copy()
    if "ALTITUDE_FT" in df.columns and df["ALTITUDE_FT"].notna().all():
        return df
    is_home = df["IS_HOME"].astype(int) == 1
    home_abbr = df["TEAM_ABBREVIATION"].where(is_home, df["OPPONENT_ABBR"]).astype("string")
    alt = home_abbr.map(ARENA_ALTITUDE_FT).astype("float64")
    if "IS_NEUTRAL" in df.columns:
        neutral_cup = (df["IS_NEUTRAL"].astype(int) == 1) & (df.get("IS_NBA_CUP", 0) == 1)
        alt = alt.where(~neutral_cup, LAS_VEGAS_ALTITUDE_FT)
    df["ALTITUDE_FT"] = alt.fillna(float(np.median(list(ARENA_ALTITUDE_FT.values()))))
    return df


def _prior_date_mean(dates: pd.Series, values: pd.Series, fallback: float) -> pd.Series:
    """League mean of ``values`` over all games on dates strictly before each row's date."""
    daily = pd.DataFrame({"d": dates.to_numpy(), "v": values.astype("float64").to_numpy()}) \
        .groupby("d")["v"].agg(["sum", "count"]).sort_index()
    cum = daily.cumsum().shift(1)
    mean_by_date = (cum["sum"] / cum["count"]).fillna(fallback)
    return pd.Series(dates.map(mean_by_date).to_numpy(dtype="float64"), index=dates.index)


def _lagged(df: pd.DataFrame, col: str, key: str, *, halflife: float | None = None,
            window: int | None = None) -> pd.Series:
    """Per-``key`` EWM (or rolling mean) of ``col`` over *previous* games only."""
    def f(s: pd.Series) -> pd.Series:
        prev = s.shift(1)
        if halflife is not None:
            return prev.ewm(halflife=halflife, min_periods=1).mean()
        return prev.rolling(window, min_periods=1).mean()
    return df.groupby(key, sort=False)[col].transform(f)


def build_team_pregame_features(team_df: pd.DataFrame, *, halflife: float = 8.0,
                                window: int = 10) -> pd.DataFrame:
    """Strictly pre-game team strength features, one row per team-game.

    Adds, for each stat in :data:`STRENGTH_STATS`, ``PRE_<STAT>_EWM`` and
    ``PRE_<STAT>_R<window>`` computed on the team's prior games (history
    carries across seasons so a new season starts from last season's form),
    plus ``GP_SEASON`` / ``GP_TOTAL`` (games played before this one) and the
    league baselines ``LG_RTG_PRE`` / ``LG_PACE_PRE``.
    """
    df = add_altitude(team_df)
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"]).astype("datetime64[ns]")
    df = df.sort_values(["TEAM_ID", "GAME_DATE", "GAME_ID"], kind="mergesort").reset_index(drop=True)

    # Opponent's offensive four factors in this game = this team's defensive four factors.
    opp = df[["GAME_ID", "TEAM_ID", *OFF_STATS]].rename(
        columns={"TEAM_ID": "_OPP_ID", **{c: f"OPP_{c}" for c in OFF_STATS}})
    df = df.drop(columns=[c for c in DEF_STATS if c in df.columns])
    df = df.merge(opp, left_on=["GAME_ID", "OPP_TEAM_ID"], right_on=["GAME_ID", "_OPP_ID"],
                  how="left").drop(columns="_OPP_ID")
    df = df.sort_values(["TEAM_ID", "GAME_DATE", "GAME_ID"], kind="mergesort").reset_index(drop=True)

    df["LG_RTG_PRE"] = _prior_date_mean(df["GAME_DATE"], df["ORTG"], LEAGUE_PRIOR["RTG"])
    df["LG_PACE_PRE"] = _prior_date_mean(df["GAME_DATE"], df["PACE"], LEAGUE_PRIOR["PACE"])

    # Raw pre-game strength, used to opponent-adjust each game's result.
    for c in ("ORTG", "DRTG", "PACE"):
        df[f"_RAW_{c}"] = _lagged(df, c, "TEAM_ID", halflife=halflife)
    raw = df[["GAME_ID", "TEAM_ID", "_RAW_ORTG", "_RAW_DRTG", "_RAW_PACE"]].rename(
        columns={"TEAM_ID": "_OPP_ID", "_RAW_ORTG": "_OPP_RAW_ORTG", "_RAW_DRTG": "_OPP_RAW_DRTG",
                 "_RAW_PACE": "_OPP_RAW_PACE"})
    df = df.merge(raw, left_on=["GAME_ID", "OPP_TEAM_ID"], right_on=["GAME_ID", "_OPP_ID"],
                  how="left").drop(columns="_OPP_ID")
    df = df.sort_values(["TEAM_ID", "GAME_DATE", "GAME_ID"], kind="mergesort").reset_index(drop=True)

    # Opponent-adjusted single-game results (adjustment uses only pre-game opponent strength).
    df["ADJ_ORTG"] = df["ORTG"] - (df["_OPP_RAW_DRTG"] - df["LG_RTG_PRE"]).fillna(0.0)
    df["ADJ_DRTG"] = df["DRTG"] - (df["_OPP_RAW_ORTG"] - df["LG_RTG_PRE"]).fillna(0.0)
    df["ADJ_PACE"] = df["PACE"] - (df["_OPP_RAW_PACE"] - df["LG_PACE_PRE"]).fillna(0.0)
    df["NET_RTG"] = df["ORTG"] - df["DRTG"]

    for c in STRENGTH_STATS:
        df[f"PRE_{c}_EWM"] = _lagged(df, c, "TEAM_ID", halflife=halflife)
        df[f"PRE_{c}_R{window}"] = _lagged(df, c, "TEAM_ID", window=window)

    df["GP_TOTAL"] = df.groupby("TEAM_ID", sort=False).cumcount()
    df["GP_SEASON"] = df.groupby(["TEAM_ID", "SEASON_ID"], sort=False).cumcount()
    return df.drop(columns=[c for c in df.columns if c.startswith("_")])


def pregame_feature_columns(window: int = 10) -> list[str]:
    return [f"PRE_{c}_{s}" for c in STRENGTH_STATS for s in ("EWM", f"R{window}")]


def build_game_frame(team_df: pd.DataFrame, *, halflife: float = 8.0, window: int = 10,
                     team_feats: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per game: home/away pre-game features, possession expectations, and targets."""
    feats = team_feats if team_feats is not None else \
        build_team_pregame_features(team_df, halflife=halflife, window=window)
    pre = pregame_feature_columns(window)
    side_cols = [*pre, *SCHEDULE_COLS, "GP_SEASON", "GP_TOTAL", "TEAM_ID", "TEAM_ABBREVIATION", "PTS", "MIN"]
    home = feats[feats["IS_HOME"] == 1]
    away = feats[feats["IS_HOME"] == 0]
    common = ["GAME_ID", "GAME_DATE", "SEASON_ID", "LG_RTG_PRE", "LG_PACE_PRE", "ALTITUDE_FT", "PACE"]
    neutral = ["IS_NEUTRAL"] if "IS_NEUTRAL" in feats.columns else []
    g = home[common + neutral + side_cols].rename(columns={c: f"H_{c}" for c in side_cols}).merge(
        away[["GAME_ID", *side_cols]].rename(columns={c: f"A_{c}" for c in side_cols}),
        on="GAME_ID", how="inner", validate="one_to_one")
    if not neutral:
        g["IS_NEUTRAL"] = 0

    # Possession-based expectations (additive matchup model around the league baseline).
    lg_rtg, lg_pace = g["LG_RTG_PRE"], g["LG_PACE_PRE"]
    g["EXP_PACE"] = g["H_PRE_ADJ_PACE_EWM"] + g["A_PRE_ADJ_PACE_EWM"] - lg_pace
    g["EXP_H_ORTG"] = g["H_PRE_ADJ_ORTG_EWM"] + g["A_PRE_ADJ_DRTG_EWM"] - lg_rtg
    g["EXP_A_ORTG"] = g["A_PRE_ADJ_ORTG_EWM"] + g["H_PRE_ADJ_DRTG_EWM"] - lg_rtg
    g["POSS_HOME_PTS"] = g["EXP_PACE"] * g["EXP_H_ORTG"] / 100
    g["POSS_AWAY_PTS"] = g["EXP_PACE"] * g["EXP_A_ORTG"] / 100
    g["POSS_SPREAD"] = g["POSS_HOME_PTS"] - g["POSS_AWAY_PTS"]
    g["POSS_TOTAL"] = g["POSS_HOME_PTS"] + g["POSS_AWAY_PTS"]
    for c in OFF_STATS:   # home offense vs away defense and vice versa
        g[f"MATCH_H_{c}"] = g[f"H_PRE_{c}_EWM"] - g[f"A_PRE_OPP_{c}_EWM"]
        g[f"MATCH_A_{c}"] = g[f"A_PRE_{c}_EWM"] - g[f"H_PRE_OPP_{c}_EWM"]
    g["REST_DIFF"] = g["H_REST_DAYS"].clip(upper=7) - g["A_REST_DAYS"].clip(upper=7)

    # Targets
    g["HOME_PTS"] = g["H_PTS"].astype("float64")
    g["AWAY_PTS"] = g["A_PTS"].astype("float64")
    g["SPREAD_MARGIN"] = g["HOME_PTS"] - g["AWAY_PTS"]
    g["TOTAL_PTS"] = g["HOME_PTS"] + g["AWAY_PTS"]
    g["HOME_WIN"] = (g["SPREAD_MARGIN"] > 0).astype(int)
    g["MIN_HISTORY"] = np.minimum(g["H_GP_TOTAL"], g["A_GP_TOTAL"])
    g["MIN_SEASON_GP"] = np.minimum(g["H_GP_SEASON"], g["A_GP_SEASON"])
    return g.drop(columns=["H_PTS", "A_PTS"]).copy().sort_values(["GAME_DATE", "GAME_ID"], kind="mergesort") \
            .reset_index(drop=True)


def model_feature_columns(window: int = 10) -> list[str]:
    pre = pregame_feature_columns(window)
    cols = [f"{s}_{c}" for s in ("H", "A") for c in pre]
    cols += [f"{s}_{c}" for s in ("H", "A") for c in SCHEDULE_COLS]
    cols += ["LG_RTG_PRE", "LG_PACE_PRE", "ALTITUDE_FT", "IS_NEUTRAL", "EXP_PACE", "EXP_H_ORTG",
             "EXP_A_ORTG", "POSS_HOME_PTS", "POSS_AWAY_PTS", "POSS_SPREAD", "POSS_TOTAL", "REST_DIFF"]
    cols += [f"MATCH_{s}_{c}" for s in ("H", "A") for c in OFF_STATS]
    return cols


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def _ridge():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         RidgeCV(alphas=np.logspace(-1, 3.5, 20)))


def _hgb(seed: int):
    return HistGradientBoostingRegressor(max_iter=150, learning_rate=0.06, max_leaf_nodes=15,
                                         min_samples_leaf=25, l2_regularization=1.0,
                                         early_stopping=False, random_state=seed)


def _clip_prob(p):
    return np.clip(np.asarray(p, dtype="float64"), PROB_EPS, 1 - PROB_EPS)


@dataclass
class TeamModel:
    """Ridge + HistGradientBoosting ensemble for pace, points, spread and total."""

    window: int = 10
    halflife: float = 8.0
    min_history: int = 5
    inner_splits: int = 3
    seed: int = 0
    features: list[str] = field(default_factory=list)
    models: dict = field(default_factory=dict)
    weights: dict = field(default_factory=dict)
    sigma: dict = field(default_factory=dict)
    residuals: dict = field(default_factory=dict)
    win_calibrator: LogisticRegression | None = None
    n_train: int = 0

    # ---- fitting ---------------------------------------------------------
    def _fit_pair(self, X, y):
        r = _ridge().fit(X, y)
        h = _hgb(self.seed).fit(X, y)
        return r, h

    def _raw_predict(self, models: dict, X: np.ndarray, weights: dict) -> dict[str, np.ndarray]:
        out = {}
        for t in TARGETS:
            r, h = models[t]
            w = weights.get(t, 0.5)
            out[t] = w * r.predict(X) + (1 - w) * h.predict(X)
        return self._reconcile(out)

    @staticmethod
    def _reconcile(p: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Blend direct spread/total with the component point models so outputs are coherent."""
        spread = 0.5 * (p["SPREAD_MARGIN"] + (p["HOME_PTS"] - p["AWAY_PTS"]))
        total = 0.5 * (p["TOTAL_PTS"] + (p["HOME_PTS"] + p["AWAY_PTS"]))
        return {"PACE": p["PACE"], "SPREAD_MARGIN": spread, "TOTAL_PTS": total,
                "HOME_PTS": (total + spread) / 2, "AWAY_PTS": (total - spread) / 2}

    def fit(self, games: pd.DataFrame) -> "TeamModel":
        train = games[games["MIN_HISTORY"] >= self.min_history].dropna(subset=TARGETS)
        train = train.sort_values(["GAME_DATE", "GAME_ID"], kind="mergesort")
        if len(train) < 50:
            raise ValueError(f"Need at least 50 training games, got {len(train)}")
        self.features = model_feature_columns(self.window)
        X = train[self.features].to_numpy(dtype="float64")
        Y = {t: train[t].to_numpy(dtype="float64") for t in TARGETS}

        # Inner, time-ordered out-of-fold predictions -> ensemble weights, dispersion, calibration.
        oof_r = {t: np.full(len(train), np.nan) for t in TARGETS}
        oof_h = {t: np.full(len(train), np.nan) for t in TARGETS}
        for tr, va in TimeSeriesSplit(n_splits=self.inner_splits).split(X):
            for t in TARGETS:
                r, h = self._fit_pair(X[tr], Y[t][tr])
                oof_r[t][va], oof_h[t][va] = r.predict(X[va]), h.predict(X[va])
        has = ~np.isnan(oof_r["PACE"])
        grid = np.linspace(0, 1, 11)
        self.weights = {}
        for t in TARGETS:
            maes = [np.mean(np.abs(w * oof_r[t][has] + (1 - w) * oof_h[t][has] - Y[t][has])) for w in grid]
            self.weights[t] = float(grid[int(np.argmin(maes))])
        blended = {t: self.weights[t] * oof_r[t][has] + (1 - self.weights[t]) * oof_h[t][has] for t in TARGETS}
        oof = self._reconcile(blended)
        self.residuals = {t: (Y[t][has] - oof[t]).astype("float32") for t in ("SPREAD_MARGIN", "TOTAL_PTS")}
        self.sigma = {t: float(np.std(Y[t][has] - oof[t], ddof=1)) for t in TARGETS}
        self.win_calibrator = LogisticRegression(C=1.0).fit(
            oof["SPREAD_MARGIN"].reshape(-1, 1), (Y["SPREAD_MARGIN"][has] > 0).astype(int))

        self.models = {t: self._fit_pair(X, Y[t]) for t in TARGETS}
        self.n_train = len(train)
        return self

    # ---- prediction ------------------------------------------------------
    def predict(self, games: pd.DataFrame) -> pd.DataFrame:
        X = games[self.features].to_numpy(dtype="float64")
        p = self._raw_predict(self.models, X, self.weights)
        out = pd.DataFrame({f"PRED_{t}": p[t] for t in TARGETS}, index=games.index)
        out["P_HOME_WIN"] = self.win_prob(p["SPREAD_MARGIN"])
        return out

    def win_prob(self, pred_spread) -> np.ndarray:
        s = np.asarray(pred_spread, dtype="float64").reshape(-1, 1)
        return _clip_prob(self.win_calibrator.predict_proba(s)[:, 1])

    def _exceed_prob(self, target: str, mu, threshold, method: str) -> np.ndarray:
        """P(actual > threshold) given point prediction ``mu`` (broadcast)."""
        mu, threshold = np.broadcast_arrays(np.asarray(mu, "float64"), np.asarray(threshold, "float64"))
        if method == "normal":
            p = norm.sf((threshold - mu) / self.sigma[target])
        elif method == "empirical":
            res = np.sort(self.residuals[target].astype("float64"))
            need = (threshold - mu).ravel()          # residual must exceed this
            p = 1 - np.searchsorted(res, need, side="right") / len(res)
            p = p.reshape(mu.shape)
        else:
            raise ValueError("method must be 'normal' or 'empirical'")
        return _clip_prob(p)

    def cover_prob(self, pred_spread, home_line, method: str = "normal") -> np.ndarray:
        """P(home covers ``home_line``): margin + line > 0. ``home_line=-5.5`` = home favored by 5.5."""
        return self._exceed_prob("SPREAD_MARGIN", pred_spread, -np.asarray(home_line, "float64"), method)

    def over_prob(self, pred_total, line, method: str = "normal") -> np.ndarray:
        """P(total points > ``line``)."""
        return self._exceed_prob("TOTAL_PTS", pred_total, line, method)

    # ---- persistence -----------------------------------------------------
    def save(self, path: Path | str = MODELS_DIR / "team_model.joblib") -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path: Path | str = MODELS_DIR / "team_model.joblib") -> "TeamModel":
        return joblib.load(path)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Fit the team projection model on all data and save it")
    p.add_argument("--team-data", type=Path, default=PROCESSED_DIR / "team_games_featured.parquet")
    p.add_argument("--out", type=Path, default=MODELS_DIR / "team_model.joblib")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    games = build_game_frame(pd.read_parquet(args.team_data))
    model = TeamModel().fit(games)
    print(f"fit on {model.n_train} games; weights(ridge)={model.weights}; sigma={model.sigma}")
    print(f"saved -> {model.save(args.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
