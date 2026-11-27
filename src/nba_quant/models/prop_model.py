"""Minutes x usage player prop model with a Gamma-Poisson Monte Carlo simulator.

For each player-game:

* ``PROJ_MIN`` comes from a gradient-boosted regression on lagged minutes
  (EWM / last-5 / last-10 / last game), starter status, recent starter rate,
  days since the player's last game, and the team's fatigue flags.
* Per-minute rates for PTS, REB, AST and FG3M are exponentially weighted over
  the player's previous games, shrunk toward the league rate (computed from
  earlier dates only), and scaled by the expected game pace and the
  opponent's pre-game adjusted defensive rating. The resulting mean is blended
  with the player's last-10 average using a weight fitted on a time-ordered
  holdout (``form_weight``).
* Outcomes are simulated: minutes ~ truncated Normal(PROJ_MIN, sigma), then
  each stat ~ Poisson(lambda) with lambda ~ Gamma(r, mu / r), i.e. a Negative
  Binomial with stat-specific overdispersion ``r`` fitted by method of
  moments. PRA = PTS + REB + AST within each simulation, so the shared
  minutes draw carries the correlation between the three.

DNP rows are dropped and rows with a null PLAYER_ID are logged and skipped
(they cannot be tracked across games).

    python -m nba_quant.models.prop_model            # fit on all data, save models/prop_model.joblib
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from nba_quant import PROCESSED_DIR
from nba_quant.models import MODELS_DIR
from nba_quant.models.team_model import _lagged, build_team_pregame_features

logger = logging.getLogger(__name__)

BASE_STATS = ["PTS", "REB", "AST", "FG3M"]
PROP_STATS = [*BASE_STATS, "PRA"]
# How strongly the opponent's defensive rating scales each per-minute rate.
DEF_EXPONENT = {"PTS": 1.0, "FG3M": 1.0, "AST": 0.5, "REB": 0.0}
# Per-minute league rates used only on the very first date (before any history exists).
LEAGUE_RATE_PRIOR = {"PTS": 0.47, "REB": 0.19, "AST": 0.11, "FG3M": 0.055}
RATE_HALFLIFE = 8.0
RATE_PRIOR_MINUTES = 80.0
MAX_MINUTES = 48.0
MINUTES_FEATURES = ["MIN_EWM", "MIN_L5", "MIN_L10", "MIN_LAST", "GP_PLAYER", "STARTER", "STARTER_RATE_L10",
                    "DAYS_SINCE_LAST", "IS_B2B", "IS_3_IN_4", "IS_4_IN_6", "REST_DAYS"]
TEAM_CONTEXT = ["IS_B2B", "IS_3_IN_4", "IS_4_IN_6", "REST_DAYS", "LG_RTG_PRE", "LG_PACE_PRE",
                "OPP_TEAM_ID", "GP_SEASON", "PRE_ADJ_PACE_EWM"]


def clean_player_games(player_df: pd.DataFrame) -> pd.DataFrame:
    """Drop DNP rows and rows without a usable PLAYER_ID / minutes; never raises on nulls."""
    df = player_df.copy()
    if "DNP" in df.columns:
        df = df[pd.to_numeric(df["DNP"], errors="coerce").fillna(0).astype(int) != 1]
    pid = pd.to_numeric(df["PLAYER_ID"], errors="coerce") if "PLAYER_ID" in df.columns \
        else pd.Series(np.nan, index=df.index)
    missing = pid.isna()
    if missing.any():
        names = df.loc[missing, "PLAYER_NAME"].dropna().unique().tolist() if "PLAYER_NAME" in df else []
        logger.warning("Skipping %d active rows with null PLAYER_ID (%s)", int(missing.sum()), names[:5])
    df = df[~missing].copy()
    df["PLAYER_ID"] = pid[~missing].astype("int64")
    for c in ["MIN", *BASE_STATS]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    bad = df[["MIN", *BASE_STATS]].isna().any(axis=1)
    if bad.any():
        logger.warning("Skipping %d active rows with blank minutes/stats", int(bad.sum()))
    df = df[~bad]
    df["STARTER"] = pd.to_numeric(df.get("STARTER", 0), errors="coerce").fillna(0).astype(int)
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"]).astype("datetime64[ns]")
    return df.sort_values(["PLAYER_ID", "GAME_DATE", "GAME_ID"], kind="mergesort").reset_index(drop=True)


def _prior_date_ratio(dates: pd.Series, num: pd.Series, den: pd.Series) -> pd.Series:
    """sum(num)/sum(den) over all rows on dates strictly before each row's date."""
    daily = pd.DataFrame({"d": dates.to_numpy(), "n": num.to_numpy(dtype="float64"),
                          "m": den.to_numpy(dtype="float64")}).groupby("d")[["n", "m"]].sum().sort_index()
    cum = daily.cumsum().shift(1)
    ratio = cum["n"] / cum["m"].where(cum["m"] > 0)
    return pd.Series(dates.map(ratio).to_numpy(dtype="float64"), index=dates.index)


def build_player_features(player_df: pd.DataFrame, team_df: pd.DataFrame | None = None, *,
                          team_feats: pd.DataFrame | None = None) -> pd.DataFrame:
    """Strictly pre-game player features (lagged minutes, shrunk adjusted rates, team context)."""
    df = clean_player_games(player_df)
    key = "PLAYER_ID"
    df["MIN_EWM"] = _lagged(df, "MIN", key, halflife=4)
    df["MIN_L5"] = _lagged(df, "MIN", key, window=5)
    df["MIN_L10"] = _lagged(df, "MIN", key, window=10)
    df["MIN_LAST"] = df.groupby(key, sort=False)["MIN"].shift(1)
    df["STARTER_RATE_L10"] = _lagged(df, "STARTER", key, window=10)
    df["GP_PLAYER"] = df.groupby(key, sort=False).cumcount()
    gap = (df["GAME_DATE"] - df.groupby(key, sort=False)["GAME_DATE"].shift(1)).dt.days
    df["DAYS_SINCE_LAST"] = gap.fillna(30).clip(upper=30)

    # Shrunk per-minute rates: EWM over previous games, pulled toward the prior-date league rate.
    n_eff = np.minimum(df["GP_PLAYER"], 1.0 / (1.0 - 0.5 ** (1.0 / RATE_HALFLIFE)))
    ewm_min = _lagged(df, "MIN", key, halflife=RATE_HALFLIFE).fillna(0.0)
    for s in BASE_STATS:
        lg = _prior_date_ratio(df["GAME_DATE"], df[s], df["MIN"])
        lg = lg.fillna(LEAGUE_RATE_PRIOR[s])   # first date only: fixed prior, no future data
        df[f"LG_RATE_{s}"] = lg
        ewm_s = _lagged(df, s, key, halflife=RATE_HALFLIFE).fillna(0.0)
        df[f"RATE_{s}"] = (ewm_s * n_eff + RATE_PRIOR_MINUTES * lg) / (ewm_min * n_eff + RATE_PRIOR_MINUTES)
        df[f"AVG10_{s}"] = _lagged(df, s, key, window=10)
    df["AVG10_PRA"] = df[["AVG10_PTS", "AVG10_REB", "AVG10_AST"]].sum(axis=1, min_count=3)

    # Team / opponent context from the (leakage-free) team pre-game features.
    if team_feats is None:
        if team_df is None:
            raise ValueError("Pass team_df or team_feats")
        team_feats = build_team_pregame_features(team_df)
    tf = team_feats[["GAME_ID", "TEAM_ID", *TEAM_CONTEXT]].copy()
    tf["TEAM_ID"] = tf["TEAM_ID"].astype("int64")
    opp = team_feats[["GAME_ID", "TEAM_ID", "PRE_ADJ_DRTG_EWM", "PRE_ADJ_PACE_EWM"]].rename(columns={
        "TEAM_ID": "OPP_TEAM_ID", "PRE_ADJ_DRTG_EWM": "OPP_PRE_ADJ_DRTG", "PRE_ADJ_PACE_EWM": "OPP_PRE_ADJ_PACE"})
    opp["OPP_TEAM_ID"] = opp["OPP_TEAM_ID"].astype("int64")
    tf["OPP_TEAM_ID"] = tf["OPP_TEAM_ID"].astype("Int64").astype("float64")
    opp["OPP_TEAM_ID"] = opp["OPP_TEAM_ID"].astype("float64")
    tf = tf.merge(opp, on=["GAME_ID", "OPP_TEAM_ID"], how="left").rename(
        columns={"PRE_ADJ_PACE_EWM": "TEAM_PRE_ADJ_PACE", "GP_SEASON": "TEAM_GP_SEASON"})
    df["TEAM_ID"] = pd.to_numeric(df["TEAM_ID"], errors="coerce").astype("int64")
    df = df.merge(tf, on=["GAME_ID", "TEAM_ID"], how="left")
    lg_pace = df["LG_PACE_PRE"]
    exp_pace = df["TEAM_PRE_ADJ_PACE"] + df["OPP_PRE_ADJ_PACE"] - lg_pace
    df["PACE_FACTOR"] = (exp_pace / lg_pace).fillna(1.0).clip(0.85, 1.15)
    df["DEF_FACTOR"] = (df["OPP_PRE_ADJ_DRTG"] / df["LG_RTG_PRE"]).fillna(1.0).clip(0.85, 1.15)
    for s in BASE_STATS:
        df[f"ADJ_RATE_{s}"] = df[f"RATE_{s}"] * df["PACE_FACTOR"] * df["DEF_FACTOR"] ** DEF_EXPONENT[s]
    df["PRA"] = df["PTS"] + df["REB"] + df["AST"]
    return df.sort_values(["GAME_DATE", "GAME_ID", "TEAM_ID", "PLAYER_ID"], kind="mergesort") \
             .reset_index(drop=True)


def _smoothed_prob(count: np.ndarray, n: int) -> np.ndarray:
    """(count + 0.5) / (n + 1): strictly inside (0, 1) and over + under sums to 1 on half lines."""
    return (count + 0.5) / (n + 1.0)


@dataclass
class PropModel:
    """Minutes model + rate bias + Negative Binomial dispersion; simulates prop outcomes."""

    seed: int = 0
    minutes_model: HistGradientBoostingRegressor | None = None
    min_sigma: dict = field(default_factory=dict)
    rate_bias: dict = field(default_factory=dict)
    dispersion: dict = field(default_factory=dict)
    form_weight: dict = field(default_factory=dict)
    n_train: int = 0

    def fit(self, feats: pd.DataFrame) -> "PropModel":
        train = feats[feats["GP_PLAYER"] >= 1].sort_values("GAME_DATE", kind="mergesort")
        if len(train) < 200:
            raise ValueError(f"Need at least 200 player-games to fit, got {len(train)}")
        X = train[MINUTES_FEATURES].to_numpy("float64")
        y = train["MIN"].to_numpy("float64")

        # Minutes sigma from a time-ordered holdout (in-sample residuals are too optimistic).
        cut = int(len(train) * 0.8)
        hold = self._minutes_regressor().fit(X[:cut], y[:cut])
        res = y[cut:] - np.clip(hold.predict(X[cut:]), 0, MAX_MINUTES)
        st = train["STARTER"].to_numpy()[cut:]
        overall = float(np.std(res, ddof=1))
        self.min_sigma = {k: float(np.std(res[st == k], ddof=1)) if (st == k).sum() > 30 else overall
                          for k in (0, 1)}
        self.minutes_model = self._minutes_regressor().fit(X, y)

        # Rate bias from actual minutes. Dispersion is *predictive*: chosen on the time-ordered
        # holdout so that simulated variance (Poisson + Gamma mixing + minutes uncertainty)
        # matches the out-of-sample squared error of the projection, which also absorbs the
        # error in the estimated per-minute rate.
        pm_hold = np.clip(hold.predict(X[cut:]), 0, MAX_MINUTES)
        sig2 = np.where(st == 1, self.min_sigma[1], self.min_sigma[0]) ** 2
        for s in BASE_STATS:
            adj = train[f"ADJ_RATE_{s}"].to_numpy("float64")
            ys = train[s].to_numpy("float64")
            self.rate_bias[s] = float(ys.sum() / max((adj * y).sum(), 1e-9))
            mu_m = adj[cut:] * self.rate_bias[s] * pm_hold
            # Blend with the player's last-10 average: weight on the model chosen by least squares.
            avg = train[f"AVG10_{s}"].to_numpy("float64")[cut:]
            ok = np.isfinite(avg)
            d = mu_m[ok] - avg[ok]
            w = float(np.dot(d, ys[cut:][ok] - avg[ok]) / max(np.dot(d, d), 1e-9)) if ok.sum() > 30 else 1.0
            self.form_weight[s] = float(np.clip(w, 0.0, 1.0))
            mu_p = np.where(ok, np.nan_to_num(avg) + self.form_weight[s] * (mu_m - np.nan_to_num(avg)), mu_m)
            mu_p = np.maximum(mu_p, 0.0)
            rate = np.where(pm_hold > 0.5, mu_p / np.maximum(pm_hold, 0.5), adj[cut:] * self.rate_bias[s])
            mse = np.mean((ys[cut:] - mu_p) ** 2)
            excess = mse - np.mean(mu_p) - np.mean(rate ** 2 * sig2)
            inv_r = max(excess / max(np.mean(rate ** 2 * (pm_hold ** 2 + sig2)), 1e-9), 1e-3)
            self.dispersion[s] = float(np.clip(1.0 / inv_r, 0.5, 1000.0))
        self.n_train = len(train)
        return self

    def _minutes_regressor(self):
        return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=31,
                                             min_samples_leaf=40, l2_regularization=1.0,
                                             early_stopping=False, random_state=self.seed)

    def project(self, feats: pd.DataFrame) -> pd.DataFrame:
        """Expected minutes and expected stat means (no simulation)."""
        X = feats[MINUTES_FEATURES].to_numpy("float64")
        out = pd.DataFrame(index=feats.index)
        out["PROJ_MIN"] = np.clip(self.minutes_model.predict(X), 0, MAX_MINUTES)
        for s in BASE_STATS:
            mu = out["PROJ_MIN"].to_numpy() * feats[f"ADJ_RATE_{s}"].to_numpy("float64") * self.rate_bias[s]
            avg = feats[f"AVG10_{s}"].to_numpy("float64")
            w = self.form_weight.get(s, 1.0)
            out[f"PROJ_{s}"] = np.maximum(np.where(np.isfinite(avg), avg + w * (mu - avg), mu), 0.0)
        out["PROJ_PRA"] = out[["PROJ_PTS", "PROJ_REB", "PROJ_AST"]].sum(axis=1)
        return out

    def simulate(self, feats: pd.DataFrame, n_sims: int = 10_000, seed: int | None = None,
                 proj: pd.DataFrame | None = None) -> dict[str, np.ndarray]:
        """Return {stat: (n_rows, n_sims) int array} including 'MIN' (float) and 'PRA'."""
        rng = np.random.default_rng(self.seed if seed is None else seed)
        proj = self.project(feats) if proj is None else proj
        n = len(feats)
        pm = proj["PROJ_MIN"].to_numpy("float64")[:, None]
        sig = np.where(feats["STARTER"].to_numpy() == 1, self.min_sigma[1], self.min_sigma[0])[:, None]
        minutes = np.clip(pm + sig * rng.standard_normal((n, n_sims)), 0.0, MAX_MINUTES)
        sims: dict[str, np.ndarray] = {"MIN": minutes.astype("float32")}
        for s in BASE_STATS:
            # Effective per-minute rate that reproduces the blended projection at PROJ_MIN.
            base_rate = feats[f"ADJ_RATE_{s}"].to_numpy("float64") * self.rate_bias[s]
            pmin = proj["PROJ_MIN"].to_numpy("float64")
            rate = np.where(pmin > 0.5, proj[f"PROJ_{s}"].to_numpy("float64") / np.maximum(pmin, 0.5),
                            base_rate)[:, None]
            r = self.dispersion[s]
            lam = rng.gamma(shape=r, scale=1.0, size=(n, n_sims)) * (rate * minutes / r)
            sims[s] = rng.poisson(lam).astype("int32")
        sims["PRA"] = sims["PTS"] + sims["REB"] + sims["AST"]
        return sims

    @staticmethod
    def over_under(sims: dict[str, np.ndarray], stat: str, lines) -> tuple[np.ndarray, np.ndarray]:
        """P(over), P(under) for per-row ``lines`` (scalar or length-n array). Pushes are excluded."""
        x = sims[stat]
        lines = np.broadcast_to(np.asarray(lines, dtype="float64"), (x.shape[0],))[:, None]
        n = x.shape[1]
        return _smoothed_prob((x > lines).sum(axis=1), n), _smoothed_prob((x < lines).sum(axis=1), n)

    def save(self, path: Path | str = MODELS_DIR / "prop_model.joblib") -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path: Path | str = MODELS_DIR / "prop_model.joblib") -> "PropModel":
        return joblib.load(path)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Fit the player prop model on all data and save it")
    p.add_argument("--team-data", type=Path, default=PROCESSED_DIR / "team_games_featured.parquet")
    p.add_argument("--player-data", type=Path, default=PROCESSED_DIR / "player_games.parquet")
    p.add_argument("--out", type=Path, default=MODELS_DIR / "prop_model.joblib")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    feats = build_player_features(pd.read_parquet(args.player_data), pd.read_parquet(args.team_data))
    model = PropModel().fit(feats)
    print(f"fit on {model.n_train} player-games; min_sigma={model.min_sigma}; "
          f"bias={model.rate_bias}; dispersion={model.dispersion}")
    print(f"saved -> {model.save(args.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
