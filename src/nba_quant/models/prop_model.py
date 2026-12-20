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

Role-split baselines. Every row also carries strictly pre-game *starter* and
*bench* baselines: rolling minutes (``MIN_STARTER`` / ``MIN_BENCH``), usage
per 36 (``USG_STARTER`` / ``USG_BENCH``, usage = FGA + 0.44 FTA + TOV), per-36
stat rates (``R36_<STAT>_STARTER`` / ``_BENCH``) and the number of prior games
in that role (``N_STARTER`` / ``N_BENCH``), each over the player's last
``ROLE_WINDOW`` games in the role. With fewer than ``ROLE_MIN_GAMES`` games in a
role the baseline is shrunk (empirical Bayes) toward a role prior: the
prior-date league mean minutes for that role (per position when the data has a
``POSITION`` column) and the player's own all-games rates scaled by the league
role / overall rate ratio. When tonight's role is known (``ROLE_BASIS`` =
``STARTER`` or ``BENCH``, set from the confirmed lineup by
:func:`nba_quant.slate.apply_role_context`), :meth:`PropModel.project` projects
from that role's baseline instead of the all-games minutes model and last-10
form, so a spot start no longer inflates a bench player's line and a promoted
bench player is projected on starter minutes. :func:`assign_role_status` gives
each player a deterministic ``ROLE_STATUS`` badge (PROMOTED / DEMOTED /
ROLE UNCONFIRMED / REGULAR).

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
# Combo props: summed from the same (paired) per-stat draws, so their correlation comes for free.
COMBO_STATS: dict[str, tuple[str, ...]] = {"PRA": ("PTS", "REB", "AST"), "PR": ("PTS", "REB"),
                                           "PA": ("PTS", "AST"), "RA": ("REB", "AST")}
PROP_STATS = [*BASE_STATS, *COMBO_STATS]
# How strongly the opponent's defensive rating scales each per-minute rate.
DEF_EXPONENT = {"PTS": 1.0, "FG3M": 1.0, "AST": 0.5, "REB": 0.0}
# Per-minute league rates used only on the very first date (before any history exists).
LEAGUE_RATE_PRIOR = {"PTS": 0.47, "REB": 0.19, "AST": 0.11, "FG3M": 0.055}
# Role-split baselines (starter vs bench)
ROLES = {"STARTER": 1, "BENCH": 0}
ROLE_WINDOW = 10                    # last N games in the role
ROLE_MIN_GAMES = 3                  # fewer games in a role -> shrink toward the role prior
ROLE_MIN_PRIOR = {"STARTER": 30.0, "BENCH": 17.0}   # first-date league role minutes (no history yet)
STAR_MIN = 28.0                     # a teammate at or above this rolling MPG is a "star" for role changes
ROLE_PROMOTED, ROLE_DEMOTED = "⬆️ PROMOTED", "⬇️ DEMOTED"
ROLE_UNCONFIRMED, ROLE_REGULAR = "⚠️ ROLE UNCONFIRMED", "REGULAR"
# Pillar 5 form inputs (unshrunk counting averages, see :func:`add_form_features`)
FORM_COLS = ["MIN", *BASE_STATS, *COMBO_STATS]
FORM_SEASON_MIN_GAMES = 5           # current-season games before form switches to current-season only
FORM_FALLBACK_WINDOW = 30           # cross-season baseline window while the season sample is thin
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
    for c in ("FGA", "FTA", "TOV"):          # usage inputs; optional in older data
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0) if c in df.columns else 0.0
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"]).astype("datetime64[ns]")
    df["SEASON_KEY"] = season_key(df["GAME_DATE"])
    return df.sort_values(["PLAYER_ID", "GAME_DATE", "GAME_ID"], kind="mergesort").reset_index(drop=True)


def season_key(dates: pd.Series) -> pd.Series:
    """NBA season start year from the game date (a season starts in August or later). Date based, so a
    placeholder row for tonight lands in tonight's season whatever ``SEASON_ID`` it copied."""
    d = pd.to_datetime(dates)
    return (d.dt.year - (d.dt.month < 8).astype(int)).astype("int64")


def _prior_date_ratio(dates: pd.Series, num: pd.Series, den: pd.Series) -> pd.Series:
    """sum(num)/sum(den) over all rows on dates strictly before each row's date."""
    daily = pd.DataFrame({"d": dates.to_numpy(), "n": num.to_numpy(dtype="float64"),
                          "m": den.to_numpy(dtype="float64")}).groupby("d")[["n", "m"]].sum().sort_index()
    cum = daily.cumsum().shift(1)
    ratio = cum["n"] / cum["m"].where(cum["m"] > 0)
    return pd.Series(dates.map(ratio).to_numpy(dtype="float64"), index=dates.index)


def _prior_role_after(df: pd.DataFrame, values: pd.DataFrame, mask: pd.Series, key: str) -> pd.DataFrame:
    """For every row, ``values`` as of the player's most recent *earlier* row where ``mask`` holds."""
    full = pd.DataFrame(np.nan, index=df.index, columns=values.columns)
    full.loc[values.index] = values.to_numpy(dtype="float64")
    full[~mask.to_numpy()] = np.nan
    shifted = full.groupby(df[key], sort=False).shift(1)
    return shifted.groupby(df[key], sort=False).ffill()


def add_role_baselines(df: pd.DataFrame, key: str = "PLAYER_ID") -> pd.DataFrame:
    """Strictly pre-game starter / bench baselines (see the module docstring). ``df`` must be
    sorted by player then date (as :func:`clean_player_games` leaves it) and carry ``RATE_*``."""
    df["STARTED"] = df["STARTER"]
    # role on the player's previous game *this season*: NaN on his first game of a season (never "bench")
    season = df["SEASON_KEY"] if "SEASON_KEY" in df.columns else season_key(df["GAME_DATE"])
    df["LAST_GAME_STARTED"] = df.groupby([df[key], season], sort=False)["STARTER"].shift(1)
    df["STARTER_RATE_L5"] = _lagged(df, "STARTER", key, window=5)
    df["USG"] = df["FGA"] + 0.44 * df["FTA"] + df["TOV"]
    pos = df["POSITION"].fillna("").astype(str) if "POSITION" in df.columns else pd.Series("", index=df.index)
    all_min = df.groupby(key, sort=False)["MIN"].transform(lambda x: x.shift(1).cumsum())
    all_usg = df.groupby(key, sort=False)["USG"].transform(lambda x: x.shift(1).cumsum())
    usg36_all = (36.0 * all_usg / all_min.where(all_min > 0)).fillna(0.0)
    for role, flag in ROLES.items():
        m = df["STARTER"] == flag
        mf = m.astype("float64")
        # role prior: prior-date league mean minutes (per position when known) and rate ratios
        lg_min = pd.Series(np.nan, index=df.index)
        for _, idx in df.groupby(pos, sort=False).groups.items():
            sub = df.loc[idx]
            lg_min.loc[idx] = _prior_date_ratio(sub["GAME_DATE"], sub["MIN"] * mf.loc[idx], mf.loc[idx])
        lg_min = lg_min.fillna(_prior_date_ratio(df["GAME_DATE"], df["MIN"] * mf, mf)).fillna(ROLE_MIN_PRIOR[role])
        sub = df[m]
        g = sub.groupby(key, sort=False)
        cols = ["MIN", "USG", *BASE_STATS]
        roll = pd.DataFrame({c: g[c].rolling(ROLE_WINDOW, min_periods=1).sum().reset_index(level=0, drop=True)
                             for c in cols}, index=sub.index)
        roll["CNT"] = g["MIN"].rolling(ROLE_WINDOW, min_periods=1).count().reset_index(level=0, drop=True)
        prev = _prior_role_after(df, roll.reindex(sub.index), m, key)
        n = df.groupby(key, sort=False)["STARTER"].transform(lambda x, f=flag: (x == f).astype(int).shift(1).cumsum())
        n = n.fillna(0).astype(int)
        df[f"N_{role}"] = n
        w_n = np.minimum(n, ROLE_MIN_GAMES).astype("float64")         # EB weight: n / max(n, 3)
        k = np.maximum(ROLE_MIN_GAMES - n, 0).astype("float64")
        denom = np.maximum(n, ROLE_MIN_GAMES).astype("float64")
        cnt = prev["CNT"].fillna(0.0)
        own_min = (prev["MIN"] / cnt.where(cnt > 0)).fillna(0.0)
        own_tot_min = prev["MIN"].fillna(0.0)
        # below ROLE_MIN_GAMES the n role games get weight n/3 and the prior the rest
        shrink = np.where(n >= ROLE_MIN_GAMES, 1.0, w_n / denom)
        df[f"MIN_{role}"] = np.where(n >= ROLE_MIN_GAMES, own_min,
                                     (own_min * n + lg_min * k) / denom)
        own_usg = (36.0 * prev["USG"] / own_tot_min.where(own_tot_min > 0)).fillna(0.0)
        df[f"USG_{role}"] = shrink * own_usg + (1.0 - shrink) * usg36_all
        for s in BASE_STATS:
            lg_role = _prior_date_ratio(df["GAME_DATE"], df[s] * mf, df["MIN"] * mf)
            ratio = (lg_role / df[f"LG_RATE_{s}"]).replace([np.inf, -np.inf], np.nan).fillna(1.0).clip(0.6, 1.6)
            prior36 = 36.0 * df[f"RATE_{s}"] * ratio
            own36 = (36.0 * prev[s] / own_tot_min.where(own_tot_min > 0)).fillna(0.0)
            df[f"R36_{s}_{role}"] = shrink * own36 + (1.0 - shrink) * prior36
    return df


def add_form_features(df: pd.DataFrame, key: str = "PLAYER_ID") -> pd.DataFrame:
    """Strictly pre-game, unshrunk form inputs for confluence Pillar 5 and the OVER / UNDER guardrails.

    For each of :data:`FORM_COLS` (minutes and counting stats, PRA included): ``FORM_L5_<C>``,
    ``FORM_L10_<C>`` (rolling means of the previous 5 / 10 games) and ``FORM_BASE_<C>`` (the
    baseline). Once a player has :data:`FORM_SEASON_MIN_GAMES`+ prior games this season all three
    use current-season games only and the baseline is his current-season average
    (``FORM_SCOPE`` = ``season``); before that they run across seasons and the baseline is his
    last :data:`FORM_FALLBACK_WINDOW` games (``FORM_SCOPE`` = ``all``). ``GP_SEASON_PLAYER``
    counts prior games this season. Nothing here is shrunk, so L5 / L10 compare like for like."""
    add_combo_stats(df)
    season = df["SEASON_KEY"] if "SEASON_KEY" in df.columns else season_key(df["GAME_DATE"])
    pid = df[key]
    vals = df[FORM_COLS].astype("float64")

    def lagged(keys) -> tuple[dict, pd.Series]:
        prev = vals.groupby(keys, sort=False).shift(1)
        grp = [k.to_numpy() for k in keys]
        out = {}
        for w in (5, 10):
            out[w] = prev.groupby(grp, sort=False).rolling(w, min_periods=1).mean() \
                .reset_index(level=list(range(len(keys))), drop=True).reindex(df.index)
        return out, prev

    s_roll, s_prev = lagged([pid, season])
    a_roll, a_prev = lagged([pid])
    gp_season = df.groupby([pid, season], sort=False).cumcount()
    cnt = s_prev.notna().groupby([pid.to_numpy(), season.to_numpy()], sort=False).cumsum()
    s_avg = s_prev.fillna(0.0).groupby([pid.to_numpy(), season.to_numpy()], sort=False).cumsum() / \
        cnt.where(cnt > 0)
    a_base = a_prev.groupby(pid.to_numpy(), sort=False).rolling(FORM_FALLBACK_WINDOW, min_periods=1).mean() \
        .reset_index(level=0, drop=True).reindex(df.index)
    use_season = (gp_season >= FORM_SEASON_MIN_GAMES).to_numpy()
    df["GP_SEASON_PLAYER"] = gp_season.astype(int)
    df["FORM_SCOPE"] = np.where(use_season, "season", "all")
    for c in FORM_COLS:
        df[f"FORM_L5_{c}"] = np.where(use_season, s_roll[5][c], a_roll[5][c])
        df[f"FORM_L10_{c}"] = np.where(use_season, s_roll[10][c], a_roll[10][c])
        df[f"FORM_BASE_{c}"] = np.where(use_season, s_avg[c], a_base[c])
    return df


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
    for c, parts in COMBO_STATS.items():
        df[f"AVG10_{c}"] = df[[f"AVG10_{p}" for p in parts]].sum(axis=1, min_count=len(parts))
    df = add_role_baselines(df, key)
    df = add_form_features(df, key)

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
    add_combo_stats(df, overwrite=True)
    return df.sort_values(["GAME_DATE", "GAME_ID", "TEAM_ID", "PLAYER_ID"], kind="mergesort") \
             .reset_index(drop=True)


def add_combo_stats(df: pd.DataFrame, overwrite: bool = False) -> pd.DataFrame:
    """Box-score combo columns (PRA, PR, PA, RA) from PTS / REB / AST, in place."""
    for c, parts in COMBO_STATS.items():
        if overwrite or c not in df.columns:
            df[c] = sum(df[p] for p in parts)
    return df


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
        if "ROLE_BASIS" in feats.columns:
            # tonight's role is known: project from that role's baseline (no all-games form blend,
            # which would carry a spot start's minutes into a bench night and vice versa)
            basis = feats["ROLE_BASIS"].fillna("").astype(str)
            for role in ROLES:
                m = (basis == role).to_numpy()
                if not m.any() or f"MIN_{role}" not in feats.columns:
                    continue
                f = feats.loc[m]
                pmin = np.clip(f[f"MIN_{role}"].to_numpy("float64"), 0, MAX_MINUTES)
                out.loc[m, "PROJ_MIN"] = pmin
                for s in BASE_STATS:
                    adj = f["PACE_FACTOR"].to_numpy("float64") * f["DEF_FACTOR"].to_numpy("float64") ** DEF_EXPONENT[s]
                    rate = f[f"R36_{s}_{role}"].to_numpy("float64") / 36.0 * adj * self.rate_bias.get(s, 1.0)
                    out.loc[m, f"PROJ_{s}"] = np.maximum(pmin * rate, 0.0)
        for c, parts in COMBO_STATS.items():
            out[f"PROJ_{c}"] = out[[f"PROJ_{p}" for p in parts]].sum(axis=1)
        return out

    def simulate(self, feats: pd.DataFrame, n_sims: int = 10_000, seed: int | None = None,
                 proj: pd.DataFrame | None = None) -> dict[str, np.ndarray]:
        """Return {stat: (n_rows, n_sims) int array} including 'MIN' (float) and the combos (PRA, PR, PA, RA)."""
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
        for c, parts in COMBO_STATS.items():           # same paired draws: combos keep their correlation
            sims[c] = sum(sims[p] for p in parts)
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


def _norm(name) -> str:
    from nba_quant.pricing.risk_gate import norm_name
    return norm_name(name)


def assign_role_status(players: pd.DataFrame, key_players: pd.DataFrame | None = None,
                       injuries: pd.DataFrame | None = None, star_min: float = STAR_MIN) -> pd.DataFrame:
    """Deterministic ``ROLE_STATUS`` badge and ``ROLE_BASIS`` for each projected player.

    ``players`` needs ``team``, ``player``, ``LAST_GAME_STARTED``, ``TODAY_STARTER``
    (True / False / None = unconfirmed), ``STARTER_RATE_L5``, ``STARTER_RATE_L10``,
    ``MIN_LAST`` and ``MIN_BENCH``. ``key_players`` is
    :func:`nba_quant.pricing.risk_gate.identify_key_players` output (``avg_min``,
    ``missed_last``, ``starter_rate``); ``injuries`` the normalized injury report.

    Rules, first match wins:

    1. ``LAST_GAME_STARTED`` False and ``TODAY_STARTER`` True -> PROMOTED;
       ``LAST_GAME_STARTED`` True and ``TODAY_STARTER`` False -> DEMOTED.
       ``LAST_GAME_STARTED`` missing (no prior game this season) is never read as
       bench: REGULAR when tonight's lineup confirms his role, else ROLE UNCONFIRMED.
    2. A >= ``star_min`` MPG starter on the team who played its last game is
       newly OUT -> the team's primary backup (highest bench-baseline minutes
       among last game's reserves, not starting tonight) is PROMOTED.
    3. A >= ``star_min`` MPG starter who missed the team's last game is back
       (not OUT / DOUBTFUL / QUESTIONABLE) -> the reserve who started in his
       place (started last game with a < 50% recent starter rate; else the
       reserve whose last-game minutes most exceeded his bench baseline) is
       DEMOTED, unless the lineup confirms he starts again.
    4. Recent starter / bench churn (0 < last-5 starter rate < 1) with
       ``TODAY_STARTER`` unconfirmed -> ROLE UNCONFIRMED (stake held at $0).
    5. Otherwise REGULAR.

    ``ROLE_BASIS``: ``STARTER`` / ``BENCH`` from a confirmed lineup, ``BENCH`` for
    rule-3 demotions, else empty (all-games model)."""
    out = players.copy()
    n = len(out)
    today = [None if v is None or (isinstance(v, float) and np.isnan(v)) else bool(v)
             for v in (out["TODAY_STARTER"] if "TODAY_STARTER" in out else [None] * n)]
    # NaN = no prior game this season: unknown, never assumed bench (a start would read as PROMOTED)
    last = pd.to_numeric(out["LAST_GAME_STARTED"], errors="coerce").to_numpy("float64") \
        if "LAST_GAME_STARTED" in out else np.full(n, np.nan)
    rate5 = pd.to_numeric(out.get("STARTER_RATE_L5"), errors="coerce").to_numpy("float64") \
        if "STARTER_RATE_L5" in out else np.full(n, np.nan)
    rate10 = pd.to_numeric(out.get("STARTER_RATE_L10"), errors="coerce").fillna(0).to_numpy("float64") \
        if "STARTER_RATE_L10" in out else np.zeros(n)
    min_last = pd.to_numeric(out.get("MIN_LAST"), errors="coerce").fillna(0).to_numpy("float64") \
        if "MIN_LAST" in out else np.zeros(n)
    min_bench = pd.to_numeric(out.get("MIN_BENCH"), errors="coerce").fillna(0).to_numpy("float64") \
        if "MIN_BENCH" in out else np.zeros(n)
    status = [""] * n
    why = [""] * n
    for i in range(n):
        if not np.isfinite(last[i]):
            continue                                   # no prior game this season: no role change to read
        if today[i] is True and last[i] == 0:
            status[i], why[i] = ROLE_PROMOTED, "bench last game, confirmed starter tonight"
        elif today[i] is False and last[i] == 1:
            status[i], why[i] = ROLE_DEMOTED, "started last game, not in tonight's starting five"

    # star absences / returns
    inj = {}
    if injuries is not None and len(injuries) and {"team", "player", "status"} <= set(injuries.columns):
        for r in injuries.itertuples(index=False):
            inj[(r.team, _norm(r.player))] = str(r.status).upper().strip()
    stars = pd.DataFrame()
    if key_players is not None and len(key_players) and "avg_min" in key_players:
        stars = key_players[(pd.to_numeric(key_players["avg_min"], errors="coerce") >= star_min)
                            & (pd.to_numeric(key_players.get("starter_rate", 1.0), errors="coerce") >= 0.5)]
    teams = out["team"].astype(str).to_numpy() if "team" in out else np.array([""] * n)
    for team in sorted(set(teams)):
        idx = np.flatnonzero(teams == team)
        ts = stars[stars["team"] == team] if len(stars) else stars
        new_out, back = [], []
        for s in ts.itertuples(index=False):
            st = inj.get((team, _norm(s.player)), "")
            missed = int(getattr(s, "missed_last", 0) or 0)
            if missed == 0 and st == "OUT":
                new_out.append(s.player)
            elif missed >= 1 and st not in ("OUT", "DOUBTFUL", "QUESTIONABLE"):
                back.append(s.player)
        star_keys = {_norm(p) for p in ts["player"]} if len(ts) else set()
        cand = [i for i in idx if _norm(out["player"].iloc[i]) not in star_keys]
        if new_out:
            bench = [i for i in cand if last[i] == 0 and today[i] is not True and not status[i]]
            for i in sorted(bench, key=lambda j: (-min_bench[j], str(out["player"].iloc[j])))[:len(new_out)]:
                status[i], why[i] = ROLE_PROMOTED, f"primary backup with {', '.join(new_out)} OUT"
        if back:
            spot = [i for i in cand if last[i] == 1 and rate10[i] < 0.5 and today[i] is not True and not status[i]]
            if not spot:
                spot = [i for i in cand if last[i] == 0 and today[i] is not True and not status[i]
                        and min_last[i] - min_bench[i] > 0]
                spot = sorted(spot, key=lambda j: (-(min_last[j] - min_bench[j]), str(out["player"].iloc[j])))
            else:
                spot = sorted(spot, key=lambda j: (rate10[j], str(out["player"].iloc[j])))
            for i in spot[:len(back)]:
                status[i], why[i] = ROLE_DEMOTED, f"back to reserve minutes with {', '.join(back)} returning"
    basis = []
    for i in range(n):
        if not status[i] and not np.isfinite(last[i]):
            # first game of the season: REGULAR once the lineup confirms his role, else unconfirmed
            status[i] = ROLE_REGULAR if today[i] is not None else ROLE_UNCONFIRMED
            why[i] = "no prior game this season; " + ("role set by the confirmed lineup" if today[i] is not None
                                                      else "tonight's lineup is not confirmed")
        elif not status[i]:
            churn = np.isfinite(rate5[i]) and 0.0 < rate5[i] < 1.0
            status[i] = ROLE_UNCONFIRMED if churn and today[i] is None else ROLE_REGULAR
            if status[i] == ROLE_UNCONFIRMED:
                why[i] = "recent starter / bench churn and tonight's lineup is not confirmed"
        if today[i] is True:
            basis.append("STARTER")
        elif today[i] is False or (status[i] == ROLE_DEMOTED and today[i] is None):
            basis.append("BENCH")
        else:
            basis.append("")
    out["ROLE_STATUS"] = status
    out["ROLE_REASON"] = why
    out["ROLE_BASIS"] = basis
    return out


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
