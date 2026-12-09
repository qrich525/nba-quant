"""Project an upcoming slate with the saved Phase 2 models.

The models were fit on every completed game (``models/team_model.joblib`` and
``models/prop_model.joblib``). For games that have not been played yet this
module appends placeholder team-game and player-game rows (no box-score
stats) and runs the same leakage-free feature builders, so every feature is
computed only from games played before tip-off:

* team rows get schedule / fatigue / travel features from the schedule alone;
* player rows are the team's recent rotation (anyone who played in the team's
  last ``rotation_games`` games), with ``STARTER`` taken from the player's
  most recent game. That doubles as the default expected lineup.
* :func:`apply_role_context` then conditions each player on tonight's role:
  ``TODAY_STARTER`` from the confirmed starting five, a ``ROLE_STATUS`` badge
  (PROMOTED / DEMOTED / ROLE UNCONFIRMED / REGULAR) and, where the role is
  known, a re-projection and re-simulation from the starter or bench baseline.

    python -m nba_quant.slate                  # print the next slate's projections
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from nba_quant import PROCESSED_DIR, RAW_DIR
from nba_quant.features.schedule_fatigue import add_schedule_fatigue_features
from nba_quant.models import MODELS_DIR
from nba_quant.models.prop_model import FORM_COLS, PROP_STATS, PropModel, assign_role_status, build_player_features
from nba_quant.models.team_model import TeamModel, build_game_frame, build_team_pregame_features

FATIGUE_DERIVED = ["IS_HOME", "OPPONENT_ABBR", "REST_DAYS", "IS_B2B", "IS_3_IN_4", "IS_4_IN_6",
                   "IS_ALTITUDE_AWAY", "TRAVEL_MILES", "OPP_TEAM_ID", "OPP_PTS", "OPP_POSS", "OPP_DREB",
                   "DRTG", "PACE", "ORB_PCT"]
SIM_QUANTILES = (0.1, 0.5, 0.9)


@dataclass
class Slate:
    date: pd.Timestamp
    games: pd.DataFrame                 # one row per game (event_id = GAME_ID)
    players: pd.DataFrame               # one row per projected player
    team_model: TeamModel
    sims: dict = field(default_factory=dict)   # stat -> (n_players, n_sims)
    n_sims: int = 10_000
    feats: pd.DataFrame | None = None   # model features, row-aligned with ``players`` (role re-projection)
    prop_model: PropModel | None = None
    seed: int = 0

    # ---- probabilities at arbitrary lines ---------------------------------
    def _game(self, event_id) -> pd.Series:
        return self.games.set_index("event_id").loc[str(event_id)]

    def home_win_prob(self, event_id) -> float:
        return float(self._game(event_id)["p_home_win"])

    def home_cover_prob(self, event_id, home_line: float) -> float:
        g = self._game(event_id)
        return float(self.team_model.cover_prob(g["pred_spread"], home_line))

    def over_prob(self, event_id, line: float) -> float:
        g = self._game(event_id)
        return float(self.team_model.over_prob(g["pred_total"], line))

    def prop_probs(self, player_row: int, stat: str, line: float) -> tuple[float, float]:
        sims = {stat: self.sims[stat][[player_row]]}
        o, u = PropModel.over_under(sims, stat, line)
        return float(o[0]), float(u[0])


def load_schedule(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    files = sorted(Path(raw_dir).glob("espn_schedule_*.parquet"))
    if not files:
        raise FileNotFoundError(f"no espn_schedule_*.parquet in {raw_dir}")
    s = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    s["GAME_ID"] = s["GAME_ID"].astype(str)
    s["GAME_DATE"] = pd.to_datetime(s["GAME_DATE"]).dt.normalize()
    return s.drop_duplicates("GAME_ID")


def next_slate_date(schedule: pd.DataFrame, played_through) -> pd.Timestamp | None:
    up = schedule[(~schedule["COMPLETED"].astype(bool)) & (schedule["GAME_DATE"] > pd.Timestamp(played_through))]
    return None if up.empty else pd.Timestamp(up["GAME_DATE"].min())


def _placeholder_team_rows(team_df: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    last = team_df.sort_values("GAME_DATE").groupby("TEAM_ABBREVIATION").last()
    season = str(team_df.sort_values("GAME_DATE")["SEASON_ID"].iloc[-1])
    rows = []
    for g in games.itertuples(index=False):
        for team, opp, home in ((g.HOME, g.AWAY, True), (g.AWAY, g.HOME, False)):
            if team not in last.index:
                raise KeyError(f"no history for team {team}")
            rows.append({"SEASON_ID": season, "TEAM_ID": last.at[team, "TEAM_ID"], "TEAM_ABBREVIATION": team,
                         "GAME_ID": str(g.GAME_ID), "GAME_DATE": g.GAME_DATE,
                         "MATCHUP": f"{team} vs. {opp}" if home else f"{team} @ {opp}",
                         "IS_NEUTRAL": int(g.IS_NEUTRAL), "IS_NBA_CUP": int(g.IS_NBA_CUP),
                         "ESPN_TEAM_ID": last.at[team, "ESPN_TEAM_ID"] if "ESPN_TEAM_ID" in last else pd.NA,
                         "SOURCE": "placeholder"})
    return pd.DataFrame(rows)


def extend_team_frame(team_featured: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Played team-games plus placeholder rows for ``games``, with fatigue features recomputed."""
    base = team_featured.drop(columns=[c for c in FATIGUE_DERIVED if c in team_featured.columns])
    ph = _placeholder_team_rows(team_featured, games)
    ext = pd.concat([base, ph.astype({"TEAM_ID": base["TEAM_ID"].dtype})], ignore_index=True)
    ext["SEASON_ID"] = ext["SEASON_ID"].astype("string")
    ext["GAME_ID"] = ext["GAME_ID"].astype("string")
    return add_schedule_fatigue_features(ext)


def rotation_rows(player_games: pd.DataFrame, games: pd.DataFrame, rotation_games: int = 3) -> pd.DataFrame:
    """Placeholder player-game rows for each slate team's recent rotation."""
    pg = player_games.copy()
    pg["GAME_DATE"] = pd.to_datetime(pg["GAME_DATE"])
    active = pg[pd.to_numeric(pg["DNP"], errors="coerce").fillna(0).astype(int) != 1]
    active = active[active["PLAYER_ID"].notna() & (active["MIN"] > 0)]
    latest = active.sort_values("GAME_DATE").groupby("PLAYER_ID").last()
    rows = []
    for g in games.itertuples(index=False):
        for team, opp, home in ((g.HOME, g.AWAY, True), (g.AWAY, g.HOME, False)):
            tg = active[active["TEAM_ABBREVIATION"] == team]
            recent_ids = tg[["GAME_ID", "GAME_DATE"]].drop_duplicates().sort_values("GAME_DATE") \
                .tail(rotation_games)["GAME_ID"]
            pids = tg.loc[tg["GAME_ID"].isin(recent_ids), "PLAYER_ID"].unique()
            for pid in pids:
                lp = latest.loc[pid]
                if lp["TEAM_ABBREVIATION"] != team:
                    continue
                rows.append({"PLAYER_ID": pid, "PLAYER_NAME": lp["PLAYER_NAME"], "TEAM_ID": lp["TEAM_ID"],
                             "TEAM_ABBREVIATION": team, "GAME_ID": str(g.GAME_ID), "GAME_DATE": g.GAME_DATE,
                             "MATCHUP": f"{team} vs. {opp}" if home else f"{team} @ {opp}",
                             "MIN": 0.0, "PTS": 0.0, "REB": 0.0, "AST": 0.0, "FG3M": 0.0, "FG3A": 0.0,
                             "FGA": 0.0, "FTA": 0.0, "TOV": 0.0, "SEASON_ID": lp["SEASON_ID"],
                             "STARTER": int(lp["STARTER"]), "DNP": 0, "SOURCE": "placeholder"})
    out = pd.DataFrame(rows)
    return out.astype({"PLAYER_ID": pg["PLAYER_ID"].dtype, "TEAM_ID": pg["TEAM_ID"].dtype}) if len(out) else out


def project_slate(date=None, *, team_featured: pd.DataFrame | None = None,
                  player_games: pd.DataFrame | None = None, schedule: pd.DataFrame | None = None,
                  team_model: TeamModel | None = None, prop_model: PropModel | None = None,
                  n_sims: int = 10_000, seed: int = 0, min_player_games: int = 5,
                  min_proj_minutes: float = 8.0) -> Slate:
    """Projections for every game on ``date`` (default: the next unplayed date)."""
    team_featured = team_featured if team_featured is not None else \
        pd.read_parquet(PROCESSED_DIR / "team_games_featured.parquet")
    player_games = player_games if player_games is not None else \
        pd.read_parquet(PROCESSED_DIR / "player_games.parquet")
    schedule = schedule if schedule is not None else load_schedule()
    team_model = team_model or TeamModel.load(MODELS_DIR / "team_model.joblib")
    prop_model = prop_model or PropModel.load(MODELS_DIR / "prop_model.joblib")

    played = set(team_featured["GAME_ID"].astype(str))
    if date is None:
        date = next_slate_date(schedule, pd.to_datetime(team_featured["GAME_DATE"]).max())
        if date is None:
            raise ValueError("no unplayed games in the schedule")
    date = pd.Timestamp(date).normalize()
    games = schedule[(schedule["GAME_DATE"] == date) & ~schedule["GAME_ID"].isin(played)]
    if games.empty:
        raise ValueError(f"no unplayed games on {date.date()}")
    games = games.sort_values("GAME_ID").reset_index(drop=True)

    ext = extend_team_frame(team_featured, games)
    team_feats = build_team_pregame_features(ext)
    frame = build_game_frame(ext, team_feats=team_feats)
    frame = frame[frame["GAME_ID"].astype(str).isin(games["GAME_ID"])].copy()
    pred = team_model.predict(frame)
    gm = pd.DataFrame({
        "event_id": frame["GAME_ID"].astype(str).to_numpy(),
        "game_date": frame["GAME_DATE"].to_numpy(),
        "home": frame["H_TEAM_ABBREVIATION"].astype(str).to_numpy(),
        "away": frame["A_TEAM_ABBREVIATION"].astype(str).to_numpy(),
        "is_neutral": frame["IS_NEUTRAL"].astype(int).to_numpy(),
        "home_rest": frame["H_REST_DAYS"].to_numpy(), "away_rest": frame["A_REST_DAYS"].to_numpy(),
        "home_b2b": frame["H_IS_B2B"].to_numpy(), "away_b2b": frame["A_IS_B2B"].to_numpy(),
        "pred_pace": pred["PRED_PACE"].to_numpy(),
        "pred_home_pts": pred["PRED_HOME_PTS"].to_numpy(), "pred_away_pts": pred["PRED_AWAY_PTS"].to_numpy(),
        "pred_spread": pred["PRED_SPREAD_MARGIN"].to_numpy(), "pred_total": pred["PRED_TOTAL_PTS"].to_numpy(),
        "p_home_win": pred["P_HOME_WIN"].to_numpy(),
    })
    # confluence context: schedule density, altitude, pre-game opponent-adjusted DRTG / pace, sample size
    for side, pre in (("home", "H_"), ("away", "A_")):
        for col, src in (("3in4", "IS_3_IN_4"), ("4in6", "IS_4_IN_6"), ("alt_away", "IS_ALTITUDE_AWAY"),
                         ("drtg", "PRE_ADJ_DRTG_EWM"), ("pace", "PRE_ADJ_PACE_EWM"), ("gp", "GP_SEASON")):
            gm[f"{side}_{col}"] = frame[pre + src].to_numpy() if pre + src in frame else np.nan
    gm["lg_rtg"] = frame["LG_RTG_PRE"].to_numpy() if "LG_RTG_PRE" in frame else np.nan
    gm["lg_pace"] = frame["LG_PACE_PRE"].to_numpy() if "LG_PACE_PRE" in frame else np.nan
    gm["min_season_gp"] = frame["MIN_SEASON_GP"].to_numpy() if "MIN_SEASON_GP" in frame else np.nan
    cup = games.set_index("GAME_ID")["IS_NBA_CUP"]
    gm["is_cup"] = gm["event_id"].map(cup).fillna(0).astype(int)
    gm["game_label"] = gm["away"] + " @ " + gm["home"]

    ph = rotation_rows(player_games, games)
    ext_players = pd.concat([player_games, ph], ignore_index=True)
    feats = build_player_features(ext_players, team_feats=team_feats)
    is_new = feats["GAME_ID"].astype(str).isin(games["GAME_ID"])
    feats = feats[is_new & (feats["GP_PLAYER"] >= min_player_games)].reset_index(drop=True)
    proj = prop_model.project(feats)
    keep = (proj["PROJ_MIN"] >= min_proj_minutes).to_numpy()
    feats, proj = feats[keep].reset_index(drop=True), proj[keep].reset_index(drop=True)
    sims = prop_model.simulate(feats, n_sims=n_sims, seed=seed, proj=proj)

    home_of = gm.set_index("event_id")["home"]
    away_of = gm.set_index("event_id")["away"]
    players = pd.DataFrame({
        "row": np.arange(len(feats)), "event_id": feats["GAME_ID"].astype(str),
        "player_id": feats["PLAYER_ID"].astype("int64"), "player": feats["PLAYER_NAME"].astype(str),
        "team": feats["TEAM_ABBREVIATION"].astype(str), "starter": feats["STARTER"].astype(int),
        "proj_min": proj["PROJ_MIN"].round(2), "gp": feats["GP_PLAYER"].astype(int),
    })
    players["opp"] = [away_of[e] if t == home_of[e] else home_of[e] for e, t in zip(players["event_id"], players["team"])]
    _fill_projection_cols(players, proj, sims, feats)
    for col, src in ROLE_COLS.items():
        players[col] = feats[src].to_numpy() if src in feats else np.nan
    # per-36 form for the confluence gate: last-10 average vs the shrunk EWM rate
    min_l10 = pd.to_numeric(feats["MIN_L10"], errors="coerce").to_numpy("float64") if "MIN_L10" in feats \
        else np.full(len(feats), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        for s in PROP_STATS:
            parts = ["PTS", "REB", "AST"] if s == "PRA" else [s]
            if all(f"AVG10_{p}" in feats for p in parts):
                avg = sum(pd.to_numeric(feats[f"AVG10_{p}"], errors="coerce").to_numpy("float64") for p in parts)
                players[f"r36_l10_{s.lower()}"] = np.where(min_l10 > 0, avg / min_l10 * 36.0, np.nan)
            if all(f"RATE_{p}" in feats for p in parts):
                players[f"r36_ewm_{s.lower()}"] = 36.0 * sum(
                    pd.to_numeric(feats[f"RATE_{p}"], errors="coerce").to_numpy("float64") for p in parts)
    # unshrunk L5 / L10 / baseline counting form (current season once 5+ games) for Pillar 5 and guardrails
    players["gp_season"] = feats["GP_SEASON_PLAYER"].to_numpy() if "GP_SEASON_PLAYER" in feats else np.nan
    players["form_scope"] = feats["FORM_SCOPE"].to_numpy() if "FORM_SCOPE" in feats else ""
    for c in FORM_COLS:
        for pre in ("L5", "L10", "BASE"):
            src = f"FORM_{pre}_{c}"
            players[f"{pre.lower()}_{c.lower()}"] = pd.to_numeric(feats[src], errors="coerce").to_numpy("float64")                 if src in feats else np.nan
    players["today_starter"] = None
    players["role_status"] = ""          # set by apply_role_context; empty = unconfirmed, never REGULAR
    players["role_reason"] = ""
    players["role_basis"] = ""
    players["role_tier"] = ""            # 5-tier rotation role (models.rotation_role), set by apply_role_context
    players["role_bump_text"] = ""
    players["role_tier_reason"] = ""
    return Slate(date=date, games=gm.sort_values("event_id").reset_index(drop=True), players=players,
                 team_model=team_model, sims=sims, n_sims=n_sims, feats=feats, prop_model=prop_model, seed=seed)


# slate.players column -> feature column (role-split baselines, see models.prop_model)
ROLE_COLS = {"last_started": "LAST_GAME_STARTED", "starter_rate_l5": "STARTER_RATE_L5",
             "starter_rate_l10": "STARTER_RATE_L10", "min_last": "MIN_LAST",
             "min_starter": "MIN_STARTER", "min_bench": "MIN_BENCH", "n_starter": "N_STARTER",
             "n_bench": "N_BENCH", "usg_starter": "USG_STARTER", "usg_bench": "USG_BENCH"}


def _fill_projection_cols(players: pd.DataFrame, proj: pd.DataFrame, sims: dict, feats: pd.DataFrame,
                          rows=None) -> None:
    """Write proj_* / avg10_* / sim quantile columns (all rows, or only ``rows``)."""
    rows = np.arange(len(players)) if rows is None else np.asarray(rows)
    if len(rows) == 0:
        return
    idx = players.index[rows]
    players.loc[idx, "proj_min"] = proj["PROJ_MIN"].to_numpy()[rows].round(2)
    for s in PROP_STATS:
        players.loc[idx, f"proj_{s.lower()}"] = proj[f"PROJ_{s}"].to_numpy()[rows].round(2)
        players.loc[idx, f"avg10_{s.lower()}"] = feats[f"AVG10_{s}"].to_numpy()[rows].round(2) \
            if f"AVG10_{s}" in feats else np.nan
        q = np.quantile(sims[s][rows], SIM_QUANTILES, axis=1)
        for qq, v in zip(SIM_QUANTILES, q):
            players.loc[idx, f"sim_{s.lower()}_p{int(qq * 100)}"] = v


def apply_role_context(slate: Slate, lineups: dict[str, list[str]] | None, injuries: pd.DataFrame | None = None,
                       key_players: pd.DataFrame | None = None,
                       projected_lineups: dict[str, list[str]] | None = None) -> Slate:
    """Condition tonight's prop projections on each player's role (in place; returns ``slate``).

    ``TODAY_STARTER`` comes from the confirmed starting five in ``lineups``
    (None while a team's lineup is unconfirmed); ``ROLE_STATUS`` / ``ROLE_BASIS``
    from :func:`nba_quant.models.prop_model.assign_role_status`. Rows with a
    role basis are re-projected from that role's baseline and re-simulated, so
    their Monte Carlo over / under probabilities price the role they will
    actually play. A slate without model features (test fakes) only gets the
    badge columns.

    ``projected_lineups`` (ESPN depth-chart fives from
    :mod:`nba_quant.data.starting_lineups`) only feed the rotation-role badge
    (``projected_starter`` -> SPOT_START); they never set ``today_starter``."""
    from nba_quant.feeds.injuries_lineups import today_starter_flags
    pl = slate.players
    if pl is None or not len(pl):
        return slate
    pl["today_starter"] = pd.Series(today_starter_flags(pl, lineups), index=pl.index, dtype=object)
    proj_only = {t: v for t, v in (projected_lineups or {}).items() if t not in (lineups or {})}
    pl["projected_starter"] = pd.Series(today_starter_flags(pl, proj_only), index=pl.index, dtype=object)
    pl["lineup_status"] = [("confirmed" if t in (lineups or {}) else "projected" if t in proj_only else "")
                           for t in pl["team"].astype(str)]
    feats = getattr(slate, "feats", None)
    frame = pd.DataFrame({"team": pl["team"].to_numpy(), "player": pl["player"].to_numpy(),
                          "TODAY_STARTER": pl["today_starter"].to_numpy()})
    for col, src in ROLE_COLS.items():
        if feats is not None and src in feats:
            frame[src] = feats[src].to_numpy()
        elif col in pl:
            frame[src] = pl[col].to_numpy()
    roles = assign_role_status(frame, key_players, injuries)
    pl["role_status"] = roles["ROLE_STATUS"].to_numpy()
    pl["role_reason"] = roles["ROLE_REASON"].to_numpy()
    pl["role_basis"] = roles["ROLE_BASIS"].to_numpy()
    model = getattr(slate, "prop_model", None)
    rows = np.flatnonzero(pl["role_basis"].astype(str).ne("").to_numpy())
    if feats is None or model is None or not len(rows) or not getattr(slate, "sims", None):
        _apply_role_tiers(pl, key_players, injuries)
        return slate
    f2 = feats.copy()
    f2["ROLE_BASIS"] = pl["role_basis"].to_numpy()
    known = pl["today_starter"].map(lambda v: v is not None).to_numpy()
    f2.loc[known, "STARTER"] = pl.loc[known, "today_starter"].astype(bool).astype(int).to_numpy()
    sub = f2.iloc[rows].reset_index(drop=True)
    proj = model.project(sub)
    sims = model.simulate(sub, n_sims=slate.n_sims, seed=int(getattr(slate, "seed", 0)) + 1, proj=proj)
    for s, arr in sims.items():
        if s in slate.sims:
            slate.sims[s][rows] = arr.astype(slate.sims[s].dtype)
    full_proj = pd.DataFrame(index=range(len(pl)), columns=proj.columns, dtype="float64")
    full_proj.iloc[rows] = proj.to_numpy()
    full_sims = {s: slate.sims[s] for s in PROP_STATS}
    _fill_projection_cols(pl, full_proj, full_sims, feats, rows)
    pl.loc[pl.index[known], "starter"] = f2.loc[known, "STARTER"].to_numpy()
    _apply_role_tiers(pl, key_players, injuries)
    return slate


def _apply_role_tiers(pl: pd.DataFrame, key_players: pd.DataFrame | None, injuries: pd.DataFrame | None) -> None:
    """``role_tier`` (STARTER / ROTATION / SPOT_START / ROLE_BUMP / LIMITED), ``role_bump_text`` and
    ``role_tier_reason`` from the role-conditioned projections (display / export only)."""
    from nba_quant.models.rotation_role import classify_rotation_roles
    tiers = classify_rotation_roles(pl, key_players, injuries)
    pl["role_tier"] = tiers["ROLE"].to_numpy()
    pl["role_bump_text"] = tiers["ROLE_BUMP_TEXT"].to_numpy()
    pl["role_tier_reason"] = tiers["ROLE_TIER_REASON"].to_numpy()


def model_probs_for_offers(slate: Slate, offers: pd.DataFrame) -> pd.DataFrame:
    """Raw (unshrunk) model probability for every distinct quoted selection/line."""
    from nba_quant.pricing.ontario_pricer import PROP_MARKET_STAT
    keys = offers[["event_id", "market", "player", "line", "selection"]].copy()
    keys["player"] = keys["player"].fillna("")
    keys = keys.drop_duplicates()
    pl = slate.players.set_index(["event_id", "player"])["row"]
    games = slate.games.set_index("event_id")
    roles = slate.players["role_status"] if "role_status" in slate.players else None
    tiers = slate.players["role_tier"] if "role_tier" in slate.players else None
    bumps = slate.players["role_bump_text"] if "role_bump_text" in slate.players else None
    out = []
    for r in keys.itertuples(index=False):
        p = np.nan
        team = ""
        role = tier = bump = ""
        if r.event_id in games.index:
            g = games.loc[r.event_id]
            if r.market == "h2h":
                ph = slate.home_win_prob(r.event_id)
                p = ph if r.selection == "home" else 1 - ph
            elif r.market == "spreads":
                ph = slate.home_cover_prob(r.event_id, r.line)
                p = ph if r.selection == "home" else 1 - ph
            elif r.market == "totals":
                po = slate.over_prob(r.event_id, r.line)
                p = po if r.selection == "over" else 1 - po
            elif r.market in PROP_MARKET_STAT and (r.event_id, r.player) in pl.index:
                row = pl.loc[(r.event_id, r.player)]
                row = int(row.iloc[0]) if isinstance(row, pd.Series) else int(row)
                o, u = slate.prop_probs(row, PROP_MARKET_STAT[r.market], r.line)
                p = o if r.selection == "over" else u
                team = slate.players.at[row, "team"]
                role = "" if roles is None else str(roles.iloc[row] or "")
                tier = "" if tiers is None else str(tiers.iloc[row] or "")
                bump = "" if bumps is None else str(bumps.iloc[row] or "")
            if r.market in ("h2h", "spreads"):
                team = g["home"] if r.selection == "home" else g["away"]
        out.append({"event_id": r.event_id, "market": r.market, "player": r.player, "line": r.line,
                    "selection": r.selection, "model_p_raw": p, "team": team, "role_status": role,
                    "role_tier": tier, "role_bump_text": bump,
                    "game_label": games.at[r.event_id, "game_label"] if r.event_id in games.index else ""})
    return pd.DataFrame(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Project the next unplayed slate with the saved models")
    ap.add_argument("--date", default=None)
    ap.add_argument("--n-sims", type=int, default=10_000)
    args = ap.parse_args(argv)
    s = project_slate(args.date, n_sims=args.n_sims)
    pd.set_option("display.width", 200)
    print(f"slate {s.date.date()}: {len(s.games)} games, {len(s.players)} players")
    print(s.games[["game_label", "pred_away_pts", "pred_home_pts", "pred_total", "pred_spread", "p_home_win"]]
          .round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
