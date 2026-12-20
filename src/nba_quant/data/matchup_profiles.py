"""Play-type, shooting-zone and matchup profiles for every slate player (PropsMadness-style).

For each player on tonight's slate this builds:

* ``dpt``: his top 2 play types (share of his possessions) paired with tonight's
  opponent defensive rank for that play type (``#1`` best defense .. ``#30`` weakest).
* ``dsz``: his top 2 shooting zones (Restricted Area, Paint (Non-RA), Mid-Range,
  Corner 3, Above-the-Break 3) and top 2 shot types (Catch & Shoot, < 10 ft,
  Pull-Up), each with the opponent's defensive rank.
* ``grade``: composite matchup grade ``A+`` .. ``F`` from a 0-100 score::

      40% play-type defense rank + 30% zone defense rank
      + 15% opponent stat allowance rank + 15% opponent pace / DRtg rank

  (each rank mapped to 0..1 where ``#30`` = 1.0 = best for the offense).
* ``game_log``: last 20 current-season games (date, opp, home, min, pts, reb,
  ast, fg3m, pra, spread, started). ``spread`` is the team's **final margin**
  in that game: no historical closing lines are stored, so the realized
  margin stands in for it.
* ``splits``: With / Without deltas for every ``OUT`` / ``DOUBTFUL`` teammate
  averaging ``>= 24`` MPG this season.

Sources
    **live**: ``stats.nba.com`` through ``nba_api`` (``SynergyPlayTypes``
    offensive / defensive, ``LeagueDashPlayerShotLocations``,
    ``LeagueDashTeamShotLocations`` (opponent), ``LeagueDashPlayerPtShot``),
    polite jittered delays, short timeouts and retries. One probe request
    decides the day: if it fails the whole build goes offline (no retry storm).
    ``NBA_MATCHUP_LIVE=0`` skips the live attempt entirely.

    **offline_proxy** (deterministic): when ``stats.nba.com`` is unreachable
    (it blocks scripted clients from many networks), shares are estimated from
    each player's current-season box-score profile in ``player_games.parquet``
    and defensive ranks from opponent-allowed box scores in
    ``team_games_featured.parquet``. Same inputs always give the same output.

Daily cache: ``data/cache/matchup_profiles/profiles_<date>.json`` (the league
distributions + team ranks are reused for the rest of the day; per-player
pairings, game logs and injury splits are rebuilt on every call because the
injury report moves between waves).
"""

from __future__ import annotations

import json
import logging
import math
import os
import random
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from nba_quant import DATA_DIR, PROCESSED_DIR

logger = logging.getLogger(__name__)

CACHE_DIR = DATA_DIR / "cache" / "matchup_profiles"
LIVE_ENV = "NBA_MATCHUP_LIVE"
SRC_LIVE, SRC_OFFLINE = "live", "offline_proxy"

# Synergy code -> display name
PLAY_TYPES: dict[str, str] = {
    "PRBallHandler": "PnR Ball Handler", "Spotup": "Spot Up", "Transition": "Transition",
    "PRRollman": "PnR Roll Man", "Isolation": "Isolation", "Cut": "Cut", "Handoff": "Handoff",
    "Postup": "Post Up", "OffScreen": "Off Screen",
}
ZONES: tuple[str, ...] = ("Restricted Area", "Paint (Non-RA)", "Mid-Range", "Corner 3", "Above-the-Break 3")
SHOT_TYPES: tuple[str, ...] = ("Catch & Shoot", "< 10 ft", "Pull-Up")
ALLOW_STATS: tuple[str, ...] = ("PTS", "REB", "AST", "FG3M", "PRA", "PR", "PA", "RA")

GRADE_WEIGHTS = {"play_type": 0.40, "zone": 0.30, "allowance": 0.15, "pace_drtg": 0.15}
GRADE_CUTS: tuple[tuple[float, str], ...] = ((85, "A+"), (75, "A"), (67, "B+"), (58, "B"), (50, "C+"),
                                            (42, "C"), (33, "D"))
KEY_TEAMMATE_MPG = 24.0
SPLIT_STATUSES = ("OUT", "DOUBTFUL")
GAME_LOG_N = 20

# offline proxy: which opponent-allowed metric stands in for each play type / zone / shot type defense
PROXY_METRIC: dict[str, str] = {
    "PnR Ball Handler": "ast_100", "Spot Up": "fg3m_100", "Transition": "pace_drtg", "PnR Roll Man": "fg2m_100",
    "Isolation": "drtg", "Cut": "fg2m_100", "Handoff": "fg3m_100", "Post Up": "fg2m_100", "Off Screen": "fg3m_100",
    "Restricted Area": "fg2m_100", "Paint (Non-RA)": "fg2m_100", "Mid-Range": "drtg", "Corner 3": "fg3m_100",
    "Above-the-Break 3": "fg3m_100", "Catch & Shoot": "fg3m_100", "< 10 ft": "fg2m_100", "Pull-Up": "drtg",
}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def norm_key(name) -> str:
    from nba_quant.pricing.risk_gate import norm_name
    return norm_name(name)


def player_key(name, team) -> str:
    return f"{norm_key(name)}|{str(team or '').upper()}"


def rank_series(values: pd.Series, *, higher_is_weaker: bool = True) -> pd.Series:
    """Defensive rank 1..N: ``#1`` = best defense. ``higher_is_weaker``: a larger allowed value is worse D."""
    v = pd.to_numeric(values, errors="coerce")
    r = v.rank(method="min", ascending=higher_is_weaker)
    return r.fillna(len(v) / 2 + 0.5).astype(int)


def rank_goodness(rank, n_teams: int = 30) -> float:
    """Rank -> 0..1 for the offense (``#30`` weakest D = 1.0, ``#1`` = 0.0)."""
    try:
        r = float(rank)
    except (TypeError, ValueError):
        return 0.5
    if not math.isfinite(r) or n_teams <= 1:
        return 0.5
    return float(np.clip((r - 1) / (n_teams - 1), 0.0, 1.0))


def letter_grade(score: float) -> str:
    for cut, g in GRADE_CUTS:
        if score >= cut - 1e-9:
            return g
    return "F"


def _num(v, default=None):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def _r(v, nd=1):
    f = _num(v)
    return None if f is None else round(f, nd)


def current_season(player_games: pd.DataFrame) -> str:
    return str(player_games.sort_values("GAME_DATE")["SEASON_ID"].astype(str).iloc[-1])


def _active(pg: pd.DataFrame) -> pd.DataFrame:
    out = pg.copy()
    out["GAME_DATE"] = pd.to_datetime(out["GAME_DATE"])
    if "DNP" in out:
        out = out[pd.to_numeric(out["DNP"], errors="coerce").fillna(0).astype(int) != 1]
    return out[pd.to_numeric(out["MIN"], errors="coerce").fillna(0) > 0]


# --------------------------------------------------------------------------- #
# Team defense (offline): opponent-allowed box scores -> ranks
# --------------------------------------------------------------------------- #
def team_defense_table(team_games: pd.DataFrame, season: str | None = None, as_of=None) -> pd.DataFrame:
    """Per-team allowed rates (per 100 opponent possessions), DRtg and pace, current season."""
    tg = team_games.copy()
    tg["GAME_DATE"] = pd.to_datetime(tg["GAME_DATE"])
    tg["GAME_ID"] = tg["GAME_ID"].astype(str)
    if as_of is not None:
        tg = tg[tg["GAME_DATE"] < pd.Timestamp(as_of)]
    season = season or str(tg.sort_values("GAME_DATE")["SEASON_ID"].astype(str).iloc[-1])
    tg = tg[tg["SEASON_ID"].astype(str) == season]
    cols = ["GAME_ID", "TEAM_ABBREVIATION", "PTS", "FGM", "FGA", "FG3M", "FG3A", "FTA", "AST", "REB", "OREB", "TOV",
            "POSS"]
    cols = [c for c in cols if c in tg]
    opp = tg[cols].rename(columns={c: f"O_{c}" for c in cols if c != "GAME_ID"})
    j = tg.merge(opp, on="GAME_ID")
    j = j[j["TEAM_ABBREVIATION"] != j["O_TEAM_ABBREVIATION"]]
    if j.empty:
        return pd.DataFrame(columns=["team", "gp", "drtg", "pace", "fg3m_100", "fg2m_100", "ast_100",
                                     "allow_PTS", "allow_REB", "allow_AST", "allow_FG3M", "allow_PRA"])
    j["O_FG2M"] = j["O_FGM"] - j["O_FG3M"]
    agg = j.groupby("TEAM_ABBREVIATION").agg(
        gp=("GAME_ID", "nunique"), opp_poss=("O_POSS", "sum"), opp_pts=("O_PTS", "sum"),
        fg3m=("O_FG3M", "sum"), fg2m=("O_FG2M", "sum"), ast=("O_AST", "sum"), reb=("O_REB", "sum"),
        poss=("POSS", "sum"))
    out = pd.DataFrame({"team": agg.index, "gp": agg["gp"].to_numpy()})
    p100 = agg["opp_poss"].replace(0, np.nan) / 100.0
    out["drtg"] = (agg["opp_pts"] / p100).to_numpy()
    out["pace"] = ((agg["poss"] + agg["opp_poss"]) / (2 * agg["gp"])).to_numpy()
    out["fg3m_100"] = (agg["fg3m"] / p100).to_numpy()
    out["fg2m_100"] = (agg["fg2m"] / p100).to_numpy()
    out["ast_100"] = (agg["ast"] / p100).to_numpy()
    out["allow_PTS"] = (agg["opp_pts"] / agg["gp"]).to_numpy()
    out["allow_REB"] = (agg["reb"] / agg["gp"]).to_numpy()
    out["allow_AST"] = (agg["ast"] / agg["gp"]).to_numpy()
    out["allow_FG3M"] = (agg["fg3m"] / agg["gp"]).to_numpy()
    out["allow_PRA"] = out["allow_PTS"] + out["allow_REB"] + out["allow_AST"]
    out["allow_PR"] = out["allow_PTS"] + out["allow_REB"]
    out["allow_PA"] = out["allow_PTS"] + out["allow_AST"]
    out["allow_RA"] = out["allow_REB"] + out["allow_AST"]
    return out.reset_index(drop=True)


def offline_team_ranks(team_games: pd.DataFrame, season: str | None = None, as_of=None) -> dict[str, dict]:
    """team -> {play type / zone / shot type / ``allow_<STAT>`` / ``pace_drtg`` -> rank (#1 best D)}."""
    d = team_defense_table(team_games, season, as_of)
    if d.empty:
        return {}
    ranks = pd.DataFrame({"team": d["team"]})
    for m in ("drtg", "fg3m_100", "fg2m_100", "ast_100"):
        ranks[m] = rank_series(d[m])
    # pace / DRtg: fast pace and a leaky defense both help the offense
    ranks["pace_drtg"] = rank_series(d["pace"].rank() + d["drtg"].rank())
    for s in ALLOW_STATS:
        ranks[f"allow_{s}"] = rank_series(d[f"allow_{s}"])
    out = {}
    for r in ranks.to_dict(orient="records"):
        t = r.pop("team")
        row = {k: int(v) for k, v in r.items()}
        for label, metric in PROXY_METRIC.items():
            row[label] = row[metric]
        out[t] = row
    return out


# --------------------------------------------------------------------------- #
# Player distributions (offline proxy)
# --------------------------------------------------------------------------- #
def _season_rates(pg: pd.DataFrame) -> pd.DataFrame:
    a = _active(pg)
    for c in ("MIN", "PTS", "REB", "AST", "FG3M", "FG3A", "FGA", "FTA", "TOV"):
        a[c] = pd.to_numeric(a.get(c, 0), errors="coerce").fillna(0.0)
    a = a.sort_values("GAME_DATE")
    g = a.groupby("PLAYER_ID").agg(player=("PLAYER_NAME", "last"), team=("TEAM_ABBREVIATION", "last"),
                                   gp=("GAME_ID", "nunique"), MIN=("MIN", "sum"), PTS=("PTS", "sum"),
                                   REB=("REB", "sum"), AST=("AST", "sum"), FG3A=("FG3A", "sum"),
                                   FGA=("FGA", "sum"), FTA=("FTA", "sum"))
    return g.reset_index()


def proxy_distributions(row: dict) -> tuple[dict, dict, dict]:
    """(play-type shares, zone shares, shot-type shares) from one player's season totals.

    A transparent box-score heuristic: assist-heavy usage -> PnR ball handler,
    3PA volume without creation -> spot up / catch & shoot, rebounding bigs with
    few threes -> roll man / cut / restricted area, FTA + 2PA creation ->
    isolation / post up / mid-range / pull-up. Shares sum to 1 within each group."""
    mins = max(_num(row.get("MIN"), 0.0), 1.0)
    per36 = {k: 36.0 * _num(row.get(k), 0.0) / mins for k in ("PTS", "REB", "AST", "FG3A", "FGA", "FTA")}
    fga = max(per36["FGA"], 0.1)
    three = float(np.clip(per36["FG3A"] / fga, 0.0, 1.0))
    two = 1.0 - three
    ast, reb, fta = per36["AST"], per36["REB"], per36["FTA"]
    creator = float(np.clip(ast / 8.0, 0.0, 1.0))
    big = float(np.clip(reb / 12.0, 0.0, 1.0)) * two
    pt = {
        "PnR Ball Handler": 1.3 * ast + 0.25 * fga * two * creator,
        "Spot Up": 1.4 * per36["FG3A"] * (1.0 - 0.7 * creator) + 0.3,
        "Transition": 1.2 + 0.10 * per36["PTS"],
        "PnR Roll Man": 4.0 * big * (1.0 - creator) + 0.1,
        "Isolation": 0.18 * fga * two * (0.5 + creator) + 0.15 * fta,
        "Cut": 2.5 * big + 0.4 * two,
        "Handoff": 0.25 * per36["FG3A"] * (1.0 - big) + 0.1 * ast,
        "Post Up": 2.0 * big * float(np.clip(fta / max(fga, 1.0) * 2.0, 0.0, 1.5)),
        "Off Screen": 0.20 * per36["FG3A"] * (1.0 - creator),
    }
    corner = 0.30 - 0.15 * creator                   # catch-and-shoot wings live in the corners
    paint_w = 0.35 + 0.65 * big
    rim_frac = float(np.clip(0.35 + 0.45 * big + 0.15 * float(np.clip(fta / fga, 0, 1)), 0.2, 0.85))
    mid_frac = float(np.clip(0.30 * creator + 0.10, 0.05, 0.45)) * (1.0 - 0.6 * big)
    paint_nra = max(two * (1.0 - rim_frac - mid_frac), 0.0) * paint_w
    zones = {
        "Restricted Area": two * rim_frac,
        "Paint (Non-RA)": paint_nra,
        "Mid-Range": two * mid_frac,
        "Corner 3": three * corner,
        "Above-the-Break 3": three * (1.0 - corner),
    }
    pull = float(np.clip(0.15 + 0.6 * creator, 0.1, 0.8))
    shots = {"Catch & Shoot": three * (1.0 - pull) + 0.05 * two,
             "< 10 ft": zones["Restricted Area"] + 0.6 * zones["Paint (Non-RA)"],
             "Pull-Up": three * pull + zones["Mid-Range"]}

    def norm(d):
        tot = sum(max(v, 0.0) for v in d.values())
        return {k: (max(v, 0.0) / tot if tot > 0 else 1.0 / len(d)) for k, v in d.items()}

    return norm(pt), norm(zones), norm(shots)


def offline_player_distributions(player_games: pd.DataFrame, season: str | None = None, as_of=None) -> dict[str, dict]:
    """player_key -> {"play_types": {...}, "zones": {...}, "shot_types": {...}} for the current season."""
    pg = player_games.copy()
    pg["GAME_DATE"] = pd.to_datetime(pg["GAME_DATE"])
    if as_of is not None:
        pg = pg[pg["GAME_DATE"] < pd.Timestamp(as_of)]
    season = season or current_season(pg)
    pg = pg[pg["SEASON_ID"].astype(str) == season]
    out = {}
    for r in _season_rates(pg).to_dict(orient="records"):
        pt, zn, st = proxy_distributions(r)
        out[player_key(r["player"], r["team"])] = {"play_types": pt, "zones": zn, "shot_types": st}
    return out


# --------------------------------------------------------------------------- #
# Live (stats.nba.com via nba_api)
# --------------------------------------------------------------------------- #
LIVE_TIMEOUT_S = 12
LIVE_ATTEMPTS = 2


def live_enabled(environ=None) -> bool:
    env = os.environ if environ is None else environ
    return str(env.get(LIVE_ENV, "1")).strip().lower() not in ("0", "false", "no", "off")


def nba_season_str(day) -> str:
    d = pd.Timestamp(day)
    start = d.year if d.month >= 9 else d.year - 1
    return f"{start}-{str(start + 1)[-2:]}"


def _result_frame(raw: dict, idx: int = 0) -> pd.DataFrame:
    """First result set of a stats.nba.com JSON payload as a frame (handles ``resultSet``/``resultSets``)."""
    rs = raw.get("resultSets", raw.get("resultSet"))
    if isinstance(rs, dict):
        rs = [rs]
    s = (rs or [])[idx]
    headers = s["headers"]
    if headers and isinstance(headers[0], dict):          # shot-location payloads: two header rows
        groups = next(h for h in headers if h.get("name") == "SHOT_CATEGORY")
        cols = next(h for h in headers if h.get("name") == "columns")["columnNames"]
        skip = int(groups.get("columnsToSkip", 0))
        names = list(cols[:skip])
        for g in groups["columnNames"]:
            names += [f"{g}|FGM", f"{g}|FGA", f"{g}|FG_PCT"]
        return pd.DataFrame(s["rowSet"], columns=names[:len(s["rowSet"][0])] if s["rowSet"] else names)
    return pd.DataFrame(s["rowSet"], columns=headers)


def parse_live_play_types(off: dict[str, pd.DataFrame], dfn: dict[str, pd.DataFrame]) -> tuple[dict, dict]:
    """Synergy offensive player frames + defensive team frames (keyed by Synergy code) ->
    (player_key -> play-type shares, team -> {play type: rank by PPP allowed})."""
    shares: dict[str, dict] = {}
    for code, df in off.items():
        label = PLAY_TYPES.get(code)
        if label is None or df is None or df.empty:
            continue
        for r in df.to_dict(orient="records"):
            k = player_key(r.get("PLAYER_NAME"), r.get("TEAM_ABBREVIATION"))
            shares.setdefault(k, {})[label] = shares.get(k, {}).get(label, 0.0) + (_num(r.get("POSS_PCT"), 0.0) or 0.0)
    for k, d in shares.items():
        tot = sum(d.values())
        shares[k] = {p: v / tot for p, v in d.items()} if tot > 0 else d
    ranks: dict[str, dict] = {}
    for code, df in dfn.items():
        label = PLAY_TYPES.get(code)
        if label is None or df is None or df.empty:
            continue
        rk = rank_series(df["PPP"])
        for t, r in zip(df["TEAM_ABBREVIATION"], rk):
            ranks.setdefault(str(t), {})[label] = int(r)
    return shares, ranks


def _zone_cols(df: pd.DataFrame, zone_src: str) -> pd.Series:
    c = f"{zone_src}|FGA"
    return pd.to_numeric(df[c], errors="coerce").fillna(0.0) if c in df else pd.Series(0.0, index=df.index)


def parse_live_zones(player_loc: pd.DataFrame, team_opp_loc: pd.DataFrame,
                     team_names: dict[str, str] | None = None) -> tuple[dict, dict]:
    """Shot-location frames (columns ``<zone>|FGA``) -> (player_key -> zone shares, team -> {zone: rank}).

    Opponent FG% allowed per zone ranks the defense (lower allowed = #1)."""
    shares: dict[str, dict] = {}
    if player_loc is not None and len(player_loc):
        ra = _zone_cols(player_loc, "Restricted Area")
        paint = _zone_cols(player_loc, "In The Paint (Non-RA)")
        mid = _zone_cols(player_loc, "Mid-Range")
        corner = _zone_cols(player_loc, "Left Corner 3") + _zone_cols(player_loc, "Right Corner 3")
        atb = _zone_cols(player_loc, "Above the Break 3")
        tot = (ra + paint + mid + corner + atb).replace(0, np.nan)
        for i, r in player_loc.iterrows():
            if not np.isfinite(tot[i]):
                continue
            shares[player_key(r.get("PLAYER_NAME"), r.get("TEAM_ABBREVIATION"))] = {
                "Restricted Area": ra[i] / tot[i], "Paint (Non-RA)": paint[i] / tot[i], "Mid-Range": mid[i] / tot[i],
                "Corner 3": corner[i] / tot[i], "Above-the-Break 3": atb[i] / tot[i]}
    ranks: dict[str, dict] = {}
    if team_opp_loc is not None and len(team_opp_loc):
        def pct(z):
            c = f"{z}|FG_PCT"
            return pd.to_numeric(team_opp_loc[c], errors="coerce") if c in team_opp_loc else pd.Series(np.nan, index=team_opp_loc.index)
        zmap = {"Restricted Area": pct("Restricted Area"), "Paint (Non-RA)": pct("In The Paint (Non-RA)"),
                "Mid-Range": pct("Mid-Range"),
                "Corner 3": (pct("Left Corner 3") + pct("Right Corner 3")) / 2, "Above-the-Break 3": pct("Above the Break 3")}
        names = team_opp_loc.get("TEAM_ABBREVIATION")
        if names is None:
            names = team_opp_loc["TEAM_NAME"].map(lambda n: (team_names or {}).get(str(n), str(n)))
        for z, v in zmap.items():
            for t, rk in zip(names, rank_series(v)):
                ranks.setdefault(str(t), {})[z] = int(rk)
    return shares, ranks


def parse_live_shot_types(frames: dict[str, pd.DataFrame], total_fga: dict[str, float]) -> dict:
    """PtShot frames keyed by shot type -> player_key -> shot-type shares of total FGA."""
    out: dict[str, dict] = {}
    for label, df in frames.items():
        if df is None or df.empty:
            continue
        for r in df.to_dict(orient="records"):
            k = player_key(r.get("PLAYER_NAME"), r.get("PLAYER_LAST_TEAM_ABBREVIATION"))
            tot = total_fga.get(k)
            if tot:
                out.setdefault(k, {})[label] = (_num(r.get("FGA"), 0.0) or 0.0) / tot
    return out


class LiveSource:
    """stats.nba.com via ``nba_api`` with polite delays, short timeouts and retries (never raises past
    :meth:`fetch_all`, which returns None when the site is unreachable)."""

    def __init__(self, season: str, *, sleep: Callable[[float], None] = time.sleep, timeout: int = LIVE_TIMEOUT_S,
                 attempts: int = LIVE_ATTEMPTS):
        self.season, self.sleep, self.timeout, self.attempts = season, sleep, timeout, attempts

    def _call(self, fn: Callable[[], dict]) -> dict:
        last = None
        for i in range(self.attempts):
            self.sleep(random.uniform(0.8, 1.4))
            try:
                return fn()
            except Exception as e:  # noqa: BLE001 - network / parse errors are all retryable here
                last = e
                if i + 1 < self.attempts:
                    self.sleep(2.0 * (2 ** i))
        raise RuntimeError(f"stats.nba.com unreachable ({type(last).__name__})") from last

    def _endpoint(self, cls, **kw) -> dict:
        from nba_quant.ingest.nba_loader import NBA_STATS_HEADERS
        return cls(headers=NBA_STATS_HEADERS, timeout=self.timeout, **kw).get_dict()

    def fetch_all(self) -> dict | None:
        try:
            from nba_api.stats.endpoints import (leaguedashplayerptshot, leaguedashplayershotlocations,
                                                 leaguedashteamshotlocations, synergyplaytypes)
        except ImportError:
            logger.info("nba_api not installed; matchup profiles use the offline proxy")
            return None
        syn = synergyplaytypes.SynergyPlayTypes
        try:
            # probe first: one request decides whether the day goes live
            probe = self._call(lambda: self._endpoint(syn, season=self.season, player_or_team_abbreviation="T",
                                                      play_type_nullable="PRBallHandler",
                                                      type_grouping_nullable="defensive",
                                                      season_type_all_star="Regular Season"))
            dfn = {"PRBallHandler": _result_frame(probe)}
            off = {}
            for code in PLAY_TYPES:
                if code != "PRBallHandler":
                    dfn[code] = _result_frame(self._call(lambda c=code: self._endpoint(
                        syn, season=self.season, player_or_team_abbreviation="T", play_type_nullable=c,
                        type_grouping_nullable="defensive", season_type_all_star="Regular Season")))
                off[code] = _result_frame(self._call(lambda c=code: self._endpoint(
                    syn, season=self.season, player_or_team_abbreviation="P", play_type_nullable=c,
                    type_grouping_nullable="offensive", season_type_all_star="Regular Season")))
            ploc = _result_frame(self._call(lambda: self._endpoint(
                leaguedashplayershotlocations.LeagueDashPlayerShotLocations, season=self.season,
                distance_range="By Zone")))
            tloc = _result_frame(self._call(lambda: self._endpoint(
                leaguedashteamshotlocations.LeagueDashTeamShotLocations, season=self.season,
                distance_range="By Zone", measure_type_simple="Opponent")))
            pts = {}
            for label, kw in (("Catch & Shoot", {"general_range_nullable": "Catch and Shoot"}),
                              ("Pull-Up", {"general_range_nullable": "Pull Ups"}),
                              ("< 10 ft", {"shot_dist_range_nullable": "<10 ft"})):
                pts[label] = _result_frame(self._call(lambda k=kw: self._endpoint(
                    leaguedashplayerptshot.LeagueDashPlayerPtShot, season=self.season, **k)))
        except Exception as e:  # noqa: BLE001
            logger.warning("stats.nba.com matchup data unavailable (%s); using the offline proxy", e)
            return None
        return {"off": off, "def": dfn, "player_loc": ploc, "team_loc": tloc, "pt_shot": pts}


def live_distributions(raw: dict, team_names: dict[str, str] | None = None) -> tuple[dict, dict]:
    """Raw live frames -> (player_key -> distributions, team -> ranks)."""
    pt_shares, pt_ranks = parse_live_play_types(raw.get("off") or {}, raw.get("def") or {})
    zn_shares, zn_ranks = parse_live_zones(raw.get("player_loc"), raw.get("team_loc"), team_names)
    ploc = raw.get("player_loc")
    total = {}
    if ploc is not None and len(ploc):
        fga_cols = [c for c in ploc.columns if c.endswith("|FGA") and not c.startswith("Backcourt")]
        for _, r in ploc.iterrows():
            total[player_key(r.get("PLAYER_NAME"), r.get("TEAM_ABBREVIATION"))] = float(
                sum(_num(r[c], 0.0) or 0.0 for c in fga_cols))
    st_shares = parse_live_shot_types(raw.get("pt_shot") or {}, total)
    players = {}
    for k in set(pt_shares) | set(zn_shares):
        players[k] = {"play_types": pt_shares.get(k, {}), "zones": zn_shares.get(k, {}),
                      "shot_types": st_shares.get(k, {})}
    ranks: dict[str, dict] = {}
    for src in (pt_ranks, zn_ranks):
        for t, d in src.items():
            ranks.setdefault(t, {}).update(d)
    return players, ranks


# --------------------------------------------------------------------------- #
# Game logs + teammate splits
# --------------------------------------------------------------------------- #
def team_margins(team_games: pd.DataFrame) -> dict[tuple[str, str], float]:
    """(GAME_ID, team) -> final margin (team PTS - opponent PTS)."""
    tg = team_games
    if "OPP_PTS" in tg:
        return {(str(g), str(t)): float(p) - float(o)
                for g, t, p, o in zip(tg["GAME_ID"], tg["TEAM_ABBREVIATION"], tg["PTS"], tg["OPP_PTS"])
                if pd.notna(p) and pd.notna(o)}
    return {}


def game_log(player_games: pd.DataFrame, name: str, team: str, *, season: str, margins: dict,
             n: int = GAME_LOG_N, as_of=None) -> list[dict]:
    a = _active(player_games)
    a = a[(a["SEASON_ID"].astype(str) == season) & (a["PLAYER_NAME"].map(norm_key) == norm_key(name))]
    if as_of is not None:
        a = a[a["GAME_DATE"] < pd.Timestamp(as_of)]
    a = a.sort_values("GAME_DATE").tail(n)
    out = []
    for r in a.to_dict(orient="records")[::-1]:
        m = str(r.get("MATCHUP") or "")
        home = " vs. " in m
        opp = m.split(" vs. ")[-1] if home else m.split(" @ ")[-1]
        pts, reb, ast = (float(r.get(k) or 0) for k in ("PTS", "REB", "AST"))
        out.append({"date": pd.Timestamp(r["GAME_DATE"]).strftime("%Y-%m-%d"), "opp": opp.strip(), "home": home,
                    "min": _r(r.get("MIN")), "pts": pts, "reb": reb, "ast": ast, "fg3m": float(r.get("FG3M") or 0),
                    "pra": pts + reb + ast, "pr": pts + reb, "pa": pts + ast, "ra": reb + ast, "spread": margins.get((str(r["GAME_ID"]), str(r["TEAM_ABBREVIATION"]))),
                    "started": bool(int(r.get("STARTER") or 0))})
    return out


def _avg(rows: pd.DataFrame) -> dict:
    if rows.empty:
        return {k: None for k in ("min", "pts", "reb", "ast", "fg3m", "pra", "pr", "pa", "ra")}
    pts, reb, ast = (pd.to_numeric(rows[c], errors="coerce").mean() for c in ("PTS", "REB", "AST"))
    return {"min": _r(rows["MIN"].mean()), "pts": _r(pts), "reb": _r(reb), "ast": _r(ast),
            "fg3m": _r(pd.to_numeric(rows["FG3M"], errors="coerce").mean()), "pra": _r(pts + reb + ast),
            "pr": _r(pts + reb), "pa": _r(pts + ast), "ra": _r(reb + ast)}


def teammate_splits(player_games: pd.DataFrame, name: str, team: str, injuries: pd.DataFrame | None, *,
                    season: str, min_mpg: float = KEY_TEAMMATE_MPG, as_of=None) -> list[dict]:
    """With / Without averages for the player vs every OUT / DOUBTFUL teammate averaging >= ``min_mpg``."""
    if injuries is None or not len(injuries):
        return []
    inj = injuries.copy()
    inj["status"] = inj["status"].astype(str).str.upper().str.strip()
    inj = inj[inj["status"].isin(SPLIT_STATUSES) & (inj["team"].astype(str) == str(team))]
    if inj.empty:
        return []
    a = _active(player_games)
    a = a[(a["SEASON_ID"].astype(str) == season) & (a["TEAM_ABBREVIATION"].astype(str) == str(team))]
    if as_of is not None:
        a = a[a["GAME_DATE"] < pd.Timestamp(as_of)]
    a = a.assign(_k=a["PLAYER_NAME"].map(norm_key))
    me = a[a["_k"] == norm_key(name)]
    if me.empty:
        return []
    out = []
    for r in inj.itertuples(index=False):
        k = norm_key(r.player)
        if k == norm_key(name):
            continue
        tm = a[a["_k"] == k]
        mpg = float(tm["MIN"].mean()) if len(tm) else 0.0
        if mpg < min_mpg:
            continue
        with_ids = set(tm["GAME_ID"].astype(str))
        w = me[me["GAME_ID"].astype(str).isin(with_ids)]
        wo = me[~me["GAME_ID"].astype(str).isin(with_ids)]
        aw, awo = _avg(w), _avg(wo)
        delta = {s: (_r(awo[s] - aw[s]) if awo[s] is not None and aw[s] is not None else None) for s in aw}
        out.append({"teammate": r.player, "status": r.status, "mpg": _r(mpg), "games_with": int(len(w)),
                    "games_without": int(len(wo)), "with": aw, "without": awo, "delta": delta})
    return out


# --------------------------------------------------------------------------- #
# Profile assembly
# --------------------------------------------------------------------------- #
def _top(shares: dict, n: int = 2) -> list[tuple[str, float]]:
    return sorted(((k, float(v)) for k, v in (shares or {}).items() if v and v > 0), key=lambda kv: (-kv[1], kv[0]))[:n]


def _paired(items, opp_ranks: dict, kind: str) -> list[dict]:
    out = []
    for name, share in items:
        rk = opp_ranks.get(name)
        out.append({"name": name, "kind": kind, "share": round(share, 3),
                    "opp_def_rank": int(rk) if rk is not None else None,
                    "label": f"{name} ({share:.0%})" + (f" vs #{int(rk)}" if rk is not None else "")})
    return out


def _weighted_goodness(paired: list[dict], n_teams: int) -> float:
    tot = sum(p["share"] for p in paired if p["opp_def_rank"] is not None)
    if tot <= 0:
        return 0.5
    return sum(p["share"] * rank_goodness(p["opp_def_rank"], n_teams) for p in paired
               if p["opp_def_rank"] is not None) / tot


def matchup_grade(dpt: list[dict], zones: list[dict], opp_ranks: dict, n_teams: int = 30,
                  stat: str = "PRA") -> dict:
    comp = {"play_type": _weighted_goodness(dpt, n_teams), "zone": _weighted_goodness(zones, n_teams),
            "allowance": rank_goodness(opp_ranks.get(f"allow_{stat}"), n_teams),
            "pace_drtg": rank_goodness(opp_ranks.get("pace_drtg"), n_teams)}
    score = 100.0 * sum(GRADE_WEIGHTS[k] * v for k, v in comp.items())
    return {"grade": letter_grade(score), "grade_score": round(score, 1),
            "components": {k: round(v, 3) for k, v in comp.items()}}


@dataclass
class ProfileBase:
    """League-wide distributions and team ranks for one date (the cached part)."""
    date: str
    source: str
    players: dict = field(default_factory=dict)      # player_key -> distributions
    team_ranks: dict = field(default_factory=dict)   # team -> rank dict
    generated_at: str = ""

    def to_json(self) -> dict:
        return {"date": self.date, "source": self.source, "generated_at": self.generated_at,
                "players": self.players, "team_ranks": self.team_ranks}


def cache_path(day, cache_dir: Path = CACHE_DIR) -> Path:
    return Path(cache_dir) / f"profiles_{pd.Timestamp(day).strftime('%Y-%m-%d')}.json"


def load_base(day, *, player_games: pd.DataFrame, team_games: pd.DataFrame, cache_dir: Path = CACHE_DIR,
              live: bool | None = None, live_source: LiveSource | None = None) -> ProfileBase:
    """Cached base for ``day`` if present, else live (if enabled + reachable), else the offline proxy."""
    p = cache_path(day, cache_dir)
    if p.exists():
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if raw.get("base"):
                b = raw["base"]
                return ProfileBase(date=b["date"], source=b["source"], players=b["players"],
                                   team_ranks=b["team_ranks"], generated_at=b.get("generated_at", ""))
        except (OSError, ValueError, KeyError):
            logger.warning("unreadable matchup cache %s; rebuilding", p)
    day_s = pd.Timestamp(day).strftime("%Y-%m-%d")
    season = current_season(player_games)
    off_players = offline_player_distributions(player_games, season, as_of=day)
    off_ranks = offline_team_ranks(team_games, as_of=day)
    base = ProfileBase(date=day_s, source=SRC_OFFLINE, players=off_players, team_ranks=off_ranks,
                       generated_at=datetime.now(timezone.utc).isoformat())
    use_live = live_enabled() if live is None else live
    if use_live:
        src = live_source or LiveSource(nba_season_str(day))
        raw = src.fetch_all()
        if raw:
            lp, lr = live_distributions(raw)
            if lp and lr:
                # live where present; offline proxy fills players / metrics the live feed lacks
                for k, d in lp.items():
                    base_d = off_players.get(k, {})
                    off_players[k] = {g: (d.get(g) or base_d.get(g) or {}) for g in ("play_types", "zones", "shot_types")}
                for t, d in lr.items():
                    off_ranks.setdefault(t, {}).update(d)
                base.source = SRC_LIVE
    return base


def build_profiles(day, slate_players: pd.DataFrame, games: pd.DataFrame | None = None, *,
                   player_games: pd.DataFrame | None = None, team_games: pd.DataFrame | None = None,
                   injuries: pd.DataFrame | None = None, cache_dir: Path = CACHE_DIR, live: bool | None = None,
                   live_source: LiveSource | None = None, write_cache: bool = True) -> dict:
    """Profiles for every slate player: ``{"date", "source", "players": {player_key: profile}}``.

    ``slate_players`` needs ``player``, ``team`` and ``opp`` (or ``event_id`` + ``games`` with home / away)."""
    player_games = player_games if player_games is not None else pd.read_parquet(PROCESSED_DIR / "player_games.parquet")
    team_games = team_games if team_games is not None else \
        pd.read_parquet(PROCESSED_DIR / "team_games_featured.parquet")
    day = pd.Timestamp(day).normalize()
    base = load_base(day, player_games=player_games, team_games=team_games, cache_dir=cache_dir, live=live,
                     live_source=live_source)
    season = current_season(player_games)
    margins = team_margins(team_games)
    n_teams = max(len(base.team_ranks), 2)
    gmap = {}
    if games is not None and len(games):
        gmap = {str(r["event_id"]): (str(r["home"]), str(r["away"])) for r in games.to_dict(orient="records")}
    by_name: dict[str, list] = {}
    for kk, dd in base.players.items():             # traded players: fall back to a unique name match
        by_name.setdefault(kk.split("|")[0], []).append(dd)
    profiles = {}
    for r in slate_players.to_dict(orient="records"):
        name, team = str(r.get("player") or ""), str(r.get("team") or "")
        opp = str(r.get("opp") or "")
        if not opp and str(r.get("event_id")) in gmap:
            h, a = gmap[str(r.get("event_id"))]
            opp = a if team == h else h
        k = player_key(name, team)
        dist = base.players.get(k)
        if dist is None:
            cands = by_name.get(norm_key(name)) or []
            dist = cands[0] if len(cands) == 1 else {}
        oranks = base.team_ranks.get(opp, {})
        dpt = _paired(_top(dist.get("play_types")), oranks, "play_type")
        dz = _paired(_top(dist.get("zones")), oranks, "zone")
        dst = _paired(_top(dist.get("shot_types")), oranks, "shot_type")
        g = matchup_grade(dpt, dz, oranks, n_teams)
        profiles[k] = {
            "player": name, "team": team, "opp": opp, "event_id": str(r.get("event_id") or ""),
            "source": base.source if dist else "none", "dpt": dpt, "dsz": dz + dst,
            "grade": g["grade"], "grade_score": g["grade_score"], "grade_components": g["components"],
            "opp_allow_rank": {s: oranks.get(f"allow_{s}") for s in ALLOW_STATS},
            "opp_pace_drtg_rank": oranks.get("pace_drtg"),
            "game_log": game_log(player_games, name, team, season=season, margins=margins, as_of=day),
            "splits": teammate_splits(player_games, name, team, injuries, season=season, as_of=day),
        }
    out = {"date": base.date, "source": base.source, "n_teams": n_teams, "players": profiles}
    if write_cache:
        p = cache_path(day, cache_dir)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"base": base.to_json(), **out}, default=str), encoding="utf-8")
        os.replace(tmp, p)
    return out


def profile_for(profiles: dict | None, player, team) -> dict | None:
    if not profiles:
        return None
    return (profiles.get("players") or {}).get(player_key(player, team))
