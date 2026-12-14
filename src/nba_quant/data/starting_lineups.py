"""Free official + projected starting fives (no Odds API credits, never ``stats.nba.com``).

Sources, best first, per team (every failure is logged and falls through; nothing raises):

1. **Official, cdn.nba.com** - the live box score
   ``cdn.nba.com/static/json/liveData/boxscore/boxscore_{gameId}.json``. The
   league locks starters ~30 minutes before tip, after which each team's
   starting five carries ``"starter": "1"``. The NBA ``gameId`` comes from the
   free ``todaysScoreboard_00.json`` on the same CDN (matched by tricodes), or a
   ``nba_game_id`` column on ``games``. Pre-game the box score file is usually
   missing (403 / 404): that is the normal state, not an error. Akamai can
   refuse scripted clients outright; one refused scoreboard request turns the
   CDN off for the rest of the fetch so a blocked network costs one request.
2. **Official, theScore box score** - ``api.thescore.com`` player records
   (``started_game``), posted ~30 minutes before tip like the league lock
   (:mod:`nba_quant.feeds.thescore`: throttled, at most one request per URL per
   15 s). It is also read when cdn.nba.com already has a team's five, as a
   cross-check: ``cross_check`` records ``agree`` / ``differ`` per team.
3. **Official, ESPN game summary** -
   ``site.api.espn.com/.../nba/summary?event={espn_id}``: ``starter: true``
   flags in the box score / pre-game roster blocks, posted close to tip.
4. **Projected, ESPN depth chart** -
   ``site.api.espn.com/.../nba/teams/{espn_team_id}/depthcharts``: the first
   healthy name at PG / SG / SF / PF / C (players ESPN lists as ``Out``, or
   who are ``OUT`` / ``DOUBTFUL`` on tonight's injury report, are skipped).
   Projected fives are labels for the rotation-role badge only: they never set
   ``TODAY_STARTER``, which still means a *confirmed* starting five and drives
   projections, the $0 unconfirmed hold and the risk gate.

``stats.nba.com`` is never called (it blocks GitHub Actions IPs). Each request
is a single short-timeout GET with no retries: a lineup refresh must not hold up
the ``closing_snapshot`` run.

    lu = fetch_starting_lineups(games, injuries=feed.injuries)
    lu.confirmed   # {"BOS": [5 names], ...}  official (cdn.nba.com or ESPN)
    lu.projected   # {"MIA": [5 names], ...}  ESPN depth chart, teams without a confirmed five
    lu.status("BOS")  -> "confirmed" | "projected" | ""
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import requests

logger = logging.getLogger(__name__)

NBA_CDN = "https://cdn.nba.com/static/json/liveData"
NBA_CDN_SCOREBOARD = f"{NBA_CDN}/scoreboard/todaysScoreboard_00.json"
NBA_CDN_BOXSCORE = NBA_CDN + "/boxscore/boxscore_{game_id}.json"
ESPN_BASE = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
ESPN_SUMMARY = f"{ESPN_BASE}/summary"
ESPN_DEPTH = ESPN_BASE + "/teams/{team_id}/depthcharts"
TIMEOUT_S = 6.0
DEPTH_POSITIONS = ("pg", "sg", "sf", "pf", "c")
OUT_STATUSES = {"OUT", "DOUBTFUL"}
CONFIRMED, PROJECTED = "confirmed", "projected"
_CDN_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; nba-quant/0.1)", "Accept": "application/json",
                "Referer": "https://www.nba.com/", "Origin": "https://www.nba.com"}
_ESPN_HEADERS = {"User-Agent": "nba-quant/0.1 (research)", "Accept": "application/json"}

GetJson = Callable[[str, dict], dict]


class FeedUnavailable(Exception):
    """A request that returned no usable JSON (HTTP error, timeout, HTML block page)."""

    def __init__(self, msg: str, status: int | None = None):
        super().__init__(msg)
        self.status = status


def _norm_abbr(a) -> str:
    from nba_quant.ingest.espn_loader import normalize_abbr
    return normalize_abbr(a or "")


def _norm_name(n) -> str:
    from nba_quant.pricing.risk_gate import norm_name
    return norm_name(n)


# --------------------------------------------------------------------------- #
# HTTP
# --------------------------------------------------------------------------- #
def http_get_json(session: requests.Session | None = None, timeout: float = TIMEOUT_S) -> GetJson:
    """One GET per call, no retries; raises :class:`FeedUnavailable` on anything but JSON 200."""
    sess = session or requests.Session()

    def get(url: str, params: dict | None = None) -> dict:
        headers = _CDN_HEADERS if "cdn.nba.com" in url else _ESPN_HEADERS
        if "stats.nba.com" in url:                      # guard: never call the blocked stats API
            raise FeedUnavailable("stats.nba.com is not used")
        try:
            resp = sess.get(url, params=params or {}, headers=headers, timeout=timeout)
        except requests.RequestException as e:
            raise FeedUnavailable(f"{type(e).__name__}") from None
        if resp.status_code != 200:
            raise FeedUnavailable(f"HTTP {resp.status_code}", resp.status_code)
        try:
            return resp.json()
        except ValueError:
            raise FeedUnavailable("not JSON", resp.status_code) from None
    return get


def fixture_get_json(fixture_dir: Path) -> GetJson:
    """Replay recorded JSON instead of the network (offline / fixture runs).

    ``nba_todays_scoreboard.json``, ``nba_boxscore_{gameId}.json``,
    ``espn_summary_{event_id}.json`` and ``espn_depth_{team_id}.json``; a
    missing file is a 404."""
    d = Path(fixture_dir)

    def get(url: str, params: dict | None = None) -> dict:
        params = params or {}
        if url == NBA_CDN_SCOREBOARD:
            name = "nba_todays_scoreboard.json"
        elif url.startswith(NBA_CDN + "/boxscore/"):
            name = "nba_" + url.rsplit("/", 1)[-1]
        elif url == ESPN_SUMMARY:
            name = f"espn_summary_{params.get('event')}.json"
        elif url.startswith(ESPN_BASE + "/teams/") and url.endswith("/depthcharts"):
            name = f"espn_depth_{url.split('/teams/')[1].split('/')[0]}.json"
        else:
            raise FeedUnavailable("no fixture for url", 404)
        p = d / name
        if not p.exists():
            raise FeedUnavailable(f"{name} not recorded", 404)
        return json.loads(p.read_text(encoding="utf-8"))
    return get


# --------------------------------------------------------------------------- #
# Parsers
# --------------------------------------------------------------------------- #
def parse_nba_scoreboard(payload: dict) -> dict[tuple[str, str], str]:
    """``{(away, home): gameId}`` from cdn.nba.com ``todaysScoreboard_00.json``."""
    out = {}
    for g in ((payload or {}).get("scoreboard") or {}).get("games") or []:
        try:
            out[(_norm_abbr(g["awayTeam"]["teamTricode"]), _norm_abbr(g["homeTeam"]["teamTricode"]))] = str(g["gameId"])
        except (KeyError, TypeError):
            continue
    return out


def parse_nba_boxscore(payload: dict) -> dict[str, list[str]]:
    """Official starters (``"starter": "1"``) per team from a cdn.nba.com box score ({} before the lock)."""
    game = (payload or {}).get("game") or {}
    out = {}
    for side in ("homeTeam", "awayTeam"):
        t = game.get(side) or {}
        team = _norm_abbr(t.get("teamTricode"))
        names = [p.get("name") or f"{p.get('firstName', '')} {p.get('familyName', '')}".strip()
                 for p in t.get("players") or [] if str(p.get("starter")) == "1"]
        names = [n for n in dict.fromkeys(names) if n]
        if team and len(names) >= 5:
            out[team] = names[:5]
    return out


def parse_espn_summary_starters(summary: dict) -> dict[str, list[str]]:
    """Official ``starter: true`` fives from an ESPN game summary (shared with the injury feed)."""
    from nba_quant.feeds.injuries_lineups import parse_espn_starters
    return {t: v[:5] for t, v in parse_espn_starters(summary).items()}


def espn_team_ids(summary: dict) -> dict[str, str]:
    """``{team abbr: ESPN team id}`` from a summary header (for the depth-chart URL)."""
    out = {}
    for comp in ((summary or {}).get("header") or {}).get("competitions") or []:
        for c in comp.get("competitors") or []:
            t = c.get("team") or {}
            if t.get("abbreviation") and t.get("id"):
                out[_norm_abbr(t["abbreviation"])] = str(t["id"])
    return out


def parse_espn_depth_chart(payload: dict, skip: set[str] | None = None) -> list[str]:
    """Projected five: the first healthy name at each of PG / SG / SF / PF / C (no repeats).

    ``skip`` holds normalized names to pass over (tonight's OUT / DOUBTFUL list).
    Returns [] unless five distinct names are found."""
    skip = skip or set()
    charts = (payload or {}).get("depthchart") or (payload or {}).get("items") or []
    if not charts:
        return []
    positions = charts[0].get("positions") or {}
    picked: list[str] = []
    seen: set[str] = set()
    for pos in DEPTH_POSITIONS:
        for a in (positions.get(pos) or {}).get("athletes") or []:
            name = a.get("displayName") or a.get("fullName") or ""
            key = _norm_name(name)
            hurt = any(str(i.get("status") or "").strip().lower() == "out" for i in a.get("injuries") or [])
            if not name or key in seen or key in skip or hurt:
                continue
            picked.append(name)
            seen.add(key)
            break
    return picked if len(picked) == 5 else []


# --------------------------------------------------------------------------- #
# Result
# --------------------------------------------------------------------------- #
@dataclass
class StartingLineups:
    confirmed: dict[str, list[str]] = field(default_factory=dict)
    projected: dict[str, list[str]] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)       # team -> nba_cdn | thescore | espn_summary | espn_depth
    errors: list[str] = field(default_factory=list)
    cross_check: dict[str, str] = field(default_factory=dict)   # team -> agree | differ (theScore vs the source used)

    def status(self, team: str) -> str:
        return CONFIRMED if team in self.confirmed else PROJECTED if team in self.projected else ""

    def starters(self, team: str) -> list[str]:
        return self.confirmed.get(team) or self.projected.get(team) or []

    def projected_flag(self, team: str, player: str) -> bool | None:
        """True / False when ``team`` has a confirmed or projected five, else None."""
        names = self.starters(team)
        if not names:
            return None
        return _norm_name(player) in {_norm_name(n) for n in names}

    def meta(self) -> dict:
        out = {"confirmed": sorted(self.confirmed), "projected": sorted(self.projected),
               "sources": dict(sorted(self.sources.items())), "errors": self.errors[:20]}
        if self.cross_check:
            out["cross_check"] = dict(sorted(self.cross_check.items()))
        return out


def _out_names(injuries: pd.DataFrame | None, team: str) -> set[str]:
    if injuries is None or not len(injuries) or not {"team", "player", "status"} <= set(injuries.columns):
        return set()
    m = (injuries["team"].astype(str) == team) & injuries["status"].astype(str).str.upper().isin(OUT_STATUSES)
    return {_norm_name(p) for p in injuries.loc[m, "player"]}


def fetch_starting_lineups(games: pd.DataFrame, *, injuries: pd.DataFrame | None = None,
                           get_json: GetJson | None = None, fixture_dir: Path | None = None,
                           use_cdn: bool = True, use_espn: bool = True, use_depth: bool = True,
                           use_thescore: bool | None = None, now=None,
                           timeout: float = TIMEOUT_S) -> StartingLineups:
    """Official / projected starting fives for the teams in ``games`` (``event_id``, ``home``, ``away``;
    optional ``tip_utc``, ``nba_game_id``, ``home_espn_id`` / ``away_espn_id``). Never raises.

    ``use_thescore`` defaults to on unless ``NBA_QUANT_THESCORE=0``; an injected ``get_json``
    also serves the theScore URLs."""
    out = StartingLineups()
    if games is None or not len(games):
        return out
    get = get_json or (fixture_get_json(fixture_dir) if fixture_dir is not None else http_get_json(timeout=timeout))
    rows = games.to_dict(orient="records")
    teams = {str(r["home"]) for r in rows} | {str(r["away"]) for r in rows}

    def call(label: str, url: str, params: dict | None = None) -> dict | None:
        try:
            return get(url, params or {})
        except FeedUnavailable as e:
            out.errors.append(f"{label}: {e}")
            return None
        except Exception as e:  # noqa: BLE001 - a lineup fetch never fails the pipeline
            out.errors.append(f"{label}: {type(e).__name__}")
            return None

    def take(found: dict[str, list[str]], source: str) -> None:
        for t, names in found.items():
            if t in teams and t not in out.confirmed and len(names) >= 5:
                out.confirmed[t] = list(names[:5])
                out.sources[t] = source

    # 1) cdn.nba.com official box score
    if use_cdn:
        ids: dict[tuple[str, str], str] = {}
        if any(not str(r.get("nba_game_id") or "").strip() for r in rows):
            sb = call("nba_cdn scoreboard", NBA_CDN_SCOREBOARD)    # refused -> no box score calls below
            ids = parse_nba_scoreboard(sb) if sb else {}
        for r in rows:
            gid = str(r.get("nba_game_id") or "").strip() or ids.get((str(r["away"]), str(r["home"])))
            if not gid:
                continue
            if str(r["home"]) in out.confirmed and str(r["away"]) in out.confirmed:
                continue
            bx = call(f"nba_cdn boxscore {gid}", NBA_CDN_BOXSCORE.format(game_id=gid))
            if bx:
                take(parse_nba_boxscore(bx), "nba_cdn")

    # 2) theScore box score (official ``started_game``), also a cross-check on the cdn.nba.com fives
    if use_thescore is None:
        from nba_quant.feeds.thescore import enabled
        use_thescore = enabled()
    if use_thescore:
        try:
            from nba_quant.feeds import thescore as ts
            snap = ts.fetch_thescore(games, get_json=get_json, fixture_dir=fixture_dir, now=now, injuries=False)
            for t, five in snap.starters.items():
                if t in out.confirmed:
                    same = {_norm_name(n) for n in five} == {_norm_name(n) for n in out.confirmed[t]}
                    out.cross_check[t] = "agree" if same else "differ"
                    if not same:
                        logger.warning("starting five for %s differs: %s says %s, theScore says %s",
                                       t, out.sources.get(t), out.confirmed[t], five)
            take(snap.starters, "thescore")
            out.errors += [f"thescore {e}" for e in snap.errors]
        except Exception as e:  # noqa: BLE001
            out.errors.append(f"thescore: {type(e).__name__}")

    # 3) ESPN game summary (official starter flags) + team ids for the depth chart
    team_ids: dict[str, str] = {}
    for r in rows:
        for side in ("home", "away"):
            v = str(r.get(f"{side}_espn_id") or "").strip()
            if v:
                team_ids[str(r[side])] = v
    if use_espn or use_depth:
        for r in rows:
            pair = {str(r["home"]), str(r["away"])}
            open_teams = pair - set(out.confirmed)
            if not open_teams:
                continue
            need_ids = use_depth and bool(open_teams - set(team_ids))
            if not use_espn and not need_ids:
                continue
            s = call(f"espn summary {r['event_id']}", ESPN_SUMMARY, {"event": str(r["event_id"])})
            if not s:
                continue
            if use_espn:
                take(parse_espn_summary_starters(s), "espn_summary")
            for t, i in espn_team_ids(s).items():
                team_ids.setdefault(t, i)

    # 4) ESPN depth chart projection for teams still without an official five
    if use_depth:
        for t in sorted(teams - set(out.confirmed)):
            tid = team_ids.get(t)
            if not tid:
                continue
            d = call(f"espn depth {t}", ESPN_DEPTH.format(team_id=tid))
            names = parse_espn_depth_chart(d, _out_names(injuries, t)) if d else []
            if names:
                out.projected[t] = names
                out.sources[t] = "espn_depth"
    if out.errors:
        logger.info("starting lineups: %d confirmed, %d projected (%d source miss(es), e.g. %s)",
                    len(out.confirmed), len(out.projected), len(out.errors), out.errors[0])
    return out


def merge_confirmed(lineups: dict[str, list[str]] | None, found: StartingLineups) -> dict[str, list[str]] | None:
    """``lineups`` plus any confirmed five it lacks (existing entries win). None stays None when nothing is known."""
    merged = dict(lineups or {})
    for t, names in found.confirmed.items():
        merged.setdefault(t, names)
    return merged or None
