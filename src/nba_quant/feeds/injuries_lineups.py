"""Live NBA injury report and starting-lineup feed for the Phase 3 lineup guard.

Sources, in order (each failure is logged and falls through; nothing raises):

* **Injuries** - ESPN's public injuries endpoint
  (``site.api.espn.com/.../nba/injuries``). nba.com / stats.nba.com reject
  scripted clients from this network (see the Phase 1 notes), so ESPN is the
  primary source. ESPN reports ``Out`` / ``Day-To-Day`` plus a fantasy status
  (``OUT`` / ``GTD`` / ``OFS``); these are normalized to the NBA report
  vocabulary ``OUT / DOUBTFUL / QUESTIONABLE / PROBABLE / AVAILABLE``.
  ``Day-To-Day`` becomes ``QUESTIONABLE`` unless the blurb says *doubtful* or
  *probable*.
* **Starting lineups** - confirmed starters from ESPN's game summary
  (``starter`` flags, posted close to tip), then the ``nba_api`` live
  box score as a fallback. A team with no confirmed starters gets no lineup
  entry; when no team has one the lineup feed is reported unavailable (gate
  WARN) rather than guessing.

* **theScore** (:mod:`nba_quant.feeds.thescore`, read alongside ESPN): team
  injury lists and, near tip, the box-score starting five and inactive list.
  :func:`nba_quant.feeds.thescore.merge_injuries` folds them into the ESPN
  report (inactive = OUT, in the starting five = AVAILABLE, else the newer
  update wins) and theScore fives fill teams ESPN has no lineup for. Turn it
  off with ``NBA_QUANT_THESCORE=0``.

The output plugs straight into :func:`nba_quant.pricing.risk_gate.lineup_guard`:
``injuries`` (team, player, status, ...) and ``lineups`` (team -> starters).
:func:`today_starter` turns the confirmed starting five into each prop
player's ``TODAY_STARTER`` flag (True / False, or None while the team's lineup
is unconfirmed) for the role-split prop projections. The Phase 3 rules are unchanged: a key starter ``OUT`` / ``DOUBTFUL`` who has
*not* already missed the team's last 3 games guards the whole game;
``QUESTIONABLE`` key starters add a WARN note to the game card.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from nba_quant.feeds.odds_api import team_abbr
from nba_quant.ingest.espn_loader import BASE_URL, EspnClient, normalize_abbr

logger = logging.getLogger(__name__)

INJURIES_URL = f"{BASE_URL}/injuries"
STATUSES = ("OUT", "DOUBTFUL", "QUESTIONABLE", "PROBABLE", "AVAILABLE")
INJURY_COLS = ["team", "player", "status", "raw_status", "note", "updated", "source"]

_STATUS_MAP = {
    "out": "OUT", "ofs": "OUT", "out for season": "OUT", "o": "OUT", "suspension": "OUT", "suspended": "OUT",
    "inactive": "OUT", "not with team": "OUT",
    "doubtful": "DOUBTFUL", "d": "DOUBTFUL",
    "questionable": "QUESTIONABLE", "q": "QUESTIONABLE", "day-to-day": "QUESTIONABLE", "day to day": "QUESTIONABLE",
    "gtd": "QUESTIONABLE", "game time decision": "QUESTIONABLE", "game-time decision": "QUESTIONABLE",
    "probable": "PROBABLE", "p": "PROBABLE",
    "available": "AVAILABLE", "active": "AVAILABLE",
}


def normalize_status(status: Any, fantasy: Any = None, comment: Any = None) -> str | None:
    """Map ESPN / NBA report wording to OUT / DOUBTFUL / QUESTIONABLE / PROBABLE / AVAILABLE."""
    s = str(status or "").strip().lower()
    f = str(fantasy or "").strip().lower()
    base = _STATUS_MAP.get(s) or _STATUS_MAP.get(f)
    if base == "QUESTIONABLE" and isinstance(comment, str):
        c = comment.lower()
        # ESPN folds doubtful / probable into Day-To-Day; the blurb keeps the real tag
        if re.search(r"\bdoubtful\b", c):
            return "DOUBTFUL"
        if re.search(r"\bprobable\b", c):
            return "PROBABLE"
    return base


# --------------------------------------------------------------------------- #
# Parsers
# --------------------------------------------------------------------------- #
def parse_espn_injuries(payload: dict, teams: set[str] | None = None) -> pd.DataFrame:
    rows = []
    for tb in (payload or {}).get("injuries") or []:
        t_abbr = team_abbr(tb.get("displayName")) or (normalize_abbr(tb.get("abbreviation")) if tb.get("abbreviation") else None)
        for inj in tb.get("injuries") or []:
            ath = inj.get("athlete") or {}
            team = t_abbr or normalize_abbr(((ath.get("team") or {}).get("abbreviation")) or "")
            if not team or (teams is not None and team not in teams):
                continue
            fantasy = ((inj.get("details") or {}).get("fantasyStatus") or {}).get("description")
            st = normalize_status(inj.get("status"), fantasy, inj.get("shortComment"))
            if st is None:
                logger.debug("unknown injury status %r / %r for %s", inj.get("status"), fantasy, ath.get("displayName"))
                continue
            rows.append({"team": team, "player": ath.get("displayName") or "", "status": st,
                         "raw_status": "/".join(x for x in (inj.get("status"), fantasy) if x),
                         "note": inj.get("shortComment") or "", "updated": inj.get("date"), "source": "espn"})
    df = pd.DataFrame(rows, columns=INJURY_COLS)
    return df.drop_duplicates(["team", "player"], keep="first").reset_index(drop=True)


def parse_espn_starters(summary: dict) -> dict[str, list[str]]:
    """Confirmed starters per team from an ESPN game summary ({} when not posted)."""
    out: dict[str, list[str]] = {}
    for block in ((summary or {}).get("boxscore") or {}).get("players") or []:
        team = normalize_abbr((block.get("team") or {}).get("abbreviation") or "")
        names = [((a.get("athlete") or {}).get("displayName") or "")
                 for tbl in block.get("statistics") or [] for a in tbl.get("athletes") or [] if a.get("starter")]
        names = [n for n in dict.fromkeys(names) if n]
        if team and len(names) >= 5:
            out[team] = names
    for ros in (summary or {}).get("rosters") or []:        # pre-game roster block, when present
        team = normalize_abbr((ros.get("team") or {}).get("abbreviation") or "")
        names = [((a.get("athlete") or {}).get("displayName") or "") for a in ros.get("roster") or [] if a.get("starter")]
        names = [n for n in dict.fromkeys(names) if n]
        if team and team not in out and len(names) >= 5:
            out[team] = names
    return out


def nba_api_starters(teams: set[str], *, timeout: float = 10.0) -> dict[str, list[str]]:
    """Fallback: confirmed starters from the nba_api live scoreboard / box score."""
    try:
        from nba_api.live.nba.endpoints import boxscore, scoreboard
    except Exception as e:  # noqa: BLE001
        logger.info("nba_api live endpoints unavailable: %s", type(e).__name__)
        return {}
    out: dict[str, list[str]] = {}
    try:
        games = scoreboard.ScoreBoard(timeout=timeout).get_dict()["scoreboard"]["games"]
    except Exception as e:  # noqa: BLE001 - nba.com blocks scripted clients from this network
        logger.warning("nba_api live scoreboard failed (%s); no nba.com lineups", type(e).__name__)
        return {}
    for g in games:
        tricodes = {g["homeTeam"]["teamTricode"], g["awayTeam"]["teamTricode"]}
        if not tricodes & teams:
            continue
        try:
            bx = boxscore.BoxScore(g["gameId"], timeout=timeout).get_dict()["game"]
        except Exception as e:  # noqa: BLE001
            logger.info("nba_api box score %s unavailable (%s)", g.get("gameId"), type(e).__name__)
            continue
        for side in ("homeTeam", "awayTeam"):
            t = bx[side]
            st = [p["name"] for p in t.get("players", []) if str(p.get("starter")) == "1"]
            if len(st) >= 5:
                out[t["teamTricode"]] = st
    return out


# --------------------------------------------------------------------------- #
# TODAY_STARTER
# --------------------------------------------------------------------------- #
MAX_STARTING_LIST = 6        # longer lists are expected rotations, not a starting five


def today_starter(lineups: dict[str, list[str]] | None, team: str, player: str) -> bool | None:
    """True / False when ``team`` has a confirmed starting five, else None (unconfirmed).

    Only a list of 5 (6 tolerates one duplicate spelling) names counts as a
    starting lineup; a longer expected-rotation list leaves the flag None."""
    from nba_quant.pricing.risk_gate import norm_name
    names = (lineups or {}).get(team)
    if not names or not 5 <= len(names) <= MAX_STARTING_LIST:
        return None
    return norm_name(player) in {norm_name(n) for n in names}


def today_starter_flags(players: pd.DataFrame, lineups: dict[str, list[str]] | None) -> list[bool | None]:
    """``TODAY_STARTER`` for every row of ``players`` (columns ``team``, ``player``)."""
    return [today_starter(lineups, t, p) for t, p in zip(players["team"].astype(str), players["player"].astype(str))]


# --------------------------------------------------------------------------- #
# Feed loader
# --------------------------------------------------------------------------- #
@dataclass
class InjuryLineupFeed:
    injuries: pd.DataFrame | None
    lineups: dict[str, list[str]] | None
    injuries_live: bool = False
    lineups_live: bool = False
    sources: dict = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    @property
    def live(self) -> bool:
        """True when the injury report came from a live feed (lineups post late, so they don't gate this)."""
        return self.injuries_live

    def status_for(self, team: str, player: str) -> str:
        from nba_quant.pricing.risk_gate import norm_name
        if self.injuries is None or self.injuries.empty:
            return ""
        k = norm_name(player)
        hit = self.injuries[(self.injuries["team"] == team) & (self.injuries["player"].map(norm_name) == k)]
        return hit["status"].iloc[0] if len(hit) else ""

    def today_starter(self, team: str, player: str) -> bool | None:
        return today_starter(self.lineups, team, player)

    def meta(self) -> dict:
        return {"injuries_live": self.injuries_live, "lineups_live": self.lineups_live, "sources": self.sources,
                "errors": self.errors, "n_injuries": 0 if self.injuries is None else int(len(self.injuries)),
                "teams_with_lineups": sorted(self.lineups or {})}


def load_injuries_lineups(games: pd.DataFrame, *, fixture_dir: Path | None = None,
                          client: EspnClient | None = None, use_nba_api: bool = True,
                          nba_starters_fn: Callable[[set[str]], dict] | None = None,
                          use_thescore: bool | None = None, thescore_get=None, now=None) -> InjuryLineupFeed:
    """Injury report + confirmed starters for the teams in ``games`` (event_id, home, away).

    ``fixture_dir`` replays recorded JSON (``espn_injuries.json`` and
    ``espn_summary_{event_id}.json``) and marks the feed as *not* live."""
    teams = set(games["home"]) | set(games["away"])
    errors, sources = [], {}
    live = fixture_dir is None

    def read(name):
        p = Path(fixture_dir) / name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    # injuries
    injuries = None
    try:
        payload = read("espn_injuries.json") if not live else (client or EspnClient()).get_json(INJURIES_URL, {})
        if payload is None:
            raise FileNotFoundError("espn_injuries.json not in fixture dir")
        injuries = parse_espn_injuries(payload, teams)
        sources["injuries"] = "espn" if live else "fixture:espn"
    except Exception as e:  # noqa: BLE001
        errors.append(f"injuries: {type(e).__name__}: {e}")
        logger.warning("injury feed unavailable: %s", e)

    # lineups
    lineups: dict[str, list[str]] = {}
    for eid in games["event_id"].astype(str):
        try:
            s = read(f"espn_summary_{eid}.json") if not live else (client or EspnClient()).summary(eid)
            if s is not None:
                lineups.update({t: v for t, v in parse_espn_starters(s).items() if t in teams})
        except Exception as e:  # noqa: BLE001
            errors.append(f"lineup {eid}: {type(e).__name__}")
    if lineups:
        sources["lineups"] = "espn" if live else "fixture:espn"

    # theScore, alongside ESPN
    from nba_quant.feeds import thescore as ts
    if use_thescore is None:
        use_thescore = ts.enabled()
    if use_thescore:
        try:
            snap = ts.fetch_thescore(games, get_json=thescore_get, fixture_dir=fixture_dir, now=now)
            merged = ts.merge_injuries(injuries, snap.injuries, snap.starters)
            if merged is not None and merged is not injuries:
                injuries = merged
                sources["injuries_thescore"] = "thescore" if live else "fixture:thescore"
            added = {t: v for t, v in snap.starters.items() if t in teams and t not in lineups}
            if added:
                lineups.update(added)
                sources["lineups_thescore"] = sorted(added)
            sources["thescore"] = snap.meta()
            errors += [f"thescore {e}" for e in snap.errors[:5]]
        except Exception as e:  # noqa: BLE001 - theScore is best effort
            errors.append(f"thescore: {type(e).__name__}")
    missing = teams - set(lineups)
    if live and use_nba_api and missing:
        extra = (nba_starters_fn or nba_api_starters)(missing)
        if extra:
            lineups.update({t: v for t, v in extra.items() if t in missing})
            sources["lineups_fallback"] = "nba_api"
    return InjuryLineupFeed(injuries=injuries, lineups=lineups or None,
                            injuries_live=live and injuries is not None,
                            lineups_live=live and bool(lineups), sources=sources, errors=errors)
