"""theScore's public JSON feed (``api.thescore.com``), read alongside ESPN for injuries and lineups.

theScore has no documented API; these are the unauthenticated endpoints its app
and site use (checked live, Dec 2026). They can change without notice, so every
failure is logged and falls through: nothing here ever raises into the pipeline.

* ``/nba/schedule`` - ``current_season`` days (``id`` ``YYYY-MM-DD``, ET game
  days) with their ``event_ids``.
* ``/nba/events?id.in=1,2`` - those events: teams (``abbreviation``, ``id``),
  ``event_status`` (``pre_game`` / ``in_progress`` / ``final``) and the
  ``box_score.id``. (``/nba/events/current`` only lists games in progress.)
* ``/nba/box_scores/{id}/player_records`` - one row per rostered player. About
  30 minutes before tip theScore fills it with ``started_game`` (the official
  starting five) and ``dnp_type`` (``Injury`` = ruled out / inactive tonight,
  ``G League Team``, ...). Hours before tip it is ``[]``, so it is only asked
  for inside :data:`LINEUP_WINDOW_MIN` of tip.
* ``/nba/teams/{id}/injuries`` - the team's injury list: ``status`` ``OUT`` /
  ``GTD`` (plus ``note``, ``updated_at`` and ``return_date``).

Request budget. Responses are cached at the edge for 10 s, so the client never
re-asks a URL within :data:`MIN_POLL_S` (15 s): a second call returns the cached
payload with no request. Requests are spaced :data:`REQUEST_GAP_S` apart and a
single fetch makes at most :data:`MAX_REQUESTS` (a full 15-game morning slate is
2 + 30 team-injury calls; a tip cluster at lineup time is 2 + 3 per game). No
API key, no credits. Personal, non-commercial use only (theScore's terms).

    snap = fetch_thescore(games)            # games: event_id, home, away[, tip_utc]
    snap.starters   # {"BOS": [5 names]}   official starting fives (box score)
    snap.bench      # {"BOS": [names]}     dressed, not starting
    snap.injuries   # DataFrame like the ESPN feed (team, player, status, ..., source="thescore")
"""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pandas as pd
import requests

logger = logging.getLogger(__name__)

BASE = "https://api.thescore.com/nba"
SCHEDULE_URL = f"{BASE}/schedule"
EVENTS_URL = f"{BASE}/events"
PLAYER_RECORDS_URL = BASE + "/box_scores/{box_id}/player_records"
TEAM_INJURIES_URL = BASE + "/teams/{team_id}/injuries"

MIN_POLL_S = 15.0           # never re-request the same URL faster than this
REQUEST_GAP_S = 0.35        # spacing between consecutive theScore requests
MAX_REQUESTS = 40           # hard cap per fetch
TIMEOUT_S = 6.0
LINEUP_WINDOW_MIN = 75      # ask for box-score player records only this close to tip (or once live)
INJURY_COLS = ["team", "player", "status", "raw_status", "note", "updated", "source"]
SOURCE = "thescore"
_HEADERS = {"User-Agent": "nba-quant/0.1 (personal research)", "Accept": "application/json"}
_STATUS = {"out": "OUT", "gtd": "QUESTIONABLE", "day-to-day": "QUESTIONABLE", "questionable": "QUESTIONABLE",
           "doubtful": "DOUBTFUL", "probable": "PROBABLE", "available": "AVAILABLE", "suspended": "OUT",
           "inactive": "OUT", "ir": "OUT", "out for season": "OUT"}

GetJson = Callable[[str, dict], object]


def enabled() -> bool:
    """theScore is read unless ``NBA_QUANT_THESCORE`` is ``0`` / ``false`` / ``off``."""
    import os
    return os.environ.get("NBA_QUANT_THESCORE", "1").strip().lower() not in ("0", "false", "off", "no")


class FeedUnavailable(Exception):
    def __init__(self, msg: str, status: int | None = None):
        super().__init__(msg)
        self.status = status


def _norm_abbr(a) -> str:
    from nba_quant.ingest.espn_loader import normalize_abbr
    return normalize_abbr(a or "")


def _norm_name(n) -> str:
    from nba_quant.pricing.risk_gate import norm_name
    return norm_name(ascii_name(n))


def ascii_name(n) -> str:
    """theScore spells names with diacritics (``Alperen Şengün``); ESPN and the model use plain ASCII
    (``Alperen Sengun``). Strip the marks so the names join."""
    import unicodedata
    if not isinstance(n, str):
        return ""
    return "".join(c for c in unicodedata.normalize("NFKD", n) if not unicodedata.combining(c))


# --------------------------------------------------------------------------- #
# HTTP: throttled, cached, fail-soft
# --------------------------------------------------------------------------- #
_CACHE: dict[str, tuple[float, object]] = {}
_LOCK = threading.Lock()
_LAST_REQ = [0.0]


def _key(url: str, params: dict | None) -> str:
    return url + ("?" + "&".join(f"{k}={v}" for k, v in sorted((params or {}).items())) if params else "")


def clear_cache() -> None:
    with _LOCK:
        _CACHE.clear()


def http_get_json(session: requests.Session | None = None, timeout: float = TIMEOUT_S, *,
                  min_poll_s: float = MIN_POLL_S, gap_s: float = REQUEST_GAP_S,
                  clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep) -> GetJson:
    """A GET that re-uses any payload fetched for the same URL in the last ``min_poll_s`` seconds
    (shared across callers in this process) and spaces real requests ``gap_s`` apart. Raises
    :class:`FeedUnavailable` on anything but a JSON 200; no retries."""
    sess = session or requests.Session()

    def get(url: str, params: dict | None = None):
        if not url.startswith(BASE):
            raise FeedUnavailable("not a theScore NBA url")
        k = _key(url, params)
        with _LOCK:
            hit = _CACHE.get(k)
            if hit is not None and clock() - hit[0] < min_poll_s:
                return hit[1]
            wait = gap_s - (clock() - _LAST_REQ[0])
            if wait > 0:
                sleep(wait)
            _LAST_REQ[0] = clock()
        try:
            resp = sess.get(url, params=params or {}, headers=_HEADERS, timeout=timeout)
        except requests.RequestException as e:
            raise FeedUnavailable(type(e).__name__) from None
        if resp.status_code != 200:
            raise FeedUnavailable(f"HTTP {resp.status_code}", resp.status_code)
        try:
            payload = resp.json()
        except ValueError:
            raise FeedUnavailable("not JSON", resp.status_code) from None
        with _LOCK:
            _CACHE[k] = (clock(), payload)
        return payload
    return get


def fixture_get_json(fixture_dir: Path) -> GetJson:
    """Replay recorded JSON: ``thescore_schedule.json``, ``thescore_events.json``,
    ``thescore_records_{box_id}.json``, ``thescore_injuries_{team_id}.json``; missing = 404."""
    d = Path(fixture_dir)

    def get(url: str, params: dict | None = None):
        if url == SCHEDULE_URL:
            name = "thescore_schedule.json"
        elif url == EVENTS_URL:
            name = "thescore_events.json"
        elif url.startswith(BASE + "/box_scores/"):
            name = f"thescore_records_{url.split('/box_scores/')[1].split('/')[0]}.json"
        elif url.startswith(BASE + "/teams/") and url.endswith("/injuries"):
            name = f"thescore_injuries_{url.split('/teams/')[1].split('/')[0]}.json"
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
def parse_schedule(payload, dates: set[str]) -> list[str]:
    """theScore event ids for the ET game days in ``dates`` (``YYYY-MM-DD``)."""
    out: list[str] = []
    for grp in ((payload or {}) if isinstance(payload, dict) else {}).values():
        for day in grp if isinstance(grp, list) else []:
            if isinstance(day, dict) and str(day.get("id")) in dates:
                out += [str(e) for e in day.get("event_ids") or []]
    return list(dict.fromkeys(out))


def parse_events(payload) -> dict[tuple[str, str], list[dict]]:
    """``{(away, home): [{event_id, box_id, status, home_id, away_id, tip}]}`` from ``/events?id.in=``."""
    out: dict[tuple[str, str], list[dict]] = {}
    for e in payload if isinstance(payload, list) else []:
        try:
            a, h = e["away_team"], e["home_team"]
            out.setdefault((_norm_abbr(a["abbreviation"]), _norm_abbr(h["abbreviation"])), []).append({
                "event_id": str(e["id"]), "box_id": str((e.get("box_score") or {}).get("id") or ""),
                "status": str(e.get("event_status") or e.get("status") or ""),
                "away_id": str(a["id"]), "home_id": str(h["id"]),
                "tip": pd.to_datetime(e.get("game_date"), errors="coerce", utc=True)})
        except (KeyError, TypeError, ValueError):
            continue
    return out


def _pick_event(cands: list[dict] | None, tip) -> dict | None:
    """The candidate whose tip is closest to ours (within 12 h); the only one when our tip is unknown."""
    if not cands:
        return None
    if tip is None or pd.isna(tip):
        return cands[0] if len(cands) == 1 else None
    timed = [(abs((c["tip"] - tip).total_seconds()), c) for c in cands if not pd.isna(c["tip"])]
    best = min(timed, key=lambda x: x[0], default=None)
    return best[1] if best and best[0] <= 12 * 3600 else None


def parse_player_records(records, home: str, away: str) -> dict:
    """Starters / bench / tonight's inactive list from a box score's player records.

    Returns ``{"starters": {team: [names]}, "bench": {team: [names]}, "inactive": [rows]}``; a team
    gets a starting five only when exactly five players have ``started_game``."""
    starters: dict[str, list[str]] = {}
    bench: dict[str, list[str]] = {}
    inactive: list[dict] = []
    for r in records if isinstance(records, list) else []:
        try:
            team = home if r.get("alignment") == "home" else away if r.get("alignment") == "away" else ""
            name = ascii_name((r.get("player") or {}).get("full_name") or "")
        except AttributeError:
            continue
        if not team or not name:
            continue
        dnp = str(r.get("dnp_type") or "").strip()
        if r.get("started_game"):
            starters.setdefault(team, []).append(name)
        elif dnp.lower() == "injury":
            inactive.append({"team": team, "player": name, "status": "OUT", "raw_status": "thescore:inactive",
                             "note": str(r.get("dnp_reason") or r.get("dnp_details") or "Injury"),
                             "updated": r.get("updated_at"), "source": SOURCE})
        elif not dnp:
            bench.setdefault(team, []).append(name)
    starters = {t: list(dict.fromkeys(v)) for t, v in starters.items()}
    starters = {t: v for t, v in starters.items() if len(v) == 5}
    return {"starters": starters, "bench": {t: v for t, v in bench.items() if t in starters}, "inactive": inactive}


def _day(v) -> str:
    try:
        return pd.Timestamp(v).strftime("%Y-%m-%d") if v else ""
    except (ValueError, TypeError):
        return ""


def parse_team_injuries(payload, team: str, game_day: str | None = None) -> list[dict]:
    """theScore team injury list in the ESPN-feed row shape. ``OUT`` / ``GTD`` -> ``OUT`` /
    ``QUESTIONABLE``. A row whose ``return_date`` is before ``game_day`` is stale and skipped."""
    rows = []
    for r in payload if isinstance(payload, list) else []:
        try:
            name = ascii_name((r.get("player") or {}).get("full_name") or "")
            raw = str(r.get("status") or "").strip()
        except AttributeError:
            continue
        st = _STATUS.get(raw.lower())
        if not name or st is None:
            continue
        ret = _day(r.get("return_date"))
        if game_day and ret and ret < game_day:
            continue
        note = " ".join(str(x) for x in (r.get("side"), r.get("note"), r.get("detail")) if x)
        rows.append({"team": team, "player": name, "status": st, "raw_status": f"thescore:{raw}",
                     "note": note, "updated": r.get("updated_at"), "source": SOURCE})
    return rows


# --------------------------------------------------------------------------- #
# Fetch
# --------------------------------------------------------------------------- #
@dataclass
class TheScoreSnapshot:
    starters: dict[str, list[str]] = field(default_factory=dict)
    bench: dict[str, list[str]] = field(default_factory=dict)
    injuries: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=INJURY_COLS))
    events: dict[str, dict] = field(default_factory=dict)        # our event_id -> theScore event info
    errors: list[str] = field(default_factory=list)
    n_requests: int = 0

    def meta(self) -> dict:
        return {"starters": sorted(self.starters), "n_injuries": int(len(self.injuries)),
                "matched_games": len(self.events), "requests": self.n_requests, "errors": self.errors[:10]}


def _game_days(games: pd.DataFrame, now) -> set[str]:
    """Schedule day ids to look in. theScore files an evening ET tip under its UTC date (a 7 pm ET
    game on the 13th is listed on the 14th), so both the ET and the UTC date of each tip are used."""
    days: set[str] = set()
    if "tip_utc" in games:
        tips = pd.to_datetime(games["tip_utc"], errors="coerce", utc=True).dropna()
        days |= {t.tz_convert("America/New_York").strftime("%Y-%m-%d") for t in tips}
        days |= {t.strftime("%Y-%m-%d") for t in tips}
    if not days and "game_date" in games:
        for d in games["game_date"]:
            if _day(d):
                days |= {_day(d), _day(pd.Timestamp(_day(d)) + pd.Timedelta(days=1))}
    if not days:
        et = pd.Timestamp(now).tz_convert("America/New_York").normalize()
        days |= {et.strftime("%Y-%m-%d"), (et + pd.Timedelta(days=1)).strftime("%Y-%m-%d")}
    return days


def fetch_thescore(games: pd.DataFrame, *, get_json: GetJson | None = None, fixture_dir: Path | None = None,
                   now=None, lineups: bool = True, injuries: bool = True,
                   max_requests: int = MAX_REQUESTS) -> TheScoreSnapshot:
    """Starters, bench and injuries for the teams in ``games`` (``event_id``, ``home``, ``away``;
    optional ``tip_utc``). Never raises."""
    snap = TheScoreSnapshot()
    if games is None or not len(games):
        return snap
    get = get_json or (fixture_get_json(fixture_dir) if fixture_dir is not None else http_get_json())
    now_ts = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    if now_ts.tzinfo is None:
        now_ts = now_ts.tz_localize("UTC")

    def call(label, url, params=None):
        if snap.n_requests >= max_requests:
            snap.errors.append(f"{label}: request cap {max_requests} reached")
            return None
        snap.n_requests += 1
        try:
            return get(url, params or {})
        except FeedUnavailable as e:
            snap.errors.append(f"{label}: {e}")
        except Exception as e:  # noqa: BLE001 - theScore is best effort
            snap.errors.append(f"{label}: {type(e).__name__}")
        return None

    try:
        sched = call("schedule", SCHEDULE_URL)
        ids = parse_schedule(sched, _game_days(games, now_ts)) if sched else []
        if not ids:
            return _done(snap)
        evs = call("events", EVENTS_URL, {"id.in": ",".join(ids)})
        found = parse_events(evs) if evs else {}
        rows = games.to_dict(orient="records")
        inj_rows: list[dict] = []
        seen_teams: set[str] = set()
        for r in rows:
            home, away = str(r["home"]), str(r["away"])
            tip = pd.to_datetime(r.get("tip_utc"), errors="coerce", utc=True) if r.get("tip_utc") is not None else pd.NaT
            ev = _pick_event(found.get((away, home)), tip)
            if ev is None:
                continue
            snap.events[str(r["event_id"])] = {k: v for k, v in ev.items() if k != "tip"}
            if pd.isna(tip):
                tip = ev["tip"]
            near = pd.isna(tip) or (tip - now_ts).total_seconds() / 60.0 <= LINEUP_WINDOW_MIN
            if lineups and ev["box_id"] and ev["status"] != "final" and near:
                recs = call(f"records {home}", PLAYER_RECORDS_URL.format(box_id=ev["box_id"]))
                if recs:
                    pr = parse_player_records(recs, home, away)
                    snap.starters.update(pr["starters"])
                    snap.bench.update(pr["bench"])
                    inj_rows += pr["inactive"]
            if injuries:
                day = tip.tz_convert("America/New_York").strftime("%Y-%m-%d") if not pd.isna(tip) else None
                for team, tid in ((home, ev["home_id"]), (away, ev["away_id"])):
                    if team in seen_teams:
                        continue
                    seen_teams.add(team)
                    p = call(f"injuries {team}", TEAM_INJURIES_URL.format(team_id=tid))
                    if p is not None:
                        inj_rows += parse_team_injuries(p, team, day)
        if inj_rows:
            df = pd.DataFrame(inj_rows, columns=INJURY_COLS)
            # the box score's inactive list (rows marked thescore:inactive) beats the team injury list
            df["_rank"] = (df["raw_status"] != "thescore:inactive").astype(int)
            df["_k"] = df["player"].map(_norm_name)
            df = df.sort_values("_rank", kind="stable").drop_duplicates(["team", "_k"], keep="first")
            snap.injuries = df.drop(columns=["_rank", "_k"]).reset_index(drop=True)
    except Exception as e:  # noqa: BLE001
        snap.errors.append(f"thescore: {type(e).__name__}: {e}")
    return _done(snap)


def _done(snap: TheScoreSnapshot) -> TheScoreSnapshot:
    if snap.errors:
        logger.info("theScore: %d starting five(s), %d injury row(s), %d request(s); %d miss(es), e.g. %s",
                    len(snap.starters), len(snap.injuries), snap.n_requests, len(snap.errors), snap.errors[0])
    return snap


# --------------------------------------------------------------------------- #
# Merge with ESPN
# --------------------------------------------------------------------------- #
_SEVERITY = {"OUT": 4, "DOUBTFUL": 3, "QUESTIONABLE": 2, "PROBABLE": 1, "AVAILABLE": 0}


def _ts(v):
    try:
        t = pd.Timestamp(v)
        return t.tz_localize("UTC") if t.tzinfo is None else t
    except (ValueError, TypeError):
        return None


def merge_injuries(espn: pd.DataFrame | None, ts: pd.DataFrame | None,
                   starters: dict[str, list[str]] | None = None) -> pd.DataFrame | None:
    """ESPN's injury report merged with theScore's, one row per (team, player).

    * theScore's box-score inactive list (``thescore:inactive``) wins: the player is OUT tonight.
    * A player in theScore's official starting five is starting: any injury row for them becomes
      ``AVAILABLE`` (the ESPN OUT / questionable tag was overtaken), noted ``thescore:starting``.
    * Otherwise the more recently updated row wins; a tie (or a missing time) keeps the more
      severe status. Players only one source lists are kept as they are.
    The ``source`` column says where each row's status came from (``espn`` / ``thescore``).
    Returns ``espn`` unchanged when theScore has nothing to add (None stays None)."""
    have_ts = ts is not None and len(ts)
    if not have_ts and (espn is None or not starters):
        return espn
    base = espn if espn is not None else pd.DataFrame(columns=INJURY_COLS)
    cols = list(dict.fromkeys(list(base.columns) + INJURY_COLS))
    rows: dict[tuple[str, str], dict] = {}
    for r in base.to_dict(orient="records"):
        rows[(str(r.get("team")), _norm_name(r.get("player")))] = {**{c: None for c in cols}, **r}
    for r in (ts.to_dict(orient="records") if have_ts else []):
        k = (str(r.get("team")), _norm_name(r.get("player")))
        cur = rows.get(k)
        if cur is None or r.get("raw_status") == "thescore:inactive":
            rows[k] = {**(cur or {c: None for c in cols}), **r}
            continue
        t_new, t_old = _ts(r.get("updated")), _ts(cur.get("updated"))
        newer = t_new is not None and t_old is not None and t_new > t_old
        older = t_new is not None and t_old is not None and t_new < t_old
        if newer or (not older and _SEVERITY.get(r.get("status"), 0) > _SEVERITY.get(cur.get("status"), 0)):
            rows[k] = {**cur, **r}
    for team, five in (starters or {}).items():
        for name in five:
            k = (str(team), _norm_name(name))
            cur = rows.get(k)
            if cur is not None and cur.get("status") != "AVAILABLE":
                rows[k] = {**cur, "status": "AVAILABLE", "raw_status": "thescore:starting",
                           "note": f"in theScore starting five (was {cur.get('status')})", "source": SOURCE}
    return pd.DataFrame(list(rows.values()), columns=cols).reset_index(drop=True)
