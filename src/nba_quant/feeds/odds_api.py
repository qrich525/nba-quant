"""Live Ontario odds and player props from The Odds API (v4).

    sport   = basketball_nba
    regions = us,eu          (eu carries the Pinnacle benchmark)
    mainlines: one batch call  /v4/sports/basketball_nba/odds            h2h, spreads, totals
    props:     one call per event (today's wave only, to save credits)
               /v4/sports/basketball_nba/events/{id}/odds  player_points, player_rebounds,
               player_assists, player_threes, player_points_rebounds_assists,
               player_points_rebounds, player_points_assists, player_rebounds_assists

Credit cost is ``markets x regions`` per call (event odds bill the markets that come back
with prices): 3 x 2 = 6 for the mainline batch and up to 8 x 2 = 16 per event for props
(10 before the P+R / P+A / R+A combos). The 3-stage daily flow on an 11-game night with
five distinct tip times costs roughly:

* ``morning_slate`` (once, ~12 PM ET): 6 + 11 x 16 = 182 credits (every game, one batch);
* ``afternoon_refresh`` (once, ~4 PM ET): up to the same 182 credits (games an hour or more from tip);
* ``pretip_delta`` (T-35m .. T-30m per tip cluster): 5 x 6 + 11 x 16 = 206 credits, each
  cluster pulling props for its own games only;
* ``lineup_close`` (T-20m .. T-10m per tip cluster): 6 per cluster with open entries + 2 per
  open prop market per event (it asks only for the markets it has open entries in; the
  starting-five check itself is free).

Hygiene:

* ``ODDS_API_KEY`` is read from the environment or a git-ignored ``.env``
  file. It is never logged, printed, cached or put into an exception: every
  message that could carry a URL goes through :func:`redact`.
* ``x-requests-remaining`` / ``x-requests-used`` / ``x-requests-last`` are
  logged on every response and kept on ``OddsApiClient.credit_log``.
* 429 and 5xx responses (and connection errors) retry with exponential
  backoff, honouring ``Retry-After``. 401 / 422 fail at once.
* Each pull is cached as raw JSON under
  ``data/raw/odds/{date}_{wave}_{run_type}.json``; ``--mock-odds`` replays a
  recorded snapshot of the same shape, so tests never spend credits.

Book mapping keeps the Phase 3 Ontario book keys (``ontario_pricer.ON_BOOKS``)
and the Pinnacle benchmark exactly. Odds API keys that are not Phase 3
Ontario books (``pointsbetus``, ``williamhill_us`` = Caesars, offshore books,
...) are dropped and counted in the snapshot meta.
"""

from __future__ import annotations

import json
import logging
import os
import time
from datetime import date as date_cls
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd
import requests

from nba_quant import PROJECT_ROOT, RAW_DIR
from nba_quant.pricing.ontario_pricer import ALL_BOOKS, MAINLINE_MARKETS, OFFER_COLS, PROP_MARKET_STAT

logger = logging.getLogger(__name__)

BASE_URL = "https://api.the-odds-api.com/v4"
SPORT = "basketball_nba"
REGIONS = "us,eu"
MAINLINE_MARKET_PARAM = ",".join(MAINLINE_MARKETS)
PROP_MARKETS: tuple[str, ...] = tuple(PROP_MARKET_STAT)
PROP_MARKET_PARAM = ",".join(PROP_MARKETS)
ENV_VAR = "ODDS_API_KEY"
ODDS_CACHE_DIR = RAW_DIR / "odds"
RETRYABLE = {429, 500, 502, 503, 504}
TIMEOUT_S = 20
MIN_CREDITS_FOR_PROPS = 25           # skip per-event prop calls when the quota is nearly spent
LIVE_LABEL = "Live The Odds API feed"
MOCK_LABEL = "Recorded Odds API fixture (offline / mock mode)"

# The Odds API bookmaker key -> Phase 3 book key (ontario_pricer.ALL_BOOKS)
BOOK_MAP: dict[str, str] = {
    "fanduel": "fanduel", "draftkings": "draftkings", "betmgm": "betmgm", "bet365": "bet365",
    "betrivers": "betrivers", "espnbet": "espnbet", "thescore": "espnbet", "thescorebet": "espnbet",
    "sportsinteraction": "sportsinteraction_ca_on", "sportsinteraction_ca_on": "sportsinteraction_ca_on",
    "proline": "proline_ca_on", "proline_ca_on": "proline_ca_on",
    "betano": "betano_ca_on", "betano_ca_on": "betano_ca_on",
    "pinnacle": "pinnacle",
}
assert set(BOOK_MAP.values()) <= set(ALL_BOOKS)

TEAM_NAME_TO_ABBR: dict[str, str] = {
    "Atlanta Hawks": "ATL", "Boston Celtics": "BOS", "Brooklyn Nets": "BKN", "Charlotte Hornets": "CHA",
    "Chicago Bulls": "CHI", "Cleveland Cavaliers": "CLE", "Dallas Mavericks": "DAL", "Denver Nuggets": "DEN",
    "Detroit Pistons": "DET", "Golden State Warriors": "GSW", "Houston Rockets": "HOU", "Indiana Pacers": "IND",
    "Los Angeles Clippers": "LAC", "LA Clippers": "LAC", "Los Angeles Lakers": "LAL", "LA Lakers": "LAL",
    "Memphis Grizzlies": "MEM", "Miami Heat": "MIA", "Milwaukee Bucks": "MIL", "Minnesota Timberwolves": "MIN",
    "New Orleans Pelicans": "NOP", "New York Knicks": "NYK", "Oklahoma City Thunder": "OKC",
    "Orlando Magic": "ORL", "Philadelphia 76ers": "PHI", "Phoenix Suns": "PHX", "Portland Trail Blazers": "POR",
    "Sacramento Kings": "SAC", "San Antonio Spurs": "SAS", "Toronto Raptors": "TOR", "Utah Jazz": "UTA",
    "Washington Wizards": "WAS",
}
ABBR_TO_TEAM_NAME: dict[str, str] = {}
for _n, _a in TEAM_NAME_TO_ABBR.items():
    ABBR_TO_TEAM_NAME.setdefault(_a, _n)

try:
    from zoneinfo import ZoneInfo
    ET = ZoneInfo("America/New_York")
except Exception:  # noqa: BLE001 - no tz database
    ET = timezone(timedelta(hours=-5), "EST")


class OddsApiError(RuntimeError):
    """Non-retryable Odds API failure (message is always key-free)."""


# --------------------------------------------------------------------------- #
# Key handling
# --------------------------------------------------------------------------- #
def _read_env_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip().removeprefix("export ").strip()
        out[k] = v.strip().strip('"').strip("'")
    return out


def load_api_key(env_file: Path | None = PROJECT_ROOT / ".env") -> str | None:
    """``ODDS_API_KEY`` from the environment, else from ``.env``. Never logged."""
    key = os.environ.get(ENV_VAR, "").strip()
    if not key and env_file is not None:
        key = _read_env_file(Path(env_file)).get(ENV_VAR, "").strip()
    return key or None


def redact(text: Any, key: str | None) -> str:
    s = str(text)
    if key:
        s = s.replace(key, "***")
    import re
    return re.sub(r"(apiKey=)[^&\s'\"]+", r"\1***", s)


# --------------------------------------------------------------------------- #
# HTTP client
# --------------------------------------------------------------------------- #
class OddsApiClient:
    """Small v4 client with credit-header logging and exponential backoff."""

    def __init__(self, api_key: str | None = None, *, session: requests.Session | None = None,
                 sleep_fn: Callable[[float], None] = time.sleep, max_attempts: int = 5,
                 backoff_base: float = 1.0, regions: str = REGIONS, base_url: str = BASE_URL):
        self._key = api_key if api_key is not None else load_api_key()
        if not self._key:
            raise OddsApiError(f"{ENV_VAR} is not set (environment or .env); use --mock-odds for offline runs")
        self.session = session or requests.Session()
        self.sleep_fn = sleep_fn
        self.max_attempts = max_attempts
        self.backoff_base = backoff_base
        self.regions = regions
        self.base_url = base_url.rstrip("/")
        self.credit_log: list[dict] = []

    def __repr__(self) -> str:          # never show the key
        return f"OddsApiClient(regions={self.regions!r}, calls={len(self.credit_log)})"

    @property
    def remaining(self) -> int | None:
        for c in reversed(self.credit_log):
            if c.get("remaining") is not None:
                return c["remaining"]
        return None

    def _log_credits(self, path: str, resp) -> dict:
        h = resp.headers or {}

        def num(name):
            v = h.get(name)
            try:
                return int(float(v))
            except (TypeError, ValueError):
                return None
        rec = {"path": path, "status": resp.status_code, "remaining": num("x-requests-remaining"),
               "used": num("x-requests-used"), "last": num("x-requests-last"),
               "at": datetime.now(timezone.utc).isoformat()}
        self.credit_log.append(rec)
        logger.info("odds-api %s -> HTTP %s | x-requests-remaining=%s x-requests-used=%s x-requests-last=%s",
                    path, resp.status_code, rec["remaining"], rec["used"], rec["last"])
        return rec

    def get(self, path: str, params: dict | None = None) -> tuple[Any, dict]:
        """GET ``path`` (relative to /v4). Returns (json, credit record)."""
        url = f"{self.base_url}/{path.lstrip('/')}"
        q = {**(params or {}), "apiKey": self._key}
        last_err = ""
        for attempt in range(self.max_attempts):
            try:
                resp = self.session.get(url, params=q, timeout=TIMEOUT_S)
            except requests.RequestException as e:          # timeout / connection reset
                last_err = redact(f"{type(e).__name__}: {e}", self._key)
                wait = self.backoff_base * 2 ** attempt
                if attempt + 1 < self.max_attempts:
                    logger.warning("odds-api %s network error (%s); retry %d/%d in %.1fs", path, last_err,
                                   attempt + 1, self.max_attempts - 1, wait)
                    self.sleep_fn(wait)
                continue
            rec = self._log_credits(path, resp)
            if resp.status_code in RETRYABLE:
                ra = resp.headers.get("Retry-After") if resp.headers else None
                try:
                    wait = max(float(ra), 0.0) if ra is not None else self.backoff_base * 2 ** attempt
                except ValueError:
                    wait = self.backoff_base * 2 ** attempt
                last_err = f"HTTP {resp.status_code}"
                if attempt + 1 < self.max_attempts:
                    logger.warning("odds-api %s HTTP %s; retry %d/%d in %.1fs", path, resp.status_code,
                                   attempt + 1, self.max_attempts - 1, wait)
                    self.sleep_fn(wait)
                continue
            if resp.status_code >= 400:
                body = redact((resp.text or "")[:300], self._key)
                raise OddsApiError(f"odds-api {path} HTTP {resp.status_code}: {body}")
            try:
                return resp.json(), rec
            except ValueError as e:
                raise OddsApiError(f"odds-api {path}: invalid JSON ({type(e).__name__})") from None
        raise OddsApiError(f"odds-api {path}: gave up after {self.max_attempts} attempts ({last_err})")

    # endpoints ------------------------------------------------------------
    def mainlines(self, commence_from: datetime | None = None, commence_to: datetime | None = None):
        p = {"regions": self.regions, "markets": MAINLINE_MARKET_PARAM, "oddsFormat": "american",
             "dateFormat": "iso"}
        if commence_from is not None:
            p["commenceTimeFrom"] = _iso_z(commence_from)
        if commence_to is not None:
            p["commenceTimeTo"] = _iso_z(commence_to)
        return self.get(f"sports/{SPORT}/odds", p)

    def event_props(self, odds_event_id: str, markets: Iterable[str] = PROP_MARKETS):
        p = {"regions": self.regions, "markets": ",".join(markets), "oddsFormat": "american", "dateFormat": "iso"}
        return self.get(f"sports/{SPORT}/events/{odds_event_id}/odds", p)


def _iso_z(t: datetime) -> str:
    t = pd.Timestamp(t)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def slate_window_utc(day) -> tuple[datetime, datetime]:
    """[day 06:00 ET, day+1 06:00 ET) in UTC: every NBA tip on that ET calendar date."""
    d = pd.Timestamp(day).date()
    start = datetime(d.year, d.month, d.day, 6, 0, tzinfo=ET)
    return start.astimezone(timezone.utc), (start + timedelta(days=1)).astimezone(timezone.utc)


# --------------------------------------------------------------------------- #
# Event matching (Odds API id -> slate / ESPN event_id)
# --------------------------------------------------------------------------- #
def team_abbr(name: str) -> str | None:
    if not isinstance(name, str):
        return None
    if name in TEAM_NAME_TO_ABBR:
        return TEAM_NAME_TO_ABBR[name]
    low = {k.lower(): v for k, v in TEAM_NAME_TO_ABBR.items()}
    return low.get(name.strip().lower())


def build_event_map(odds_events: list[dict], games: pd.DataFrame) -> tuple[dict[str, str], list[dict]]:
    """Map Odds API event ids to slate ``event_id`` by (home, away) and ET date.

    ``games``: event_id, home, away and optionally tip_utc / game_date.
    Returns (map, unmatched odds events)."""
    by_teams: dict[tuple[str, str], list[dict]] = {}
    for g in games.to_dict(orient="records"):
        by_teams.setdefault((g["home"], g["away"]), []).append(g)
    mapping, unmatched = {}, []
    for ev in odds_events:
        h, a = team_abbr(ev.get("home_team")), team_abbr(ev.get("away_team"))
        cands = by_teams.get((h, a), [])
        ct = pd.to_datetime(ev.get("commence_time"), utc=True, errors="coerce")
        if len(cands) > 1 and ct is not pd.NaT:
            cands = [c for c in cands if c.get("game_date") is None or
                     pd.Timestamp(c["game_date"]).date() == ct.tz_convert(ET).date()] or cands
        if cands:
            mapping[str(ev["id"])] = str(cands[0]["event_id"])
        else:
            unmatched.append({"id": ev.get("id"), "home_team": ev.get("home_team"),
                              "away_team": ev.get("away_team"), "commence_time": ev.get("commence_time")})
    return mapping, unmatched


# --------------------------------------------------------------------------- #
# Parsing raw JSON -> Phase 3 long offers
# --------------------------------------------------------------------------- #
def _norm_player(name) -> str:
    from nba_quant.pricing.risk_gate import norm_name
    return norm_name(name)


def parse_event_markets(event: dict, slate_event_id: str, *, player_lookup: dict[str, str] | None = None,
                        stats: dict | None = None) -> list[dict]:
    """Rows in :data:`OFFER_COLS` (+ commence_time, odds_event_id) for one raw event.

    Spreads are stored on the *home* line (Phase 3 convention): the away
    outcome's point is negated. Player names are mapped onto slate names via
    ``player_lookup`` (normalized name -> slate name) when given."""
    stats = stats if stats is not None else {}
    home, away = event.get("home_team"), event.get("away_team")
    rows = []
    for bk in event.get("bookmakers") or []:
        raw_key = str(bk.get("key", ""))
        book = BOOK_MAP.get(raw_key)
        if book is None:
            stats.setdefault("dropped_books", set()).add(raw_key)
            continue
        for mk in bk.get("markets") or []:
            m = mk.get("key")
            for o in mk.get("outcomes") or []:
                price, point, name = o.get("price"), o.get("point"), o.get("name")
                try:
                    price = float(price)
                except (TypeError, ValueError):
                    continue
                player, line, sel = "", np.nan, None
                if m == "h2h":
                    sel = "home" if name == home else ("away" if name == away else None)
                elif m == "spreads":
                    if point is None:
                        continue
                    if name == home:
                        sel, line = "home", float(point)
                    elif name == away:
                        sel, line = "away", -float(point)
                elif m == "totals" or m in PROP_MARKET_STAT:
                    if point is None:
                        continue
                    sel = str(name).strip().lower()
                    sel = sel if sel in ("over", "under") else None
                    line = float(point)
                    if m in PROP_MARKET_STAT:
                        raw_pl = o.get("description") or ""
                        player = raw_pl
                        if player_lookup is not None:
                            mapped = player_lookup.get(_norm_player(raw_pl))
                            if mapped is None:
                                stats.setdefault("unmatched_players", set()).add(raw_pl)
                            player = mapped or raw_pl
                else:
                    continue
                if sel is None:
                    continue
                rows.append({"event_id": slate_event_id, "market": m, "player": player, "line": line,
                             "selection": sel, "book": book, "american": price,
                             "commence_time": event.get("commence_time"), "odds_event_id": str(event.get("id")),
                             "book_last_update": bk.get("last_update")})
    return rows


def parse_snapshot(snapshot: dict, games: pd.DataFrame, *, player_names: Iterable[str] | None = None) -> tuple[pd.DataFrame, dict]:
    """Raw snapshot ``{mainlines: [...], props: {odds_id: event}, ...}`` -> (offers, meta)."""
    events = list(snapshot.get("mainlines") or [])
    props = snapshot.get("props") or {}
    known = {str(e.get("id")) for e in events}
    events_all = events + [p for k, p in props.items() if str(k) not in known]
    emap, unmatched = build_event_map(events_all, games)
    lookup = {_norm_player(n): n for n in player_names} if player_names is not None else None
    stats: dict = {}
    rows = []
    for ev in events:
        sid = emap.get(str(ev.get("id")))
        if sid:
            rows += parse_event_markets(ev, sid, player_lookup=lookup, stats=stats)
    for oid, ev in props.items():
        sid = emap.get(str(oid)) or emap.get(str(ev.get("id")))
        if sid:
            rows += [r for r in parse_event_markets(ev, sid, player_lookup=lookup, stats=stats)
                     if r["market"] in PROP_MARKET_STAT]
    cols = OFFER_COLS + ["commence_time", "odds_event_id", "book_last_update"]
    offers = pd.DataFrame(rows, columns=cols)
    # a book can list the same outcome twice (alt lines are not requested, but be safe): keep the last
    offers = offers.drop_duplicates(["event_id", "market", "player", "line", "selection", "book"], keep="last") \
        .reset_index(drop=True)
    mock = bool(snapshot.get("mock"))
    meta = {
        "sample": False, "live": not mock, "mock": mock,
        "label": MOCK_LABEL if mock else LIVE_LABEL,
        "fetched_at": snapshot.get("fetched_at"), "run_type": snapshot.get("run_type"),
        "wave_id": snapshot.get("wave_id"), "slate_date": snapshot.get("slate_date"),
        "n_offers": int(len(offers)), "n_events": len(emap),
        "unmatched_events": unmatched, "dropped_books": sorted(stats.get("dropped_books", set())),
        "unmatched_players": sorted(stats.get("unmatched_players", set())),
        "credits": snapshot.get("credits") or [],
        "credits_remaining": next((c.get("remaining") for c in reversed(snapshot.get("credits") or [])
                                   if c.get("remaining") is not None), None),
        "props_skipped": snapshot.get("props_skipped") or [],
    }
    return offers, meta


# --------------------------------------------------------------------------- #
# Snapshots (fetch + cache, or replay)
# --------------------------------------------------------------------------- #
def snapshot_path(day, wave_id: str, run_type: str, cache_dir: Path = ODDS_CACHE_DIR) -> Path:
    d = pd.Timestamp(day).strftime("%Y-%m-%d")
    return Path(cache_dir) / f"{d}_{wave_id}_{run_type}.json"


def save_snapshot(snapshot: dict, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(snapshot, indent=1), encoding="utf-8")
    os.replace(tmp, path)
    return path


def load_snapshot(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fetch_snapshot(client: OddsApiClient, day, games: pd.DataFrame, *, wave_id: str, run_type: str,
                   prop_event_ids: Iterable[str] | None = None, include_props: bool = True,
                   cache_dir: Path = ODDS_CACHE_DIR, min_credits_for_props: int = MIN_CREDITS_FOR_PROPS) -> dict:
    """Mainline batch for the ET date + per-event props for ``prop_event_ids`` (slate ids).

    ``prop_event_ids`` may be a mapping ``{slate id: [prop market, ...]}`` to request only those
    markets for that event (the closing snapshot only needs markets with open entries)."""
    start, end = slate_window_utc(day)
    mains, _ = client.mainlines(start, end)
    mains = mains if isinstance(mains, list) else []
    emap, _ = build_event_map(mains, games)
    want = set(map(str, prop_event_ids)) if prop_event_ids is not None else set(emap.values())
    props, skipped = {}, []
    if include_props:
        for oid, sid in emap.items():
            if sid not in want:
                continue
            rem = client.remaining
            if rem is not None and rem < min_credits_for_props:
                logger.warning("odds-api credits low (%s remaining): skipping props for event %s", rem, sid)
                skipped.append(sid)
                continue
            try:
                mk = prop_event_ids.get(sid) if isinstance(prop_event_ids, dict) else None
                ev, _ = client.event_props(oid, mk) if mk else client.event_props(oid)
                props[oid] = ev
            except OddsApiError as e:
                logger.warning("props unavailable for %s: %s", sid, e)
                skipped.append(sid)
    snap = {"fetched_at": datetime.now(timezone.utc).isoformat(), "slate_date": pd.Timestamp(day).strftime("%Y-%m-%d"),
            "wave_id": wave_id, "run_type": run_type, "mock": False, "regions": client.regions,
            "mainlines": mains, "props": props, "props_skipped": skipped, "credits": list(client.credit_log)}
    save_snapshot(snap, snapshot_path(day, wave_id, run_type, cache_dir))
    return snap


def mock_snapshot(path: Path, *, run_type: str, wave_id: str, fetched_at: datetime | None = None) -> dict:
    """Replay a recorded snapshot. ``path`` is a JSON file or a directory holding
    ``odds_{run_type}.json`` (``tipoff_close`` / ``lineup_close`` fall back to
    ``odds_closing_snapshot.json``; anything else to ``odds_full_slate.json``)."""
    p = Path(path)
    if p.is_dir():
        close = run_type in ("tipoff_close", "lineup_close")
        chain = [run_type] + (["tipoff_close", "closing_snapshot"] if close else []) + ["full_slate"]
        p = next((p / f"odds_{r}.json" for r in chain if (p / f"odds_{r}.json").exists()), p / "odds_full_slate.json")
    snap = load_snapshot(p)
    snap = {**snap, "mock": True, "run_type": run_type, "wave_id": wave_id}
    if fetched_at is not None:
        snap["fetched_at"] = pd.Timestamp(fetched_at).isoformat()
    return snap


# --------------------------------------------------------------------------- #
# Fixture helper: Phase 3 long offers -> Odds API wire format
# --------------------------------------------------------------------------- #
def offers_to_wire(offers: pd.DataFrame, games: pd.DataFrame, *, fetched_at: str | None = None,
                   id_prefix: str = "oa") -> dict:
    """Build a raw snapshot (as The Odds API would return it) from long offers.

    Used to record offline fixtures from the Phase 3 SAMPLE odds; the result
    round-trips through :func:`parse_snapshot`."""
    g = games.set_index("event_id")
    mains, props = [], {}
    for eid, grp in offers.groupby("event_id", sort=True):
        if eid not in g.index:
            continue
        row = g.loc[eid]
        home, away = ABBR_TO_TEAM_NAME.get(row["home"], row["home"]), ABBR_TO_TEAM_NAME.get(row["away"], row["away"])
        tip = row.get("tip_utc") if "tip_utc" in row else None
        base = {"id": f"{id_prefix}{eid}", "sport_key": SPORT, "sport_title": "NBA",
                "commence_time": _iso_z(tip) if tip is not None and not pd.isna(tip) else None,
                "home_team": home, "away_team": away}
        ml_books, pr_books = {}, {}
        for r in grp.itertuples(index=False):
            target = ml_books if r.market in MAINLINE_MARKETS else pr_books
            mk = target.setdefault(r.book, {}).setdefault(r.market, [])
            if r.market == "h2h":
                o = {"name": home if r.selection == "home" else away, "price": int(r.american)}
            elif r.market == "spreads":
                pt = float(r.line) if r.selection == "home" else -float(r.line)
                o = {"name": home if r.selection == "home" else away, "price": int(r.american), "point": pt}
            elif r.market == "totals":
                o = {"name": r.selection.title(), "price": int(r.american), "point": float(r.line)}
            else:
                o = {"name": r.selection.title(), "description": r.player, "price": int(r.american),
                     "point": float(r.line)}
            mk.append(o)

        def books(d):
            return [{"key": b, "title": b, "last_update": fetched_at,
                     "markets": [{"key": m, "last_update": fetched_at, "outcomes": outs} for m, outs in ms.items()]}
                    for b, ms in d.items()]
        mains.append({**base, "bookmakers": books(ml_books)})
        if pr_books:
            props[base["id"]] = {**base, "bookmakers": books(pr_books)}
    return {"fetched_at": fetched_at, "mock": True, "mainlines": mains, "props": props,
            "credits": [{"path": "fixture", "status": 200, "remaining": 19_000, "used": 1_000, "last": 0}]}
