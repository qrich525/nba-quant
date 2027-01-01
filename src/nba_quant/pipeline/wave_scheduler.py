"""Daily 3-stage orchestrator: ``morning_slate`` -> ``pretip_delta`` -> ``lineup_close`` -> ``grade_clv``.

The whole day's prop slate is loaded once, early; the evening runs then touch
only the games of one tip-off cluster each:

* **Tip clusters.** Games sharing a tip time form one cluster (``tip_1900``,
  ``tip_1930`` ... in ET, :func:`group_tips`). **Waves** (games within 45 minutes
  of the wave's first tip, ``wave_1900`` ...) remain the unit of ``grade_clv``.
* **Stage 1, ``morning_slate``** (once per slate date, from 12:00 PM ET, or two
  hours before an earlier first tip, until the first cluster's T-35m): every game
  and prop market on today's schedule in one Odds API batch, Phase 2 Monte Carlo
  projections, Phase 3 pricing + risk gate, hybrid 0-100 scores, the full-day
  dashboard, the full slate POSTed to Prop Tracker ``/api/quant/ingest`` and one
  Telegram slate summary (key ``date|slate|morning_slate``). It logs nothing to
  the ledgers: stakes are logged at ``pretip_delta``, closest to the starter lock.
  Its qualifying picks (5.0/5 Core Quant confluence or DIAMOND 80+ hybrid) are
  saved to ``data/state/morning_slate.json`` as the delta baseline. Games the
  injury report already guards still get their props pulled here and again at
  ``pretip_delta`` (stakes stay $0), so Prop Tracker shows every game of the day
  and a guarded game's ranking is refreshed with near-final injuries / lineups.
* **``afternoon_refresh``** (once per slate date, 4:00 - 5:30 PM ET): the same pricing on fresh odds for
  the games at least an hour from tip, re-pushed to Prop Tracker so its prices are not the noon ones
  until T-35m. Display only: nothing is logged, no Telegram, the delta baseline and the dashboard's picks
  stay as the morning left them. Skipped without a pull when ``morning_slate`` ran under 90 minutes ago
  or could not be delivered to Prop Tracker.
* **Stage 2, ``pretip_delta``** (T-35m .. T-30m before each cluster's tip, still
  due until T-20m if a run starts late): fresh injuries / lineups and odds for
  that cluster's games only (props for its non-guarded events), priced and logged
  to the predictions ledger exactly as ``full_slate`` did, its games re-pushed to
  Prop Tracker and merged into the dashboard. Telegram gets a delta alert
  (``date|tip_HHMM|pretip_delta``) only for newly surfaced qualifying picks or a
  morning pick whose player is now OUT or DEMOTED.
* **Stage 3, ``lineup_close``** (T-20m .. T-10m per cluster, still due until T-1m):
  the zero-prop-credit official starting-five check (cdn.nba.com + ESPN) re-runs
  the role tiers saved at ``pretip_delta`` (``roleTier`` / ``roleBumpText`` re-pushed
  when they move; Telegram ``role_update`` only when a staked or DIAMOND 80+
  player's tier changed), then the final pre-tipoff odds snapshot closes the
  cluster's open ledger entries (``close_kind = "tipoff"``, ``clv_pct`` /
  ``clv_prob``, ``close_mins_to_tip``). It replaces both ``closing_snapshot`` and
  ``tipoff_close``.
* **Legacy modes.** ``full_slate`` (per wave, T-45m .. T-30m), ``closing_snapshot``
  (per wave, role refresh) and ``tipoff_close`` (per tip, T-15m .. T-5m) still run
  when asked for with ``--mode``, but ``--mode auto`` no longer schedules them.
* **Starting fives.** The pricing runs also pull official / projected starters
  (``nba_quant.data.starting_lineups``: cdn.nba.com box score, ESPN summary,
  ESPN depth chart; never stats.nba.com). Official fives join the confirmed
  lineups; projected fives only label SPOT_START badges.
* ``grade_clv`` (3h after the wave's last tip, or the next morning): final
  ESPN box scores, WIN / LOSS / PUSH (VOID for a prop on a player who sat),
  staked parlay tickets graded once every leg is final,
  realized CLV, and the Backtest & CLV tab switches to real tracked bets once
  10+ are graded (the Phase 3 demo ledger stays until then).
* **Idempotency.** ``data/state/dispatched_runs.json`` records every successful
  ``(date, wave_id, mode)``; repeated cron triggers are skipped (no Odds API
  credits spent) unless ``--force``. A lock file stops two triggers racing.
* **Alerts (Phase 5).** The CLI sends the alerts above (plus one per legacy
  ``full_slate`` wave) and one ``grade_clv`` daily recap once every wave of the date is graded
  (``nba_quant.alerts.telegram_notifier``). Alerts are deduplicated in the
  same ``dispatched_runs.json`` (``alerts`` section) and are never re-sent,
  even with ``--force``. ``--dry-run-alerts`` prints the exact payloads and
  writes ``data/state/last_dry_run_alert.txt`` instead of calling Telegram;
  ``--no-alerts`` turns them off. ``--mode auto`` also grades the previous ET
  date's waves (morning ``grade_clv``) when they are still outstanding.
* **Hybrid shadow ledger + Prop Tracker.** ``full_slate`` also builds the
  play-type / zone matchup profiles (``nba_quant.data.matchup_profiles``),
  scores every prop 0-100 (``nba_quant.pricing.hybrid_score``) and logs
  DIAMOND / STRONG picks to ``data/ledger/hybrid_props_ledger.jsonl``;
  ``grade_clv`` grades them. Neither changes a stake, and a failure there is
  logged, never raised. At the end of both modes the run is POSTed to the Prop
  Tracker app (``nba_quant.export.prop_tracker_sync``) when
  ``PROP_TRACKER_URL`` / ``PROP_TRACKER_SECRET`` are set (``--no-prop-tracker``
  turns it off).

    python -m nba_quant.pipeline.wave_scheduler --date 2026-11-27 --list
    python -m nba_quant.pipeline.wave_scheduler --mode auto                     # cron: run whatever is due
    python -m nba_quant.pipeline.wave_scheduler --mode auto --dry-run-alerts    # print alerts, don't send
    python -m nba_quant.pipeline.wave_scheduler --date 2026-11-27 --mode morning_slate \\
        --mock-odds tests/fixtures/phase4 --fixtures tests/fixtures/phase4
    python -m nba_quant.pipeline.wave_scheduler --date 2026-11-27 --wave tip_1900 --mode pretip_delta \\
        --mock-odds tests/fixtures/phase4 --fixtures tests/fixtures/phase4
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import pandas as pd

from nba_quant import DATA_DIR, PROCESSED_DIR
from nba_quant.alerts import telegram_notifier as tg
from nba_quant.feeds import odds_api as oa
from nba_quant.feeds.injuries_lineups import InjuryLineupFeed, load_injuries_lineups
from nba_quant.ingest.espn_loader import EspnClient, normalize_abbr
from nba_quant.pipeline import hybrid_ledger as hl
from nba_quant.pipeline import lineup_refresh as lr
from nba_quant.pipeline import risk_shadow as rs
from nba_quant.pipeline import ledger as lg
from nba_quant.pricing import clv_maturity as cm
from nba_quant.pricing.ontario_pricer import PricingConfig
from nba_quant.pricing.confluence import ConfluenceConfig

logger = logging.getLogger(__name__)

STATE_DIR = DATA_DIR / "state"
STATE_PATH = STATE_DIR / "dispatched_runs.json"
PAYLOAD_PATH = STATE_DIR / "last_report_payload.json"
MORNING_PATH = STATE_DIR / "morning_slate.json"
WINDOWS_PATH = STATE_DIR / "due_windows.json"   # read by the Cloudflare Worker: dispatch only inside a window
WAVE_GAP = timedelta(minutes=45)
SLATE_ID = "slate"                             # unit id of the once-a-day morning_slate run
READINESS_NAME = "readiness.json"
READINESS_WEEKDAY = 0                      # the daily recap after Monday's slate carries the weekly readiness report
MODES = ("morning_slate", "afternoon_refresh", "pretip_delta", "lineup_close", "grade_clv")   # --mode auto
LEGACY_MODES = ("full_slate", "closing_snapshot", "tipoff_close")          # manual --mode only
ALL_MODES = MODES + LEGACY_MODES
WINDOWS = {"full_slate": (timedelta(minutes=45), timedelta(minutes=30)),
           "closing_snapshot": (timedelta(minutes=20), timedelta(minutes=10)),
           "tipoff_close": (timedelta(minutes=15), timedelta(minutes=5)),
           "pretip_delta": (timedelta(minutes=35), timedelta(minutes=30)),
           "lineup_close": (timedelta(minutes=20), timedelta(minutes=10))}
TIP_MODES = ("pretip_delta", "lineup_close", "tipoff_close")   # per tip cluster (``tip_HHMM``), not per wave
SLATE_MODES = ("morning_slate", "afternoon_refresh")   # once per slate date (unit ``slate``)
# a run that starts late (Actions queue, the pytest gate) is still due for a while after its window
LATE_GRACE = {"tipoff_close": timedelta(minutes=4), "pretip_delta": timedelta(minutes=10),
              "lineup_close": timedelta(minutes=9)}
MORNING_OPEN_ET = (12, 0)                      # 12:00 PM ET, once the day's prop markets are posted
MORNING_MIN_LEAD = timedelta(hours=2)          # an earlier first tip (holiday matinee) opens it sooner
REFRESH_OPEN_ET = (16, 0)                      # afternoon_refresh: 4:00 PM ET ...
REFRESH_WINDOW = timedelta(minutes=90)         # ... still due until 5:30 PM ET if the tick or run is late
REFRESH_MIN_LEAD = timedelta(hours=1)          # a game tipping sooner is about to get its own pretip_delta
REFRESH_MIN_AGE = timedelta(minutes=90)        # a late morning_slate this recent is still fresh: no second pull
QUALIFY_CONFLUENCE = 5.0                       # 5.0/5 Core Quant confluence
QUALIFY_HYBRID = 80.0                          # DIAMOND hybrid
MORNING_KEEP_DAYS = 3
GRADE_AFTER_LAST_TIP = timedelta(hours=3)
# due_windows.json: grade_clv has no end in due_runs; the Worker stops paging it after this long
# (the Worker's daily refresh tick still re-checks anything left ungraded) and only every 15 minutes.
GRADE_WINDOW = timedelta(hours=18)
GRADE_EVERY_MIN = 15
WINDOW_DAYS_AHEAD = 2                          # today + this many ET days of windows in the file
WINDOWS_VALID_UTC = (15, 30)                   # file is stale after 15:30 UTC the next day (Worker refreshes at 15:00)
LOCK_STALE = timedelta(minutes=20)
ET = oa.ET


# --------------------------------------------------------------------------- #
# Schedule + waves
# --------------------------------------------------------------------------- #
def parse_scoreboard_tips(payload: dict) -> pd.DataFrame:
    rows = []
    for ev in (payload or {}).get("events") or []:
        comp = (ev.get("competitions") or [{}])[0]
        sides = {c.get("homeAway"): c for c in comp.get("competitors") or []}
        if "home" not in sides or "away" not in sides:
            continue
        st = (comp.get("status") or ev.get("status") or {}).get("type") or {}
        tip = pd.to_datetime(ev.get("date") or comp.get("date"), utc=True, errors="coerce")
        rows.append({"event_id": str(ev["id"]),
                     "home": normalize_abbr((sides["home"].get("team") or {}).get("abbreviation") or ""),
                     "away": normalize_abbr((sides["away"].get("team") or {}).get("abbreviation") or ""),
                     "tip_utc": tip, "completed": bool(st.get("completed")), "state": st.get("state"),
                     "status": st.get("name")})
    df = pd.DataFrame(rows, columns=["event_id", "home", "away", "tip_utc", "completed", "state", "status"])
    if len(df):
        df["game_date"] = df["tip_utc"].dt.tz_convert(ET).dt.tz_localize(None).dt.normalize()
    return df


def fetch_schedule(day, *, fixture_dir: Path | None = None, client: EspnClient | None = None) -> pd.DataFrame:
    tag = pd.Timestamp(day).strftime("%Y%m%d")
    if fixture_dir is not None:
        payload = json.loads((Path(fixture_dir) / f"espn_scoreboard_{tag}.json").read_text(encoding="utf-8"))
    else:
        payload = (client or EspnClient()).scoreboard(pd.Timestamp(day).date())
    g = parse_scoreboard_tips(payload)
    # postponed / TBD games have no usable tip time
    bad = g["tip_utc"].isna() | g["status"].fillna("").str.contains("POSTPONED|CANCELED|CANCELLED", case=False)
    if bad.any():
        logger.warning("dropping %d postponed / untimed game(s): %s", int(bad.sum()), list(g.loc[bad, "event_id"]))
    return g[~bad].reset_index(drop=True)


def wave_label(tip_utc) -> str:
    return "wave_" + pd.Timestamp(tip_utc).tz_convert(ET).strftime("%H%M")


def group_waves(games: pd.DataFrame, gap: timedelta = WAVE_GAP) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assign ``wave_id`` to every game. Returns (games with wave_id, waves).

    A game joins the open wave when it tips within ``gap`` of that wave's first
    tip; otherwise it opens a new one."""
    g = games.sort_values(["tip_utc", "event_id"]).reset_index(drop=True).copy()
    ids, first = [], None
    for t in g["tip_utc"]:
        if first is None or pd.Timestamp(t) - first > gap:
            first = pd.Timestamp(t)
        ids.append(wave_label(first))
    g["wave_id"] = ids
    waves = (g.groupby("wave_id", sort=False)
             .agg(first_tip=("tip_utc", "min"), last_tip=("tip_utc", "max"), n_games=("event_id", "size"),
                  event_ids=("event_id", list))
             .reset_index())
    # two waves can only share a label if the slate spans midnight ET twice; keep them apart
    if waves["wave_id"].duplicated().any():
        waves["wave_id"] = waves["wave_id"] + "_" + waves.groupby("wave_id").cumcount().astype(str)
    return g, waves


def group_tips(games: pd.DataFrame) -> pd.DataFrame:
    """One unit per distinct tip time (``tip_HHMM`` ET), shaped like the waves frame, for ``tipoff_close``."""
    g = games.sort_values(["tip_utc", "event_id"]).reset_index(drop=True)
    if g.empty:
        return pd.DataFrame(columns=["wave_id", "first_tip", "last_tip", "n_games", "event_ids"])
    tips = (g.groupby("tip_utc", sort=True)
            .agg(n_games=("event_id", "size"), event_ids=("event_id", list)).reset_index())
    tips["first_tip"] = tips["tip_utc"]
    tips["last_tip"] = tips["tip_utc"]
    tips["wave_id"] = ["tip_" + pd.Timestamp(t).tz_convert(ET).strftime("%H%M") for t in tips["tip_utc"]]
    if tips["wave_id"].duplicated().any():
        tips["wave_id"] = tips["wave_id"] + "_" + tips.groupby("wave_id").cumcount().astype(str)
    return tips[["wave_id", "first_tip", "last_tip", "n_games", "event_ids"]]


def slate_unit(games: pd.DataFrame) -> pd.DataFrame:
    """The whole day as one unit (``wave_id = "slate"``), shaped like the waves frame, for ``morning_slate``."""
    if games is None or games.empty:
        return pd.DataFrame(columns=["wave_id", "first_tip", "last_tip", "n_games", "event_ids"])
    g = games.sort_values(["tip_utc", "event_id"])
    return pd.DataFrame([{"wave_id": SLATE_ID, "first_tip": g["tip_utc"].min(), "last_tip": g["tip_utc"].max(),
                          "n_games": int(len(g)), "event_ids": list(g["event_id"].astype(str))}])


def morning_window(first_tip) -> tuple[pd.Timestamp, pd.Timestamp]:
    """``morning_slate``: 12:00 PM ET on the slate date (or ``MORNING_MIN_LEAD`` before an earlier
    first tip) until the first cluster's ``pretip_delta`` window opens."""
    first = pd.Timestamp(first_tip)
    local = first.tz_convert(ET)
    noon = local.normalize().replace(hour=MORNING_OPEN_ET[0], minute=MORNING_OPEN_ET[1]).tz_convert("UTC")
    end = first - WINDOWS["pretip_delta"][0]
    return min(noon, first - MORNING_MIN_LEAD), end


def refresh_window(first_tip, last_tip) -> tuple[pd.Timestamp, pd.Timestamp]:
    """``afternoon_refresh``: 4:00 PM ET on the slate date for ``REFRESH_WINDOW``, or until no game is
    ``REFRESH_MIN_LEAD`` away. The end is before the start on an all-matinee date: never due."""
    local = pd.Timestamp(first_tip).tz_convert(ET)
    start = local.normalize().replace(hour=REFRESH_OPEN_ET[0], minute=REFRESH_OPEN_ET[1]).tz_convert("UTC")
    return start, min(start + REFRESH_WINDOW, pd.Timestamp(last_tip) - REFRESH_MIN_LEAD)


def run_window(wave: pd.Series | dict, mode: str) -> tuple[pd.Timestamp, pd.Timestamp | None]:
    first, last = pd.Timestamp(wave["first_tip"]), pd.Timestamp(wave["last_tip"])
    if mode == "morning_slate":
        return morning_window(first)
    if mode == "afternoon_refresh":
        return refresh_window(first, last)
    if mode in WINDOWS:
        a, b = WINDOWS[mode]
        return first - a, first - b
    if mode == "grade_clv":
        return last + GRADE_AFTER_LAST_TIP, None
    raise ValueError(f"unknown mode {mode!r}")


def due_runs(waves: pd.DataFrame, now: datetime, modes=MODES, tips: pd.DataFrame | None = None) -> list[tuple[str, str]]:
    """(unit_id, mode) whose window contains ``now`` (grade_clv: any time after it opens).

    ``morning_slate`` runs once for the whole day (unit ``slate``, from the waves' first tip).
    Tip modes (``pretip_delta``, ``lineup_close``, legacy ``tipoff_close``) run per tip cluster
    from ``tips`` (:func:`group_tips`) and stay due for ``LATE_GRACE`` after their window so a
    late-starting run still lands before tip. Order: morning, then wave modes, then tip modes
    in ``modes`` order (``pretip_delta`` before ``lineup_close`` when both are due), then
    ``afternoon_refresh``, which can wait."""
    now = pd.Timestamp(now)
    now = now.tz_localize("UTC") if now.tzinfo is None else now
    out = []
    if "morning_slate" in modes and len(waves):
        a, b = morning_window(pd.Timestamp(waves["first_tip"].min()))
        if a <= now <= b:
            out.append((SLATE_ID, "morning_slate"))
    for w in waves.to_dict(orient="records"):
        for m in modes:
            if m in TIP_MODES or m in SLATE_MODES:
                continue
            a, b = run_window(w, m)
            if a <= now and (b is None or now <= b):
                out.append((w["wave_id"], m))
    tip_due = []
    for m in [m for m in modes if m in TIP_MODES]:
        for t in ([] if tips is None else tips.to_dict(orient="records")):
            a, b = run_window(t, m)
            deadline = b + LATE_GRACE.get(m, timedelta(0))
            if a <= now <= deadline:
                tip_due.append((deadline, t["wave_id"], m))
    # the most urgent first: a cluster's lineup_close (deadline T-1m) beats a later cluster's pretip_delta
    out += [(w, m) for _, w, m in sorted(tip_due, key=lambda x: x[0])]
    if "afternoon_refresh" in modes and len(waves):
        a, b = refresh_window(waves["first_tip"].min(), waves["last_tip"].max())
        if a <= now <= b:
            out.append((SLATE_ID, "afternoon_refresh"))
    return out


# --------------------------------------------------------------------------- #
# Idempotency
# --------------------------------------------------------------------------- #
def run_key(day, wave_id: str, mode: str) -> str:
    return f"{pd.Timestamp(day).strftime('%Y-%m-%d')}|{wave_id}|{mode}"


class DispatchState:
    """``data/state/dispatched_runs.json``: successful (date, wave, mode) runs."""

    def __init__(self, path: Path = STATE_PATH):
        self.path = Path(path)
        self.runs: dict[str, dict] = {}
        self.alerts: dict[str, dict] = {}       # Phase 5: Telegram alert dedupe, same key format
        self.clv_milestones_notified: list[int] = []   # live-sample review milestones already announced
        self.export_hashes: dict[str, list[str]] = {}  # slate date -> Prop Tracker payload fingerprints sent
        if self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                self.runs = raw.get("runs", {})
                self.alerts = raw.get("alerts", {})
                self.clv_milestones_notified = sorted({int(m) for m in raw.get("clv_milestones_notified", [])})
                self.export_hashes = {str(k): list(v) for k, v in (raw.get("export_hashes") or {}).items()}
            except (OSError, ValueError):
                logger.warning("unreadable %s; starting a fresh dispatch log", self.path)

    def done(self, day, wave_id, mode) -> bool:
        return self.runs.get(run_key(day, wave_id, mode), {}).get("status") == "ok"

    def mark(self, day, wave_id, mode, *, status: str = "ok", at: datetime | None = None, **info) -> None:
        k = run_key(day, wave_id, mode)
        prev = self.runs.get(k, {})
        self.runs[k] = {"date": pd.Timestamp(day).strftime("%Y-%m-%d"), "wave_id": wave_id, "mode": mode,
                        "status": status, "dispatched_at": pd.Timestamp(at or datetime.now(timezone.utc)).isoformat(),
                        "n_dispatches": int(prev.get("n_dispatches", 0)) + 1, **info}
        self.save()

    def annotate(self, day, wave_id, mode, **info) -> None:
        """Attach extra fields (e.g. the Prop Tracker export outcome) to a recorded run."""
        k = run_key(day, wave_id, mode)
        if k in self.runs:
            self.runs[k].update(info)
            self.save()

    def export_sent(self, day) -> set[str]:
        return set(self.export_hashes.get(pd.Timestamp(day).strftime("%Y-%m-%d"), []))

    def record_export(self, day, fingerprint: str, keep_days: int = 3) -> None:
        """Remember a Prop Tracker payload that was delivered, so an identical one is never re-POSTed."""
        d = pd.Timestamp(day).strftime("%Y-%m-%d")
        sent = self.export_hashes.setdefault(d, [])
        if fingerprint not in sent:
            sent.append(fingerprint)
        for old in sorted(self.export_hashes)[:-keep_days]:
            self.export_hashes.pop(old, None)
        self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        doc = {"runs": self.runs, "alerts": self.alerts,
               "clv_milestones_notified": sorted(self.clv_milestones_notified)}
        if self.export_hashes:
            doc["export_hashes"] = self.export_hashes
        tmp.write_text(json.dumps(doc, indent=1, default=str), encoding="utf-8")
        os.replace(tmp, self.path)


class RunLock:
    """Exclusive lock file so overlapping cron triggers cannot both spend credits."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.fd = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists() and time.time() - self.path.stat().st_mtime > LOCK_STALE.total_seconds():
            logger.warning("removing stale lock %s", self.path)
            self.path.unlink(missing_ok=True)
        try:
            self.fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise RuntimeError(f"another wave run holds {self.path}") from None
        os.write(self.fd, str(os.getpid()).encode())
        return self

    def __exit__(self, *exc):
        if self.fd is not None:
            os.close(self.fd)
            self.path.unlink(missing_ok=True)
        return False


# --------------------------------------------------------------------------- #
# Run context
# --------------------------------------------------------------------------- #
@dataclass
class RunContext:
    day: pd.Timestamp
    now: datetime
    mock_odds: Path | None = None             # recorded Odds API snapshot (file or dir); None = live
    fixtures: Path | None = None              # recorded ESPN scoreboard / injuries / summaries; None = live
    ledger_path: Path = lg.LEDGER_PATH
    state_path: Path = STATE_PATH
    payload_path: Path = PAYLOAD_PATH
    dist_dir: Path | None = None
    odds_cache_dir: Path = oa.ODDS_CACHE_DIR
    cfg: PricingConfig = field(default_factory=PricingConfig)
    confluence: ConfluenceConfig = field(default_factory=ConfluenceConfig)   # pre-alert confirmation gate
    n_sims: int = 10_000
    force: bool = False
    # injectable for tests (default: Phase 2 slate projection / key players from processed data)
    slate_fn: Callable | None = None
    key_players_fn: Callable | None = None
    odds_client: oa.OddsApiClient | None = None
    espn_client: EspnClient | None = None
    sigma: dict | None = None
    demo_ledger_fn: Callable | None = None
    # Phase 5 Telegram alerts: off by default for library / test use, on by default in the CLI
    alerts: bool = False
    dry_run_alerts: bool = False
    telegram: tg.TelegramSettings | None = None    # None = load from env / .env when needed
    telegram_session: object | None = None          # injectable HTTP session (tests)
    alert_sleep: Callable = time.sleep
    # hybrid score + shadow ledger and the Prop Tracker export: off for library / test use, on in the CLI
    hybrid: bool = False
    profiles_fn: Callable | None = None             # (ctx, slate, feed) -> profiles dict (tests)
    prop_tracker: bool = False
    prop_tracker_settings: object | None = None     # PropTrackerSettings; None = load from env / .env
    prop_tracker_session: object | None = None      # injectable HTTP session (tests)
    # shadow auto-betting risk simulator (data/state/risk_shadow_ledger.json): never changes a stake
    risk_shadow: bool = True
    # official / projected starting fives (cdn.nba.com + ESPN, 0 credits) and the closing_snapshot role refresh
    starting_lineups: bool = True
    lineups_fn: Callable | None = None              # (ctx, games, injuries) -> StartingLineups (tests)
    # Odds pull at closing_snapshot (~T-20m of the wave's first tip). Off: the true close comes from
    # tipoff_close (T-15m .. T-5m per tip time), so the old pull would only spend credits twice.
    provisional_close: bool = False
    # Close every hybrid shadow pick (DIAMOND / STRONG, staked or not) from the same pre-tipoff snapshot,
    # adding their prop markets to the pull. Needs ``hybrid``. Costs about 2 credits per extra market per event.
    shadow_clv: bool = True
    # morning_slate and pretip_delta pull props for injury-guarded games too (stakes stay $0) so Prop Tracker
    # lists every game and re-ranks it near tip (~10 credits a guarded game per run). False: skip them again.
    guarded_props_morning: bool = True


GUARDED_PROP_MODES = ("morning_slate", "afternoon_refresh", "pretip_delta")    # runs that still price an injury-guarded game's props


def parlay_ledger_path(ctx: RunContext) -> Path:
    """Parlay tickets live next to the predictions ledger (``parlays_ledger.jsonl``)."""
    return Path(ctx.ledger_path).parent / lg.PARLAY_LEDGER_PATH.name


def hybrid_ledger_path(ctx: RunContext) -> Path:
    """The hybrid shadow ledger lives next to the predictions ledger (``hybrid_props_ledger.jsonl``)."""
    return Path(ctx.ledger_path).parent / hl.HYBRID_LEDGER_NAME


def risk_shadow_path(ctx: RunContext) -> Path:
    """The risk shadow ledger lives next to the dispatch state (``data/state/risk_shadow_ledger.json``)."""
    return Path(ctx.state_path).parent / rs.RISK_SHADOW_NAME


def _risk_shadow_wave(ctx: RunContext, led: pd.DataFrame, date_s: str, wave_ids) -> tuple[pd.DataFrame, dict | None]:
    """Shadow-evaluate this wave's new Core Quant picks and tag their ledger entries.
    Never raises; never touches a stake."""
    if not ctx.risk_shadow or led is None or led.empty:
        return led, None
    try:
        path = risk_shadow_path(ctx)
        state = rs.load_state(path)
        mine = led[(led["slate_date"].astype(str) == date_s) & led["event_id"].astype(str).isin(set(wave_ids))]
        mine = lg.live_entries(mine)
        evals = rs.evaluate_wave(state, mine, cfg=ctx.cfg)
        if evals:
            rs.save_state(state, path)
            led = rs.annotate_ledger(led, evals)
            led = lg.tag_shadow_gate(led, evals)      # gate_reason on correlation-capped live picks
        return led, rs.wave_summary(evals, state)
    except Exception as e:  # noqa: BLE001 - the shadow simulator never fails the main pipeline
        logger.error("risk shadow evaluation failed: %s: %s", type(e).__name__, e)
        return led, {"error": type(e).__name__}


def _risk_shadow_settle(ctx: RunContext, led: pd.DataFrame) -> dict | None:
    """Settle graded shadow picks and return the Uncapped vs Risk-Guarded comparison. Never raises."""
    if not ctx.risk_shadow:
        return None
    path = risk_shadow_path(ctx)
    if not path.exists():
        return None
    try:
        state = rs.load_state(path)
        n = rs.settle(state, led, now=ctx.now)
        if n:
            rs.save_state(state, path)
        line = rs.comparison_line(state)
        logger.info("risk shadow: %s", line)
        return {"settled": n, "summary": line, **rs.comparison(state)}
    except Exception as e:  # noqa: BLE001
        logger.error("risk shadow settlement failed: %s: %s", type(e).__name__, e)
        return {"error": type(e).__name__}


def _odds_snapshot(ctx: RunContext, games: pd.DataFrame, wave_id: str, run_type: str, prop_ids) -> dict:
    if ctx.mock_odds is not None:
        snap = oa.mock_snapshot(ctx.mock_odds, run_type=run_type, wave_id=wave_id,
                                fetched_at=pd.Timestamp(ctx.now) - pd.Timedelta(minutes=2))
        oa.save_snapshot(snap, oa.snapshot_path(ctx.day, wave_id, run_type, ctx.odds_cache_dir))
        return snap
    client = ctx.odds_client or oa.OddsApiClient()
    return oa.fetch_snapshot(client, ctx.day, games, wave_id=wave_id, run_type=run_type, prop_event_ids=prop_ids,
                             cache_dir=ctx.odds_cache_dir)


def ensure_upcoming_schedule(day, *, raw_dir: Path | None = None, client: EspnClient | None = None,
                             refresh_fn: Callable | None = None, expected_ids=None) -> bool:
    """Refresh the cached schedule parquet from ESPN's scoreboard (next 14 days) when it has no
    unplayed games after ``day``, none on ``day`` itself, or is missing any of ``expected_ids``
    (tonight's scoreboard event ids: NBA Cup knockout games are published after the cache was
    built, often on a date that already has other games). Returns True when a refresh ran.
    A refresh failure is logged, never raised: the caller falls through to the cached schedule."""
    from nba_quant import RAW_DIR
    from nba_quant.ingest.espn_loader import refresh_upcoming_schedule
    from nba_quant.slate import load_schedule, next_slate_date
    raw_dir = Path(raw_dir) if raw_dir is not None else RAW_DIR
    day = pd.Timestamp(day).normalize()
    try:
        schedule = load_schedule(raw_dir)
    except FileNotFoundError:
        schedule = None
    missing = sorted(set(map(str, expected_ids or [])) - set(schedule["GAME_ID"].astype(str)))         if schedule is not None else []
    if schedule is not None and next_slate_date(schedule, day) is not None             and (schedule["GAME_DATE"] == day).any() and not missing:
        return False
    if missing:
        logger.info("cached schedule lacks tonight's event(s) %s (e.g. NBA Cup knockout); refreshing from ESPN",
                    missing)
    else:
        logger.info("cached schedule has no games for %s or later; refreshing the next 14 days from ESPN",
                    day.date())
    try:
        (refresh_fn or refresh_upcoming_schedule)(client=client, raw_dir=raw_dir, today=day.date())
    except Exception as e:  # noqa: BLE001
        logger.error("upcoming-schedule refresh failed (%s: %s); using the cached schedule", type(e).__name__, e)
        return False
    return True


def _default_slate(ctx: RunContext, games: pd.DataFrame | None = None):
    from nba_quant.slate import project_slate
    if ctx.fixtures is None:            # live runs only; fixture replays never touch the network
        ids = list(games["event_id"].astype(str)) if games is not None and len(games) else None
        ensure_upcoming_schedule(ctx.day, client=ctx.espn_client, expected_ids=ids)
    return project_slate(ctx.day, n_sims=ctx.n_sims)


def _default_key_players(ctx: RunContext, slate):
    from nba_quant.pricing import risk_gate as rg
    pg = pd.read_parquet(PROCESSED_DIR / "player_games.parquet")
    return rg.identify_key_players(pg, as_of=slate.date)


def _team_sigma(ctx: RunContext) -> dict:
    if ctx.sigma is not None:
        return ctx.sigma
    try:
        from nba_quant.models import MODELS_DIR
        from nba_quant.models.team_model import TeamModel
        s = TeamModel.load(MODELS_DIR / "team_model.joblib").sigma
        return {"spreads": float(s["SPREAD_MARGIN"]), "totals": float(s["TOTAL_PTS"])}
    except Exception as e:  # noqa: BLE001
        logger.info("team model sigma unavailable (%s); using defaults %s", type(e).__name__, lg.DEFAULT_SIGMA)
        return dict(lg.DEFAULT_SIGMA)


def _demo_ledger(ctx: RunContext) -> pd.DataFrame | None:
    if ctx.demo_ledger_fn is not None:
        return ctx.demo_ledger_fn()
    from nba_quant.models import OUTPUTS_DIR
    p = OUTPUTS_DIR / "sample" / "clv_ledger_sample.json"
    if not p.exists():
        return None
    rows = json.loads(p.read_text(encoding="utf-8")).get("rows", [])
    df = pd.DataFrame(rows)
    if len(df):
        df["placed_at"] = pd.to_datetime(df["placed_at"])
    return df


def clv_source(ctx: RunContext, ledger: pd.DataFrame) -> tuple[pd.DataFrame | None, dict]:
    """Real tracked bets once 10+ are graded, else the Phase 3 demo ledger."""
    # only bets priced off the live Odds API feed count; mock / fixture runs never unlock the live tab
    real = ledger[ledger["odds_source"] == "live"] if ledger is not None and len(ledger) and "odds_source" in ledger         else lg.empty_ledger()
    n_other = 0 if ledger is None else int(len(ledger) - len(real))
    counts = lg.ledger_counts(real)
    mat = cm.maturity(real)                 # live graded WIN / LOSS / PUSH only (VOID never counts)
    counts["live_graded"] = mat["n"]
    extra = f" (+{n_other} fixture/mock entries not counted)" if n_other else ""
    if mat["n"] >= lg.LIVE_CLV_MIN_GRADED:
        return lg.ledger_for_clv_tab(real), {
            "source": "live", "live_counts": counts, "maturity": mat,
            "note": f"Live tracked bets: {counts['graded']} graded, {counts['closed']} closed, {counts['open']} open{extra}."}
    return _demo_ledger(ctx), {"source": "demo", "live_counts": counts, "maturity": mat,
                               "note": f"{counts['n']} live bet(s) tracked, {counts['graded']} graded{extra}: showing "
                                       f"the demo ledger until {lg.LIVE_CLV_MIN_GRADED} live bets are graded."}


def _rerender_clv(ctx: RunContext, ledger: pd.DataFrame) -> Path | None:
    """Swap the CLV section of the last full_slate dashboard and re-render it."""
    from nba_quant.report import build_html_report as rep
    p = Path(ctx.payload_path)
    if not p.exists():
        logger.info("no saved dashboard payload; CLV tab refreshes on the next full_slate run")
        return None
    payload = json.loads(p.read_text(encoding="utf-8"))
    led, info = clv_source(ctx, ledger)
    payload["clv"] = rep.clv_payload(led, info["source"] == "demo", info)
    p.write_text(json.dumps(rep._deep(payload)), encoding="utf-8")
    dist = Path(ctx.dist_dir or rep.DIST_DIR)
    dist.mkdir(parents=True, exist_ok=True)
    out = dist / rep.REPORT_FILE
    out.write_text(rep.render_html(payload), encoding="utf-8")
    return out


# --------------------------------------------------------------------------- #
# Modes
# --------------------------------------------------------------------------- #
def run_full_slate(ctx: RunContext, games: pd.DataFrame, wave: dict) -> dict:
    """Legacy per-wave pricing run (T-45m .. T-30m): price, log stakes, alert, export."""
    res, _ = _price_unit(ctx, games, wave, run_type="full_slate")
    return res


def _log_units(wave: dict, games: pd.DataFrame, per_tip: bool) -> list[tuple[str, list[str]]]:
    """(wave_id, event_ids) pairs to log under: the unit itself, or (``morning_slate``) one per tip
    cluster, so each pick carries the ``tip_HHMM`` id its pretip_delta / lineup_close / grade_clv use."""
    ids = [str(e) for e in wave["event_ids"]]
    if not per_tip:
        return [(wave["wave_id"], ids)]
    g = games[games["event_id"].astype(str).isin(set(ids))]
    return [(t["wave_id"], [str(e) for e in t["event_ids"]]) for t in group_tips(g).to_dict(orient="records")]


def reconcile_export(props: list[dict], led: pd.DataFrame, date_s: str) -> list[dict]:
    """Keep Prop Tracker's Core Quant book 1:1 with the ledger: a staked row whose pick is a live
    ledger entry carries that ``entryId`` and ``ledgerCommitted: True``; any other staked row goes out
    at $0 with ``ledgerCommitted: False`` (logged earlier at another line, or never written to the
    ledger), so Prop Tracker never books a Core Quant pick nba-quant does not grade."""
    if not props:
        return props
    live = lg.live_entries(led) if led is not None and len(led) else None
    day = live[live["slate_date"].astype(str) == date_s] if live is not None else None
    have = set(day["entry_id"].astype(str)) if day is not None else set()
    picks = lg.logged_picks(day, date_s) if day is not None else set()
    out = []
    for r in props:
        if (r.get("stake") or 0) > 0:
            eid = r.get("entryId") or lg.entry_id(date_s, r.get("eventId"), r.get("market"), r.get("player"),
                                                  r.get("selection"), r.get("line"))
            if eid in have:
                r = {**r, "entryId": eid, "ledgerCommitted": True}
            else:
                pk = lg.pick_ident(date_s, r.get("eventId"), r.get("market"), r.get("player"), r.get("selection"))
                note = "Logged earlier at another line, $0 here" if pk in picks else "Not in the ledger, $0 here"
                r = {**r, "stake": 0.0, "ledgerCommitted": False,
                     "roleBumpText": f"{r['roleBumpText']} · {note}" if r.get("roleBumpText") else note}
        out.append(r)
    return out


def _am(v) -> str:
    return f"{int(v):+d}" if v else "no price"


def _booked_note(bet: dict, same: dict | None, moved: dict | None) -> str:
    """Why a booked pick is shown as it was booked: the line moved, the lean changed, or there is no price."""
    was = f"BOOKED {bet['line']:g} ({_am(bet['american'])})"
    if same is not None and same["status"] == "GUARDED":
        why = str(same["roleBumpText"] or "").replace("GUARDED, $0 stake", "game now guarded, no new bets")
        return f"{was} · {why}"
    if same is not None and same["american"]:
        return f"{was} · now {_am(same['american'])}, model no longer likes this side"
    if moved is not None:
        return f"{was} · line now {moved['line']:g} ({_am(moved['american'])})"
    return f"{was} · no current price"


def keep_booked_picks(props: list[dict], scored: pd.DataFrame | None, led: pd.DataFrame, date_s: str) -> list[dict]:
    """Keep every open ledger prop on Prop Tracker's slate list (it deletes what a game's payload leaves out).

    Same line and still an edge: the current price, with the stake that was logged. Otherwise (the line moved,
    the edge is gone, the game is guarded, no price): the pick exactly as booked, and ``bookedNote`` /
    ``roleBumpText`` say what changed. Rows set here are never ``ledgerCommitted``, so Prop Tracker leaves the
    booked bet alone. Only games already in ``props`` are touched: a game with no row is not pruned over there."""
    from nba_quant.export.prop_tracker_sync import prop_row
    live = lg.live_entries(led) if led is not None and len(led) else None
    if not props or live is None or not len(live):
        return props
    games = {str(r.get("eventId")) for r in props}
    bets = live[(live["slate_date"].astype(str) == date_s) & (live["market_type"] == "prop")
                & (live["status"].astype(str).str.lower() == "open") & live["event_id"].astype(str).isin(games)]

    def ids(r: dict) -> tuple[str, str]:
        key = (date_s, r.get("eventId"), r.get("market"), r.get("player"), r.get("selection"))
        return lg.entry_id(*key, r.get("line")), lg.pick_ident(*key)

    sent = {(r.get("entryId") or ids(r)[0]): i for i, r in enumerate(props)}
    same, lines = {}, {}                     # every current price, also of rows too low-scored to be exported
    picks = {lg.pick_ident(date_s, b["event_id"], b["market"], b["player"], b["selection"])
             for b in bets.to_dict(orient="records")}
    for r in (scored.to_dict(orient="records") if scored is not None and len(scored) else []):
        pick = lg.pick_ident(date_s, r.get("event_id"), r.get("market"), r.get("player"), r.get("selection"))
        if pick in picks:
            row = prop_row(r)
            same[ids(row)[0]] = row
            lines.setdefault(pick, []).append(row)
    out = list(props)
    for b in bets.to_dict(orient="records"):
        eid = str(b["entry_id"])
        bet = {**prop_row(b), "entryId": eid, "status": "priced", "ledgerCommitted": False}
        now = same.get(eid)
        at = sent.get(eid)
        if now is not None and now["american"] and (now["edge"] or 0) > 0 and now["status"] != "GUARDED":
            row = out[at] if at is not None else now
            if (row.get("stake") or 0) <= 0:
                row = {**row, "entryId": eid, "stake": bet["stake"], "ledgerCommitted": False}
        else:
            pick = lg.pick_ident(date_s, b["event_id"], b["market"], b["player"], b["selection"])
            others = [r for r in lines.get(pick, []) if r["line"] != bet["line"] and r["american"]]
            moved = min(others, key=lambda r: abs(r["line"] - bet["line"])) if others else None
            like = now or moved or {}        # the matchup and role are the player's, whatever the line
            note = _booked_note(bet, now, moved)
            row = {**bet, **{k: like[k] for k in ("role", "roleTier", "hybridScore", "hybridTier", "matchupGrade",
                                                  "playTypes", "zones") if like.get(k) is not None},
                   "roleBumpText": note, "bookedNote": note}
            if now is not None and now["status"] == "GUARDED":
                row["status"] = "GUARDED"
        if at is None:
            out.append(row)
        else:
            out[at] = row
    return out


def refresh_export(props: list[dict], scored: pd.DataFrame | None, led: pd.DataFrame, date_s: str) -> list[dict]:
    """``afternoon_refresh`` export rows: new prices for display only, with the stakes that were logged. No row
    is ``ledgerCommitted``, so Prop Tracker leaves the booked bets at the price they were logged at."""
    booked = set(lg.live_entries(led)["entry_id"].astype(str)) if led is not None and len(led) else set()
    rows = [{**r, "stake": 0.0} if r.get("entryId") in booked else r for r in reconcile_export(props, led, date_s)]
    return [{**r, "ledgerCommitted": False} for r in keep_booked_picks(rows, scored, led, date_s)]


def _price_unit(ctx: RunContext, games: pd.DataFrame, wave: dict, *, run_type: str, log: bool = True,
                snapshot_mode: str | None = None, merge_dashboard: bool = False,
                log_per_tip: bool = False) -> tuple[dict, dict]:
    """Price ``wave``'s games (a wave, a tip cluster or the whole ``slate``).

    ``log``: append staked singles / HELD rows / parlays / hybrid shadow picks to the ledgers. False
    (``afternoon_refresh``): only new prices for Prop Tracker; no ledger or dashboard pick changes.
    ``log_per_tip`` (``morning_slate``): log the whole day at once, each game under its tip cluster's
    id. A pick already logged for the date (any line) is never logged twice. ``merge_dashboard``: keep
    the other games of the saved dashboard (the morning full-day board) and replace only this unit's games.
    Returns (result, internals) where internals carries the priced frame, hybrid scores and feed."""
    from nba_quant.pricing.parlays import used_leg_keys
    from nba_quant.report import build_html_report as rep
    wave_ids = [str(e) for e in wave["event_ids"]]
    feed: InjuryLineupFeed = load_injuries_lineups(games, fixture_dir=ctx.fixtures, client=ctx.espn_client,
                                                   use_nba_api=not ctx.starting_lineups, now=ctx.now)
    starters = _starting_lineups(ctx, games[games["event_id"].astype(str).isin(wave_ids)], feed.injuries)
    if starters is not None:
        from nba_quant.data.starting_lineups import merge_confirmed
        added = sorted(set(starters.confirmed) - set(feed.lineups or {}))
        feed.lineups = merge_confirmed(feed.lineups, starters)
        if added:
            feed.sources["lineups_official"] = {t: starters.sources.get(t) for t in added}
            feed.lineups_live = feed.lineups_live or ctx.fixtures is None
        feed.sources["lineups_projected"] = sorted(starters.projected)
    projected = starters.projected if starters is not None else None
    slate = ctx.slate_fn(ctx) if ctx.slate_fn else _default_slate(ctx, games)
    unprojected = sorted(set(wave_ids) - set(slate.games["event_id"].astype(str)))
    if unprojected:
        logger.warning("%s game(s) %s have no projection (missing from the cached schedule): not priced",
                       wave["wave_id"], unprojected)
    sg = slate.games.merge(games[["event_id", "tip_utc"]], on="event_id", how="left")
    kp = ctx.key_players_fn(ctx, slate) if ctx.key_players_fn else _default_key_players(ctx, slate)
    # games already guarded by the injury report are staked at $0, so the evening runs don't spend prop
    # credits on them; morning_slate still loads them once so the day's board (Prop Tracker) is complete
    from nba_quant.pricing import risk_gate as rg
    pre = rg.lineup_guard(slate.games, kp, feed.injuries, feed.lineups)
    pre_guarded = set(pre.loc[pre["guarded"], "event_id"].astype(str))
    if run_type in GUARDED_PROP_MODES and ctx.guarded_props_morning:
        pre_guarded = set()
    prop_ids = [e for e in wave_ids if e not in pre_guarded]
    snap = _odds_snapshot(ctx, sg, wave["wave_id"], run_type, prop_ids)
    offers, meta = oa.parse_snapshot(snap, sg, player_names=slate.players["player"])
    offers = offers[offers["event_id"].isin(wave_ids)].reset_index(drop=True)
    live = bool(meta["live"]) and feed.live
    odds_meta = {**meta, "sample": not live, "n_offers": int(len(offers))}
    if not live:
        odds_meta["label"] = oa.MOCK_LABEL if meta.get("mock") else odds_meta.get("label")
    led = lg.load_ledger(ctx.ledger_path)
    date_s = ctx.day.strftime("%Y-%m-%d")
    committed = lg.committed_stake(led, date_s, exclude_wave=wave["wave_id"]) if log else \
        lg.committed_stake(led[~led["event_id"].astype(str).isin(set(wave_ids))], date_s)
    room = max(0.0, ctx.cfg.max_slate_exposure - committed / ctx.cfg.bankroll)
    cfg = replace(ctx.cfg, max_slate_exposure=room)
    scoring: dict = {}                       # hybrid scores: parlay leg tiers now, shadow ledger + export below

    def score_fn(priced):
        scoring.update(_score_hybrid(ctx, slate, priced, feed, wave_ids))
        return scoring.get("scored")
    pled = lg.load_parlays(parlay_ledger_path(ctx))
    used_legs = used_leg_keys(pled[pled["slate_date"].astype(str) == date_s].to_dict(orient="records"))
    final, guards, gate, tickets, legs = rep.price_and_gate(slate, offers, odds_meta, key_players=kp,
                                                           injuries=feed.injuries, lineups=feed.lineups,
                                                           cfg=cfg, now=ctx.now, confluence_cfg=ctx.confluence,
                                                           projected_lineups=projected, score_fn=score_fn,
                                                           used_legs=used_legs)
    src = "live" if live else ("mock" if meta.get("mock") else "fixture")
    n_new = n_dup = n_held = n_par = 0
    risk_shadow = None
    units = _log_units(wave, games, log_per_tip)
    if log:
        for uid, uids in units:
            led, a, b = lg.log_entries(led, final, slate_date=date_s, wave_id=uid,
                                       event_ids=uids, placed_at=ctx.now, odds_source=src)
            # Risk-Gate holds (ROLE UNCONFIRMED / DEMOTED / PROMOTED) and game-line shadow picks:
            # stake 0, status HELD, graded for the gate audit / Brier + CLV
            led, c = lg.log_held(led, final, slate_date=date_s, wave_id=uid, event_ids=uids,
                                 placed_at=ctx.now, odds_source=src)
            n_new, n_dup, n_held = n_new + a, n_dup + b, n_held + c
        led, risk_shadow = _risk_shadow_wave(ctx, led, date_s, wave_ids)
        lg.save_ledger(led, ctx.ledger_path)
        pled, n_par = lg.log_parlays(pled, tickets, slate_date=date_s, wave_id=wave["wave_id"],
                                     placed_at=ctx.now, odds_source=src)
        if n_par:
            lg.save_parlays(pled, parlay_ledger_path(ctx))
    hybrid = _run_hybrid(ctx, scoring, wave, wave_ids, date_s, src, log=log, units=units)
    if hybrid.get("export_props"):                     # also when nothing was logged: then nothing is staked
        if log:
            hybrid["export_props"] = keep_booked_picks(reconcile_export(hybrid["export_props"], led, date_s),
                                                       hybrid.get("scored"), led, date_s)
        else:
            hybrid["export_props"] = refresh_export(hybrid["export_props"], hybrid.get("scored"), led, date_s)
    role_snapshot = _save_role_snapshot(ctx, slate, kp, feed, projected, final, wave,
                                        hybrid.get("export_props") or [], mode=snapshot_mode or run_type)
    if log:
        clv_led, clv_info = clv_source(ctx, led)
        run_info = {"mode": run_type, "wave_id": wave["wave_id"], "wave_games": len(wave_ids),
                    "first_tip_et": _et_label(wave["first_tip"]), "committed_other_waves": round(committed, 2)}
        parts = dict(slate=slate, priced=final, gate=gate, guards=guards, key_players=kp, injuries=feed.injuries,
                     tickets=tickets, legs=legs, backtest=rep._read_json(rep.OUTPUTS_DIR / "backtest_summary.json"),
                     ledger=clv_led, odds_meta=odds_meta, now=ctx.now, cfg=cfg,
                     source_label=(f"{'Live' if live else 'Fixture'} feeds · {wave['wave_id']} {run_type}"),
                     feed_meta=feed.meta(), clv_info=clv_info, run_info=run_info)
        payload = rep.build_payload(**parts)
        if merge_dashboard:
            payload = merge_dashboard_payload(_read_payload(ctx), payload, wave_ids)
        Path(ctx.payload_path).parent.mkdir(parents=True, exist_ok=True)
        Path(ctx.payload_path).write_text(json.dumps(rep._deep(payload)), encoding="utf-8")
        dist = Path(ctx.dist_dir or rep.DIST_DIR)
        dist.mkdir(parents=True, exist_ok=True)
        html_path = dist / rep.REPORT_FILE
        html_path.write_text(rep.render_html(rep._deep(payload)), encoding="utf-8")
    else:                                              # the day's board keeps the picks as they were logged
        html_path = _rerender_clv(ctx, led)
    staked = final[final["stake"] > 0]
    alert_data = full_slate_alert_data(ctx, games, wave, final, guards, gate, tickets, src)
    res = {"mode": run_type, "wave_id": wave["wave_id"], "games": len(wave_ids), "offers": int(len(offers)),
           "gate": gate["status"], "guarded": [g for g in guards.loc[guards["guarded"], "event_id"]],
           "questionable": [w for ws in guards["warnings"] for w in ws],
           "staked": int(len(staked)), "stake_total": round(float(staked["stake"].sum()), 2),
           "parlays": int(len(tickets)), "ledger_new": n_new, "ledger_dup": n_dup, "ledger_held": n_held,
           "parlays_logged": n_par,
           "props_skipped_guarded": sorted(pre_guarded & set(wave_ids)),
           "slate_room_pct": round(room, 4), "unprojected_games": unprojected, "sample": not live, "html": str(html_path),
           "credits_remaining": meta.get("credits_remaining"), "dropped_books": meta.get("dropped_books"),
           "unmatched_players": len(meta.get("unmatched_players") or []), "feed_errors": feed.errors,
           "hybrid": hybrid.get("summary"), "risk_shadow": risk_shadow, "alert_data": alert_data,
           "lineups": starters.meta() if starters is not None else None, "role_snapshot": role_snapshot,
           "export_data": {"props": hybrid.get("export_props") or []}}
    internals = {"final": final, "scored": hybrid.get("scored"), "feed": feed, "games": games, "src": src,
                 "guards": guards, "gate": gate, "tickets": tickets}
    return res, internals


def _et_label(ts) -> str:
    return pd.Timestamp(ts).tz_convert(ET).strftime("%I:%M %p ET").lstrip("0")


def _read_payload(ctx: RunContext) -> dict | None:
    p = Path(ctx.payload_path)
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    except (OSError, ValueError):
        return None


def merge_dashboard_payload(prev: dict | None, new: dict, event_ids) -> dict:
    """Keep the full-day dashboard: the saved payload's other games (board rows, singles, guards)
    plus ``new``'s rows for ``event_ids``. Only a payload of the same slate date is merged."""
    if not prev or (prev.get("meta") or {}).get("slate_iso") != (new.get("meta") or {}).get("slate_iso"):
        return new
    ids = {str(e) for e in event_ids}
    out = dict(new)
    new_board = {str(r.get("event_id")): r for r in new.get("board") or []}
    prev_board = {str(r.get("event_id")): r for r in prev.get("board") or []}
    out["board"] = [new_board[e] if e in ids or e not in prev_board else prev_board[e]
                    for e in sorted(set(new_board) | set(prev_board))]
    singles = [r for r in prev.get("singles") or [] if str(r.get("eid")) not in ids] + \
        [r for r in new.get("singles") or [] if str(r.get("eid")) in ids]
    out["singles"] = [{**r, "id": i} for i, r in enumerate(singles)]
    out["guards"] = [g for g in prev.get("guards") or [] if str(g.get("event_id")) not in ids] + \
        [g for g in new.get("guards") or [] if str(g.get("event_id")) in ids]
    out["meta"] = {**(new.get("meta") or {}),
                   "merged": {"refreshed_events": sorted(ids),
                              "kept_from": (prev.get("meta") or {}).get("generated_utc")}}
    return out


def _default_profiles(ctx: RunContext, slate, feed) -> dict:
    from nba_quant.data.matchup_profiles import build_profiles
    return build_profiles(ctx.day, slate.players, slate.games, injuries=feed.injuries)


def _score_hybrid(ctx: RunContext, slate, final: pd.DataFrame, feed, wave_ids) -> dict:
    """Matchup profiles -> 0-100 hybrid scores: ``{"scored", "profiles_source"}``, ``{"error"}`` or, with
    hybrid off, ``{}``. Never raises; never touches single stakes."""
    if not ctx.hybrid:
        return {}
    from nba_quant.pricing.hybrid_score import score_props
    try:
        try:
            profiles = (ctx.profiles_fn or _default_profiles)(ctx, slate, feed)
        except Exception as e:  # noqa: BLE001 - narrative pillars score 0 without profiles
            logger.warning("matchup profiles unavailable (%s: %s); hybrid scores run without them",
                           type(e).__name__, e)
            profiles = None
        scored = score_props(final, profiles, players=slate.players, games=slate.games)
        scored = scored[scored["event_id"].astype(str).isin(set(wave_ids))] if len(scored) else scored
        return {"scored": scored, "profiles_source": (profiles or {}).get("source", "none")}
    except Exception as e:  # noqa: BLE001 - no scores means no parlays, never a failed run
        logger.error("hybrid scoring failed: %s: %s", type(e).__name__, e)
        return {"error": type(e).__name__}


def _run_hybrid(ctx: RunContext, scoring: dict, wave: dict, wave_ids, date_s: str, src: str, log: bool = True,
                units: list[tuple[str, list[str]]] | None = None) -> dict:
    """Hybrid scores (:func:`_score_hybrid`) -> shadow ledger (when ``log``) + export. Never raises."""
    if "scored" not in scoring:
        return {"summary": {"error": scoring["error"]}} if "error" in scoring else {}
    from nba_quant.export.prop_tracker_sync import select_props
    scored = scoring["scored"]
    try:
        n_new = 0
        if log:
            path = hybrid_ledger_path(ctx)
            shadow = hl.load_shadow(path)
            for uid, uids in units or [(wave["wave_id"], list(wave_ids))]:
                shadow, k = hl.log_shadow(shadow, scored, slate_date=date_s, wave_id=uid,
                                          event_ids=uids, placed_at=ctx.now, odds_source=src)
                n_new += k
            if n_new:
                hl.save_shadow(shadow, path)
        tiers = scored["hybrid_tier"].value_counts().to_dict() if len(scored) else {}
        return {"summary": {"scored": int(len(scored)), "tiers": tiers, "shadow_new": n_new,
                            "profiles_source": scoring["profiles_source"]},
                "export_props": select_props(scored), "scored": scored}
    except Exception as e:  # noqa: BLE001 - the shadow ledger never fails the main pipeline
        logger.error("hybrid shadow ledger / export failed: %s: %s", type(e).__name__, e)
        return {"summary": {"error": type(e).__name__}}


def _clean_val(v):
    try:
        return None if v is None or (not isinstance(v, (list, dict, str)) and pd.isna(v)) else v
    except (TypeError, ValueError):
        return v


def full_slate_alert_data(ctx: RunContext, games: pd.DataFrame, wave: dict, final: pd.DataFrame,
                          guards: pd.DataFrame, gate: dict, tickets: pd.DataFrame, odds_source: str) -> dict:
    """Everything the Telegram ``full_slate`` alert shows (plain JSON-able dict)."""
    labels = {str(r.event_id): f"{r.away} @ {r.home}" for r in games.itertuples(index=False)}
    staked = final[pd.to_numeric(final["stake"], errors="coerce") > 0] if len(final) else final
    plays = [play_dict(r, labels) for r in staked.to_dict(orient="records")]
    plays = [p for p in plays if tg.alert_eligible(p)]
    plays.sort(key=tg.confluence_sort_key)
    wave_ids = {str(e) for e in wave["event_ids"]}
    wg = guards[guards["event_id"].astype(str).isin(wave_ids)] if guards is not None and len(guards)         else pd.DataFrame(columns=["event_id", "guarded", "reason", "warnings"])
    g = wg[wg["guarded"].astype(bool)]
    return {"date": ctx.day.strftime("%Y-%m-%d"), "wave_id": wave["wave_id"],
            "first_tip_et": pd.Timestamp(wave["first_tip"]).tz_convert(ET).strftime("%I:%M %p ET").lstrip("0"),
            "games": len(wave["event_ids"]),
            "gate": {"status": gate.get("status"),
                     "checks": [{k: c.get(k) for k in ("name", "status", "detail")} for c in gate.get("checks") or []]},
            "guarded": [{"game": labels.get(str(r["event_id"]), str(r["event_id"])), "reason": r.get("reason", "")}
                        for r in g.to_dict(orient="records")],
            "questionable": [w for ws in wg["warnings"] for w in (ws or [])],
            "plays": plays[:tg.TOP_PLAYS * 2], "staked": len(plays), "watch_only": _watch_only(final),
            "stake_total": round(float(sum(p["stake"] or 0 for p in plays)), 2),
            "bankroll": float(ctx.cfg.bankroll), "kelly_mult": float(ctx.cfg.kelly_mult),
            "parlays": int(len(tickets)) if tickets is not None else 0, "odds_source": odds_source,
            "parlay_tickets": _alert_tickets(tickets)}


def play_dict(r: dict, labels: dict | None = None) -> dict:
    """One priced row as a Telegram play card (plain JSON-able dict)."""
    from nba_quant.pricing.ontario_pricer import BOOK_DISPLAY
    r = {k: _clean_val(v) for k, v in r.items()}
    try:
        label = lg._entry_label({**r, "player": r.get("player") or ""})
    except (TypeError, ValueError, KeyError):
        label = f"{r.get('market')} {r.get('selection')}"
    return {"label": label, "game": r.get("game_label") or (labels or {}).get(str(r.get("event_id")), ""),
            "book": BOOK_DISPLAY.get(r.get("best_book"), r.get("best_book")),
            "american": r.get("best_american"), "edge": r.get("edge"), "stake": r.get("stake"),
            "kelly_frac": r.get("kelly_frac"), "market_type": r.get("market_type"),
            "role": (r.get("role_status") or "") if r.get("market_type") == "prop" else "",
            "confluence_score": r.get("confluence_score"), "confluence_tier": r.get("confluence_tier"),
            "confluence_badge": r.get("confluence_badge"),
            "confluence_summary": r.get("confluence_summary")}


def _watch_only(final: pd.DataFrame | None) -> int:
    """Edges the confluence gate zeroed (LOW CONFLUENCE / BLOCKED) that would otherwise have been staked."""
    if final is None or not len(final) or "stake_pre_confluence" not in final:
        return 0
    pre = pd.to_numeric(final["stake_pre_confluence"], errors="coerce").fillna(0.0)
    return int(((pre > 0) & final["confluence_tier"].isin(tg.LOW_CONFLUENCE_TIERS)).sum())


def _alert_tickets(tickets: pd.DataFrame | None) -> list[dict]:
    """Staked parlay tickets for the Telegram alert (plain JSON-able dicts)."""
    from nba_quant.pricing.ontario_pricer import BOOK_DISPLAY, decimal_to_american
    from nba_quant.report.build_html_report import team_tagged
    out = []
    if tickets is None or not len(tickets):
        return out
    for t in tickets.to_dict(orient="records"):
        stake = _clean_val(t.get("stake")) or 0.0
        if stake <= 0:
            continue
        try:
            am = decimal_to_american(float(t["decimal"]))
        except (TypeError, ValueError):
            am = None
        out.append({"n": int(t["n_legs"]), "book": BOOK_DISPLAY.get(t.get("book"), t.get("book")), "american": am,
                    "decimal": _clean_val(t.get("decimal")), "ev": _clean_val(t.get("ev")), "stake": stake,
                    "legs": [{"label": team_tagged(l.get("label"), l.get("player"), l.get("team")),
                              "role_status": l.get("role_status") or ""} for l in t.get("legs") or []]})
    return out


def run_closing_snapshot(ctx: RunContext, games: pd.DataFrame, wave: dict) -> dict:
    wave_ids = [str(e) for e in wave["event_ids"]]
    roles = refresh_roles(ctx, games, wave)          # 0 Odds API credits; never raises
    extra = {"role_refresh": roles.get("summary")}
    if roles.get("alert_data"):
        extra["alert_data"] = roles["alert_data"]
    if roles.get("export_props"):
        extra["export_data"] = {"props": roles["export_props"]}
    if not ctx.provisional_close:
        return {"mode": "closing_snapshot", "wave_id": wave["wave_id"], "closed": 0, "no_quote": 0,
                "note": "role refresh only; closing odds come from tipoff_close (T-15m..T-5m per tip)", **extra}
    res = _close_odds(ctx, games, wave, "closing_snapshot", lg.CLOSE_PROVISIONAL)
    return {**res, **extra}


def _close_odds(ctx: RunContext, games: pd.DataFrame, unit: dict, mode: str, kind: str) -> dict:
    """Pull one odds snapshot for ``unit``'s events with open live entries and close them (``kind``)."""
    ids = [str(e) for e in unit["event_ids"]]
    led = lg.load_ledger(ctx.ledger_path)
    # live entries, plus ungraded $0 game-line shadow picks (their CLV comes from the featured-market
    # pull every snapshot makes anyway; they never add prop events)
    pending = led["status"].isin(["open", "closed"]) | (lg.is_mainline_shadow(led) & led["graded_at"].isna()) \
        if len(led) else None
    open_ids = set(led.loc[pending & led["event_id"].astype(str).isin(ids),
                           "event_id"].astype(str)) if len(led) else set()
    # hybrid shadow picks (every DIAMOND / STRONG prop, staked or not) are closed from the same snapshot,
    # so the shadow record carries CLV too; their prop markets are added to the pull (extra credits)
    shadow, shadow_open = _shadow_to_close(ctx, ids, kind)
    if not open_ids and not shadow_open:
        return {"mode": mode, "wave_id": unit["wave_id"], "closed": 0, "no_quote": 0,
                "note": "no open ledger entries; no odds pulled"}
    live = led["status"].isin(["open", "closed"]) if len(led) else None
    # only the prop markets with open entries, per event (each extra market costs credits per region)
    prop_ids = {}
    if len(led):
        open_props = led.loc[live & (led["market_type"] == "prop") & led["event_id"].astype(str).isin(open_ids)]
        prop_ids = {e: sorted(set(g["market"].astype(str)) & set(oa.PROP_MARKETS)) or list(oa.PROP_MARKETS)
                    for e, g in open_props.groupby(open_props["event_id"].astype(str))}
    for e, mk in shadow_open.items():
        extra = mk & set(oa.PROP_MARKETS)
        if extra:
            prop_ids[e] = sorted(set(prop_ids.get(e, [])) | extra)
    prop_ids = dict(sorted(prop_ids.items()))
    shadow_ids = set(shadow_open)
    snap = _odds_snapshot(ctx, games, unit["wave_id"], mode, prop_ids)
    names = set(led["player"].dropna().unique()) if len(led) else set()
    if shadow is not None and len(shadow):
        names |= set(shadow["player"].dropna().unique())
    offers, meta = oa.parse_snapshot(snap, games, player_names=sorted(names))
    tips = dict(zip(games["event_id"].astype(str), games["tip_utc"])) if "tip_utc" in games else {}
    n_ok = n_miss = 0
    if open_ids:
        led, n_ok, n_miss = lg.close_entries(led, offers, event_ids=open_ids, now=ctx.now, cfg=ctx.cfg,
                                             sigma=_team_sigma(ctx), kind=kind, tips=tips)
        lg.save_ledger(led, ctx.ledger_path)
    shadow_res = _close_shadow(ctx, shadow, offers, shadow_ids, kind, tips) if shadow_ids else None
    html = _rerender_clv(ctx, led)
    mine = lg.live_entries(led)
    mine = mine[mine["event_id"].astype(str).isin(open_ids)]
    w = mine[mine["clv_prob"].notna()]
    credits = [c.get("last") for c in (snap.get("credits") or []) if isinstance(c, dict)]
    return {"mode": mode, "wave_id": unit["wave_id"], "closed": n_ok, "no_quote": n_miss,
            "mean_clv_prob": round(float(pd.to_numeric(w["clv_prob"]).mean()), 4) if len(w) else None,
            "methods": mine["close_method"].value_counts().to_dict(),
            "prop_events": len(prop_ids), "credits_used": sum(c for c in credits if isinstance(c, (int, float))),
            "credits_remaining": meta.get("credits_remaining"), "html": str(html) if html else None,
            **({"shadow_close": shadow_res} if shadow_res is not None else {})}


def _shadow_to_close(ctx: RunContext, event_ids, kind: str) -> tuple[pd.DataFrame | None, dict[str, set[str]]]:
    """(shadow ledger, ``{event_id: {markets}}`` still waiting for a close) or (None, {}). Never raises."""
    if not (ctx.hybrid and ctx.shadow_clv):
        return None, {}
    try:
        path = hybrid_ledger_path(ctx)
        if not path.exists():
            return None, {}
        shadow = hl.load_shadow(path)
        return shadow, hl.open_markets(shadow, event_ids, kind)
    except Exception as e:  # noqa: BLE001 - the shadow ledger never fails the main pipeline
        logger.error("shadow ledger close lookup failed: %s: %s", type(e).__name__, e)
        return None, {}


def _close_shadow(ctx: RunContext, shadow: pd.DataFrame, offers: pd.DataFrame, event_ids, kind: str,
                  tips: dict) -> dict:
    """Close the shadow picks in ``event_ids`` and save the shadow ledger. Never raises."""
    try:
        shadow, n_ok, n_miss = hl.close_shadow(shadow, offers, event_ids=event_ids, now=ctx.now, cfg=ctx.cfg,
                                               sigma=_team_sigma(ctx), kind=kind, tips=tips)
        if n_ok or n_miss:
            hl.save_shadow(shadow, hybrid_ledger_path(ctx))
        mine = shadow[shadow["event_id"].astype(str).isin(set(event_ids))]
        clv = pd.to_numeric(mine["clv_prob"], errors="coerce").dropna()
        return {"closed": n_ok, "no_quote": n_miss,
                "mean_clv_prob": round(float(clv.mean()), 4) if len(clv) else None}
    except Exception as e:  # noqa: BLE001
        logger.error("shadow ledger close failed: %s: %s", type(e).__name__, e)
        return {"error": type(e).__name__}


def run_tipoff_close(ctx: RunContext, games: pd.DataFrame, tip: dict) -> dict:
    """Final pre-tipoff odds snapshot (T-15m .. T-5m) for the games tipping at ``tip``: the true close."""
    res = _close_odds(ctx, games, tip, "tipoff_close", lg.CLOSE_TIPOFF)
    res["mins_to_tip"] = round((pd.Timestamp(tip["first_tip"]) - pd.Timestamp(ctx.now)).total_seconds() / 60.0, 1)
    return res


# --------------------------------------------------------------------------- #
# 3-stage daily flow: morning_slate -> pretip_delta -> lineup_close
# --------------------------------------------------------------------------- #
def pick_key(r: dict) -> str:
    """Identity of a pick across runs (``event|market|player|selection``): a line move is the same pick."""
    return "|".join(str(_clean_val(r.get(k)) or "") for k in ("event_id", "market", "player", "selection"))


def _pick_ident(r: dict) -> dict:
    r = {k: _clean_val(r.get(k)) for k in ("event_id", "market", "player", "team", "selection", "line")}
    return {"key": pick_key(r), **{k: (str(v) if k == "event_id" and v is not None else v) for k, v in r.items()}}


def _num(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if pd.isna(f) else f


def qualifying_picks(final: pd.DataFrame | None, scored: pd.DataFrame | None,
                     games: pd.DataFrame | None = None) -> list[dict]:
    """Picks worth a Telegram call-out: a staked, alert-eligible 5.0/5 Core Quant confluence pick, or a
    DIAMOND (80+) hybrid prop. Sorted: Core first, then hybrid score, then edge."""
    from nba_quant.pricing.hybrid_score import DIAMOND
    labels = {str(r.event_id): f"{r.away} @ {r.home}" for r in games.itertuples(index=False)} \
        if games is not None and len(games) and {"away", "home"} <= set(games) else {}
    out: dict[str, dict] = {}
    if final is not None and len(final) and "stake" in final:
        staked = final[pd.to_numeric(final["stake"], errors="coerce") > 0]
        for r in staked.to_dict(orient="records"):
            p = play_dict(r, labels)
            c = _num(p.get("confluence_score"))
            if tg.alert_eligible(p) and c is not None and c >= QUALIFY_CONFLUENCE:
                out[pick_key(r)] = {**p, **_pick_ident(r), "hybrid_score": _num(r.get("hybrid_score")),
                                    "why": ["core"]}
    if scored is not None and len(scored) and "hybrid_score" in scored:
        for r in scored.to_dict(orient="records"):
            h = _num(r.get("hybrid_score"))
            if h is None or h < QUALIFY_HYBRID or r.get("hybrid_tier") != DIAMOND:
                continue
            k = pick_key(r)
            if k in out:
                out[k]["hybrid_score"] = h
                out[k]["why"].append("diamond")
            else:
                out[k] = {**play_dict(r, labels), **_pick_ident(r), "hybrid_score": h, "why": ["diamond"]}
    return sorted(out.values(), key=lambda p: ("core" not in p["why"], -(p.get("hybrid_score") or 0.0),
                                               -(_num(p.get("edge")) or 0.0)))


def pretip_delta(baseline: list[dict], current: list[dict], injuries: pd.DataFrame | None,
                 final: pd.DataFrame | None) -> dict:
    """What changed since ``morning_slate`` for one tip cluster.

    ``new``: qualifying picks the morning run did not surface. ``downgrades``: morning picks whose
    player is now OUT on the injury report or whose prop role is now DEMOTED."""
    seen = {p["key"] for p in baseline}
    new = [p for p in current if p["key"] not in seen]
    out_now: dict[str, str] = {}
    if injuries is not None and len(injuries) and {"player", "status"} <= set(injuries):
        for r in injuries.to_dict(orient="records"):
            if str(r.get("status") or "").upper() == "OUT" and r.get("player"):
                out_now[str(r["player"]).casefold()] = str(_clean_val(r.get("note")) or "")
    demoted: dict[tuple[str, str], str] = {}
    if final is not None and len(final) and "role_status" in final:
        for r in final[final["role_status"].astype(str).str.contains("DEMOTED", na=False)].to_dict(orient="records"):
            if r.get("player"):
                demoted[(str(r.get("event_id")), str(r["player"]).casefold())] = str(r.get("role_status"))
    downs = []
    for b in baseline:
        name = str(b.get("player") or "").casefold()
        if not name:
            continue
        if name in out_now:
            downs.append({**b, "status": "OUT", "detail": out_now[name]})
        elif (str(b.get("event_id")), name) in demoted:
            downs.append({**b, "status": "DEMOTED", "detail": demoted[(str(b.get("event_id")), name)]})
    return {"new": new, "downgrades": downs}


def morning_path(ctx: RunContext) -> Path:
    """The delta baseline lives next to the dispatch state (``data/state/morning_slate.json``)."""
    return Path(ctx.state_path).parent / MORNING_PATH.name


def load_morning(path: Path) -> dict:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) and isinstance(raw.get("dates"), dict) else {"dates": {}}
    except (OSError, ValueError):
        return {"dates": {}}


def save_morning(path: Path, date_s: str, rec: dict) -> None:
    """Write atomically, keeping the last ``MORNING_KEEP_DAYS`` slate dates."""
    store = load_morning(path)
    store["dates"][date_s] = rec
    keep = sorted(store["dates"])[-MORNING_KEEP_DAYS:]
    store["dates"] = {d: store["dates"][d] for d in keep}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(store, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, path)


def cluster_lines(games: pd.DataFrame) -> list[dict]:
    """Tip clusters for the morning summary: tip time, id and matchups."""
    out = []
    for t in group_tips(games).to_dict(orient="records"):
        ids = {str(e) for e in t["event_ids"]}
        g = games[games["event_id"].astype(str).isin(ids)]
        out.append({"wave_id": t["wave_id"], "tip_et": _et_label(t["first_tip"]), "n_games": int(t["n_games"]),
                    "games": [f"{r.away} @ {r.home}" for r in g.itertuples(index=False)]})
    return out


def run_morning_slate(ctx: RunContext, games: pd.DataFrame, unit: dict) -> dict:
    """Stage 1: every game + prop market of the day in one batch; priced, scored, logged, exported,
    summarized. The whole day's picks (Core stakes, HELD rows, parlays, hybrid shadow picks) are logged
    here, each under its tip cluster's id, so Prop Tracker has every game's picks and grades from the
    first run. ``pretip_delta`` only adds picks that newly qualify near tip."""
    res, it = _price_unit(ctx, games, unit, run_type="morning_slate", log=True, log_per_tip=True)
    picks = qualifying_picks(it["final"], it["scored"], games)
    date_s = ctx.day.strftime("%Y-%m-%d")
    save_morning(morning_path(ctx), date_s, {"saved_at": pd.Timestamp(ctx.now).isoformat(),
                                             "event_ids": [str(e) for e in unit["event_ids"]],
                                             "odds_source": it["src"], "picks": picks})
    n_core = sum("core" in p["why"] for p in picks)
    n_dia = sum("diamond" in p["why"] for p in picks)
    res["qualifying"] = {"total": len(picks), "core": n_core, "diamond": n_dia}
    if res.get("alert_data") is not None:
        res["alert_data"].update(kind="morning_slate", clusters=cluster_lines(games), qualifying=picks,
                                 n_core=n_core, n_diamond=n_dia)
    return res


def run_afternoon_refresh(ctx: RunContext, games: pd.DataFrame, unit: dict) -> dict:
    """4 PM ET: fresh odds, injuries and scores for the games still ``REFRESH_MIN_LEAD`` or more from tip,
    re-pushed to Prop Tracker so its odds are not the noon ones until ``pretip_delta``. Logs no pick,
    sends no alert, and leaves the morning baseline and the dashboard's picks alone. Spends nothing when
    ``morning_slate`` itself ran less than ``REFRESH_MIN_AGE`` ago, its Prop Tracker export failed, or no
    game is left to refresh. ``--force`` overrides the first two."""
    now = pd.Timestamp(ctx.now)
    res = {"mode": "afternoon_refresh", "wave_id": unit["wave_id"], "games": 0}
    morning = DispatchState(ctx.state_path).runs.get(run_key(ctx.day, SLATE_ID, "morning_slate")) or {}
    fresh = morning.get("status") == "ok" and now - pd.Timestamp(morning["dispatched_at"]) < REFRESH_MIN_AGE
    left = games[pd.to_datetime(games["tip_utc"], utc=True) >= now + REFRESH_MIN_LEAD]
    # the pull is only for Prop Tracker: don't pay for it on a day it is down (e.g. its database is over quota)
    down = ctx.prop_tracker and (morning.get("prop_tracker") or {}).get("status") == "error"
    skip = "no game left to refresh" if left.empty else None if ctx.force else \
        "morning_slate just ran" if fresh else "Prop Tracker did not take the morning export" if down else None
    if skip:
        _rerender_clv(ctx, lg.load_ledger(ctx.ledger_path))      # dist/ is deployed after every ok run
        return {**res, "note": skip}
    todo = slate_unit(left).iloc[0].to_dict()
    res, _ = _price_unit(ctx, games, todo, run_type="afternoon_refresh", log=False)
    res.pop("alert_data", None)
    return res


def run_pretip_delta(ctx: RunContext, games: pd.DataFrame, tip: dict) -> dict:
    """Stage 2 (T-35m .. T-30m): re-price only this tip cluster's games, log picks that newly qualify
    (a morning pick is never logged twice, whatever its line now), re-push them to Prop Tracker, and
    alert only on what changed since ``morning_slate``."""
    res, it = _price_unit(ctx, games, tip, run_type="pretip_delta", log=True, merge_dashboard=True)
    ids = {str(e) for e in tip["event_ids"]}
    base = load_morning(morning_path(ctx))["dates"].get(ctx.day.strftime("%Y-%m-%d"))
    baseline = [p for p in (base or {}).get("picks") or [] if str(p.get("event_id")) in ids]
    current = qualifying_picks(it["final"], it["scored"], games)
    delta = pretip_delta(baseline, current, it["feed"].injuries, it["final"])
    res["delta"] = {"baseline": "morning_slate" if base else "none", "baseline_picks": len(baseline),
                    "qualifying": len(current), "new": [p["label"] for p in delta["new"]],
                    "downgrades": [f"{p['label']} ({p['status']})" for p in delta["downgrades"]]}
    full = res.pop("alert_data", None) or {}
    if delta["new"] or delta["downgrades"]:
        res["alert_data"] = {"kind": "pretip_delta", "date": ctx.day.strftime("%Y-%m-%d"), "wave_id": tip["wave_id"],
                             "first_tip_et": _et_label(tip["first_tip"]), "games": len(ids),
                             "game_labels": cluster_lines(games[games["event_id"].astype(str).isin(ids)]),
                             "baseline": bool(base), "new": delta["new"], "downgrades": delta["downgrades"],
                             "gate": full.get("gate"), "odds_source": it["src"],
                             "bankroll": float(ctx.cfg.bankroll), "kelly_mult": float(ctx.cfg.kelly_mult)}
    return res


def run_lineup_close(ctx: RunContext, games: pd.DataFrame, tip: dict) -> dict:
    """Stage 3 (T-20m .. T-10m): official starting fives (0 prop credits) re-tier the cluster's
    players, then the final pre-tipoff odds snapshot closes its open entries (true tip-off CLV)."""
    keys = [run_key(ctx.day, tip["wave_id"], "pretip_delta"), run_key(ctx.day, SLATE_ID, "afternoon_refresh"),
            run_key(ctx.day, SLATE_ID, "morning_slate")]
    roles = refresh_roles(ctx, games, tip, snapshot_keys=keys)       # 0 Odds API credits; never raises
    res = _close_odds(ctx, games, tip, "lineup_close", lg.CLOSE_TIPOFF)
    res["mins_to_tip"] = round((pd.Timestamp(tip["first_tip"]) - pd.Timestamp(ctx.now)).total_seconds() / 60.0, 1)
    res["role_refresh"] = roles.get("summary")
    if roles.get("alert_data"):
        res["alert_data"] = roles["alert_data"]
    if roles.get("export_props"):
        res["export_data"] = {"props": roles["export_props"]}
    return res


def _starting_lineups(ctx: RunContext, games: pd.DataFrame, injuries):
    """Official / projected fives for ``games`` (None when turned off or on failure). Never raises."""
    if not ctx.starting_lineups or games is None or not len(games):
        return None
    try:
        if ctx.lineups_fn is not None:
            return ctx.lineups_fn(ctx, games, injuries)
        from nba_quant.data.starting_lineups import fetch_starting_lineups
        return fetch_starting_lineups(games, injuries=injuries, fixture_dir=ctx.fixtures, now=ctx.now)
    except Exception as e:  # noqa: BLE001 - lineups are best effort
        logger.warning("starting lineups unavailable: %s: %s", type(e).__name__, e)
        return None


def _save_role_snapshot(ctx: RunContext, slate, kp, feed, projected, final, wave, export_props,
                        mode: str = "full_slate") -> dict | None:
    """Save this unit's role inputs + tiers for the starting-five refresh (key ``date|unit|mode``). Never raises."""
    if not ctx.starting_lineups:
        return None
    try:
        rec = lr.save_snapshot(ctx.state_path, day=ctx.day, wave=wave, slate_players=slate.players, key_players=kp,
                               injuries=feed.injuries, confirmed=feed.lineups, projected=projected, final=final,
                               export_props=export_props, now=ctx.now, mode=mode)
        return {"players": len(rec["players"]), "tracked": len(rec["tracked"]),
                "spot_starts": sum(1 for p in rec["players"] if p.get("role_tier") == "SPOT_START")}
    except Exception as e:  # noqa: BLE001
        logger.error("role snapshot not saved: %s: %s", type(e).__name__, e)
        return {"error": type(e).__name__}


def _fresh_injuries(ctx: RunContext, teams: set[str]) -> pd.DataFrame | None:
    """Tonight's ESPN injury report (free); None falls back to the full_slate copy."""
    from nba_quant.feeds.injuries_lineups import INJURIES_URL, parse_espn_injuries
    try:
        if ctx.fixtures is not None:
            p = Path(ctx.fixtures) / "espn_injuries.json"
            payload = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
        else:
            payload = (ctx.espn_client or EspnClient()).get_json(INJURIES_URL, {})
        return parse_espn_injuries(payload, teams) if payload is not None else None
    except Exception as e:  # noqa: BLE001
        logger.info("fresh injury report unavailable (%s); using the full_slate copy", type(e).__name__)
        return None


def _thescore_injuries(ctx: RunContext, games: pd.DataFrame, base: pd.DataFrame | None):
    """``base`` (ESPN or the saved copy) merged with theScore's injury list, inactive list and
    starting fives. Returns (injuries, theScore meta or None when it added nothing). Never raises."""
    from nba_quant.feeds import thescore as ts
    if not ts.enabled() or games is None or not len(games):
        return base, None
    try:
        snap = ts.fetch_thescore(games, fixture_dir=ctx.fixtures, now=ctx.now)
        merged = ts.merge_injuries(base if base is not None and len(base) else None, snap.injuries, snap.starters)
        if merged is None or merged is base:
            return base, None
        return merged, snap.meta()
    except Exception as e:  # noqa: BLE001
        logger.info("theScore injuries unavailable (%s)", type(e).__name__)
        return base, None


def refresh_roles(ctx: RunContext, games: pd.DataFrame, wave: dict, snapshot_keys: list[str] | None = None) -> dict:
    """Re-run the rotation-role tiers on the official starters (0 Odds API credits).

    ``snapshot_keys``: role snapshots to try in order (default: this wave's ``full_slate``;
    ``lineup_close`` passes its cluster's ``pretip_delta``, then the ``afternoon_refresh`` and
    ``morning_slate`` ones, cut to the cluster's games; one that covers none of them is passed over). Returns ``summary`` (for the dispatch log), plus ``alert_data`` when a
    tracked player's tier changed and ``export_props`` when an exported prop's tier / text
    changed. Never raises."""
    if not ctx.starting_lineups:
        return {"summary": {"status": "off"}}
    keys = snapshot_keys or [run_key(ctx.day, wave["wave_id"], "full_slate")]
    try:
        store = lr.load_store(lr.snapshot_path(ctx.state_path))["waves"]
        wave_ids = {str(e) for e in wave["event_ids"]}
        key = next((k for k in keys if store.get(k)
                    and wave_ids & set(map(str, store[k].get("event_ids") or wave_ids))), None)
        if key is None:
            return {"summary": {"status": "no_snapshot", "note": f"no role snapshot for {wave['wave_id']}"}}
        rec = lr.subset(store[key], wave_ids)
        wg = games[games["event_id"].astype(str).isin(wave_ids)]
        teams = set(wg["home"].astype(str)) | set(wg["away"].astype(str))
        inj = _fresh_injuries(ctx, teams)
        fresh = inj is not None
        inj, ts_meta = _thescore_injuries(ctx, wg, inj if fresh else pd.DataFrame(rec.get("injuries") or []))
        fresh = fresh or ts_meta is not None
        starters = _starting_lineups(ctx, wg, inj if inj is not None else pd.DataFrame(rec.get("injuries") or []))
        res = lr.refresh(rec, confirmed=starters.confirmed if starters else None,
                         projected=starters.projected if starters else None, injuries=inj,
                         sources=starters.sources if starters else None)
        lr.mark_refreshed(ctx.state_path, key, res, now=ctx.now)
        summary = {"status": "ok", "odds_credits": 0, "snapshot": key.split("|", 1)[1],
                   "confirmed_teams": res["confirmed_teams"],
                   "new_confirmed": res["new_confirmed"], "official_sources": res.get("sources") or {},
                   "tier_changes": len(res["changes"]), "tracked_alerts": len(res["alerts"]),
                   "props_changed": res["props_changed"],
                   "changes": [f"{c['player']} ({c['team']}) {c['old_tier']}->{c['new_tier']}"
                               for c in res["changes"]][:30],
                   "status_moves": [f"{m['player']} ({m['team']}) {m['from']}->{m['to']}"
                                    for m in res.get("moves") or []][:30],
                   "injuries": "fresh" if fresh else "full_slate copy",
                   "thescore": ts_meta,
                   "lineup_errors": (starters.errors[:5] if starters else [])}
        out = {"summary": summary}
        if res["alerts"]:
            out["alert_data"] = {"kind": "role_update", "date": ctx.day.strftime("%Y-%m-%d"),
                                 "wave_id": wave["wave_id"],
                                 "first_tip_et": _et_label(wave["first_tip"]),
                                 "new_confirmed": res["new_confirmed"], "alerts": res["alerts"]}
        if res["props_changed"]:
            out["export_props"] = res["export_props"]
        return out
    except Exception as e:  # noqa: BLE001 - the role refresh never fails the closing snapshot
        logger.error("role refresh failed: %s: %s", type(e).__name__, e)
        return {"summary": {"status": "error", "error": type(e).__name__}}


def fetch_finals(event_ids, games: pd.DataFrame, *, fixture_dir: Path | None = None,
                 client: EspnClient | None = None) -> dict[str, dict]:
    out = {}
    g = games.set_index("event_id")
    for eid in map(str, event_ids):
        try:
            if fixture_dir is not None:
                p = Path(fixture_dir) / f"espn_summary_{eid}.json"
                if not p.exists():
                    continue
                s = json.loads(p.read_text(encoding="utf-8"))
            else:
                s = (client or EspnClient()).summary(eid)
            row = g.loc[eid] if eid in g.index else {}
            game = {"GAME_ID": eid, "GAME_DATE": row.get("game_date", pd.Timestamp.now().normalize()),
                    "IS_NEUTRAL": 0, "IS_NBA_CUP": 0}
            out[eid] = lg.finals_from_summary(s, game)
        except Exception as e:  # noqa: BLE001
            logger.warning("box score for %s unavailable: %s", eid, e)
    return out


def run_grade_clv(ctx: RunContext, games: pd.DataFrame, wave: dict) -> dict:
    wave_ids = [str(e) for e in wave["event_ids"]]
    led = lg.load_ledger(ctx.ledger_path)
    held_done = lg.is_held(led) & led["graded_at"].notna() if len(led) else None
    todo = sorted(set(led.loc[(led["status"] != "graded") & ~held_done & led["event_id"].astype(str).isin(wave_ids),
                              "event_id"].astype(str))) if len(led) else []
    finals = fetch_finals(todo, games, fixture_dir=ctx.fixtures, client=ctx.espn_client) if todo else {}
    led, n = lg.grade_entries(led, finals, now=ctx.now)
    lg.save_ledger(led, ctx.ledger_path)
    # parlay tickets: grade once every leg (possibly in other waves of the date) is final
    pled = lg.load_parlays(parlay_ledger_path(ctx))
    n_par = 0
    if len(pled):
        open_p = pled[(pled["status"] != "graded") & (pled["slate_date"].astype(str) == ctx.day.strftime("%Y-%m-%d"))]
        date_ids = set(games["event_id"].astype(str))
        need = sorted({str(e) for ids in open_p["event_ids"] for e in (ids or [])} & date_ids - set(finals))
        if need:
            finals = {**finals, **fetch_finals(need, games, fixture_dir=ctx.fixtures, client=ctx.espn_client)}
        pled, n_par = lg.grade_parlays(pled, finals, now=ctx.now)
        if n_par:
            lg.save_parlays(pled, parlay_ledger_path(ctx))
    shadow_res = _grade_hybrid(ctx, games, wave_ids, finals)
    readiness = _update_readiness(ctx, led)
    risk_shadow = _risk_shadow_settle(ctx, led)
    html = _rerender_clv(ctx, led)
    w = led[led["event_id"].astype(str).isin(wave_ids) & (led["status"] == "graded")]
    pending = [e for e in todo if not (finals.get(e) or {}).get("completed")]
    export_props = []
    if ctx.prop_tracker and len(led):
        from nba_quant.export.prop_tracker_sync import prop_row
        mine = lg.live_entries(led)
        mine = mine[(mine["market_type"] == "prop") & mine["event_id"].astype(str).isin(wave_ids)]
        export_props = [{**prop_row(r), "ledgerCommitted": True} for r in mine.to_dict(orient="records")]
    return {"mode": "grade_clv", "wave_id": wave["wave_id"], "graded": n, "parlays_graded": n_par,
            "grades": w["grade"].value_counts().to_dict(), "not_final": pending,
            "mean_clv_prob": round(float(pd.to_numeric(w["clv_prob"], errors="coerce").mean()), 4)
            if len(w) and pd.to_numeric(w["clv_prob"], errors="coerce").notna().any() else None,
            "held_graded": int((lg.is_held(led) & led["event_id"].astype(str).isin(wave_ids)
                                & led["graded_at"].notna()).sum()) if len(led) else 0,
            "live_counts": lg.ledger_counts(led), "hybrid": shadow_res, "readiness": readiness,
            "risk_shadow": risk_shadow, "html": str(html) if html else None,
            "export_data": {"props": export_props}}


def readiness_path(ctx: RunContext) -> Path:
    """The auto-bet readiness report lives next to the dispatch state (``data/state/readiness.json``)."""
    return Path(ctx.state_path).parent / READINESS_NAME


def _update_readiness(ctx: RunContext, led: pd.DataFrame) -> dict | None:
    """Re-score every pick type against the readiness gates and save the report. Never raises;
    never touches a stake."""
    try:
        from nba_quant.pricing import readiness as rd
        shadow = hl.load_shadow(hybrid_ledger_path(ctx))
        rep = rd.readiness_report(shadow, led, asof=ctx.day.strftime("%Y-%m-%d"))
        rd.save_report(rep, readiness_path(ctx))
        return {k: {"ready": v["ready"], "passed": v["passed"], "decided": v["decided"]} for k, v in rep["types"].items()}
    except Exception as e:  # noqa: BLE001 - the report never fails a pipeline run
        logger.error("readiness report failed: %s: %s", type(e).__name__, e)
        return {"error": type(e).__name__}


def _grade_hybrid(ctx: RunContext, games: pd.DataFrame, wave_ids, finals: dict) -> dict | None:
    """Grade this wave's shadow-ledger picks (fetching any box score the main ledger didn't need)."""
    path = hybrid_ledger_path(ctx)
    if not path.exists():
        return None
    try:
        shadow = hl.load_shadow(path)
        mine = shadow[(shadow["status"] != "graded") & shadow["event_id"].astype(str).isin(set(wave_ids))]
        need = sorted(set(mine["event_id"].astype(str)) - set(finals))
        if need:
            finals = {**finals, **fetch_finals(need, games, fixture_dir=ctx.fixtures, client=ctx.espn_client)}
        shadow, n = hl.grade_shadow(shadow, finals, now=ctx.now)
        if n:
            hl.save_shadow(shadow, path)
        summ = hl.shadow_summary(shadow, ctx.day.strftime("%Y-%m-%d"))
        return {"shadow_graded": n, "record": summ["slate"], "guarded_record": summ["guarded"]["byTier"]}
    except Exception as e:  # noqa: BLE001
        logger.error("shadow ledger grading failed: %s: %s", type(e).__name__, e)
        return {"error": type(e).__name__}


RUNNERS = {"morning_slate": run_morning_slate, "afternoon_refresh": run_afternoon_refresh,
           "pretip_delta": run_pretip_delta, "lineup_close": run_lineup_close, "grade_clv": run_grade_clv, "full_slate": run_full_slate, "closing_snapshot": run_closing_snapshot,
           "tipoff_close": run_tipoff_close}
EXPORT_MODES = ("morning_slate", "afternoon_refresh", "pretip_delta", "lineup_close", "full_slate", "grade_clv",
                "closing_snapshot")
# export only when there are props to send (a role tier / text moved, or the refresh really pulled odds)
REPUSH_ONLY_MODES = ("closing_snapshot", "lineup_close", "afternoon_refresh")


def export_prop_tracker(ctx: RunContext, res: dict, state: DispatchState | None = None) -> dict | None:
    """POST the finished run to Prop Tracker (skipped when unconfigured). ``morning_slate`` sends the
    whole day; ``pretip_delta`` its cluster's games; ``lineup_close`` only re-tiered props.

    With ``state``, a payload identical to one already delivered for this slate date (same props,
    shadow picks and summary; the timestamp and run key don't count) is skipped as ``unchanged``,
    so a no-change run never wakes the Prop Tracker database."""
    data = res.pop("export_data", None)
    if not ctx.prop_tracker or res.get("mode") not in EXPORT_MODES:
        return None
    if res.get("mode") in REPUSH_ONLY_MODES and not (data or {}).get("props"):
        return None
    from nba_quant.export import prop_tracker_sync as pts
    try:
        shadow = hl.load_shadow(hybrid_ledger_path(ctx))
        out = pts.sync(slate_date=ctx.day.strftime("%Y-%m-%d"), mode=res["mode"], wave_id=res.get("wave_id"),
                       props=(data or {}).get("props") or [], shadow=shadow, settings=ctx.prop_tracker_settings,
                       session=ctx.prop_tracker_session, sleep=ctx.alert_sleep, generated_at=ctx.now,
                       sent_fingerprints=state.export_sent(ctx.day) if state is not None else None)
        if state is not None and out.get("status") == "sent" and out.get("fingerprint"):
            state.record_export(ctx.day, out["fingerprint"])
        return out
    except Exception as e:  # noqa: BLE001 - the export never fails a pipeline run
        logger.error("Prop Tracker export failed: %s", type(e).__name__)
        return {"status": "error", "error": type(e).__name__}


EXPORT_LOG_FIELDS = ("status", "http_status", "attempts", "n_props", "n_shadow", "error", "reason")


def export_log_entry(result: dict, at) -> dict:
    """The Prop Tracker outcome as saved in ``dispatched_runs.json`` (already secret-free: errors are redacted)."""
    out = {k: result.get(k) for k in EXPORT_LOG_FIELDS if k != "reason" or k in result}
    if out.get("status") == "skipped":
        out["attempts"] = 0
    out["at"] = pd.Timestamp(at).isoformat()
    return out


def _alert_kw(ctx: RunContext, dry_blocks: list[str]) -> dict:
    if ctx.telegram is None:
        ctx.telegram = tg.load_settings()
    return dict(settings=ctx.telegram, dry_run=ctx.dry_run_alerts, session=ctx.telegram_session,
                sleep=ctx.alert_sleep, dry_blocks=dry_blocks)


def send_alerts(ctx: RunContext, state: DispatchState, res: dict, waves: pd.DataFrame,
                dry_blocks: list[str]) -> dict | None:
    """Telegram alert for a finished run: the ``morning_slate`` summary once per date, a
    ``pretip_delta`` alert only when the cluster has new qualifying picks or downgrades, a
    ``lineup_close`` / ``closing_snapshot`` role update when a tracked player's tier changed,
    ``full_slate`` per wave (legacy) and ``grade_clv`` once per date."""
    alert_data = res.pop("alert_data", None)
    if not ctx.alerts:
        return None
    try:
        kw = _alert_kw(ctx, dry_blocks)
        if res["mode"] == "morning_slate" and alert_data is not None:
            key = run_key(ctx.day, SLATE_ID, "morning_slate")
            return tg.deliver(key, "morning_slate", tg.format_morning_slate(alert_data, ctx.telegram.dashboard_url),
                              state=state, **kw)
        if res["mode"] == "pretip_delta" and alert_data is not None:
            key = run_key(ctx.day, res["wave_id"], "pretip_delta")
            return tg.deliver(key, "pretip_delta", tg.format_pretip_delta(alert_data, ctx.telegram.dashboard_url),
                              state=state, **kw)
        if res["mode"] == "full_slate" and alert_data is not None:
            key = run_key(ctx.day, res["wave_id"], "full_slate")
            msgs = tg.format_full_slate(alert_data, ctx.telegram.dashboard_url)
            return tg.deliver(key, "full_slate", msgs, state=state, **kw)
        if res["mode"] in ("closing_snapshot", "lineup_close") and alert_data is not None:
            key = run_key(ctx.day, res["wave_id"], "role_update")
            msgs = tg.format_role_update(alert_data, ctx.telegram.dashboard_url)
            return tg.deliver(key, "role_update", msgs, state=state, **kw)
        if res["mode"] == "grade_clv":
            left = [w for w in waves["wave_id"] if not state.done(ctx.day, w, "grade_clv")]
            if left:
                return {"alert": "waiting", "note": f"daily recap after {', '.join(left)} grade"}
            key = run_key(ctx.day, "slate", "grade_clv")
            data = tg.grade_recap_data(lg.load_ledger(ctx.ledger_path), ctx.day.strftime("%Y-%m-%d"),
                                       bankroll=ctx.cfg.bankroll, live_target=lg.LIVE_CLV_MIN_GRADED,
                                       parlays=lg.load_parlays(parlay_ledger_path(ctx)))
            data["waves"] = list(waves["wave_id"])
            # one-time review callout: milestones (75 / 150 / 300) crossed and not yet announced
            data["milestones_new"] = cm.new_milestones(data["live_graded"], state.clv_milestones_notified)
            msgs = tg.format_grade_recap(data, ctx.telegram.dashboard_url)
            if ctx.day.weekday() == READINESS_WEEKDAY:
                msgs = msgs + _readiness_messages(ctx)
            meta = {"clv_milestones": data["milestones_new"]} if data["milestones_new"] else None
            return tg.deliver(key, "grade_clv", msgs, state=state, meta=meta, **kw)
    except Exception as e:  # noqa: BLE001 - alerts never fail a pipeline run
        logger.error("alert for %s %s failed: %s", res.get("wave_id"), res.get("mode"), type(e).__name__)
        return {"alert": "error", "error": type(e).__name__}
    return None


def _readiness_messages(ctx: RunContext) -> list[str]:
    """The weekly readiness report as Telegram messages ([] when there is no report yet)."""
    path = readiness_path(ctx)
    if not path.exists():
        return []
    from nba_quant.pricing import readiness as rd
    rep = json.loads(path.read_text(encoding="utf-8"))
    lines = rd.format_lines(rep)
    head = f"🧭 <b>{tg.esc(lines[0])}</b>"
    return tg.pack_messages(tg.list_blocks(head, [tg.esc(x) for x in lines[1:]]))


def dispatch(ctx: RunContext, mode: str, wave_id: str | None = None, *, games: pd.DataFrame | None = None,
             dry_blocks: list[str] | None = None) -> list[dict]:
    """Run ``mode`` for one wave (or every due wave when ``mode == 'auto'`` / no wave given).

    ``dry_blocks`` collects ``--dry-run-alerts`` output; when it is omitted the
    dry-run file is written here."""
    own_dry = dry_blocks is None
    dry_blocks = [] if own_dry else dry_blocks
    try:
        return _dispatch(ctx, mode, wave_id, games=games, dry_blocks=dry_blocks)
    finally:
        if own_dry and ctx.alerts and ctx.dry_run_alerts:
            tg.write_dry_run(dry_blocks, Path(ctx.state_path).parent / tg.DRY_RUN_FILE)


def _dispatch(ctx: RunContext, mode: str, wave_id: str | None, *, games: pd.DataFrame | None,
              dry_blocks: list[str]) -> list[dict]:
    games = games if games is not None else fetch_schedule(ctx.day, fixture_dir=ctx.fixtures, client=ctx.espn_client)
    if games.empty:
        return [{"status": "skipped", "note": f"no games on {ctx.day.date()}"}]
    games, waves = group_waves(games)
    tips = group_tips(games)
    slate = slate_unit(games)

    def units_for(m):
        return slate if m in SLATE_MODES else tips if m in TIP_MODES else waves

    if mode in SLATE_MODES and not wave_id:
        wave_id = SLATE_ID                          # a manual slate run always covers the whole day
    if mode == "auto":
        todo = due_runs(waves, ctx.now, tips=tips)
    elif wave_id:
        units = units_for(mode)
        if wave_id not in set(units["wave_id"]):
            kind = "slate" if mode in SLATE_MODES else "tips" if mode in TIP_MODES else "waves"
            raise ValueError(f"{wave_id} not on {ctx.day.date()}; {kind}: {list(units['wave_id'])}")
        todo = [(wave_id, mode)]
    else:
        todo = [(w, m) for w, m in due_runs(waves, ctx.now, modes=(mode,), tips=tips)]
        if not todo:
            return [{"status": "skipped", "mode": mode, "note": "no wave is inside its run window; pass --wave"}]
    state = DispatchState(ctx.state_path)
    results = []
    with RunLock(Path(ctx.state_path).with_suffix(".lock")):
        for wid, m in todo:
            if state.done(ctx.day, wid, m) and not ctx.force:
                results.append({"status": "skipped", "mode": m, "wave_id": wid,
                                "note": "already dispatched (use --force to re-run)"})
                continue
            wave = units_for(m).set_index("wave_id").loc[wid].to_dict() | {"wave_id": wid}
            a, b = run_window(wave, m)
            now = pd.Timestamp(ctx.now)
            outside = now < a or (b is not None and now > b)
            try:
                res = RUNNERS[m](ctx, games, wave)
            except Exception as e:  # noqa: BLE001 - record and surface, never mark as done
                state.mark(ctx.day, wid, m, status="error", at=ctx.now, error=f"{type(e).__name__}: {e}"[:300])
                raise
            res["status"] = "ok"
            res["outside_window"] = bool(outside)
            state.mark(ctx.day, wid, m, status="ok", at=ctx.now,
                       summary={k: v for k, v in res.items() if k not in ("html", "alert_data", "export_data")})
            alert = send_alerts(ctx, state, res, waves, dry_blocks)
            if alert is not None:
                res["alert"] = alert
            export = export_prop_tracker(ctx, res, state)
            if export is not None:
                res["prop_tracker"] = export
                state.annotate(ctx.day, wid, m, prop_tracker=export_log_entry(export, ctx.now))
            results.append(res)
        if ctx.alerts and not ctx.dry_run_alerts:
            kw = {k: v for k, v in _alert_kw(ctx, dry_blocks).items() if k not in ("dry_run", "dry_blocks")}
            for r in tg.retry_failed(state, prefix=ctx.day.strftime("%Y-%m-%d") + "|", **kw):
                results.append({"status": "alert_retry", **r})
    return results


def pending_runs(ctx: RunContext, games: pd.DataFrame | None, prev_games: pd.DataFrame | None = None) -> list[str]:
    """``date|wave|mode`` keys ``dispatch_auto`` would run now (cheap: schedule + state only, no odds)."""
    state = DispatchState(ctx.state_path)
    out = []
    prev_day = (ctx.day - pd.Timedelta(days=1)).normalize()
    for day, g, modes in ((prev_day, prev_games, ("grade_clv",)), (ctx.day, games, MODES)):
        if g is None or not len(g):
            continue
        gw, waves = group_waves(g)
        for wid, m in due_runs(waves, ctx.now, modes=modes, tips=group_tips(gw)):
            if ctx.force or not state.done(day, wid, m):
                out.append(run_key(day, wid, m))
    return out


def due_windows(state: DispatchState, schedules, now) -> list[dict]:
    """Every not-yet-dispatched run window that has not closed, for the Cloudflare Worker.

    ``schedules``: ``(day, games, modes)`` triples (yesterday's grade_clv, today, the next days).
    Tip windows include ``LATE_GRACE`` (same as :func:`due_runs`); grade_clv is open-ended there,
    so here it closes after ``GRADE_WINDOW`` and asks the Worker to page it every ``GRADE_EVERY_MIN``."""
    now = pd.Timestamp(now)
    now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")
    iso = lambda t: pd.Timestamp(t).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    out = []
    for day, g, modes in schedules:
        if g is None or not len(g):
            continue
        gw, waves = group_waves(g)
        tips = group_tips(gw)
        units = []
        if "morning_slate" in modes and len(waves):
            units.append((SLATE_ID, "morning_slate", *morning_window(waves["first_tip"].min())))
        if "afternoon_refresh" in modes and len(waves):
            a, b = refresh_window(waves["first_tip"].min(), waves["last_tip"].max())
            if a < b:
                units.append((SLATE_ID, "afternoon_refresh", a, b))
        for w in waves.to_dict(orient="records"):
            for m in modes:
                if m in TIP_MODES or m in SLATE_MODES:
                    continue
                a, b = run_window(w, m)
                units.append((w["wave_id"], m, a, a + GRADE_WINDOW if b is None else b))
        for t in tips.to_dict(orient="records"):
            for m in modes:
                if m in TIP_MODES:
                    a, b = run_window(t, m)
                    units.append((t["wave_id"], m, a, b + LATE_GRACE.get(m, timedelta(0))))
        for wid, m, a, b in units:
            if pd.Timestamp(b) < now or state.done(day, wid, m):
                continue
            w = {"key": run_key(day, wid, m), "mode": m, "start": iso(a), "end": iso(b)}
            if m == "grade_clv":
                w["every_min"] = GRADE_EVERY_MIN
            out.append(w)
    return sorted(out, key=lambda w: (w["start"], w["key"]))


def windows_doc(ctx: RunContext, schedule: Callable | None = None) -> dict | None:
    """The ``due_windows.json`` document, or None when today's schedule is unavailable
    (the Worker then keeps the last file, or falls back to its hourly heartbeat once that is stale)."""
    schedule = schedule or (lambda d: _safe_schedule(d, ctx))
    today = schedule(ctx.day)
    if today is None:
        return None
    one = pd.Timedelta(days=1)
    sched = [(ctx.day - one, schedule(ctx.day - one), ("grade_clv",)), (ctx.day, today, MODES)]
    sched += [(ctx.day + one * k, schedule(ctx.day + one * k), MODES) for k in range(1, WINDOW_DAYS_AHEAD + 1)]
    valid = (pd.Timestamp(ctx.day.date()) + one).replace(hour=WINDOWS_VALID_UTC[0], minute=WINDOWS_VALID_UTC[1])
    return {"version": 1, "slate_date": ctx.day.strftime("%Y-%m-%d"),
            "valid_until": valid.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "windows": due_windows(DispatchState(ctx.state_path), sched, ctx.now)}


def write_windows(ctx: RunContext, path: Path | None = None, schedule: Callable | None = None) -> Path | None:
    """Write ``due_windows.json`` next to the dispatch log; unchanged content leaves the file untouched."""
    doc = windows_doc(ctx, schedule)
    if doc is None:
        logger.warning("today's schedule unavailable; due_windows.json left as is")
        return None
    path = Path(path) if path else Path(ctx.state_path).parent / WINDOWS_PATH.name
    text = json.dumps(doc, indent=1) + "\n"
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return path


def _safe_schedule(day, ctx: RunContext) -> pd.DataFrame | None:
    try:
        return fetch_schedule(day, fixture_dir=ctx.fixtures, client=ctx.espn_client)
    except Exception as e:  # noqa: BLE001
        logger.info("schedule for %s unavailable (%s)", pd.Timestamp(day).date(), type(e).__name__)
        return None


def github_output(**kv) -> None:
    """Append ``key=value`` lines to ``$GITHUB_OUTPUT`` when running in GitHub Actions."""
    path = os.environ.get("GITHUB_OUTPUT")
    if not path:
        return
    with open(path, "a", encoding="utf-8") as fh:
        for k, v in kv.items():
            fh.write(f"{k}={str(v).lower() if isinstance(v, bool) else v}\n")


def dispatch_auto(ctx: RunContext, *, games: pd.DataFrame | None = None, dry_blocks: list[str] | None = None,
                  prev_games: pd.DataFrame | None = None) -> list[dict]:
    """Cron entry point: the previous ET date's outstanding ``grade_clv`` runs
    (the morning recap for late waves), then whatever is due today."""
    out = []
    prev = replace(ctx, day=(ctx.day - pd.Timedelta(days=1)).normalize())
    try:
        pg = prev_games if prev_games is not None else fetch_schedule(prev.day, fixture_dir=prev.fixtures,
                                                                       client=prev.espn_client)
    except Exception as e:  # noqa: BLE001 - yesterday's schedule is best effort
        logger.info("previous-day schedule unavailable (%s); skipping morning grade_clv", type(e).__name__)
        pg = None
    if pg is not None and len(pg):
        _, pw = group_waves(pg)
        st = DispatchState(prev.state_path)
        if any(not st.done(prev.day, w, "grade_clv") for w in pw["wave_id"]):
            out += [{"date": prev.day.strftime("%Y-%m-%d"), **r}
                    for r in dispatch(prev, "auto", games=pg, dry_blocks=dry_blocks)
                    if r.get("mode") == "grade_clv" or r.get("status") == "alert_retry"]
    out += [{"date": ctx.day.strftime("%Y-%m-%d"), **r}
            for r in dispatch(ctx, "auto", games=games, dry_blocks=dry_blocks)]
    return out


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _print_waves(day, games, waves) -> None:
    f = lambda t: pd.Timestamp(t).tz_convert(ET).strftime("%I:%M %p").lstrip("0")
    print(f"{pd.Timestamp(day).date()}: {len(games)} games in {len(waves)} wave(s)")
    if len(waves):
        ms = morning_window(waves["first_tip"].min())
        print(f"  morning_slate {f(ms[0])}-{f(ms[1])} ET (all {len(games)} games, one batch)")
        ar = refresh_window(waves["first_tip"].min(), waves["last_tip"].max())
        if ar[0] < ar[1]:
            print(f"  afternoon_refresh {f(ar[0])}-{f(ar[1])} ET (odds only, games 1h+ from tip)")
    for w in waves.to_dict(orient="records"):
        tips = games[games["wave_id"] == w["wave_id"]]
        gr = run_window(w, "grade_clv")[0]
        print(f"  {w['wave_id']}: {w['n_games']} game(s) "
              f"[{', '.join(f'{r.away}@{r.home} {f(r.tip_utc)}' for r in tips.itertuples())}] · "
              f"grade_clv after {f(gr)} ET")
        for t in group_tips(tips).to_dict(orient="records"):
            pd_, lc = run_window(t, "pretip_delta"), run_window(t, "lineup_close")
            print(f"      {t['wave_id']}: pretip_delta {f(pd_[0])}-{f(pd_[1])} · lineup_close {f(lc[0])}-{f(lc[1])} ET "
                  f"({t['n_games']} game(s))")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="NBA daily scheduler: morning_slate / afternoon_refresh / pretip_delta / lineup_close / "
                                             "grade_clv (legacy: full_slate / closing_snapshot / tipoff_close)")
    ap.add_argument("--date", default=None, help="slate date (ET), default today ET")
    ap.add_argument("--mode", choices=ALL_MODES + ("auto",), default="auto")
    ap.add_argument("--wave", default=None,
                    help="tip cluster id for pretip_delta / lineup_close / tipoff_close, e.g. tip_1930; wave id for "
                         "grade_clv / full_slate / closing_snapshot, e.g. wave_1900; morning_slate / afternoon_refresh are always 'slate' "
                         "(default: whichever is due)")
    ap.add_argument("--now", default=None, help="override the clock (ISO time) for dry runs")
    ap.add_argument("--force", action="store_true", help="re-run even if (date, wave, mode) was dispatched")
    ap.add_argument("--mock-odds", type=Path, default=None,
                    help="replay a recorded Odds API snapshot (file or dir with odds_{mode}.json); no credits used")
    ap.add_argument("--fixtures", type=Path, default=None,
                    help="recorded ESPN scoreboard / injuries / summaries dir (offline mode)")
    ap.add_argument("--list", action="store_true", help="print the date's waves and run windows, then exit")
    ap.add_argument("--n-sims", type=int, default=10_000)
    ap.add_argument("--dist", type=Path, default=None)
    ap.add_argument("--ledger", type=Path, default=lg.LEDGER_PATH)
    ap.add_argument("--state", type=Path, default=STATE_PATH)
    ap.add_argument("--dry-run-alerts", action="store_true",
                    help="build + validate the Telegram payloads and print them instead of sending")
    ap.add_argument("--no-alerts", action="store_true", help="do not send Telegram alerts")
    ap.add_argument("--no-prop-tracker", action="store_true",
                    help="do not POST runs to Prop Tracker (it is skipped anyway when PROP_TRACKER_URL is unset)")
    ap.add_argument("--check-only", action="store_true",
                    help="auto mode: print the runs that are due (schedule + state only, no odds), "
                         "write due=true|false to $GITHUB_OUTPUT and exit")
    ap.add_argument("--write-windows", action="store_true",
                    help="write data/state/due_windows.json (the open run windows the Cloudflare Worker "
                         "dispatches on) from the schedule + dispatch log, then exit; no odds")
    args = ap.parse_args(argv)
    tg.utf8_stdout()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    now = pd.Timestamp(args.now) if args.now else pd.Timestamp.now(tz="UTC")
    now = (now.tz_localize("UTC") if now.tzinfo is None else now).to_pydatetime()
    day = pd.Timestamp(args.date) if args.date else pd.Timestamp(pd.Timestamp(now).tz_convert(ET).date())
    if args.mock_odds is None and args.fixtures is not None and not args.list:
        logger.warning("--fixtures without --mock-odds: odds will be pulled live")
    ctx = RunContext(day=day.normalize(), now=now, mock_odds=args.mock_odds, fixtures=args.fixtures,
                     ledger_path=args.ledger, state_path=args.state,
                     payload_path=Path(args.state).parent / PAYLOAD_PATH.name, dist_dir=args.dist, n_sims=args.n_sims,
                     force=args.force, alerts=not args.no_alerts, dry_run_alerts=args.dry_run_alerts,
                     hybrid=True, prop_tracker=not args.no_prop_tracker)
    if args.write_windows:
        path = write_windows(ctx)
        print(json.dumps({"windows": str(path) if path else None}))
        return 0
    if args.check_only:
        due = pending_runs(ctx, _safe_schedule(ctx.day, ctx),
                           _safe_schedule(ctx.day - pd.Timedelta(days=1), ctx))
        print(json.dumps({"due": bool(due), "runs": due, "now": pd.Timestamp(now).isoformat()}))
        github_output(due=bool(due))
        return 0
    games = fetch_schedule(ctx.day, fixture_dir=ctx.fixtures)
    if args.list:
        g, w = group_waves(games)
        _print_waves(ctx.day, g, w)
        return 0
    dry_blocks: list[str] = []
    try:
        if args.mode == "auto" and not args.wave and not args.date:
            results = dispatch_auto(ctx, games=games, dry_blocks=dry_blocks)
        else:
            results = dispatch(ctx, args.mode, args.wave, games=games, dry_blocks=dry_blocks)
    finally:
        if ctx.alerts and ctx.dry_run_alerts:
            path = tg.write_dry_run(dry_blocks, Path(args.state).parent / tg.DRY_RUN_FILE)
            print(f"dry-run alerts: {len(dry_blocks)} alert(s) written to {path}")
    for r in results:
        print(json.dumps(r, default=str))
    github_output(ran=any(r.get("status") == "ok" for r in results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
