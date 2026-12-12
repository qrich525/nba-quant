"""Wave-aware daily orchestrator: ``full_slate`` -> ``closing_snapshot`` -> ``tipoff_close`` -> ``grade_clv``.

NBA nights tip off in waves (7:00 / 7:30 / 8:00 / 10:00 PM ET) and late
scratches land ~30 minutes before tip, so every wave is priced, closed and
graded on its own clock:

* **Waves.** Games are sorted by tip; a game joins the current wave when it
  tips within 45 minutes of that wave's *first* tip, otherwise it starts a new
  wave. Wave ids use the first tip in ET: ``wave_1900``, ``wave_2000``, ...
* ``full_slate`` (window T-45m .. T-30m before the wave's first tip): live
  injuries / lineups + Odds API mainlines (batch) and props (this wave's
  events only), Phase 2 projections, Phase 3 Ontario pricing + risk gate,
  staked singles logged to the predictions ledger, ``dist/index.html`` rebuilt.
  Earlier waves' logged stakes count against the daily slate cap
  (``PricingConfig.max_slate_exposure``; uncapped at 1.0 during calibration).
* ``closing_snapshot`` (T-20m .. T-10m, right after the league's ~T-30m
  starter lock): role refresh only by default (0 Odds API credits); with
  ``RunContext.provisional_close`` it also pulls a provisional close
  (``close_kind = "provisional"``). At 0 Odds API credits, the official
  starting fives (cdn.nba.com / ESPN) re-run the rotation-role tiers saved at
  ``full_slate`` (``nba_quant.pipeline.lineup_refresh``): changed
  ``roleTier`` / ``roleBumpText`` are re-pushed to Prop Tracker, and a Telegram
  ``role_update`` goes out only when a staked or DIAMOND (80+) player's tier
  changed.
* ``tipoff_close`` (T-15m .. T-5m before *each* tip time, not the wave's
  first tip; ids ``tip_1930`` ...): the one final pre-tipoff odds snapshot per
  game. Open ledger entries get ``close_novig_p``, ``clv_prob`` and ``clv_pct``
  from it (``close_kind = "tipoff"``, ``close_mins_to_tip``). Mainline batch
  (6 credits) per tip time + 10 credits per event with open props, so it
  costs what the old ``closing_snapshot`` pull did, plus 6 credits for each
  extra tip time inside a wave. A run that starts late (queue delay) still
  closes up to T-1m (``outside_window`` is then true).
* **Starting fives.** ``full_slate`` also pulls official / projected starters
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
* **Alerts (Phase 5).** The CLI sends a Telegram alert per ``full_slate`` wave
  and one ``grade_clv`` daily recap once every wave of the date is graded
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
    python -m nba_quant.pipeline.wave_scheduler --date 2026-11-27 --wave wave_1900 --mode full_slate \\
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
WAVE_GAP = timedelta(minutes=45)
MODES = ("full_slate", "closing_snapshot", "tipoff_close", "grade_clv")
WINDOWS = {"full_slate": (timedelta(minutes=45), timedelta(minutes=30)),
           "closing_snapshot": (timedelta(minutes=20), timedelta(minutes=10)),
           "tipoff_close": (timedelta(minutes=15), timedelta(minutes=5))}
TIP_MODES = ("tipoff_close",)                  # scheduled per tip time (``tip_HHMM``), not per wave
LATE_GRACE = {"tipoff_close": timedelta(minutes=4)}   # a late-starting run still closes before tip
GRADE_AFTER_LAST_TIP = timedelta(hours=3)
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


def run_window(wave: pd.Series | dict, mode: str) -> tuple[pd.Timestamp, pd.Timestamp | None]:
    first, last = pd.Timestamp(wave["first_tip"]), pd.Timestamp(wave["last_tip"])
    if mode in WINDOWS:
        a, b = WINDOWS[mode]
        return first - a, first - b
    if mode == "grade_clv":
        return last + GRADE_AFTER_LAST_TIP, None
    raise ValueError(f"unknown mode {mode!r}")


def due_runs(waves: pd.DataFrame, now: datetime, modes=MODES, tips: pd.DataFrame | None = None) -> list[tuple[str, str]]:
    """(wave_id, mode) whose window contains ``now`` (grade_clv: any time after it opens).

    Tip modes (``tipoff_close``) run per tip time from ``tips`` (:func:`group_tips`) and stay
    due for ``LATE_GRACE`` after their window so a late-starting run still closes before tip."""
    now = pd.Timestamp(now)
    now = now.tz_localize("UTC") if now.tzinfo is None else now
    out = []
    for w in waves.to_dict(orient="records"):
        for m in modes:
            if m in TIP_MODES:
                continue
            a, b = run_window(w, m)
            if a <= now and (b is None or now <= b):
                out.append((w["wave_id"], m))
    for m in [m for m in modes if m in TIP_MODES]:
        for t in ([] if tips is None else tips.to_dict(orient="records")):
            a, b = run_window(t, m)
            if a <= now <= b + LATE_GRACE.get(m, timedelta(0)):
                out.append((t["wave_id"], m))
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
        if self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                self.runs = raw.get("runs", {})
                self.alerts = raw.get("alerts", {})
                self.clv_milestones_notified = sorted({int(m) for m in raw.get("clv_milestones_notified", [])})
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

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"runs": self.runs, "alerts": self.alerts,
                                   "clv_milestones_notified": sorted(self.clv_milestones_notified)},
                                  indent=1, default=str), encoding="utf-8")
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
    from nba_quant.report import build_html_report as rep
    wave_ids = [str(e) for e in wave["event_ids"]]
    feed: InjuryLineupFeed = load_injuries_lineups(games, fixture_dir=ctx.fixtures, client=ctx.espn_client,
                                                   use_nba_api=not ctx.starting_lineups)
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
        logger.warning("wave %s game(s) %s have no projection (missing from the cached schedule): not priced",
                       wave["wave_id"], unprojected)
    sg = slate.games.merge(games[["event_id", "tip_utc"]], on="event_id", how="left")
    kp = ctx.key_players_fn(ctx, slate) if ctx.key_players_fn else _default_key_players(ctx, slate)
    # games already guarded by the injury report are staked at $0, so don't spend prop credits on them
    from nba_quant.pricing import risk_gate as rg
    pre = rg.lineup_guard(slate.games, kp, feed.injuries, feed.lineups)
    pre_guarded = set(pre.loc[pre["guarded"], "event_id"].astype(str))
    prop_ids = [e for e in wave_ids if e not in pre_guarded]
    snap = _odds_snapshot(ctx, sg, wave["wave_id"], "full_slate", prop_ids)
    offers, meta = oa.parse_snapshot(snap, sg, player_names=slate.players["player"])
    offers = offers[offers["event_id"].isin(wave_ids)].reset_index(drop=True)
    live = bool(meta["live"]) and feed.live
    odds_meta = {**meta, "sample": not live, "n_offers": int(len(offers))}
    if not live:
        odds_meta["label"] = oa.MOCK_LABEL if meta.get("mock") else odds_meta.get("label")
    led = lg.load_ledger(ctx.ledger_path)
    date_s = ctx.day.strftime("%Y-%m-%d")
    committed = lg.committed_stake(led, date_s, exclude_wave=wave["wave_id"])
    room = max(0.0, ctx.cfg.max_slate_exposure - committed / ctx.cfg.bankroll)
    cfg = replace(ctx.cfg, max_slate_exposure=room)
    final, guards, gate, tickets, legs = rep.price_and_gate(slate, offers, odds_meta, key_players=kp,
                                                           injuries=feed.injuries, lineups=feed.lineups,
                                                           cfg=cfg, now=ctx.now, confluence_cfg=ctx.confluence,
                                                           projected_lineups=projected)
    src = "live" if live else ("mock" if meta.get("mock") else "fixture")
    led, n_new, n_dup = lg.log_entries(led, final, slate_date=date_s, wave_id=wave["wave_id"], event_ids=wave_ids,
                                       placed_at=ctx.now, odds_source=src)
    # Risk-Gate holds (ROLE UNCONFIRMED / DEMOTED / PROMOTED): stake 0, status HELD, graded for the gate audit
    led, n_held = lg.log_held(led, final, slate_date=date_s, wave_id=wave["wave_id"], event_ids=wave_ids,
                              placed_at=ctx.now, odds_source=src)
    led, risk_shadow = _risk_shadow_wave(ctx, led, date_s, wave_ids)
    lg.save_ledger(led, ctx.ledger_path)
    pled, n_par = lg.log_parlays(lg.load_parlays(parlay_ledger_path(ctx)), tickets, slate_date=date_s,
                                 wave_id=wave["wave_id"], placed_at=ctx.now, odds_source=src)
    if n_par:
        lg.save_parlays(pled, parlay_ledger_path(ctx))
    hybrid = _run_hybrid(ctx, slate, final, feed, wave, wave_ids, date_s, src)
    role_snapshot = _save_role_snapshot(ctx, slate, kp, feed, projected, final, wave,
                                        hybrid.get("export_props") or [])
    clv_led, clv_info = clv_source(ctx, led)
    run_info = {"mode": "full_slate", "wave_id": wave["wave_id"], "wave_games": len(wave_ids),
                "first_tip_et": pd.Timestamp(wave["first_tip"]).tz_convert(ET).strftime("%I:%M %p ET").lstrip("0"),
                "committed_other_waves": round(committed, 2)}
    parts = dict(slate=slate, priced=final, gate=gate, guards=guards, key_players=kp, injuries=feed.injuries,
                 tickets=tickets, legs=legs, backtest=rep._read_json(rep.OUTPUTS_DIR / "backtest_summary.json"),
                 ledger=clv_led, odds_meta=odds_meta, now=ctx.now, cfg=cfg,
                 source_label=(f"{'Live' if live else 'Fixture'} feeds · {wave['wave_id']} full_slate"),
                 feed_meta=feed.meta(), clv_info=clv_info, run_info=run_info)
    payload = rep.build_payload(**parts)
    Path(ctx.payload_path).parent.mkdir(parents=True, exist_ok=True)
    Path(ctx.payload_path).write_text(json.dumps(rep._deep(payload)), encoding="utf-8")
    html_path = rep.write_report(parts, ctx.dist_dir or rep.DIST_DIR)
    staked = final[final["stake"] > 0]
    alert_data = full_slate_alert_data(ctx, games, wave, final, guards, gate, tickets, src)
    return {"mode": "full_slate", "wave_id": wave["wave_id"], "games": len(wave_ids), "offers": int(len(offers)),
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


def _default_profiles(ctx: RunContext, slate, feed) -> dict:
    from nba_quant.data.matchup_profiles import build_profiles
    return build_profiles(ctx.day, slate.players, slate.games, injuries=feed.injuries)


def _run_hybrid(ctx: RunContext, slate, final: pd.DataFrame, feed, wave: dict, wave_ids, date_s: str,
                src: str) -> dict:
    """Matchup profiles -> 0-100 hybrid scores -> shadow ledger. Never raises; never touches stakes."""
    if not ctx.hybrid:
        return {}
    from nba_quant.export.prop_tracker_sync import select_props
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
        path = hybrid_ledger_path(ctx)
        shadow, n_new = hl.log_shadow(hl.load_shadow(path), scored, slate_date=date_s, wave_id=wave["wave_id"],
                                      event_ids=wave_ids, placed_at=ctx.now, odds_source=src)
        if n_new:
            hl.save_shadow(shadow, path)
        tiers = scored["hybrid_tier"].value_counts().to_dict() if len(scored) else {}
        return {"summary": {"scored": int(len(scored)), "tiers": tiers, "shadow_new": n_new,
                            "profiles_source": (profiles or {}).get("source", "none")},
                "export_props": select_props(scored)}
    except Exception as e:  # noqa: BLE001 - the shadow ledger never fails the main pipeline
        logger.error("hybrid scoring failed: %s: %s", type(e).__name__, e)
        return {"summary": {"error": type(e).__name__}}


def _clean_val(v):
    try:
        return None if v is None or (not isinstance(v, (list, dict, str)) and pd.isna(v)) else v
    except (TypeError, ValueError):
        return v


def full_slate_alert_data(ctx: RunContext, games: pd.DataFrame, wave: dict, final: pd.DataFrame,
                          guards: pd.DataFrame, gate: dict, tickets: pd.DataFrame, odds_source: str) -> dict:
    """Everything the Telegram ``full_slate`` alert shows (plain JSON-able dict)."""
    from nba_quant.pricing.ontario_pricer import BOOK_DISPLAY
    labels = {str(r.event_id): f"{r.away} @ {r.home}" for r in games.itertuples(index=False)}
    plays = []
    staked = final[pd.to_numeric(final["stake"], errors="coerce") > 0] if len(final) else final
    for r in staked.to_dict(orient="records"):
        r = {k: _clean_val(v) for k, v in r.items()}
        try:
            label = lg._entry_label({**r, "player": r.get("player") or ""})
        except (TypeError, ValueError, KeyError):
            label = f"{r.get('market')} {r.get('selection')}"
        plays.append({"label": label, "game": r.get("game_label") or labels.get(str(r.get("event_id")), ""),
                      "book": BOOK_DISPLAY.get(r.get("best_book"), r.get("best_book")),
                      "american": r.get("best_american"), "edge": r.get("edge"), "stake": r.get("stake"),
                      "kelly_frac": r.get("kelly_frac"), "market_type": r.get("market_type"),
                      "role": (r.get("role_status") or "") if r.get("market_type") == "prop" else "",
                      "confluence_score": r.get("confluence_score"), "confluence_tier": r.get("confluence_tier"),
                      "confluence_badge": r.get("confluence_badge"),
                      "confluence_summary": r.get("confluence_summary")})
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
    open_ids = set(led.loc[led["status"].isin(["open", "closed"]) & led["event_id"].astype(str).isin(ids),
                           "event_id"].astype(str)) if len(led) else set()
    if not open_ids:
        return {"mode": mode, "wave_id": unit["wave_id"], "closed": 0, "no_quote": 0,
                "note": "no open ledger entries; no odds pulled"}
    live = led["status"].isin(["open", "closed"])
    prop_ids = sorted(set(led.loc[live & (led["market_type"] == "prop") & led["event_id"].astype(str).isin(open_ids),
                                  "event_id"].astype(str)))
    snap = _odds_snapshot(ctx, games, unit["wave_id"], mode, prop_ids)
    offers, meta = oa.parse_snapshot(snap, games, player_names=led["player"].dropna().unique())
    tips = dict(zip(games["event_id"].astype(str), games["tip_utc"])) if "tip_utc" in games else {}
    led, n_ok, n_miss = lg.close_entries(led, offers, event_ids=open_ids, now=ctx.now, cfg=ctx.cfg,
                                         sigma=_team_sigma(ctx), kind=kind, tips=tips)
    lg.save_ledger(led, ctx.ledger_path)
    html = _rerender_clv(ctx, led)
    mine = lg.live_entries(led)
    mine = mine[mine["event_id"].astype(str).isin(open_ids)]
    w = mine[mine["clv_prob"].notna()]
    credits = [c.get("last") for c in (snap.get("credits") or []) if isinstance(c, dict)]
    return {"mode": mode, "wave_id": unit["wave_id"], "closed": n_ok, "no_quote": n_miss,
            "mean_clv_prob": round(float(pd.to_numeric(w["clv_prob"]).mean()), 4) if len(w) else None,
            "methods": mine["close_method"].value_counts().to_dict(),
            "prop_events": len(prop_ids), "credits_used": sum(c for c in credits if isinstance(c, (int, float))),
            "credits_remaining": meta.get("credits_remaining"), "html": str(html) if html else None}


def run_tipoff_close(ctx: RunContext, games: pd.DataFrame, tip: dict) -> dict:
    """Final pre-tipoff odds snapshot (T-15m .. T-5m) for the games tipping at ``tip``: the true close."""
    res = _close_odds(ctx, games, tip, "tipoff_close", lg.CLOSE_TIPOFF)
    res["mins_to_tip"] = round((pd.Timestamp(tip["first_tip"]) - pd.Timestamp(ctx.now)).total_seconds() / 60.0, 1)
    return res


def _starting_lineups(ctx: RunContext, games: pd.DataFrame, injuries):
    """Official / projected fives for ``games`` (None when turned off or on failure). Never raises."""
    if not ctx.starting_lineups or games is None or not len(games):
        return None
    try:
        if ctx.lineups_fn is not None:
            return ctx.lineups_fn(ctx, games, injuries)
        from nba_quant.data.starting_lineups import fetch_starting_lineups
        return fetch_starting_lineups(games, injuries=injuries, fixture_dir=ctx.fixtures)
    except Exception as e:  # noqa: BLE001 - lineups are best effort
        logger.warning("starting lineups unavailable: %s: %s", type(e).__name__, e)
        return None


def _save_role_snapshot(ctx: RunContext, slate, kp, feed, projected, final, wave, export_props) -> dict | None:
    """Save this wave's role inputs + tiers for the closing_snapshot refresh. Never raises."""
    if not ctx.starting_lineups:
        return None
    try:
        rec = lr.save_snapshot(ctx.state_path, day=ctx.day, wave=wave, slate_players=slate.players, key_players=kp,
                               injuries=feed.injuries, confirmed=feed.lineups, projected=projected, final=final,
                               export_props=export_props, now=ctx.now)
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


def refresh_roles(ctx: RunContext, games: pd.DataFrame, wave: dict) -> dict:
    """closing_snapshot: re-run the rotation-role tiers on the official starters (0 Odds API credits).

    Returns ``summary`` (for the dispatch log), plus ``alert_data`` when a tracked
    player's tier changed and ``export_props`` when an exported prop's tier / text
    changed. Never raises."""
    if not ctx.starting_lineups:
        return {"summary": {"status": "off"}}
    key = run_key(ctx.day, wave["wave_id"], "full_slate")
    try:
        rec = lr.load_store(lr.snapshot_path(ctx.state_path))["waves"].get(key)
        if not rec:
            return {"summary": {"status": "no_snapshot", "note": "no full_slate role snapshot for this wave"}}
        wave_ids = {str(e) for e in wave["event_ids"]}
        wg = games[games["event_id"].astype(str).isin(wave_ids)]
        teams = set(wg["home"].astype(str)) | set(wg["away"].astype(str))
        inj = _fresh_injuries(ctx, teams)
        starters = _starting_lineups(ctx, wg, inj if inj is not None else pd.DataFrame(rec.get("injuries") or []))
        res = lr.refresh(rec, confirmed=starters.confirmed if starters else None,
                         projected=starters.projected if starters else None, injuries=inj,
                         sources=starters.sources if starters else None)
        lr.mark_refreshed(ctx.state_path, key, res, now=ctx.now)
        summary = {"status": "ok", "odds_credits": 0, "confirmed_teams": res["confirmed_teams"],
                   "new_confirmed": res["new_confirmed"], "official_sources": res.get("sources") or {},
                   "tier_changes": len(res["changes"]), "tracked_alerts": len(res["alerts"]),
                   "props_changed": res["props_changed"],
                   "changes": [f"{c['player']} ({c['team']}) {c['old_tier']}->{c['new_tier']}"
                               for c in res["changes"]][:30],
                   "injuries": "fresh" if inj is not None else "full_slate copy",
                   "lineup_errors": (starters.errors[:5] if starters else [])}
        out = {"summary": summary}
        if res["alerts"]:
            out["alert_data"] = {"kind": "role_update", "date": ctx.day.strftime("%Y-%m-%d"),
                                 "wave_id": wave["wave_id"],
                                 "first_tip_et": pd.Timestamp(wave["first_tip"]).tz_convert(ET)
                                 .strftime("%I:%M %p ET").lstrip("0"),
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
    risk_shadow = _risk_shadow_settle(ctx, led)
    html = _rerender_clv(ctx, led)
    w = led[led["event_id"].astype(str).isin(wave_ids) & (led["status"] == "graded")]
    pending = [e for e in todo if not (finals.get(e) or {}).get("completed")]
    export_props = []
    if ctx.prop_tracker and len(led):
        from nba_quant.export.prop_tracker_sync import prop_row
        mine = lg.live_entries(led)
        mine = mine[(mine["market_type"] == "prop") & mine["event_id"].astype(str).isin(wave_ids)]
        export_props = [prop_row(r) for r in mine.to_dict(orient="records")]
    return {"mode": "grade_clv", "wave_id": wave["wave_id"], "graded": n, "parlays_graded": n_par,
            "grades": w["grade"].value_counts().to_dict(), "not_final": pending,
            "mean_clv_prob": round(float(pd.to_numeric(w["clv_prob"], errors="coerce").mean()), 4)
            if len(w) and pd.to_numeric(w["clv_prob"], errors="coerce").notna().any() else None,
            "held_graded": int((lg.is_held(led) & led["event_id"].astype(str).isin(wave_ids)
                                & led["graded_at"].notna()).sum()) if len(led) else 0,
            "live_counts": lg.ledger_counts(led), "hybrid": shadow_res, "risk_shadow": risk_shadow, "html": str(html) if html else None,
            "export_data": {"props": export_props}}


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
        return {"shadow_graded": n, "record": hl.shadow_summary(shadow, ctx.day.strftime("%Y-%m-%d"))["slate"]}
    except Exception as e:  # noqa: BLE001
        logger.error("shadow ledger grading failed: %s: %s", type(e).__name__, e)
        return {"error": type(e).__name__}


RUNNERS = {"full_slate": run_full_slate, "closing_snapshot": run_closing_snapshot, "tipoff_close": run_tipoff_close,
           "grade_clv": run_grade_clv}


def export_prop_tracker(ctx: RunContext, res: dict) -> dict | None:
    """POST the finished ``full_slate`` / ``grade_clv`` run to Prop Tracker (skipped when unconfigured)."""
    data = res.pop("export_data", None)
    if not ctx.prop_tracker or res.get("mode") not in ("full_slate", "grade_clv", "closing_snapshot"):
        return None
    if res.get("mode") == "closing_snapshot" and not (data or {}).get("props"):
        return None                                  # only re-push when a role tier / bump text changed
    from nba_quant.export import prop_tracker_sync as pts
    try:
        shadow = hl.load_shadow(hybrid_ledger_path(ctx))
        return pts.sync(slate_date=ctx.day.strftime("%Y-%m-%d"), mode=res["mode"], wave_id=res.get("wave_id"),
                        props=(data or {}).get("props") or [], shadow=shadow, settings=ctx.prop_tracker_settings,
                        session=ctx.prop_tracker_session, sleep=ctx.alert_sleep, generated_at=ctx.now)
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
    """Telegram alert for a finished run (``full_slate`` per wave, a ``closing_snapshot`` role update
    when a tracked player's tier changed, ``grade_clv`` once per date)."""
    alert_data = res.pop("alert_data", None)
    if not ctx.alerts:
        return None
    try:
        kw = _alert_kw(ctx, dry_blocks)
        if res["mode"] == "full_slate" and alert_data is not None:
            key = run_key(ctx.day, res["wave_id"], "full_slate")
            msgs = tg.format_full_slate(alert_data, ctx.telegram.dashboard_url)
            return tg.deliver(key, "full_slate", msgs, state=state, **kw)
        if res["mode"] == "closing_snapshot" and alert_data is not None:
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
            meta = {"clv_milestones": data["milestones_new"]} if data["milestones_new"] else None
            return tg.deliver(key, "grade_clv", msgs, state=state, meta=meta, **kw)
    except Exception as e:  # noqa: BLE001 - alerts never fail a pipeline run
        logger.error("alert for %s %s failed: %s", res.get("wave_id"), res.get("mode"), type(e).__name__)
        return {"alert": "error", "error": type(e).__name__}
    return None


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
    if mode == "auto":
        todo = due_runs(waves, ctx.now, tips=tips)
    elif wave_id:
        units = tips if mode in TIP_MODES else waves
        if wave_id not in set(units["wave_id"]):
            raise ValueError(f"{wave_id} not on {ctx.day.date()}; {'tips' if mode in TIP_MODES else 'waves'}: "
                             f"{list(units['wave_id'])}")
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
            units = tips if m in TIP_MODES else waves
            wave = units.set_index("wave_id").loc[wid].to_dict() | {"wave_id": wid}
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
            export = export_prop_tracker(ctx, res)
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
    print(f"{pd.Timestamp(day).date()}: {len(games)} games in {len(waves)} wave(s)")
    for w in waves.to_dict(orient="records"):
        tips = games[games["wave_id"] == w["wave_id"]]
        fs = run_window(w, "full_slate")
        cs = run_window(w, "closing_snapshot")
        gr = run_window(w, "grade_clv")[0]
        f = lambda t: pd.Timestamp(t).tz_convert(ET).strftime("%I:%M %p").lstrip("0")
        print(f"  {w['wave_id']}: {w['n_games']} game(s) "
              f"[{', '.join(f'{r.away}@{r.home} {f(r.tip_utc)}' for r in tips.itertuples())}]")
        print(f"      full_slate {f(fs[0])}-{f(fs[1])} · closing_snapshot {f(cs[0])}-{f(cs[1])} · "
              f"grade_clv after {f(gr)} ET")
        for t in group_tips(tips).to_dict(orient="records"):
            tc = run_window(t, "tipoff_close")
            print(f"      {t['wave_id']}: tipoff_close {f(tc[0])}-{f(tc[1])} ET ({t['n_games']} game(s))")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="NBA wave scheduler: full_slate / closing_snapshot / grade_clv")
    ap.add_argument("--date", default=None, help="slate date (ET), default today ET")
    ap.add_argument("--mode", choices=MODES + ("auto",), default="auto")
    ap.add_argument("--wave", default=None,
                    help="wave id, e.g. wave_1900, or tip id for tipoff_close, e.g. tip_1930 (default: whichever is due)")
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
