"""Wave-aware daily orchestrator: ``full_slate`` -> ``closing_snapshot`` -> ``grade_clv``.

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
  Earlier waves' logged stakes count against the 15% daily slate cap.
* ``closing_snapshot`` (T-15m .. T-5m): closing mainline + prop odds; open
  ledger entries get ``close_novig_p`` and CLV.
* ``grade_clv`` (3h after the wave's last tip, or the next morning): final
  ESPN box scores, WIN / LOSS / PUSH (VOID for a prop on a player who sat),
  realized CLV, and the Backtest & CLV tab switches to real tracked bets once
  10+ are graded (the Phase 3 demo ledger stays until then).
* **Idempotency.** ``data/state/dispatched_runs.json`` records every successful
  ``(date, wave_id, mode)``; repeated cron triggers are skipped (no Odds API
  credits spent) unless ``--force``. A lock file stops two triggers racing.

    python -m nba_quant.pipeline.wave_scheduler --date 2026-11-27 --list
    python -m nba_quant.pipeline.wave_scheduler --mode auto                     # cron: run whatever is due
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
from nba_quant.feeds import odds_api as oa
from nba_quant.feeds.injuries_lineups import InjuryLineupFeed, load_injuries_lineups
from nba_quant.ingest.espn_loader import EspnClient, normalize_abbr
from nba_quant.pipeline import ledger as lg
from nba_quant.pricing.ontario_pricer import PricingConfig

logger = logging.getLogger(__name__)

STATE_DIR = DATA_DIR / "state"
STATE_PATH = STATE_DIR / "dispatched_runs.json"
PAYLOAD_PATH = STATE_DIR / "last_report_payload.json"
WAVE_GAP = timedelta(minutes=45)
MODES = ("full_slate", "closing_snapshot", "grade_clv")
WINDOWS = {"full_slate": (timedelta(minutes=45), timedelta(minutes=30)),
           "closing_snapshot": (timedelta(minutes=15), timedelta(minutes=5))}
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


def run_window(wave: pd.Series | dict, mode: str) -> tuple[pd.Timestamp, pd.Timestamp | None]:
    first, last = pd.Timestamp(wave["first_tip"]), pd.Timestamp(wave["last_tip"])
    if mode in WINDOWS:
        a, b = WINDOWS[mode]
        return first - a, first - b
    if mode == "grade_clv":
        return last + GRADE_AFTER_LAST_TIP, None
    raise ValueError(f"unknown mode {mode!r}")


def due_runs(waves: pd.DataFrame, now: datetime, modes=MODES) -> list[tuple[str, str]]:
    """(wave_id, mode) whose window contains ``now`` (grade_clv: any time after it opens)."""
    now = pd.Timestamp(now)
    now = now.tz_localize("UTC") if now.tzinfo is None else now
    out = []
    for w in waves.to_dict(orient="records"):
        for m in modes:
            a, b = run_window(w, m)
            if a <= now and (b is None or now <= b):
                out.append((w["wave_id"], m))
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
        if self.path.exists():
            try:
                self.runs = json.loads(self.path.read_text(encoding="utf-8")).get("runs", {})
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

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"runs": self.runs}, indent=1, default=str), encoding="utf-8")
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
    n_sims: int = 10_000
    force: bool = False
    # injectable for tests (default: Phase 2 slate projection / key players from processed data)
    slate_fn: Callable | None = None
    key_players_fn: Callable | None = None
    odds_client: oa.OddsApiClient | None = None
    espn_client: EspnClient | None = None
    sigma: dict | None = None
    demo_ledger_fn: Callable | None = None


def _odds_snapshot(ctx: RunContext, games: pd.DataFrame, wave_id: str, run_type: str, prop_ids) -> dict:
    if ctx.mock_odds is not None:
        snap = oa.mock_snapshot(ctx.mock_odds, run_type=run_type, wave_id=wave_id,
                                fetched_at=pd.Timestamp(ctx.now) - pd.Timedelta(minutes=2))
        oa.save_snapshot(snap, oa.snapshot_path(ctx.day, wave_id, run_type, ctx.odds_cache_dir))
        return snap
    client = ctx.odds_client or oa.OddsApiClient()
    return oa.fetch_snapshot(client, ctx.day, games, wave_id=wave_id, run_type=run_type, prop_event_ids=prop_ids,
                             cache_dir=ctx.odds_cache_dir)


def _default_slate(ctx: RunContext):
    from nba_quant.slate import project_slate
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
    extra = f" (+{n_other} fixture/mock entries not counted)" if n_other else ""
    if counts["graded"] >= lg.LIVE_CLV_MIN_GRADED:
        return lg.ledger_for_clv_tab(real), {
            "source": "live", "live_counts": counts,
            "note": f"Live tracked bets: {counts['graded']} graded, {counts['closed']} closed, {counts['open']} open{extra}."}
    return _demo_ledger(ctx), {"source": "demo", "live_counts": counts,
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
    feed: InjuryLineupFeed = load_injuries_lineups(games, fixture_dir=ctx.fixtures, client=ctx.espn_client)
    slate = ctx.slate_fn(ctx) if ctx.slate_fn else _default_slate(ctx)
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
                                                           cfg=cfg, now=ctx.now)
    src = "live" if live else ("mock" if meta.get("mock") else "fixture")
    led, n_new, n_dup = lg.log_entries(led, final, slate_date=date_s, wave_id=wave["wave_id"], event_ids=wave_ids,
                                       placed_at=ctx.now, odds_source=src)
    lg.save_ledger(led, ctx.ledger_path)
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
    return {"mode": "full_slate", "wave_id": wave["wave_id"], "games": len(wave_ids), "offers": int(len(offers)),
            "gate": gate["status"], "guarded": [g for g in guards.loc[guards["guarded"], "event_id"]],
            "questionable": [w for ws in guards["warnings"] for w in ws],
            "staked": int(len(staked)), "stake_total": round(float(staked["stake"].sum()), 2),
            "parlays": int(len(tickets)), "ledger_new": n_new, "ledger_dup": n_dup,
            "props_skipped_guarded": sorted(pre_guarded & set(wave_ids)),
            "slate_room_pct": round(room, 4), "sample": not live, "html": str(html_path),
            "credits_remaining": meta.get("credits_remaining"), "dropped_books": meta.get("dropped_books"),
            "unmatched_players": len(meta.get("unmatched_players") or []), "feed_errors": feed.errors}


def run_closing_snapshot(ctx: RunContext, games: pd.DataFrame, wave: dict) -> dict:
    wave_ids = [str(e) for e in wave["event_ids"]]
    led = lg.load_ledger(ctx.ledger_path)
    open_ids = set(led.loc[led["status"].isin(["open", "closed"]) & led["event_id"].astype(str).isin(wave_ids),
                           "event_id"].astype(str)) if len(led) else set()
    if not open_ids:
        return {"mode": "closing_snapshot", "wave_id": wave["wave_id"], "closed": 0, "no_quote": 0,
                "note": "no open ledger entries in this wave; no odds pulled"}
    snap = _odds_snapshot(ctx, games, wave["wave_id"], "closing_snapshot",
                          sorted(set(led.loc[(led["market_type"] == "prop") & led["event_id"].isin(open_ids),
                                             "event_id"])))
    offers, meta = oa.parse_snapshot(snap, games, player_names=led["player"].dropna().unique())
    led, n_ok, n_miss = lg.close_entries(led, offers, event_ids=open_ids, now=ctx.now, cfg=ctx.cfg,
                                         sigma=_team_sigma(ctx))
    lg.save_ledger(led, ctx.ledger_path)
    html = _rerender_clv(ctx, led)
    w = led[led["event_id"].isin(open_ids) & led["clv_prob"].notna()]
    return {"mode": "closing_snapshot", "wave_id": wave["wave_id"], "closed": n_ok, "no_quote": n_miss,
            "mean_clv_prob": round(float(pd.to_numeric(w["clv_prob"]).mean()), 4) if len(w) else None,
            "methods": led.loc[led["event_id"].isin(open_ids), "close_method"].value_counts().to_dict(),
            "credits_remaining": meta.get("credits_remaining"), "html": str(html) if html else None}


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
    todo = sorted(set(led.loc[(led["status"] != "graded") & led["event_id"].astype(str).isin(wave_ids),
                              "event_id"].astype(str))) if len(led) else []
    finals = fetch_finals(todo, games, fixture_dir=ctx.fixtures, client=ctx.espn_client) if todo else {}
    led, n = lg.grade_entries(led, finals, now=ctx.now)
    lg.save_ledger(led, ctx.ledger_path)
    html = _rerender_clv(ctx, led)
    w = led[led["event_id"].astype(str).isin(wave_ids) & (led["status"] == "graded")]
    pending = [e for e in todo if not (finals.get(e) or {}).get("completed")]
    return {"mode": "grade_clv", "wave_id": wave["wave_id"], "graded": n,
            "grades": w["grade"].value_counts().to_dict(), "not_final": pending,
            "mean_clv_prob": round(float(pd.to_numeric(w["clv_prob"], errors="coerce").mean()), 4)
            if len(w) and pd.to_numeric(w["clv_prob"], errors="coerce").notna().any() else None,
            "live_counts": lg.ledger_counts(led), "html": str(html) if html else None}


RUNNERS = {"full_slate": run_full_slate, "closing_snapshot": run_closing_snapshot, "grade_clv": run_grade_clv}


def dispatch(ctx: RunContext, mode: str, wave_id: str | None = None, *, games: pd.DataFrame | None = None) -> list[dict]:
    """Run ``mode`` for one wave (or every due wave when ``mode == 'auto'`` / no wave given)."""
    games = games if games is not None else fetch_schedule(ctx.day, fixture_dir=ctx.fixtures, client=ctx.espn_client)
    if games.empty:
        return [{"status": "skipped", "note": f"no games on {ctx.day.date()}"}]
    games, waves = group_waves(games)
    if mode == "auto":
        todo = due_runs(waves, ctx.now)
    elif wave_id:
        if wave_id not in set(waves["wave_id"]):
            raise ValueError(f"{wave_id} not on {ctx.day.date()}; waves: {list(waves['wave_id'])}")
        todo = [(wave_id, mode)]
    else:
        todo = [(w, m) for w, m in due_runs(waves, ctx.now, modes=(mode,))]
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
            wave = waves.set_index("wave_id").loc[wid].to_dict() | {"wave_id": wid}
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
                       summary={k: v for k, v in res.items() if k not in ("html",)})
            results.append(res)
    return results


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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="NBA wave scheduler: full_slate / closing_snapshot / grade_clv")
    ap.add_argument("--date", default=None, help="slate date (ET), default today ET")
    ap.add_argument("--mode", choices=MODES + ("auto",), default="auto")
    ap.add_argument("--wave", default=None, help="wave id, e.g. wave_1900 (default: whichever is due)")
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
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    now = pd.Timestamp(args.now) if args.now else pd.Timestamp.now(tz="UTC")
    now = (now.tz_localize("UTC") if now.tzinfo is None else now).to_pydatetime()
    day = pd.Timestamp(args.date) if args.date else pd.Timestamp(pd.Timestamp(now).tz_convert(ET).date())
    if args.mock_odds is None and args.fixtures is not None and not args.list:
        logger.warning("--fixtures without --mock-odds: odds will be pulled live")
    ctx = RunContext(day=day.normalize(), now=now, mock_odds=args.mock_odds, fixtures=args.fixtures,
                     ledger_path=args.ledger, state_path=args.state,
                     payload_path=Path(args.state).parent / PAYLOAD_PATH.name, dist_dir=args.dist, n_sims=args.n_sims,
                     force=args.force)
    games = fetch_schedule(ctx.day, fixture_dir=ctx.fixtures)
    if args.list:
        g, w = group_waves(games)
        _print_waves(ctx.day, g, w)
        return 0
    for r in dispatch(ctx, args.mode, args.wave, games=games):
        print(json.dumps(r, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
