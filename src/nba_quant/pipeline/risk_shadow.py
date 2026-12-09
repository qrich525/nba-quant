"""Shadow auto-betting risk simulator: ``data/state/risk_shadow_ledger.json``.

Shadow only. Nothing here changes a ``stake``, ``MAX_SLATE_EXPOSURE`` (1.0 during
the CLV calibration phase), the 1.5% single-bet cap, or any prop exported to
Prop Tracker. Every staked Core Quant pick (``stake > 0`` in
``predictions_ledger.jsonl``) is re-evaluated against the guardrails a future
auto-better would run, and the result is tracked as a parallel bankroll.

At ``full_slate`` (:func:`evaluate_wave`), this wave's new picks, highest EV edge first:

1. **Drawdown regime** (from the settled shadow bankroll):
   ``NORMAL`` (drawdown < 8%) 1.0x; ``THROTTLED`` (8% to 15%) 0.5x and the pick needs
   ``min_edge + 1.0%`` (else ``throttle_min_edge``); ``PAUSED`` (>= 15%) 0.0x,
   ``blocked_reason = "drawdown_circuit_breaker"``. A pause resumes at 0.5x
   (``THROTTLED``) once simulated equity is back within 10% of ``peak_equity``.
2. **Correlation / concentration caps** per ``slate_date`` (picks from earlier waves
   that the shadow already took count first): 1 bet per player (``player_cap``),
   2 per game (``game_cap``), 2 per team in the same OVER / UNDER direction
   (``team_direction_cap``).
3. **Sizing**: 0.50x the Core Quant stake (quarter Kelly, 0.75% single-bet ceiling)
   times the regime multiplier, held to ``CALIBRATED_SLATE_EXPOSURE`` (15%) of
   bankroll across every wave of the date. The pick that crosses the ceiling is
   trimmed; the rest are ``slate_cap``.

While ``PAUSED`` a blocked pick is paper-traded at the stake it would get on
resume (``risk_shadow_paper_stake``) so simulated equity can recover. Paper P&L
moves ``current_equity`` / ``peak_equity`` / drawdown (the circuit breaker's
recovery signal) but is kept apart as ``paper_pnl`` and never counts as a pick
taken or toward ROI.

At ``grade_clv`` (:func:`settle`), graded picks settle in grading order: the shadow
bankroll (start 1000.0) and an uncapped Core Quant bankroll at the real stakes are
both updated, the regime steps after each settled pick, and :func:`comparison_line`
gives the one-line Uncapped vs Risk-Guarded summary.
"""

from __future__ import annotations

import json
import math
import os
from datetime import datetime
from pathlib import Path

import pandas as pd

from nba_quant import DATA_DIR
from nba_quant.pricing.ontario_pricer import CALIBRATED_SLATE_EXPOSURE, PricingConfig

RISK_SHADOW_NAME = "risk_shadow_ledger.json"
RISK_SHADOW_PATH = DATA_DIR / "state" / RISK_SHADOW_NAME
VERSION = 1

START_EQUITY = 1000.0
KELLY_SCALE = 0.50                  # 0.25x Kelly main stake -> quarter-Kelly-of-that shadow sizing
SINGLE_BET_CAP = 0.0075             # 0.75% of bankroll
MAX_PER_PLAYER = 1
MAX_PER_GAME = 2
MAX_PER_TEAM_DIRECTION = 2
YELLOW_DD = 0.08
RED_DD = 0.15
RESUME_DD = 0.10
THROTTLE_MULT = 0.5
THROTTLE_EXTRA_EDGE = 0.01

NORMAL, THROTTLED, PAUSED = "NORMAL", "THROTTLED", "PAUSED"
REGIME_MULT = {NORMAL: 1.0, THROTTLED: THROTTLE_MULT, PAUSED: 0.0}
PLAYER_CAP, GAME_CAP, TEAM_DIR_CAP = "player_cap", "game_cap", "team_direction_cap"
SLATE_CAP, BREAKER, THROTTLE_EDGE = "slate_cap", "drawdown_circuit_breaker", "throttle_min_edge"

# optional metadata written onto predictions_ledger.jsonl entries (not part of the Prop Tracker payload)
LEDGER_FIELDS = ("risk_shadow_eligible", "risk_shadow_stake", "risk_shadow_blocked_reason", "risk_shadow_regime")
WIN, LOSS, PUSH, VOID = "WIN", "LOSS", "PUSH", "VOID"


# --------------------------------------------------------------------------- #
# State
# --------------------------------------------------------------------------- #
def _book(equity: float = START_EQUITY) -> dict:
    return {"equity": equity, "peak": equity, "max_drawdown_pct": 0.0, "pnl": 0.0, "risked": 0.0, "n": 0}


def empty_state(start_equity: float = START_EQUITY) -> dict:
    return {"version": VERSION, "start_equity": start_equity, "peak_equity": start_equity,
            "current_equity": start_equity, "drawdown_pct": 0.0, "max_drawdown_pct": 0.0, "regime": NORMAL,
            "pnl": 0.0, "paper_pnl": 0.0, "risked": 0.0, "roi": None, "n_taken": 0, "n_settled": 0,
            "uncapped": _book(start_equity), "updated_at": None, "picks": {}}


def load_state(path: Path = RISK_SHADOW_PATH) -> dict:
    p = Path(path)
    if not p.exists():
        return empty_state()
    st = json.loads(p.read_text(encoding="utf-8"))
    base = empty_state(float(st.get("start_equity", START_EQUITY)))
    base.update(st)
    base.setdefault("picks", {})
    return base


def save_state(state: dict, path: Path = RISK_SHADOW_PATH) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(state, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(tmp, p)
    return p


# --------------------------------------------------------------------------- #
# Drawdown regime
# --------------------------------------------------------------------------- #
def drawdown(peak: float, equity: float) -> float:
    return max(0.0, (peak - equity) / peak) if peak > 0 else 0.0


def next_regime(prev: str, dd: float) -> str:
    """Regime after a drawdown reading. A pause holds until simulated equity is back within
    ``RESUME_DD`` of the peak, then resumes at 0.5x (``THROTTLED``)."""
    if prev == PAUSED:
        return THROTTLED if dd <= RESUME_DD + 1e-12 else PAUSED
    if dd >= RED_DD - 1e-12:
        return PAUSED
    if dd >= YELLOW_DD - 1e-12:
        return THROTTLED
    return NORMAL


# --------------------------------------------------------------------------- #
# full_slate: evaluate a wave
# --------------------------------------------------------------------------- #
def _f(v, default=0.0) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def _s(v) -> str:
    return "" if v is None or (isinstance(v, float) and math.isnan(v)) else str(v)


def _direction(market: str, selection: str) -> str | None:
    sel = selection.lower()
    if market == "totals" or sel not in ("over", "under"):
        return None
    return sel.upper()


def evaluate_wave(state: dict, entries: pd.DataFrame, *, cfg: PricingConfig = PricingConfig(),
                  slate_exposure: float = CALIBRATED_SLATE_EXPOSURE) -> dict[str, dict]:
    """Shadow evaluation of this wave's Core Quant picks (``stake > 0``) not already in ``state``.

    ``entries`` are predictions-ledger rows. Picks from earlier waves of the same slate date
    that the shadow took (or paper-took while paused) count against the caps first; this
    wave's picks are ranked by EV edge, highest first. Returns ``{entry_id: evaluation}``
    and adds each evaluation to ``state["picks"]``. Never changes ``entries``."""
    if entries is None or not len(entries):
        return {}
    have = state.setdefault("picks", {})
    rows = [r for r in entries.to_dict(orient="records")
            if _f(r.get("stake")) > 0 and _s(r.get("entry_id")) and _s(r.get("entry_id")) not in have]
    if not rows:
        return {}
    regime = state.get("regime", NORMAL)
    sizing_regime = THROTTLED if regime == PAUSED else regime        # paper-trade at the resume size
    mult = KELLY_SCALE * REGIME_MULT[sizing_regime]
    single_cap = SINGLE_BET_CAP * cfg.bankroll
    out: dict[str, dict] = {}
    for date in sorted({_s(r.get("slate_date")) for r in rows}):
        prior = [p for p in have.values() if p.get("slate_date") == date
                 and (_f(p.get("risk_shadow_stake")) > 0 or _f(p.get("risk_shadow_paper_stake")) > 0)]
        players = {}
        games = {}
        team_dir = {}
        used = 0.0
        for p in prior:
            if p.get("player"):
                players[p["player"].lower()] = players.get(p["player"].lower(), 0) + 1
            games[p["event_id"]] = games.get(p["event_id"], 0) + 1
            d = _direction(p.get("market", ""), p.get("selection", ""))
            if d and p.get("team"):
                team_dir[(p["team"], d)] = team_dir.get((p["team"], d), 0) + 1
            used += _f(p.get("risk_shadow_stake")) + _f(p.get("risk_shadow_paper_stake"))
        room = round(slate_exposure * cfg.bankroll - used, 2)
        todo = sorted((r for r in rows if _s(r.get("slate_date")) == date),
                      key=lambda r: (-_f(r.get("edge"), -1e9), _s(r.get("entry_id"))))
        for r in todo:
            eid = _s(r["entry_id"])
            player, team, ev = _s(r.get("player")), _s(r.get("team")), _s(r.get("event_id"))
            market, sel = _s(r.get("market")), _s(r.get("selection"))
            d = _direction(market, sel)
            stake = 0.0
            reason = None
            if sizing_regime == THROTTLED and _f(r.get("edge"), -1e9) < \
                    cfg.min_edge(market, sel) + THROTTLE_EXTRA_EDGE - 1e-9:
                reason = THROTTLE_EDGE
            elif player and players.get(player.lower(), 0) >= MAX_PER_PLAYER:
                reason = PLAYER_CAP
            elif games.get(ev, 0) >= MAX_PER_GAME:
                reason = GAME_CAP
            elif d and team and team_dir.get((team, d), 0) >= MAX_PER_TEAM_DIRECTION:
                reason = TEAM_DIR_CAP
            else:
                want = math.floor(min(_f(r.get("stake")) * mult, single_cap) * 100 + 1e-9) / 100
                stake = round(min(want, max(room, 0.0)), 2)
                if stake <= 0:
                    stake, reason = 0.0, SLATE_CAP
            if stake > 0:
                room = round(room - stake, 2)
                if player:
                    players[player.lower()] = players.get(player.lower(), 0) + 1
                games[ev] = games.get(ev, 0) + 1
                if d and team:
                    team_dir[(team, d)] = team_dir.get((team, d), 0) + 1
            paper = 0.0
            if regime == PAUSED:
                paper, stake, reason = stake, 0.0, BREAKER
            ev_row = {
                "risk_shadow_eligible": stake > 0, "risk_shadow_stake": stake,
                "risk_shadow_blocked_reason": reason, "risk_shadow_regime": regime,
                "risk_shadow_paper_stake": paper, "entry_id": eid, "slate_date": date,
                "wave_id": _s(r.get("wave_id")), "event_id": ev, "game_label": _s(r.get("game_label")),
                "market": market, "player": player, "team": team, "selection": sel, "line": r.get("line"),
                "edge": _f(r.get("edge"), None), "entry_decimal": _f(r.get("entry_decimal"), None),
                "main_stake": round(_f(r.get("stake")), 2), "placed_at": _s(r.get("placed_at")),
                "settled": False, "grade": None, "main_pnl": None, "shadow_pnl": None, "paper_pnl": None,
                "equity_after": None, "regime_after": None, "settled_at": None}
            have[eid] = ev_row
            out[eid] = ev_row
    return out


def annotate_ledger(ledger: pd.DataFrame, evals: dict[str, dict]) -> pd.DataFrame:
    """Copy the four ``risk_shadow_*`` fields onto matching ledger entries as optional metadata.
    ``stake`` and every other column are left exactly as they were."""
    if ledger is None or ledger.empty or not evals:
        return ledger
    led = ledger.copy()
    ids = led["entry_id"].astype(str)
    for c in LEDGER_FIELDS:
        if c not in led:
            led[c] = None
        led[c] = led[c].astype(object)
    for i, eid in ids.items():
        e = evals.get(eid)
        if e is not None:
            for c in LEDGER_FIELDS:
                led.at[i, c] = e[c]
    return led


def wave_summary(evals: dict[str, dict], state: dict) -> dict:
    vals = list(evals.values())
    blocked: dict[str, int] = {}
    for e in vals:
        if e["risk_shadow_blocked_reason"]:
            blocked[e["risk_shadow_blocked_reason"]] = blocked.get(e["risk_shadow_blocked_reason"], 0) + 1
    return {"evaluated": len(vals), "taken": sum(e["risk_shadow_eligible"] for e in vals),
            "shadow_stake": round(sum(e["risk_shadow_stake"] for e in vals), 2),
            "main_stake": round(sum(e["main_stake"] for e in vals), 2), "blocked": blocked,
            "regime": state.get("regime"), "drawdown_pct": state.get("drawdown_pct")}


# --------------------------------------------------------------------------- #
# grade_clv: settle
# --------------------------------------------------------------------------- #
def pnl(grade: str, stake: float, decimal) -> float:
    if grade == WIN:
        return round(stake * (_f(decimal, 1.0) - 1.0), 2)
    if grade == LOSS:
        return -round(stake, 2)
    return 0.0


def _risked(grade: str, stake: float) -> float:
    return 0.0 if grade == VOID else stake


def _step_book(book: dict, delta: float, stake: float, grade: str, *, count: bool = True) -> None:
    book["equity"] = round(book["equity"] + delta, 2)
    book["peak"] = max(book["peak"], book["equity"])
    book["max_drawdown_pct"] = round(max(book["max_drawdown_pct"], drawdown(book["peak"], book["equity"])), 6)
    if count:
        book["pnl"] = round(book["pnl"] + delta, 2)
        book["risked"] = round(book["risked"] + _risked(grade, stake), 2)
        book["n"] += 1


def settle(state: dict, ledger: pd.DataFrame, *, now: datetime) -> int:
    """Settle every unsettled shadow pick whose ledger entry is graded. Returns the count."""
    picks = state.get("picks") or {}
    if ledger is None or ledger.empty or not picks:
        return 0
    g = ledger[ledger["status"].astype(str) == "graded"]
    graded = {str(r["entry_id"]): r for r in g.to_dict(orient="records")}
    todo = [p for eid, p in picks.items() if not p.get("settled") and eid in graded]
    todo.sort(key=lambda p: (_s(graded[p["entry_id"]].get("graded_at")), p.get("placed_at") or "",
                             -_f(p.get("edge"), -1e9), p["entry_id"]))
    shadow = {"equity": state["current_equity"], "peak": state["peak_equity"],
              "max_drawdown_pct": state["max_drawdown_pct"], "pnl": state["pnl"], "risked": state["risked"],
              "n": state["n_taken"]}
    unc = state.setdefault("uncapped", _book(state.get("start_equity", START_EQUITY)))
    regime = state.get("regime", NORMAL)
    for p in todo:
        r = graded[p["entry_id"]]
        grade = _s(r.get("grade"))
        dec = r.get("entry_decimal") if r.get("entry_decimal") is not None else p.get("entry_decimal")
        main = _f(p.get("main_stake"))
        p["main_pnl"] = pnl(grade, main, dec)
        _step_book(unc, p["main_pnl"], main, grade)
        st, paper = _f(p.get("risk_shadow_stake")), _f(p.get("risk_shadow_paper_stake"))
        if st > 0:
            p["shadow_pnl"] = pnl(grade, st, dec)
            _step_book(shadow, p["shadow_pnl"], st, grade)
        elif paper > 0:
            p["paper_pnl"] = pnl(grade, paper, dec)
            _step_book(shadow, p["paper_pnl"], paper, grade, count=False)
            state["paper_pnl"] = round(state.get("paper_pnl", 0.0) + p["paper_pnl"], 2)
        if st > 0 or paper > 0:
            regime = next_regime(regime, drawdown(shadow["peak"], shadow["equity"]))
        p.update(settled=True, grade=grade, equity_after=shadow["equity"], regime_after=regime,
                 settled_at=pd.Timestamp(now).isoformat())
    state.update(current_equity=shadow["equity"], peak_equity=shadow["peak"],
                 drawdown_pct=round(drawdown(shadow["peak"], shadow["equity"]), 6),
                 max_drawdown_pct=shadow["max_drawdown_pct"], pnl=shadow["pnl"], risked=shadow["risked"],
                 n_taken=shadow["n"], roi=round(shadow["pnl"] / shadow["risked"], 6) if shadow["risked"] else None,
                 regime=regime, n_settled=int(state.get("n_settled", 0)) + len(todo),
                 updated_at=pd.Timestamp(now).isoformat())
    return len(todo)


def comparison(state: dict) -> dict:
    unc = state.get("uncapped") or _book()
    return {"uncapped": {"picks": unc["n"], "roi": round(unc["pnl"] / unc["risked"], 4) if unc["risked"] else None,
                         "max_drawdown_pct": round(unc["max_drawdown_pct"], 4), "equity": unc["equity"]},
            "shadow": {"picks": state.get("n_taken", 0), "roi": None if state.get("roi") is None
                       else round(state["roi"], 4), "max_drawdown_pct": round(state.get("max_drawdown_pct", 0.0), 4),
                       "equity": state.get("current_equity"), "paper_pnl": state.get("paper_pnl", 0.0)},
            "regime": state.get("regime"), "drawdown_pct": round(state.get("drawdown_pct", 0.0), 4)}


def _pct(v) -> str:
    return "n/a" if v is None else f"{v:+.1%}"


def comparison_line(state: dict) -> str:
    c = comparison(state)
    u, s = c["uncapped"], c["shadow"]
    return (f"Uncapped Core Quant: {u['picks']} picks, ROI {_pct(u['roi'])}, max DD {u['max_drawdown_pct']:.1%} | "
            f"Risk-Guarded Shadow: {s['picks']} picks, ROI {_pct(s['roi'])}, max DD {s['max_drawdown_pct']:.1%} "
            f"({c['regime']}, DD {c['drawdown_pct']:.1%})")
