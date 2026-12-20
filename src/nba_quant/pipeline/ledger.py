"""Predictions ledger: entry odds at ``full_slate``, true pre-tipoff closing odds at
``tipoff_close`` (one snapshot per tip time, T-15m .. T-5m), results and realized CLV
at ``grade_clv``.

Stored as JSON lines at ``data/ledger/predictions_ledger.jsonl`` (one staked
single per line; rewritten atomically). Each entry has a stable ``entry_id``
(slate date, event, market, player, selection, line), so a forced re-run of
``full_slate`` never logs the same bet twice and never overwrites the entry
price that was actually available.

CLV (per the Phase 4 spec)::

    clv_prob = close_novig_p - entry_novig_p      # no-vig probability points at the entry line
    clv_pct  = entry_decimal * close_novig_p - 1  # EV of the ticket at the closing fair price (Phase 3)

The closing benchmark follows Phase 3: Pinnacle's no-vig price when Pinnacle
quotes the entry line, else the median no-vig price of 2+ Ontario books, else
a single Ontario book (flagged). When the line has moved and nobody quotes the
entry line any more, the closing fair price at the new market line is moved
to the entry line with a normal approximation (``close_method =
"line_shift_normal"``; sigma from the Phase 2 team model for spreads / totals,
``~1.1 * sqrt(line)`` for props).

Closing snapshot: ``close_kind = "tipoff"`` marks a close taken in the final
pre-tipoff window (``close_mins_to_tip`` minutes before that game's tip);
``"provisional"`` marks the older wave-level ``closing_snapshot`` close
(~T-20m of the wave's first tip), which a tipoff close always replaces and
never the other way round. A later snapshot with no quote never wipes an
earlier close.

Risk Gate holds: actionable props the pricer would have staked but the Risk
Gate held at $0.00 (``⚠️ ROLE UNCONFIRMED``, OVER on ``⬇️ DEMOTED``, UNDER on
``⬆️ PROMOTED``) are logged with ``stake = 0``, ``status = "HELD"``,
``gate_reason`` and the pre-gate ``theoretical_stake``. They are graded like
any pick (their ``status`` stays ``HELD``; ``graded_at`` marks them done) and get
CLV whenever their game's props are pulled anyway, but they are never live
bets: :func:`live_entries` drops them, so live ROI, win rate, CLV tab and
counts only ever see staked picks. Picks blocked by the risk shadow
simulator's correlation caps stay live (the shadow never changes a stake);
they only get ``gate_reason = "SHADOW <cap>"`` for the same audit.

Game-line shadow: unless ``PricingConfig.mainline_live``, every game line
(h2h / spreads / totals) the pricer would have staked is logged the same way,
``stake = 0`` / ``status = "HELD"`` with ``gate_reason = "GAME LINE SHADOW"`` and
the pre-shadow stake as ``theoretical_stake``. It is closed (CLV) and graded
like a held prop, so Brier / CLV data keeps coming, but never counts as live.

Grading: moneyline / spread / total from the final score, props from the
player's box-score line (``PRA = PTS + REB + AST``, ``FG3M`` for threes). A
prop on a player who did not play is ``VOID`` (refunded, result 0.5), as
Ontario books settle it.

Parlay tickets (Phase 3 ``build_parlays`` output with a stake) are tracked
in ``data/ledger/parlays_ledger.jsonl``: logged at ``full_slate``, graded at
``grade_clv`` once every leg is final. Any losing leg loses the ticket; a
pushed / voided leg drops out (the ticket pays the remaining legs); a ticket
whose every leg pushes or voids is ``VOID`` (refunded).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from nba_quant import DATA_DIR
from nba_quant.pricing.ontario_pricer import (MARKET_SELECTIONS, ON_BOOKS, PROP_MARKET_STAT, SHARP_BOOK,
                                              PricingConfig, _market_line, _same_line, american_to_decimal,
                                              consensus_benchmark)
from nba_quant.pricing.risk_gate import norm_name
from nba_quant.models.prop_model import COMBO_STATS

LEDGER_DIR = DATA_DIR / "ledger"
LEDGER_PATH = LEDGER_DIR / "predictions_ledger.jsonl"
PARLAY_LEDGER_PATH = LEDGER_DIR / "parlays_ledger.jsonl"
LIVE_CLV_MIN_GRADED = 10           # below this the CLV tab keeps the Phase 3 demo ledger

ENTRY_COLS = ["entry_id", "slate_date", "wave_id", "placed_at", "event_id", "game_label", "market", "market_type",
              "player", "team", "selection", "line", "book", "entry_american", "entry_decimal", "entry_novig_p",
              "entry_novig_source", "model_p_raw", "model_p", "edge", "stake", "odds_source", "status",
              "confluence_score", "confluence_tier", "confluence_checks", "role_status",
              "gate_reason", "theoretical_stake",
              "close_at", "close_kind", "close_mins_to_tip", "close_line", "close_novig_p", "close_novig_source", "close_method", "close_best_american",
              "clv_prob", "clv_pct", "result", "grade", "actual", "final_score", "graded_at"]
DEFAULT_SIGMA = {"spreads": 12.0, "totals": 17.0}
WIN, LOSS, PUSH, VOID = "WIN", "LOSS", "PUSH", "VOID"
RESULT = {WIN: 1.0, LOSS: 0.0, PUSH: 0.5, VOID: 0.5}
HELD = "HELD"
GATE_ROLE_UNCONFIRMED, GATE_DEMOTED, GATE_PROMOTED = "ROLE UNCONFIRMED", "DEMOTED", "PROMOTED"
GATE_MAINLINE_SHADOW = "GAME LINE SHADOW"
SHADOW_GATE_CAPS = ("player_cap", "game_cap", "team_direction_cap")
CLOSE_TIPOFF, CLOSE_PROVISIONAL = "tipoff", "provisional"


def is_mainline_shadow(ledger: pd.DataFrame) -> pd.Series:
    """True for $0 game-line shadow rows (HELD, ``gate_reason = "GAME LINE SHADOW"``)."""
    if ledger is None or not len(ledger) or "gate_reason" not in ledger:
        return pd.Series(False, index=getattr(ledger, "index", None), dtype=bool)
    return is_held(ledger) & ledger["gate_reason"].astype(str).eq(GATE_MAINLINE_SHADOW)


def is_held(ledger: pd.DataFrame) -> pd.Series:
    """True for Risk-Gate HELD rows (``status == "HELD"``): never a live bet."""
    if ledger is None or not len(ledger) or "status" not in ledger:
        return pd.Series(False, index=getattr(ledger, "index", None), dtype=bool)
    return ledger["status"].astype(str).eq(HELD)


def live_entries(ledger: pd.DataFrame) -> pd.DataFrame:
    """Staked picks only (HELD rows dropped): the base for live ROI / win rate / CLV."""
    if ledger is None or ledger.empty:
        return ledger
    return ledger[~is_held(ledger)]


# --------------------------------------------------------------------------- #
# Storage
# --------------------------------------------------------------------------- #
def entry_id(slate_date, event_id, market, player, selection, line) -> str:
    ln = "" if line is None or (isinstance(line, float) and math.isnan(line)) else f"{float(line):g}"
    raw = "|".join([str(slate_date), str(event_id), str(market), norm_name(player or ""), str(selection), ln])
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def pick_ident(slate_date, event_id, market, player, selection) -> str:
    """A pick whatever its line: ``morning_slate`` and ``pretip_delta`` never log the same pick twice."""
    return "|".join([str(slate_date), str(event_id), str(market), norm_name(player or ""), str(selection).lower()])


def logged_picks(ledger: pd.DataFrame, slate_date: str, *, live_only: bool = False) -> set[str]:
    """``pick_ident`` of every row already logged for ``slate_date`` (staked only with ``live_only``)."""
    if ledger is None or not len(ledger):
        return set()
    led = live_entries(ledger) if live_only else ledger
    led = led[led["slate_date"].astype(str) == str(slate_date)]
    return {pick_ident(r["slate_date"], r["event_id"], r["market"], r.get("player"), r["selection"])
            for r in led.to_dict(orient="records")}


def empty_ledger() -> pd.DataFrame:
    return pd.DataFrame(columns=ENTRY_COLS)


def load_ledger(path: Path = LEDGER_PATH) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        return empty_ledger()
    rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    df = pd.DataFrame(rows)
    for c in ENTRY_COLS:
        if c not in df:
            df[c] = None
    return df[ENTRY_COLS + [c for c in df.columns if c not in ENTRY_COLS]]


def _jsonable(v):
    if v is None:
        return None
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v) if math.isfinite(float(v)) else None
    if isinstance(v, (pd.Timestamp, datetime)):
        return pd.Timestamp(v).isoformat()
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return v


def _checks_jsonable(checks):
    """Confluence checks as plain JSON (list of dicts with native types), or None."""
    if checks is None or isinstance(checks, (float, str)):
        return None
    try:
        return [{k: _jsonable(v) for k, v in dict(c).items()} for c in list(checks)]
    except (TypeError, ValueError):
        return None


def save_ledger(df: pd.DataFrame, path: Path = LEDGER_PATH) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for rec in df.to_dict(orient="records"):
            fh.write(json.dumps({k: _jsonable(v) for k, v in rec.items()}, ensure_ascii=False) + "\n")
    os.replace(tmp, p)
    return p


# --------------------------------------------------------------------------- #
# full_slate: log entries
# --------------------------------------------------------------------------- #
def committed_stake(ledger: pd.DataFrame, slate_date: str, exclude_wave: str | None = None) -> float:
    if ledger is None or ledger.empty:
        return 0.0
    m = ledger["slate_date"].astype(str) == str(slate_date)
    if exclude_wave is not None:
        m &= ledger["wave_id"].astype(str) != str(exclude_wave)
    return float(pd.to_numeric(ledger.loc[m, "stake"], errors="coerce").fillna(0).sum())


def log_entries(ledger: pd.DataFrame, priced: pd.DataFrame, *, slate_date: str, wave_id: str,
                event_ids, placed_at: datetime, odds_source: str) -> tuple[pd.DataFrame, int, int]:
    """Append every staked single in ``event_ids``. Returns (ledger, n_new, n_already_logged).

    A pick already staked for the date at any line counts as logged (one bet per pick). A HELD row
    with the same ``entry_id`` (held earlier, staked now) is turned into the staked entry."""
    ledger = empty_ledger() if ledger is None else ledger
    have = set(ledger["entry_id"].astype(str)) if len(ledger) else set()
    picks = logged_picks(ledger, slate_date, live_only=True)
    ev = set(map(str, event_ids))
    new, dup = [], 0
    staked = priced[(pd.to_numeric(priced["stake"], errors="coerce") > 0) & priced["event_id"].astype(str).isin(ev)] \
        if len(priced) else priced
    for r in staked.to_dict(orient="records"):
        eid = entry_id(slate_date, r["event_id"], r["market"], r.get("player"), r["selection"], r.get("line"))
        pk = pick_ident(slate_date, r["event_id"], r["market"], r.get("player"), r["selection"])
        if pk in picks:
            dup += 1
            continue
        picks.add(pk)
        row = _entry_row(r, eid, slate_date=slate_date, wave_id=wave_id, placed_at=placed_at,
                         odds_source=odds_source)
        if eid in have:                                # a HELD row of the same line: now a live bet
            i = ledger.index[ledger["entry_id"].astype(str) == eid]
            ledger = ledger.drop(index=i).reset_index(drop=True)
        have.add(eid)
        new.append(row)
    return _append(ledger, new), len(new), dup


def _entry_row(r: dict, eid: str, *, slate_date, wave_id, placed_at, odds_source) -> dict:
    return {
        "entry_id": eid, "slate_date": str(slate_date), "wave_id": wave_id,
        "placed_at": pd.Timestamp(placed_at).isoformat(), "event_id": str(r["event_id"]),
        "game_label": r.get("game_label") or "", "market": r["market"], "market_type": r.get("market_type"),
        "player": r.get("player") or "", "team": r.get("team") or "", "selection": r["selection"],
        "line": _jsonable(r.get("line")), "book": r.get("best_book"),
        "entry_american": _jsonable(r.get("best_american")), "entry_decimal": _jsonable(r.get("best_decimal")),
        "entry_novig_p": _jsonable(r.get("novig_p")), "entry_novig_source": r.get("novig_source"),
        "model_p_raw": _jsonable(r.get("model_p_raw")), "model_p": _jsonable(r.get("model_p")),
        "edge": _jsonable(r.get("edge")), "stake": _jsonable(r.get("stake")), "odds_source": odds_source,
        "status": "open",
        # confluence gate + role badge at entry, so CLV / ROI can be sliced by tier and badge
        "confluence_score": _jsonable(r.get("confluence_score")),
        "confluence_tier": _jsonable(r.get("confluence_tier")),
        "confluence_checks": _checks_jsonable(r.get("confluence_checks")),
        "role_status": (_jsonable(r.get("role_status")) or "") if r.get("market_type") == "prop" else "",
    }


def _append(ledger: pd.DataFrame, new: list[dict]) -> pd.DataFrame:
    if not new:
        return ledger
    add = pd.DataFrame(new)
    for c in ENTRY_COLS:
        if c not in add:
            add[c] = None
    return add[ENTRY_COLS] if ledger.empty else pd.concat([ledger, add[ENTRY_COLS]], ignore_index=True)


def _role_block_label(checks) -> str | None:
    """``OVER on DEMOTED`` / ``UNDER on PROMOTED`` hard block from the confluence role pillar, if any."""
    if checks is None or isinstance(checks, (float, str)):
        return None
    try:
        items = list(checks)
    except TypeError:
        return None
    for c in items:
        c = dict(c) if not isinstance(c, dict) else c
        if c.get("key") == "role" and c.get("block"):
            lab = str(c.get("label") or "").upper()
            if "DEMOTED" in lab:
                return GATE_DEMOTED
            if "PROMOTED" in lab:
                return GATE_PROMOTED
    return None


def gate_hold_reason(r: dict) -> str | None:
    """Why the Risk Gate held this prop at $0.00 (ROLE UNCONFIRMED / DEMOTED / PROMOTED), else None."""
    from nba_quant.pricing.risk_gate import ROLE_HOLD_FLAG
    if r.get("market_type") != "prop":
        return None
    if bool(_jsonable(r.get("role_hold"))) or str(r.get("role_status") or "") == ROLE_HOLD_FLAG:
        return GATE_ROLE_UNCONFIRMED
    return _role_block_label(r.get("confluence_checks"))


def held_candidates(priced: pd.DataFrame) -> pd.DataFrame:
    """Actionable props the pricer would have staked that the Risk Gate held at $0.00, plus game
    lines staked at $0 as shadow picks (``mainline_shadow``; injury-guarded games left out).

    Adds ``gate_reason`` and ``theoretical_stake`` (the pre-gate stake, when known)."""
    if priced is None or priced.empty:
        return pd.DataFrame()
    parts = [x for x in (_prop_holds(priced), _mainline_shadow_holds(priced)) if len(x)]
    if not parts:
        return pd.DataFrame()
    return parts[0] if len(parts) == 1 else pd.concat(parts, ignore_index=True)


def _mainline_shadow_holds(priced: pd.DataFrame) -> pd.DataFrame:
    if "mainline_shadow" not in priced:
        return pd.DataFrame()
    m = priced[priced["mainline_shadow"].fillna(False).astype(bool)]
    if "guarded" in m:
        m = m[~m["guarded"].fillna(False).astype(bool)]
    if m.empty:
        return pd.DataFrame()
    m = m.copy()
    m["gate_reason"] = GATE_MAINLINE_SHADOW
    m["theoretical_stake"] = pd.to_numeric(m["stake_pre_shadow"], errors="coerce") \
        if "stake_pre_shadow" in m else np.nan
    return m


def _prop_holds(priced: pd.DataFrame) -> pd.DataFrame:
    p = priced[(priced.get("market_type") == "prop") & (pd.to_numeric(priced["stake"], errors="coerce").fillna(0) <= 0)]
    if "edge_flag" in p:
        from nba_quant.pricing.ontario_pricer import FLAG_OK
        p = p[p["edge_flag"].astype(str) == FLAG_OK]
    if "stake_pre_confluence" in p:
        p = p[pd.to_numeric(p["stake_pre_confluence"], errors="coerce").fillna(0) > 0]
    if "guarded" in p:                         # an injury-guarded game is the guard's $0, not a Risk-Gate hold
        p = p[~p["guarded"].fillna(False).astype(bool)]
    if p.empty:
        return pd.DataFrame()
    p = p.copy()
    p["gate_reason"] = [gate_hold_reason(r) for r in p.to_dict(orient="records")]
    p = p[p["gate_reason"].notna()]
    p["theoretical_stake"] = pd.to_numeric(p["stake_pre_confluence"], errors="coerce") \
        if "stake_pre_confluence" in p else np.nan
    return p


def log_held(ledger: pd.DataFrame, priced: pd.DataFrame, *, slate_date: str, wave_id: str,
             event_ids, placed_at: datetime, odds_source: str) -> tuple[pd.DataFrame, int]:
    """Append Risk-Gate held props and game-line shadow picks in ``event_ids`` as ``stake = 0`` /
    ``status = "HELD"`` rows (deduplicated by ``entry_id``). Returns (ledger, n_new)."""
    ledger = empty_ledger() if ledger is None else ledger
    held = held_candidates(priced)
    if held.empty:
        return ledger, 0
    held = held[held["event_id"].astype(str).isin(set(map(str, event_ids)))]
    have = set(ledger["entry_id"].astype(str)) if len(ledger) else set()
    picks = logged_picks(ledger, slate_date)
    new = []
    for r in held.to_dict(orient="records"):
        eid = entry_id(slate_date, r["event_id"], r["market"], r.get("player"), r["selection"], r.get("line"))
        pk = pick_ident(slate_date, r["event_id"], r["market"], r.get("player"), r["selection"])
        if eid in have or pk in picks:
            continue
        have.add(eid)
        picks.add(pk)
        row = _entry_row(r, eid, slate_date=slate_date, wave_id=wave_id, placed_at=placed_at,
                         odds_source=odds_source)
        row.update(stake=0.0, status=HELD, gate_reason=r["gate_reason"],
                   theoretical_stake=_jsonable(r.get("theoretical_stake")))
        new.append(row)
    return _append(ledger, new), len(new)


def tag_shadow_gate(ledger: pd.DataFrame, evals: dict[str, dict] | None) -> pd.DataFrame:
    """``gate_reason = "SHADOW <cap>"`` on live picks the risk shadow's correlation caps blocked.
    Stake and status are untouched (the shadow never changes a live stake)."""
    if ledger is None or ledger.empty or not evals:
        return ledger
    led = ledger.copy()
    led["gate_reason"] = led["gate_reason"].astype(object)
    for i, eid in led["entry_id"].astype(str).items():
        why = (evals.get(eid) or {}).get("risk_shadow_blocked_reason")
        if why in SHADOW_GATE_CAPS and not is_held(led.loc[[i]]).iloc[0]:
            led.at[i, "gate_reason"] = f"SHADOW {why}"
    return led


# --------------------------------------------------------------------------- #
# closing_snapshot
# --------------------------------------------------------------------------- #
def _first_sel(market: str) -> str:
    return MARKET_SELECTIONS[market][0]


def _threshold(market: str, line: float) -> float:
    """Value the underlying must exceed for the first selection (home / over) to win."""
    return -float(line) if market == "spreads" else float(line)


def shift_prob_normal(p_first_close: float, market: str, line_close: float, line_entry: float,
                      sigma: float) -> float:
    """First-selection fair probability at ``line_entry`` given its value at ``line_close``."""
    p = float(np.clip(p_first_close, 1e-4, 1 - 1e-4))
    t_c, t_e = _threshold(market, line_close), _threshold(market, line_entry)
    mu = t_c + sigma * norm.ppf(p)
    return float(norm.cdf((mu - t_e) / sigma))


def prop_sigma(line: float) -> float:
    return max(1.0, 1.1 * math.sqrt(max(float(line), 0.5)))


def closing_fair(offers: pd.DataFrame, event_id, market, player, line, selection, *,
                 cfg: PricingConfig = PricingConfig(), sigma: dict | None = None) -> dict:
    """Closing no-vig probability for one ledger selection at its entry line."""
    sigma = {**DEFAULT_SIGMA, **(sigma or {})}
    o = offers[(offers["event_id"].astype(str) == str(event_id)) & (offers["market"] == market)
               & (offers["player"].fillna("").map(norm_name) == norm_name(player or ""))]
    o = o[o["book"].isin(tuple(ON_BOOKS) + (SHARP_BOOK,))]
    out = {"close_novig_p": None, "close_novig_source": "none", "close_method": None, "close_line": None,
           "close_best_american": None}
    if o.empty:
        out["close_method"] = "no_close_quote"
        return out
    sels = MARKET_SELECTIONS[market]

    def bench(at):
        quotes: dict = {}
        for r in at.itertuples(index=False):
            quotes.setdefault(r.book, {})[r.selection] = float(r.american)
        return consensus_benchmark(quotes, sels, method=cfg.novig_method, min_books=cfg.min_consensus_books)

    at = o[[_same_line(x, line) for x in o["line"]]]
    if len(at):
        nv, src, _ = bench(at)
        if np.isfinite(nv.get(selection, np.nan)):
            best = at[(at["selection"] == selection) & at["book"].isin(ON_BOOKS)]
            out.update(close_novig_p=float(nv[selection]), close_novig_source=src, close_method="exact_line",
                       close_line=_jsonable(line),
                       close_best_american=int(best.loc[best["american"].map(american_to_decimal).idxmax(), "american"])
                       if len(best) else None)
            return out
    if market == "h2h":
        out["close_method"] = "no_close_quote"
        return out
    mline = _market_line(o)
    at = o[[_same_line(x, mline) for x in o["line"]]]
    nv, src, _ = bench(at)
    first = _first_sel(market)
    if not np.isfinite(nv.get(first, np.nan)):
        out["close_method"] = "no_close_quote"
        return out
    s = sigma.get(market) if market in ("spreads", "totals") else prop_sigma(line)
    p_first = shift_prob_normal(nv[first], market, mline, line, s)
    out.update(close_novig_p=p_first if selection == first else 1 - p_first, close_novig_source=src,
               close_method="line_shift_normal", close_line=float(mline))
    return out


def _has(v) -> bool:
    return v is not None and not (isinstance(v, float) and math.isnan(v))


def close_entries(ledger: pd.DataFrame, close_offers: pd.DataFrame, *, event_ids, now: datetime,
                  cfg: PricingConfig = PricingConfig(), sigma: dict | None = None,
                  kind: str = CLOSE_TIPOFF, tips: dict | None = None) -> tuple[pd.DataFrame, int, int]:
    """Fill closing no-vig probability and CLV for open entries in ``event_ids``.

    ``kind`` is ``"tipoff"`` (final pre-tipoff snapshot; replaces any earlier close) or
    ``"provisional"`` (never replaces a tipoff close). ``tips`` maps event id -> tip time
    for ``close_mins_to_tip``. A snapshot without a quote never wipes an earlier close.
    Ungraded HELD rows in these events are closed too (their status stays HELD).
    Returns (ledger, n_closed, n_without_quote) counted over live entries only."""
    if ledger is None or ledger.empty:
        return ledger, 0, 0
    led = ledger.copy()
    for c in ("close_kind", "close_mins_to_tip"):
        led[c] = led[c].astype(object) if c in led else None
    ev = set(map(str, event_ids))
    tips = {str(k): pd.Timestamp(v) for k, v in (tips or {}).items() if v is not None}
    now_ts = pd.Timestamp(now)
    now_ts = now_ts.tz_localize("UTC") if now_ts.tzinfo is None else now_ts
    n_ok = n_miss = 0
    for i, r in led.iterrows():
        held = r["status"] == HELD
        if str(r["event_id"]) not in ev or not (r["status"] in ("open", "closed") or (held and not _has(r.get("graded_at")))):
            continue
        if kind != CLOSE_TIPOFF and r.get("close_kind") == CLOSE_TIPOFF:
            continue                                   # a provisional pull never overrides the true close
        line = r["line"] if r["line"] is not None and not (isinstance(r["line"], float) and math.isnan(r["line"])) else np.nan
        cf = closing_fair(close_offers, r["event_id"], r["market"], r["player"], line, r["selection"],
                          cfg=cfg, sigma=sigma)
        if cf["close_novig_p"] is None:
            if not held:
                n_miss += 1
            if not _has(r.get("close_novig_p")):
                led.at[i, "close_method"] = cf["close_method"]
                led.at[i, "close_novig_source"] = cf["close_novig_source"]
            continue
        for k, v in cf.items():
            led.at[i, k] = v
        led.at[i, "close_at"] = now_ts.isoformat()
        led.at[i, "close_kind"] = kind
        tip = tips.get(str(r["event_id"]))
        if tip is not None:
            tip = tip.tz_localize("UTC") if tip.tzinfo is None else tip
            led.at[i, "close_mins_to_tip"] = round((tip - now_ts).total_seconds() / 60.0, 1)
        led.at[i, "clv_prob"] = float(cf["close_novig_p"]) - float(r["entry_novig_p"])
        led.at[i, "clv_pct"] = float(r["entry_decimal"]) * float(cf["close_novig_p"]) - 1
        if not held:
            n_ok += 1
            led.at[i, "status"] = "closed"
    return led, n_ok, n_miss


# --------------------------------------------------------------------------- #
# grade_clv
# --------------------------------------------------------------------------- #
def finals_from_summary(summary: dict, game: dict) -> dict:
    """Final score and player lines from an ESPN summary (via the Phase 1 parser)."""
    from nba_quant.ingest.espn_loader import parse_summary
    comp = summary["header"]["competitions"][0]
    status = (comp.get("status") or {}).get("type") or {}
    completed = bool(status.get("completed"))
    out = {"completed": completed, "status": status.get("name") or status.get("description"),
           "home": None, "away": None, "home_pts": None, "away_pts": None, "players": {}}
    if not completed:
        return out
    teams, players = parse_summary(summary, game)
    for t in teams:
        side = "home" if "vs." in t["MATCHUP"] else "away"
        out[side] = t["TEAM_ABBREVIATION"]
        out[f"{side}_pts"] = float(t["PTS"])
    for p in players:
        out["players"][norm_name(p["PLAYER_NAME"])] = {
            "team": p["TEAM_ABBREVIATION"], "MIN": p["MIN"], "DNP": int(p["DNP"]),
            "PTS": p["PTS"], "REB": p["REB"], "AST": p["AST"], "FG3M": p["FG3M"]}
    return out


def _cmp(actual: float, threshold: float) -> str:
    if abs(actual - threshold) < 1e-9:
        return PUSH
    return WIN if actual > threshold else LOSS


def grade_selection(market: str, selection: str, line, final: dict, player: str = "") -> tuple[str | None, float | None]:
    """(grade, actual) for one selection; (None, None) when the game is not final."""
    if not final or not final.get("completed"):
        return None, None
    hp, ap = final["home_pts"], final["away_pts"]
    if market == "h2h":
        margin = hp - ap
        g = PUSH if margin == 0 else (WIN if (margin > 0) == (selection == "home") else LOSS)
        return g, margin
    if market == "spreads":
        margin = hp - ap
        # home covers when margin + home_line > 0; away line = -home_line
        res = margin + float(line) if selection == "home" else -margin - float(line)
        return _cmp(res, 0.0), margin
    if market == "totals":
        tot = hp + ap
        g = _cmp(tot, float(line))
        return (g if selection == "over" or g == PUSH else (WIN if g == LOSS else LOSS)), tot
    if market in PROP_MARKET_STAT:
        p = final["players"].get(norm_name(player))
        if p is None or p["DNP"] or (p["MIN"] or 0) <= 0:
            return VOID, None
        stat = PROP_MARKET_STAT[market]
        val = sum(p[s] for s in COMBO_STATS[stat]) if stat in COMBO_STATS else p[stat]
        g = _cmp(float(val), float(line))
        return (g if selection == "over" or g == PUSH else (WIN if g == LOSS else LOSS)), float(val)
    return None, None


def grade_entries(ledger: pd.DataFrame, finals: dict[str, dict], *, now: datetime) -> tuple[pd.DataFrame, int]:
    if ledger is None or ledger.empty:
        return ledger, 0
    led = ledger.copy()
    n = 0
    for i, r in led.iterrows():
        held = r["status"] == HELD
        if r["status"] == "graded" or (held and _has(r.get("graded_at"))):
            continue
        f = finals.get(str(r["event_id"]))
        g, actual = grade_selection(r["market"], r["selection"], r["line"], f, r["player"])
        if g is None:
            continue
        led.at[i, "grade"] = g
        led.at[i, "result"] = RESULT[g]
        led.at[i, "actual"] = actual
        led.at[i, "final_score"] = f"{f['away']} {f['away_pts']:g} @ {f['home']} {f['home_pts']:g}"
        led.at[i, "graded_at"] = pd.Timestamp(now).isoformat()
        if not held:                                   # HELD rows keep their status: theoretical outcome only
            led.at[i, "status"] = "graded"
        if r.get("close_novig_p") is not None and not pd.isna(r.get("close_novig_p")):
            led.at[i, "clv_prob"] = float(r["close_novig_p"]) - float(r["entry_novig_p"])
            led.at[i, "clv_pct"] = float(r["entry_decimal"]) * float(r["close_novig_p"]) - 1
        n += 1
    return led, n


# --------------------------------------------------------------------------- #
# Dashboard hand-off (Phase 3 CLV tab format)
# --------------------------------------------------------------------------- #
def _entry_label(r) -> str:
    from nba_quant.pricing.ontario_pricer import MARKET_LABEL
    mk = r["market"]
    if r.get("player"):
        return f"{r['player']} {str(r['selection']).title()} {float(r['line']):g} {MARKET_LABEL.get(mk, mk)}"
    if mk == "h2h":
        return f"{r.get('team') or r['selection']} ML"
    if mk == "spreads":
        ln = float(r["line"]) if r["selection"] == "home" else -float(r["line"])
        return f"{r.get('team') or r['selection']} {ln:+g}"
    return f"{str(r['selection']).title()} {float(r['line']):g}"


def ledger_for_clv_tab(ledger: pd.DataFrame) -> pd.DataFrame:
    """Entries with a closing price, in ``pricing.clv.LEDGER_COLS`` shape."""
    if ledger is None or ledger.empty:
        return pd.DataFrame()
    ledger = live_entries(ledger)
    t = ledger[pd.to_numeric(ledger["close_novig_p"], errors="coerce").notna()].copy()
    if t.empty:
        return pd.DataFrame()
    return pd.DataFrame({
        "placed_at": pd.to_datetime(t["placed_at"], utc=True).dt.tz_localize(None),
        "event_id": t["event_id"].astype(str),
        "label": [f"{_entry_label(r)} ({r['game_label']})" if r.get("game_label") else _entry_label(r)
                  for r in t.to_dict(orient="records")],
        "market": t["market"], "book": t["book"],
        "entry_decimal": pd.to_numeric(t["entry_decimal"]), "entry_novig_p": pd.to_numeric(t["entry_novig_p"]),
        "close_novig_p": pd.to_numeric(t["close_novig_p"]), "stake": pd.to_numeric(t["stake"]),
        "result": pd.to_numeric(t["result"], errors="coerce"),
    }).reset_index(drop=True)


def ledger_counts(ledger: pd.DataFrame) -> dict:
    """Live (staked) counts; Risk-Gate HELD rows are reported apart and never in ``n``."""
    if ledger is None or ledger.empty:
        return {"n": 0, "open": 0, "closed": 0, "graded": 0, "held": 0, "held_graded": 0}
    held = is_held(ledger)
    st = ledger.loc[~held, "status"].value_counts()
    hg = ledger.loc[held, "graded_at"].map(_has) if held.any() else pd.Series(dtype=bool)
    return {"n": int((~held).sum()), "open": int(st.get("open", 0)), "closed": int(st.get("closed", 0)),
            "graded": int(st.get("graded", 0)), "held": int(held.sum()), "held_graded": int(hg.sum())}


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


# --------------------------------------------------------------------------- #
# Parlay tickets
# --------------------------------------------------------------------------- #
PARLAY_COLS = ["parlay_id", "slate_date", "wave_id", "placed_at", "n_legs", "legs", "event_ids", "book",
               "decimal", "joint_prob", "ev", "stake", "odds_source", "status", "grade", "result", "pnl",
               "graded_at"]


def parlay_id(slate_date, book, legs) -> str:
    keys = sorted(entry_id(slate_date, l.get("event_id"), l.get("market"), l.get("player"), l.get("selection"),
                           l.get("line")) for l in legs)
    return hashlib.sha1("|".join([str(slate_date), str(book), *keys]).encode("utf-8")).hexdigest()[:16]


def empty_parlays() -> pd.DataFrame:
    return pd.DataFrame(columns=PARLAY_COLS)


def load_parlays(path: Path = PARLAY_LEDGER_PATH) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        return empty_parlays()
    df = pd.DataFrame([json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()])
    for c in PARLAY_COLS:
        if c not in df:
            df[c] = None
    return df[PARLAY_COLS]


def save_parlays(df: pd.DataFrame, path: Path = PARLAY_LEDGER_PATH) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for rec in df.to_dict(orient="records"):
            out = {k: (v if isinstance(v, (list, dict)) else _jsonable(v)) for k, v in rec.items()}
            fh.write(json.dumps(out, ensure_ascii=False, default=str) + "\n")
    os.replace(tmp, p)
    return p


def log_parlays(pled: pd.DataFrame, tickets: pd.DataFrame, *, slate_date: str, wave_id: str, placed_at: datetime,
                odds_source: str) -> tuple[pd.DataFrame, int]:
    """Append every staked ticket (deduplicated by ``parlay_id``). Returns (ledger, n_new)."""
    pled = empty_parlays() if pled is None else pled
    if tickets is None or not len(tickets):
        return pled, 0
    have = set(pled["parlay_id"].astype(str)) if len(pled) else set()
    new = []
    for t in tickets.to_dict(orient="records"):
        if not (_jsonable(t.get("stake")) or 0) > 0:
            continue
        legs = [{k: _jsonable(v) for k, v in l.items()} for l in t["legs"]]
        pid = parlay_id(slate_date, t["book"], legs)
        if pid in have:
            continue
        have.add(pid)
        new.append({"parlay_id": pid, "slate_date": str(slate_date), "wave_id": wave_id,
                    "placed_at": pd.Timestamp(placed_at).isoformat(), "n_legs": int(t["n_legs"]), "legs": legs,
                    "event_ids": [str(e) for e in t["event_ids"]], "book": t["book"],
                    "decimal": _jsonable(t["decimal"]), "joint_prob": _jsonable(t["joint_prob"]),
                    "ev": _jsonable(t["ev"]), "stake": _jsonable(t["stake"]), "odds_source": odds_source,
                    "status": "open"})
    if new:
        add = pd.DataFrame(new).reindex(columns=PARLAY_COLS)
        pled = add if pled.empty else pd.concat([pled, add], ignore_index=True)
    return pled, len(new)


def grade_parlays(pled: pd.DataFrame, finals: dict[str, dict], *, now: datetime) -> tuple[pd.DataFrame, int]:
    """Grade open tickets whose every leg is final."""
    if pled is None or pled.empty:
        return pled, 0
    out = pled.copy().reset_index(drop=True)
    legs_col = list(out["legs"])
    n = 0
    for i, r in out.iterrows():
        if r["status"] == "graded":
            continue
        legs, grades = [dict(l) for l in r["legs"]], []
        for l in legs:
            g, actual = grade_selection(l.get("market"), l.get("selection"), l.get("line"),
                                        finals.get(str(l.get("event_id"))), l.get("player") or "")
            l["grade"], l["actual"] = g, actual
            grades.append(g)
        if any(g is None for g in grades):
            continue
        stake = float(r["stake"] or 0.0)
        if LOSS in grades:
            grade, dec = LOSS, 0.0
        elif all(g in (PUSH, VOID) for g in grades):
            grade, dec = VOID, 1.0
        else:
            grade = WIN
            dec = float(np.prod([float(l.get("decimal") or 1.0) for l, g in zip(legs, grades) if g == WIN]))
            if len(legs) == sum(g == WIN for g in grades):
                dec = float(r["decimal"])          # the ticket's quoted price when every leg wins
        legs_col[i] = legs
        out.at[i, "grade"] = grade
        out.at[i, "result"] = RESULT[grade]
        out.at[i, "pnl"] = round(stake * (dec - 1.0), 2) if grade != LOSS else -stake
        out.at[i, "graded_at"] = pd.Timestamp(now).isoformat()
        out.at[i, "status"] = "graded"
        n += 1
    out["legs"] = legs_col
    return out, n
