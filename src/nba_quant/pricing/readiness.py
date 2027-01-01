"""Auto-bet readiness report: scores each pick type against the same gates every week.

A pick type is *auto-bet ready* when its live record clears every gate below. No sportsbook the
user bets at allows automated betting, so "ready" means its picks can be sent as ready-to-place
alerts; this module only measures, it never changes a stake, a tier or a threshold.

Pick types (flat 1 unit at the logged price, live odds only, decided = WIN or LOSS):

* ``S_TIER``: hybrid shadow picks with tier ``DIAMOND_HYBRID`` *and* 5.0/5 confluence;
* ``DIAMOND``: every ``DIAMOND_HYBRID`` shadow pick (S-Tier included);
* ``STRONG``: ``STRONG_CONFLUENCE`` shadow picks;
* ``CORE_5``: staked main-ledger picks with 5.0/5 confluence (Quant 5 star);
* ``CORE_ALL``: every staked main-ledger pick.

Injury-guarded shadow picks are left out, as in ``hybrid_ledger.shadow_summary``. Counts can differ
slightly from the Prop Tracker's cards, which build S-Tier from its own joined rows.

Gates (the Multi-sport plan's "Auto-bet readiness check"):

* **sample**: at least 500 decided picks (300 when the low end of CLV's 95% range is above +1 point),
  over at least 8 weeks, with no market holding more than half of them;
* **profit**: the low end of the 90% range on flat-stake ROI is above zero;
* **clv**: at least 30 picks with a closing price, the low end of CLV's 95% range above zero, and
  at least 55% of them beating the close;
* **calibration**: every model-probability bucket (5 points wide) with 50+ decided picks hits within
  3 points of its average model probability, and the model's log loss beats the closing no-vig line;
* **drawdown**: worst peak-to-trough fall under 25 units;
* **stability**: positive units in both the first and the second half of the sample.

Each gate is ``pass``, ``fail`` or ``pending`` (not enough data to judge). A pick type is ready
only when every gate passes.

    python -m nba_quant.pricing.readiness            # print the report from data/ledger
    python -m nba_quant.pricing.readiness --json     # the same, as JSON
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PERFECT_CONFLUENCE = 4.995
DIAMOND_TIER, STRONG_TIER = "DIAMOND_HYBRID", "STRONG_CONFLUENCE"
PASS, FAIL, PENDING = "pass", "fail", "pending"

PICK_TYPES = {
    "S_TIER": "S-Tier",
    "DIAMOND": "Diamond Hybrid",
    "STRONG": "Strong Confluence",
    "CORE_5": "Quant 5 star (Core 5.0)",
    "CORE_ALL": "Core Quant (all staked)",
}


@dataclass(frozen=True)
class Gates:
    min_picks: int = 500
    min_picks_fast: int = 300           # when CLV's 95% low end is above clv_fast_floor
    clv_fast_floor: float = 0.01
    min_weeks: int = 8
    max_market_share: float = 0.5
    roi_z: float = 1.645                # 90% two-sided range
    clv_z: float = 1.96                 # 95% two-sided range
    min_clv_picks: int = 30
    min_beat_close: float = 0.55
    bucket_width: float = 0.05
    bucket_min: int = 50
    bucket_tol: float = 0.03
    max_drawdown: float = 25.0


GATES = Gates()


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _guarded(v) -> bool:
    try:
        return bool(v) and not pd.isna(v)
    except (TypeError, ValueError):
        return bool(v)


def _frame(df: pd.DataFrame, stake_col: str | None) -> pd.DataFrame:
    """Decided picks in a common shape: date, market, model_p, decimal, win, units, clv, close p."""
    cols = ["slate_date", "placed_at", "market", "model_p", "entry_decimal", "grade", "clv_prob", "close_novig_p"]
    if df is None or not len(df):
        return pd.DataFrame(columns=cols + ["win", "units"])
    d = df.reindex(columns=list(dict.fromkeys(cols + ([stake_col] if stake_col else [])))).copy()
    d = d[d["grade"].isin(["WIN", "LOSS"])]
    dec = _num(d["entry_decimal"])
    d["win"] = (d["grade"] == "WIN").astype(int)
    d["units"] = np.where(d["win"] == 1, dec - 1.0, -1.0)
    d = d[dec.notna()]
    return d.sort_values(["placed_at", "slate_date"], na_position="last").reset_index(drop=True)


def pick_type_frames(shadow: pd.DataFrame | None, ledger: pd.DataFrame | None) -> dict[str, pd.DataFrame]:
    """Each pick type's decided picks (see the module docstring for the definitions)."""
    out: dict[str, pd.DataFrame] = {}
    sh = shadow if shadow is not None else pd.DataFrame()
    if len(sh):
        live = sh[(sh.get("odds_source") == "live") & ~sh.get("guarded", pd.Series(False, index=sh.index)).map(_guarded)]
        conf = _num(live.get("confluence_score", pd.Series(index=live.index, dtype=float)))
        diamond = live[live["hybrid_tier"] == DIAMOND_TIER]
        out["S_TIER"] = _frame(diamond[conf.loc[diamond.index] >= PERFECT_CONFLUENCE], None)
        out["DIAMOND"] = _frame(diamond, None)
        out["STRONG"] = _frame(live[live["hybrid_tier"] == STRONG_TIER], None)
    else:
        out["S_TIER"] = out["DIAMOND"] = out["STRONG"] = _frame(None, None)
    led = ledger if ledger is not None else pd.DataFrame()
    if len(led):
        staked = led[(led.get("odds_source") == "live") & (led.get("status") != "HELD")
                     & (_num(led.get("stake", pd.Series(index=led.index, dtype=float))) > 0)]
        conf = _num(staked.get("confluence_score", pd.Series(index=staked.index, dtype=float)))
        out["CORE_5"] = _frame(staked[conf >= PERFECT_CONFLUENCE], "stake")
        out["CORE_ALL"] = _frame(staked, "stake")
    else:
        out["CORE_5"] = out["CORE_ALL"] = _frame(None, None)
    return out


def _gate(status: str, value, target: str, note: str = "") -> dict:
    return {"status": status, "value": value, "target": target, **({"note": note} if note else {})}


def _r(v, nd=4):
    return None if v is None or (isinstance(v, float) and not math.isfinite(v)) else round(float(v), nd)


def max_drawdown(units: pd.Series) -> float:
    if not len(units):
        return 0.0
    cum = units.cumsum()
    return float((cum.cummax().clip(lower=0) - cum).max())


def _log_loss(p: pd.Series, y: pd.Series) -> float:
    p = p.clip(1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def evaluate(d: pd.DataFrame, g: Gates = GATES) -> dict:
    """Score one pick type's decided picks against every gate."""
    n = int(len(d))
    units = _num(d["units"]) if n else pd.Series(dtype=float)
    wins = int(d["win"].sum()) if n else 0
    roi = float(units.mean()) if n else None
    sd = float(units.std(ddof=1)) if n > 1 else None
    roi_low = roi - g.roi_z * sd / math.sqrt(n) if n > 1 and sd is not None else None

    clv = _num(d["clv_prob"]).dropna() if n else pd.Series(dtype=float)
    cn = int(len(clv))
    clv_mean = float(clv.mean()) if cn else None
    clv_low = clv_mean - g.clv_z * float(clv.std(ddof=1)) / math.sqrt(cn) if cn > 1 else None
    beat = float((clv > 0).mean()) if cn else None

    # sample
    need = g.min_picks_fast if (clv_low is not None and cn >= g.min_clv_picks and clv_low > g.clv_fast_floor) \
        else g.min_picks
    dates = pd.to_datetime(d["slate_date"], errors="coerce").dropna() if n else pd.Series(dtype="datetime64[ns]")
    weeks = float((dates.max() - dates.min()).days / 7.0) if len(dates) else 0.0
    share = float(d["market"].value_counts(normalize=True).max()) if n else None
    enough = n >= need and weeks >= g.min_weeks
    s_ok = enough and share is not None and share <= g.max_market_share
    gates = {"sample": _gate(PASS if s_ok else (FAIL if enough else PENDING),
                             {"decided": n, "needed": need, "weeks": round(weeks, 1), "top_market_share": _r(share, 3)},
                             f">= {need} decided over >= {g.min_weeks} weeks, no market over {g.max_market_share:.0%}")}

    roi_high = roi + g.roi_z * sd / math.sqrt(n) if n > 1 and sd is not None else None
    # a range that still straddles zero is "pending" until the sample is big enough to call it
    if roi_low is None:
        pstat = PENDING
    elif roi_low > 0:
        pstat = PASS
    elif roi_high < 0 or enough:
        pstat = FAIL
    else:
        pstat = PENDING
    gates["profit"] = _gate(pstat, {"roi": _r(roi), "roi_low90": _r(roi_low), "roi_high90": _r(roi_high)},
                            "low end of the 90% ROI range above 0")

    clv_high = clv_mean + (clv_mean - clv_low) if clv_low is not None else None
    if cn < g.min_clv_picks or clv_low is None:
        cstat = PENDING
    elif clv_low > 0 and beat >= g.min_beat_close:
        cstat = PASS
    elif clv_high < 0 or enough:
        cstat = FAIL
    else:
        cstat = PENDING
    gates["clv"] = _gate(cstat, {"n": cn, "mean": _r(clv_mean), "low95": _r(clv_low), "high95": _r(clv_high), "beat_close": _r(beat, 3)},
                         f"95% CLV range above 0 and >= {g.min_beat_close:.0%} beating the close")

    # calibration
    p = _num(d["model_p"]) if n else pd.Series(dtype=float)
    cal = d.assign(_p=p).dropna(subset=["_p"]) if n else d
    buckets, worst = [], None
    if len(cal):
        b = (cal["_p"] // g.bucket_width) * g.bucket_width
        for lo, grp in cal.groupby(b):
            if len(grp) < g.bucket_min:
                continue
            gap = float(grp["win"].mean() - grp["_p"].mean())
            buckets.append({"bucket": f"{lo:.2f}-{lo + g.bucket_width:.2f}", "n": int(len(grp)),
                            "hit": _r(grp["win"].mean(), 3), "model_p": _r(grp["_p"].mean(), 3), "gap": _r(gap, 3)})
            worst = gap if worst is None or abs(gap) > abs(worst) else worst
    both = cal.assign(_c=_num(cal["close_novig_p"])).dropna(subset=["_c"]) if len(cal) else cal
    ll_model = _log_loss(both["_p"], both["win"]) if len(both) >= g.bucket_min else None
    ll_close = _log_loss(both["_c"], both["win"]) if len(both) >= g.bucket_min else None
    if not buckets or ll_model is None:
        kstat = PENDING
    else:
        kstat = PASS if abs(worst) <= g.bucket_tol and ll_model < ll_close else FAIL
    gates["calibration"] = _gate(kstat, {"buckets": buckets, "worst_gap": _r(worst, 3), "log_loss_model": _r(ll_model),
                                         "log_loss_close": _r(ll_close), "n_with_close": int(len(both))},
                                 f"buckets with {g.bucket_min}+ picks within {g.bucket_tol:.0%}; log loss beats the close")

    dd = max_drawdown(units) if n else 0.0
    gates["drawdown"] = _gate(PENDING if n == 0 else (PASS if dd < g.max_drawdown else FAIL),
                              {"max_drawdown_units": _r(dd, 2)}, f"under {g.max_drawdown:g} units")

    if n < 2:
        st = PENDING
        halves = (None, None)
    else:
        h = n // 2
        halves = (float(units.iloc[:h].sum()), float(units.iloc[h:].sum()))
        st = PASS if halves[0] > 0 and halves[1] > 0 else (FAIL if enough else PENDING)
    gates["stability"] = _gate(st, {"first_half_units": _r(halves[0], 2), "second_half_units": _r(halves[1], 2)},
                               "positive units in both halves")

    statuses = [v["status"] for v in gates.values()]
    return {"decided": n, "wins": wins, "losses": n - wins, "units": _r(float(units.sum()) if n else 0.0, 2),
            "roi": _r(roi), "ready": all(s == PASS for s in statuses),
            "passed": sum(s == PASS for s in statuses), "failed": sum(s == FAIL for s in statuses),
            "picks_to_go": max(need - n, 0), "gates": gates}


def readiness_report(shadow: pd.DataFrame | None, ledger: pd.DataFrame | None, *, asof: str,
                     g: Gates = GATES) -> dict:
    frames = pick_type_frames(shadow, ledger)
    return {"asof": asof, "gates_version": 1,
            "types": {k: {"label": PICK_TYPES[k], **evaluate(frames[k], g)} for k in PICK_TYPES}}


def save_report(report: dict, path: Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    tmp.replace(p)
    return p


ICON = {PASS: "✅", FAIL: "❌", PENDING: "⏳"}


def _to_go(t: dict) -> str:
    v = t["gates"]["sample"]["value"]
    parts = []
    if t["picks_to_go"]:
        parts.append(f"{t['picks_to_go']} picks to go")
    if v["weeks"] < GATES.min_weeks:
        parts.append(f"{v['weeks']:g} of {GATES.min_weeks} weeks")
    return ", ".join(parts) or "sample complete"


def format_lines(report: dict) -> list[str]:
    """Plain-text lines, one block per pick type (used by the CLI and the Telegram message)."""
    lines = [f"Auto-bet readiness · {report['asof']}"]
    for t in report["types"].values():
        head = (f"{t['label']}: {t['wins']}-{t['losses']}, {t['units']:+.2f}u"
                + (f", ROI {t['roi']:+.1%}" if t["roi"] is not None else "")
                + (" · READY" if t["ready"] else f" · {t['passed']}/6 gates passed, {_to_go(t)}"))
        lines.append(head)
        lines.append("  " + " ".join(f"{ICON[v['status']]}{k}" for k, v in t["gates"].items()))
    return lines


def main(argv=None) -> int:
    from nba_quant.pipeline import hybrid_ledger as hl
    from nba_quant.pipeline import ledger as lg
    ap = argparse.ArgumentParser(description="Auto-bet readiness report from the live ledgers")
    ap.add_argument("--ledger", type=Path, default=lg.LEDGER_PATH)
    ap.add_argument("--shadow", type=Path, default=None)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    shadow_path = a.shadow or a.ledger.parent / hl.HYBRID_LEDGER_NAME
    rep = readiness_report(hl.load_shadow(shadow_path), lg.load_ledger(a.ledger),
                           asof=pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d"))
    print(json.dumps(rep, indent=1, default=str) if a.json else "\n".join(format_lines(rep)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
