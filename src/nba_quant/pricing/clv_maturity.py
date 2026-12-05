"""CLV sample maturity: how much live evidence the tracked ledger holds.

Only real-money graded bets count: ``odds_source == "live"`` entries of the
``pipeline.ledger`` predictions ledger with status ``graded`` and grade WIN,
LOSS or PUSH. VOID bets (DNP props) and bets priced off mock / fixture odds
never count.

Tiers (live graded count ``n``)::

    n < 10        DEMO MODE              (CLV tab still shows the demo ledger)
    10 - 74       BUILDING SAMPLE        progress toward 150
    75 - 149      EARLY CHECKPOINT       directional check available
    150 - 299     MEANINGFUL SAMPLE      ready for model review
    n >= 300      HIGH-CONFIDENCE SAMPLE full calibration depth

Milestones 75 / 150 / 300 trigger a one-time Telegram review callout (the
notified set lives in ``data/state/dispatched_runs.json``).
"""

from __future__ import annotations

import pandas as pd

LIVE_UNLOCK = 10          # mirrors pipeline.ledger.LIVE_CLV_MIN_GRADED
EARLY_TARGET = 75
REVIEW_TARGET = 150
HIGH_TARGET = 300
MILESTONES = (EARLY_TARGET, REVIEW_TARGET, HIGH_TARGET)
COUNTED_GRADES = ("WIN", "LOSS", "PUSH")

MILESTONE_TEXT = {
    EARLY_TARGET: "early checkpoint: a directional CLV check is available",
    REVIEW_TARGET: "meaningful sample: ready for a full CLV & calibration review",
    HIGH_TARGET: "high-confidence sample: full calibration depth for the review",
}


def live_graded(ledger: pd.DataFrame | None) -> pd.DataFrame:
    """Rows that count toward the live sample (live odds, graded WIN / LOSS / PUSH)."""
    if ledger is None or not len(ledger) or not {"odds_source", "status", "grade"} <= set(ledger.columns):
        return pd.DataFrame(columns=list(ledger.columns) if ledger is not None else [])
    m = (ledger["odds_source"].astype(str) == "live") & (ledger["status"].astype(str) == "graded") \
        & ledger["grade"].isin(COUNTED_GRADES)
    return ledger[m]


def count_live_graded(ledger: pd.DataFrame | None) -> int:
    return int(len(live_graded(ledger)))


def tier(n: int) -> dict:
    """Tier badge, full label and progress for ``n`` live graded bets."""
    n = max(int(n or 0), 0)
    if n < LIVE_UNLOCK:
        key, badge, label, target = "demo", "DEMO MODE", f"DEMO MODE ({n} / {LIVE_UNLOCK} to unlock live CLV)", LIVE_UNLOCK
    elif n < EARLY_TARGET:
        key, badge, target = "building", "⏳ BUILDING SAMPLE", REVIEW_TARGET
        label = f"⏳ BUILDING SAMPLE ({n} / {REVIEW_TARGET} to meaningful review sample)"
    elif n < REVIEW_TARGET:
        key, badge, target = "early", "🔎 EARLY CHECKPOINT", REVIEW_TARGET
        label = f"🔎 EARLY CHECKPOINT ({n} / {REVIEW_TARGET} — directional check available)"
    elif n < HIGH_TARGET:
        key, badge, target = "meaningful", "📊 MEANINGFUL SAMPLE REACHED", HIGH_TARGET
        label = f"📊 MEANINGFUL SAMPLE REACHED ({n} graded — ready for model review)"
    else:
        key, badge, target = "high", "🎯 HIGH-CONFIDENCE SAMPLE", None
        label = f"🎯 HIGH-CONFIDENCE SAMPLE ({n} graded — full calibration depth)"
    return {"key": key, "badge": badge, "label": label, "n": n, "next_target": target,
            "pct_review": min(n / REVIEW_TARGET, 1.0), "pct_high": min(n / HIGH_TARGET, 1.0)}


def sample_line(n: int) -> str:
    """``Sample: 42 / 150 live graded bets`` (then / 300, then the bare count)."""
    n = max(int(n or 0), 0)
    if n < REVIEW_TARGET:
        return f"Sample: {n} / {REVIEW_TARGET} live graded bets"
    if n < HIGH_TARGET:
        return f"Sample: {n} / {HIGH_TARGET} live graded bets"
    return f"Sample: {n} live graded bets"


def _is_prop(df: pd.DataFrame) -> pd.Series:
    if "market_type" in df.columns and df["market_type"].notna().any():
        return df["market_type"].astype(str) == "prop"
    if "player" in df.columns:
        return df["player"].fillna("").astype(str).str.strip() != ""
    return pd.Series(False, index=df.index)


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def segment_stats(df: pd.DataFrame) -> dict:
    """Count, win % (W / (W + L)), ROI on risked stake and average CLV % of live graded rows."""
    n = int(len(df))
    if not n:
        return {"n": 0, "wins": 0, "losses": 0, "pushes": 0, "win_pct": None, "roi": None, "pnl": 0.0,
                "risked": 0.0, "avg_clv_pct": None, "n_clv": 0}
    g = df["grade"].astype(str)
    st = _num(df["stake"]).fillna(0.0) if "stake" in df else pd.Series(0.0, index=df.index)
    dec = _num(df["entry_decimal"]).fillna(1.0) if "entry_decimal" in df else pd.Series(1.0, index=df.index)
    pnl = float((st * (dec - 1)).where(g == "WIN", 0.0).sum() - st.where(g == "LOSS", 0.0).sum())
    risked = float(st.sum())
    w, l, p = int((g == "WIN").sum()), int((g == "LOSS").sum()), int((g == "PUSH").sum())
    clv = _num(df["clv_pct"]).dropna() if "clv_pct" in df else pd.Series(dtype=float)
    return {"n": n, "wins": w, "losses": l, "pushes": p, "win_pct": (w / (w + l)) if (w + l) else None,
            "roi": (pnl / risked) if risked > 0 else None, "pnl": round(pnl, 2), "risked": round(risked, 2),
            "avg_clv_pct": float(clv.mean()) if len(clv) else None, "n_clv": int(len(clv))}


def maturity(ledger: pd.DataFrame | None) -> dict:
    """Tier + Mainlines vs Player Props breakdown of the live graded sample."""
    lv = live_graded(ledger)
    props = _is_prop(lv) if len(lv) else pd.Series(dtype=bool)
    return {**tier(len(lv)), "review_target": REVIEW_TARGET, "high_target": HIGH_TARGET,
            "milestones": list(MILESTONES), "sample_line": sample_line(len(lv)),
            "breakdown": {"mainlines": segment_stats(lv[~props] if len(lv) else lv),
                          "props": segment_stats(lv[props] if len(lv) else lv),
                          "all": segment_stats(lv)}}


def new_milestones(n: int, notified) -> list[int]:
    """Milestones reached at ``n`` that have not been announced yet."""
    done = {int(m) for m in (notified or [])}
    return [m for m in MILESTONES if int(n or 0) >= m and m not in done]
