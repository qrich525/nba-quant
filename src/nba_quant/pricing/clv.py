"""Closing line value (CLV) tracking.

A ledger row is one staked bet: entry decimal price, entry no-vig probability,
closing no-vig probability at the same line, stake and result (1 win, 0 loss,
0.5 push / void). Per bet::

    entry_implied   = 1 / entry_decimal
    clv_pct         = entry_decimal * close_novig_p - 1   # EV of the ticket at the closing fair price
    expected_clv    = stake * clv_pct
    realized_pnl    = stake * (entry_decimal - 1) on a win, -stake on a loss, 0 on a push

Cumulative expected CLV vs realized P&L shows whether results are tracking the
edge we got at entry (luck) or not.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LEDGER_COLS = ["placed_at", "event_id", "label", "market", "book", "entry_decimal", "entry_novig_p",
               "close_novig_p", "stake", "result"]


def clv_table(ledger: pd.DataFrame) -> pd.DataFrame:
    if ledger is None or ledger.empty:
        return pd.DataFrame(columns=LEDGER_COLS + ["entry_implied", "clv_pct", "beat_close", "expected_clv",
                                                   "realized_pnl", "cum_expected_clv", "cum_realized_pnl"])
    t = ledger.copy().sort_values("placed_at", kind="mergesort").reset_index(drop=True)
    d = t["entry_decimal"].astype(float)
    t["entry_implied"] = 1 / d
    t["clv_pct"] = d * t["close_novig_p"].astype(float) - 1
    t["beat_close"] = t["close_novig_p"].astype(float) > t["entry_implied"]
    st = t["stake"].astype(float)
    res = pd.to_numeric(t["result"], errors="coerce")
    t["expected_clv"] = st * t["clv_pct"]
    t["realized_pnl"] = np.where(res == 1, st * (d - 1), np.where(res == 0, -st, 0.0))
    t["realized_pnl"] = t["realized_pnl"].where(res.notna(), np.nan)
    t["cum_expected_clv"] = t["expected_clv"].cumsum()
    t["cum_realized_pnl"] = t["realized_pnl"].fillna(0.0).cumsum()
    return t


def clv_summary(table: pd.DataFrame) -> dict:
    if table is None or table.empty:
        return {"n": 0}
    graded = table["result"].notna()
    return {
        "n": int(len(table)), "n_graded": int(graded.sum()),
        "total_staked": round(float(table["stake"].sum()), 2),
        "mean_clv_pct": float(table["clv_pct"].mean()),
        "beat_close_rate": float(table["beat_close"].mean()),
        "expected_clv": round(float(table["expected_clv"].sum()), 2),
        "realized_pnl": round(float(table["realized_pnl"].sum()), 2),
        "roi": float(table.loc[graded, "realized_pnl"].sum() / table.loc[graded, "stake"].sum())
        if graded.any() and table.loc[graded, "stake"].sum() > 0 else None,
    }
