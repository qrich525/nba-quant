"""Re-send past slate dates to Prop Tracker from the committed ledgers, e.g. after its database was down.

One ``grade_clv`` payload per date, oldest first, built exactly like the nightly grading export: the graded,
staked main-ledger props (Core Quant) plus that date's unguarded shadow picks (Hybrid). Prop Tracker upserts by
entry id and never prunes on ``grade_clv``, so running it twice is harmless. Ungraded rows are left to the
scheduler. The ledgers are only read: no Odds API credits, no Telegram alerts.

    python -m nba_quant.export.backfill --from 2026-12-22 --to 2026-12-30             # print counts, send nothing
    python -m nba_quant.export.backfill --from 2026-12-22 --to 2026-12-30 --publish

On GitHub: Actions > prop_tracker_backfill.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from nba_quant.export import prop_tracker_sync as pts
from nba_quant.pipeline import hybrid_ledger as hl
from nba_quant.pipeline import ledger as lg


def payload_for(day: str, ledger: pd.DataFrame, shadow: pd.DataFrame) -> dict | None:
    """The backfill payload of one slate date, or None when neither ledger has a graded pick to send."""
    props = []
    if len(ledger):
        live = lg.live_entries(ledger)
        mine = live[(live["market_type"] == "prop") & (live["status"] == "graded")
                    & (live["slate_date"].astype(str) == day)]
        props = [{**pts.prop_row(r), "ledgerCommitted": True} for r in mine.to_dict(orient="records")]
    payload = pts.build_payload(slate_date=day, mode="grade_clv", wave_id="backfill", props=props, shadow=shadow)
    payload["shadowPicks"] = [p for p in payload["shadowPicks"] if p["grade"]]
    return payload if props or payload["shadowPicks"] else None


def main(argv=None, *, session=None) -> int:
    ap = argparse.ArgumentParser(description="Re-send past graded slates to Prop Tracker (0 credits, 0 alerts)")
    ap.add_argument("--from", dest="start", required=True, type=pd.Timestamp, help="first slate date, YYYY-MM-DD")
    ap.add_argument("--to", dest="end", required=True, type=pd.Timestamp, help="last slate date, YYYY-MM-DD")
    ap.add_argument("--publish", action="store_true", help="actually POST (default: print the counts)")
    ap.add_argument("--ledger", type=Path, default=lg.LEDGER_PATH)
    ap.add_argument("--shadow", type=Path, default=hl.HYBRID_LEDGER_PATH)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if args.end < args.start:
        ap.error("--to is before --from")
    settings = pts.load_settings() if args.publish else None
    if args.publish and settings is None:
        print("Prop Tracker is not configured", file=sys.stderr)
        return 1
    ledger, shadow = lg.load_ledger(args.ledger), hl.load_shadow(args.shadow)
    failed = 0
    for ts in pd.date_range(args.start, args.end):
        day = ts.strftime("%Y-%m-%d")
        payload = payload_for(day, ledger, shadow)
        if payload is None:
            print(f"{day}: nothing to send")
            continue
        status = "not sent (pass --publish)"
        if args.publish:
            res = pts.post_payload(payload, settings, session=session)
            status = res["status"]
            failed += status != "sent"
        print(f"{day}: {len(payload['props'])} core, {len(payload['shadowPicks'])} hybrid: {status}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
