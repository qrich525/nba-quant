"""Record offline fixtures for Phase 4 dry runs and tests (no Odds API credits).

    python -m nba_quant.feeds.fixture_tools --date 2026-11-27 --out data/raw/fixtures/2026-11-27

* ESPN scoreboard / injuries / game summaries are fetched once from the free
  public endpoints and trimmed to the fields the pipeline reads.
* Odds come from the Phase 3 SAMPLE offers (``outputs/sample/ontario_odds_sample.json``)
  rewritten in The Odds API v4 wire format (``odds_full_slate.json``), plus a
  ``odds_closing_snapshot.json`` where every market's fair price drifts
  (log-odds sd 0.15) and ~15% of spread / total / prop lines move half a
  point, so the closing pass exercises both the exact-line and the
  line-shift paths. These are SAMPLE prices, never real ones.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from nba_quant.feeds import odds_api as oa
from nba_quant.ingest.espn_loader import EspnClient
from nba_quant.pricing.ontario_pricer import american_to_decimal


def trim_summary(s: dict) -> dict:
    comp = s["header"]["competitions"][0]
    return {
        "header": {"season": s["header"].get("season"),
                   "competitions": [{"status": comp.get("status"), "date": comp.get("date"),
                                     "competitors": [{"homeAway": c.get("homeAway"),
                                                      "team": {"id": c["team"]["id"],
                                                               "abbreviation": c["team"]["abbreviation"]},
                                                      "score": c.get("score"),
                                                      "linescores": c.get("linescores")} for c in comp["competitors"]]}]},
        "boxscore": {"teams": s["boxscore"].get("teams", []),
                     "players": [{"team": {"id": b["team"]["id"], "abbreviation": b["team"]["abbreviation"]},
                                  "statistics": [{"keys": t.get("keys"),
                                                  "athletes": [{"athlete": {"id": a["athlete"].get("id"),
                                                                            "displayName": a["athlete"].get("displayName")},
                                                                "starter": a.get("starter"),
                                                                "didNotPlay": a.get("didNotPlay"),
                                                                "reason": a.get("reason"), "stats": a.get("stats")}
                                                               for a in t.get("athletes", [])]}
                                                 for t in b.get("statistics", [])]}
                                 for b in s["boxscore"].get("players", [])]},
    }


def trim_scoreboard(sb: dict) -> dict:
    evs = []
    for e in sb.get("events", []):
        c = e["competitions"][0]
        evs.append({"id": e["id"], "date": e["date"], "season": e.get("season"),
                    "competitions": [{"status": c.get("status"), "neutralSite": c.get("neutralSite"),
                                      "competitors": [{"homeAway": x["homeAway"],
                                                       "team": {"id": x["team"]["id"],
                                                                "abbreviation": x["team"]["abbreviation"]},
                                                       "score": x.get("score")} for x in c["competitors"]]}]})
    return {"events": evs}


def trim_injuries(inj: dict) -> dict:
    return {"timestamp": inj.get("timestamp"), "injuries": [
        {"displayName": t.get("displayName"), "injuries": [
            {"status": i.get("status"), "date": i.get("date"), "shortComment": i.get("shortComment"),
             "athlete": {"displayName": (i.get("athlete") or {}).get("displayName")},
             "details": {"fantasyStatus": ((i.get("details") or {}).get("fantasyStatus"))}}
            for i in t.get("injuries", [])]} for t in inj.get("injuries", [])]}


def _write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1), encoding="utf-8")


def record_espn(day, out: Path, client: EspnClient | None = None) -> list[str]:
    from nba_quant.feeds.injuries_lineups import INJURIES_URL
    client = client or EspnClient()
    tag = pd.Timestamp(day).strftime("%Y%m%d")
    sb = client.scoreboard(pd.Timestamp(day).date())
    _write(out / f"espn_scoreboard_{tag}.json", trim_scoreboard(sb))
    _write(out / "espn_injuries.json", trim_injuries(client.get_json(INJURIES_URL, {})))
    ids = [e["id"] for e in sb.get("events", [])]
    for eid in ids:
        _write(out / f"espn_summary_{eid}.json", trim_summary(client.summary(eid)))
    return ids


def _price(p: float, margin: float, round_to: int = 5) -> int:
    d = 1 / min(max(p * (1 + margin), 0.02), 0.98)
    a = (d - 1) * 100 if d >= 2 else -100 / (d - 1)
    a = int(round(a / round_to) * round_to)
    return 100 if -100 < a < 100 and a >= 0 else (-100 if -100 < a < 100 else a)


def closing_offers(offers: pd.DataFrame, *, seed: int = 21, drift_sd: float = 0.15,
                   move_share: float = 0.15) -> pd.DataFrame:
    """Drifted closing prices (and some half-point line moves) from entry offers."""
    rng = np.random.default_rng(seed)
    out = []
    for (eid, mk, pl), g in offers.groupby(["event_id", "market", "player"], sort=False):
        shift = float(rng.normal(0, drift_sd))
        move = 0.0 if mk == "h2h" or rng.random() > move_share else float(rng.choice([-0.5, 0.5]))
        for (book, line), q in g.groupby(["book", g["line"].fillna(-9999.0)], sort=False):
            q = q.set_index("selection")["american"]
            if len(q) != 2:
                continue
            imp = np.array([1 / american_to_decimal(a) for a in q])
            margin = imp.sum() - 1
            fair = imp / imp.sum()
            lo = np.log(fair[0] / (1 - fair[0])) + shift
            p0 = 1 / (1 + np.exp(-lo))
            rt = 1 if book == "pinnacle" else 5
            for sel, p in zip(q.index, (p0, 1 - p0)):
                out.append({"event_id": eid, "market": mk, "player": pl,
                            "line": np.nan if line == -9999.0 else line + move, "selection": sel, "book": book,
                            "american": _price(float(p), float(margin), rt)})
    return pd.DataFrame(out)


def build_mock_odds(sample_odds_json: Path, games: pd.DataFrame, out: Path, *, seed: int = 21) -> None:
    od = json.loads(Path(sample_odds_json).read_text(encoding="utf-8"))
    offers = pd.DataFrame(od["offers"])
    offers["player"] = offers["player"].fillna("")
    entry = oa.offers_to_wire(offers, games, fetched_at=od.get("fetched_at"))
    _write(out / "odds_full_slate.json", {**entry, "label": "SAMPLE prices in Odds API wire format"})
    close = oa.offers_to_wire(closing_offers(offers, seed=seed), games, fetched_at=od.get("fetched_at"))
    _write(out / "odds_closing_snapshot.json", {**close, "label": "SAMPLE closing prices in Odds API wire format"})


def main(argv=None) -> int:
    from nba_quant.models import OUTPUTS_DIR
    from nba_quant.pipeline.wave_scheduler import fetch_schedule
    ap = argparse.ArgumentParser(description="Record Phase 4 offline fixtures")
    ap.add_argument("--date", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sample-odds", type=Path, default=OUTPUTS_DIR / "sample" / "ontario_odds_sample.json")
    ap.add_argument("--skip-espn", action="store_true", help="reuse ESPN files already in --out")
    args = ap.parse_args(argv)
    if not args.skip_espn:
        ids = record_espn(args.date, args.out)
        print(f"recorded ESPN scoreboard, injuries and {len(ids)} summaries -> {args.out}")
    games = fetch_schedule(args.date, fixture_dir=args.out)
    build_mock_odds(args.sample_odds, games, args.out)
    print(f"wrote odds_full_slate.json / odds_closing_snapshot.json -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
