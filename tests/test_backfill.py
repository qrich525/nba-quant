"""Prop Tracker backfill: graded picks of past dates, read-only, nothing sent without --publish."""
import pandas as pd
import pytest

from nba_quant.export import backfill as bf
from nba_quant.pipeline import hybrid_ledger as hl
from nba_quant.pipeline import ledger as lg

DAY = "2026-12-23"


def _core(eid, **kw):
    return {"entry_id": eid, "slate_date": DAY, "event_id": "1", "game_label": "A @ B", "market": "player_points",
            "market_type": "prop", "player": "P", "team": "A", "selection": "over", "line": 10.5, "book": "betmgm",
            "entry_american": -110, "entry_decimal": 1.9091, "stake": 5.0, "status": "graded", "grade": "WIN",
            "actual": 12.0, "clv_prob": 0.01, **kw}


def _shadow(eid, **kw):
    return {"entry_id": eid, "slate_date": DAY, "event_id": "1", "market": "player_points", "player": "P",
            "selection": "over", "line": 10.5, "entry_american": -110, "entry_decimal": 1.9091, "units": 0.9091,
            "hybrid_score": 70.0, "hybrid_tier": "STRONG_CONFLUENCE", "status": "graded", "grade": "WIN", **kw}


@pytest.fixture
def paths(tmp_path):
    led = pd.DataFrame([_core("c1"), _core("held", status="HELD"), _core("open", status="open", grade=None),
                        _core("ml", market="h2h", market_type="game"), _core("other", slate_date="2026-12-24")])
    sh = pd.DataFrame([_shadow("h1"), _shadow("guarded", guarded=True), _shadow("hopen", status="open", grade=None)])
    a, b = tmp_path / "l.jsonl", tmp_path / "s.jsonl"
    lg.save_ledger(led, a)
    hl.save_shadow(sh, b)
    return a, b


def test_payload_has_only_the_days_graded_live_picks(paths):
    p = bf.payload_for(DAY, lg.load_ledger(paths[0]), hl.load_shadow(paths[1]))
    assert [x["entryId"] for x in p["props"]] == ["c1"] and p["props"][0]["ledgerCommitted"] is True
    assert [x["entryId"] for x in p["shadowPicks"]] == ["h1"]
    assert (p["mode"], p["runKey"]) == ("grade_clv", f"{DAY}|backfill|grade_clv")


def test_publishes_one_payload_per_day_and_reports_failure(paths, monkeypatch, capsys):
    sent = []

    class Session:
        code = 200

        def post(self, url, json, headers, timeout):
            sent.append(json["slateDate"])
            return type("R", (), {"status_code": self.code, "headers": {}})()

    monkeypatch.setenv("PROP_TRACKER_URL", "https://tracker.test")
    monkeypatch.setenv("PROP_TRACKER_SECRET", "s3cret")
    args = ["--from", "2026-12-22", "--to", "2026-12-24", "--ledger", str(paths[0]), "--shadow", str(paths[1])]
    before = paths[0].read_bytes(), paths[1].read_bytes()
    assert bf.main(args, session=Session()) == 0 and sent == []
    assert bf.main([*args, "--publish"], session=Session()) == 0 and sent == [DAY, "2026-12-24"]
    Session.code = 400
    assert bf.main([*args, "--publish"], session=Session()) == 1
    assert (paths[0].read_bytes(), paths[1].read_bytes()) == before
    assert "s3cret" not in capsys.readouterr().out
