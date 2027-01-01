"""Auto-bet readiness report: pick-type definitions, the six gates, and the weekly recap block."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from nba_quant.pipeline import hybrid_ledger as hl
from nba_quant.pipeline import ledger as lg
from nba_quant.pipeline import wave_scheduler as ws
from nba_quant.pricing import readiness as rd


def picks(n, *, win_rate=0.58, decimal=1.91, clv=0.02, model_p=0.55, close_p=0.52, start="2026-10-01",
          days=70, markets=("player_points", "player_rebounds", "player_assists"), seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=days, freq="D")
    i = np.arange(n)
    wins = np.floor((i + 1) * win_rate) > np.floor(i * win_rate)   # exact hit rate, spread evenly
    return pd.DataFrame({
        "slate_date": [dates[i * days // n].strftime("%Y-%m-%d") for i in range(n)],
        "placed_at": [dates[i * days // n].isoformat() for i in range(n)],
        "market": [markets[i % len(markets)] for i in range(n)],
        "model_p": model_p, "entry_decimal": decimal, "grade": np.where(wins, "WIN", "LOSS"),
        "clv_prob": clv + rng.normal(0, 0.01, n), "close_novig_p": close_p})


def framed(df):
    return rd._frame(df, None)


def test_a_strong_long_record_passes_every_gate():
    r = rd.evaluate(framed(picks(600, win_rate=0.60, model_p=0.60, close_p=0.56)))
    assert {k: v["status"] for k, v in r["gates"].items()} == {k: rd.PASS for k in r["gates"]}
    assert r["ready"] and r["picks_to_go"] == 0


def test_small_samples_stay_pending_not_failed():
    r = rd.evaluate(framed(picks(60, win_rate=0.55, days=20, clv=0.0)))
    g = r["gates"]
    assert g["sample"]["status"] == rd.PENDING and g["sample"]["value"]["needed"] == 500
    assert g["profit"]["status"] == rd.PENDING and g["stability"]["status"] in (rd.PENDING, rd.PASS)
    assert not r["ready"] and r["picks_to_go"] == 440


def test_clearly_positive_clv_lowers_the_sample_to_300():
    r = rd.evaluate(framed(picks(320, clv=0.03, days=70)))
    assert r["gates"]["sample"]["value"]["needed"] == 300 and r["gates"]["sample"]["status"] == rd.PASS


def test_negative_clv_and_one_market_sample_fail():
    r = rd.evaluate(framed(picks(520, clv=-0.02, markets=("player_points",))))
    assert r["gates"]["clv"]["status"] == rd.FAIL
    assert r["gates"]["sample"]["status"] == rd.FAIL           # one market holds every pick


def test_drawdown_and_calibration_fail_on_a_losing_overconfident_record():
    r = rd.evaluate(framed(picks(500, win_rate=0.40, model_p=0.60, close_p=0.50)))
    assert r["gates"]["drawdown"]["status"] == rd.FAIL and r["gates"]["drawdown"]["value"]["max_drawdown_units"] >= 25
    assert r["gates"]["calibration"]["status"] == rd.FAIL


def test_max_drawdown_counts_from_the_running_peak():
    assert rd.max_drawdown(pd.Series([1, 1, -1, -1, -1, 2])) == 3.0
    assert rd.max_drawdown(pd.Series([-1, -1])) == 2.0


def shadow(**kw):
    row = {c: None for c in hl.SHADOW_COLS}
    row.update({"entry_id": "s", "slate_date": "2026-12-20", "placed_at": "2026-12-20T23:00:00+00:00",
                "market": "player_points", "entry_decimal": 1.91, "model_p": 0.6, "grade": "WIN", "status": "graded",
                "odds_source": "live", "hybrid_tier": hl.DIAMOND, "confluence_score": 5.0, "guarded": False})
    row.update(kw)
    return row


def entry(**kw):
    row = {c: None for c in lg.ENTRY_COLS}
    row.update({"entry_id": "e", "slate_date": "2026-12-20", "placed_at": "2026-12-20T23:00:00+00:00",
                "market": "player_points", "entry_decimal": 1.91, "model_p": 0.6, "grade": "LOSS", "status": "graded",
                "odds_source": "live", "stake": 10.0, "confluence_score": 5.0})
    row.update(kw)
    return row


def test_pick_types_follow_the_tracker_definitions():
    sh = pd.DataFrame([shadow(entry_id="s1"), shadow(entry_id="s2", confluence_score=4.0),
                       shadow(entry_id="s3", hybrid_tier=hl.STRONG), shadow(entry_id="g", guarded=True),
                       shadow(entry_id="m", odds_source="mock"), shadow(entry_id="v", grade="VOID")])
    led = pd.DataFrame([entry(entry_id="c5"), entry(entry_id="c4", confluence_score=4.0),
                        entry(entry_id="h", status="HELD", stake=0.0), entry(entry_id="z", stake=0.0)])
    f = rd.pick_type_frames(sh, led)
    assert [len(f[k]) for k in ("S_TIER", "DIAMOND", "STRONG", "CORE_5", "CORE_ALL")] == [1, 2, 1, 1, 2]
    assert f["CORE_5"]["units"].tolist() == [-1.0]
    assert f["S_TIER"]["units"].tolist() == [pytest.approx(0.91)]


def test_grade_run_saves_the_report_and_the_monday_recap_carries_it(tmp_path):
    path = tmp_path / "ledger" / "predictions_ledger.jsonl"
    led = pd.DataFrame([entry()])
    lg.save_ledger(led, path)
    hl.save_shadow(pd.DataFrame([shadow()]).reindex(columns=hl.SHADOW_COLS), path.parent / hl.HYBRID_LEDGER_NAME)
    ctx = ws.RunContext(day=pd.Timestamp("2027-01-04"), now=pd.Timestamp("2027-01-05T04:00Z").to_pydatetime(),
                        ledger_path=path, state_path=tmp_path / "state" / "dispatched_runs.json", risk_shadow=False)
    summ = ws._update_readiness(ctx, led)
    assert summ["S_TIER"] == {"ready": False, "passed": summ["S_TIER"]["passed"], "decided": 1}
    rep = json.loads(ws.readiness_path(ctx).read_text(encoding="utf-8"))
    assert set(rep["types"]) == set(rd.PICK_TYPES) and rep["asof"] == "2027-01-04"
    msgs = ws._readiness_messages(ctx)
    assert msgs and "Auto-bet readiness" in msgs[0] and "S-Tier" in msgs[0]
    assert ws.readiness_path(ctx).name == "readiness.json"


def test_readiness_never_fails_the_run(tmp_path, monkeypatch):
    ctx = ws.RunContext(day=pd.Timestamp("2027-01-04"), now=pd.Timestamp("2027-01-05T04:00Z").to_pydatetime(),
                        ledger_path=tmp_path / "ledger" / "predictions_ledger.jsonl",
                        state_path=tmp_path / "state" / "dispatched_runs.json", risk_shadow=False)
    monkeypatch.setattr(rd, "readiness_report", lambda *a, **k: (_ for _ in ()).throw(ValueError("boom")))
    assert ws._update_readiness(ctx, lg.empty_ledger()) == {"error": "ValueError"}
    assert ws._readiness_messages(ctx) == []
