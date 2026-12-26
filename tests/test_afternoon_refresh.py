"""``afternoon_refresh``: one 4 PM ET odds pull that only refreshes what Prop Tracker shows. Offline."""

from __future__ import annotations

import json
from dataclasses import replace

import pandas as pd
import pytest

from nba_quant.pipeline import ledger as lg
from nba_quant.pipeline import lineup_refresh as lr
from nba_quant.pipeline import wave_scheduler as ws
from test_phase4_pipeline import DAY, FIX, et  # noqa: E402
from test_three_stage_flow import TIP_1900, TIP_1930, TIP_2030, due, flow_ctx, games4  # noqa: E402

REFRESH = ("slate", "afternoon_refresh")


@pytest.fixture
def pulls(monkeypatch):
    seen, real = [], ws._odds_snapshot
    monkeypatch.setattr(ws, "_odds_snapshot", lambda ctx, g, wid, rt, ids: seen.append((wid, rt, list(ids)))
                        or real(ctx, g, wid, rt, ids))
    return seen


def test_window_is_four_to_five_thirty_et():
    assert REFRESH not in due(et(15, 59)) and REFRESH in due(et(16, 0)) and REFRESH in due(et(17, 30))
    assert REFRESH not in due(et(17, 31))
    # daylight time: still 4 PM ET (20:00 UTC)
    tip = pd.Timestamp(2026, 10, 27, 19, 30, tz=ws.ET).tz_convert("UTC")
    assert ws.refresh_window(tip, tip)[0] == pd.Timestamp("2026-10-27 20:00", tz="UTC")


def test_matinee_dates():
    early = pd.DataFrame([{"event_id": "m1", "tip_utc": et(13, 0), "home": "DET", "away": "MIL"}])
    assert all(REFRESH not in due(t, early) for t in (et(15, 0), et(16, 0), et(17, 0)))
    # a 4:35 PM tip: its pretip_delta goes first, and the refresh is still due for the later games
    mixed = pd.concat([games4(), pd.DataFrame([{"event_id": "m2", "tip_utc": et(16, 35), "home": "CHI",
                                                "away": "ATL"}])], ignore_index=True)
    assert due(et(16, 1), mixed) == [("tip_1635", "pretip_delta"), REFRESH]


def test_due_windows_file_lists_it_until_done(tmp_path):
    games = ws.fetch_schedule(DAY, fixture_dir=FIX)
    st = ws.DispatchState(tmp_path / "s.json")
    get = lambda: [w for w in ws.due_windows(st, [(DAY, games, ws.MODES)], et(11, 0))
                   if w["mode"] == "afternoon_refresh"]
    assert get() == [{"key": "2026-11-27|slate|afternoon_refresh", "mode": "afternoon_refresh",
                      "start": "2026-11-27T21:00:00Z", "end": "2026-11-27T22:30:00Z"}]
    st.mark(DAY, *REFRESH)
    assert get() == []


def test_refresh_reprices_and_exports_but_logs_and_alerts_nothing(tmp_path, pulls):
    ws.dispatch(flow_ctx(tmp_path, (12, 5), alerts=False), "auto")
    led_path = tmp_path / "ledger" / "predictions_ledger.jsonl"
    files = [p for p in (tmp_path / "ledger").iterdir()] + [tmp_path / "state" / "morning_slate.json"]
    before = {p: p.read_bytes() for p in files}
    singles = json.loads((tmp_path / "state" / "last_report_payload.json").read_text(encoding="utf-8"))["singles"]
    (tmp_path / "dist" / "index.html").unlink()
    st = ws.DispatchState(tmp_path / "state" / "dispatched_runs.json")
    st.export_hashes = {}                    # the fixture odds never move; don't let the no-change check skip it
    st.save()

    ctx = flow_ctx(tmp_path, (16, 1))
    res = ws.dispatch(ctx, "auto")
    ran = [r for r in res if r["status"] == "ok"]
    assert [(r["wave_id"], r["mode"], r["games"]) for r in ran] == [(*REFRESH, 3)]
    assert pulls[-1] == (*REFRESH, [TIP_1900, TIP_1930, TIP_2030])
    r = ran[0]
    assert r["ledger_new"] == r["ledger_held"] == r["parlays_logged"] == 0 and "alert" not in r
    assert ctx.telegram_session.calls == []
    assert {p: p.read_bytes() for p in files} == before and led_path in before
    payload = json.loads(ctx.payload_path.read_text(encoding="utf-8"))
    assert payload["singles"] == singles                                    # dashboard picks unchanged
    assert (tmp_path / "dist" / "index.html").exists()                      # but dist/ is there to deploy
    # once a day
    n = len(pulls)
    ws.dispatch(replace(ctx, now=et(16, 6).to_pydatetime()), "auto")
    assert len(pulls) == n


def test_refresh_leaves_out_games_close_to_tip(tmp_path, pulls):
    ws.dispatch(flow_ctx(tmp_path, (18, 10), alerts=False), "afternoon_refresh")       # 7:00 is under an hour away
    assert pulls == [(*REFRESH, [TIP_1930, TIP_2030])]
    # so tip_1900's lineup_close never falls back to a role snapshot without its game
    assert "2026-11-27|slate|afternoon_refresh" in lr.load_store(tmp_path / "state" / lr.SNAPSHOT_NAME)["waves"]
    r = ws.dispatch(flow_ctx(tmp_path, (18, 45), alerts=False), "lineup_close", "tip_1900")[0]
    assert r["role_refresh"]["status"] == "no_snapshot"
    r = ws.dispatch(flow_ctx(tmp_path, (19, 15), alerts=False), "lineup_close", "tip_1930")[0]
    assert r["role_refresh"]["snapshot"] == "slate|afternoon_refresh"


def test_a_late_morning_run_is_not_paid_for_twice(tmp_path, pulls):
    ctx = flow_ctx(tmp_path, (16, 1), alerts=False)
    res = ws.dispatch(ctx, "auto")                                  # morning_slate was missed until now
    assert [r["mode"] for r in res] == ["morning_slate", "afternoon_refresh"]
    assert [p[1] for p in pulls] == ["morning_slate"]
    assert res[1]["note"] == "morning_slate just ran" and "prop_tracker" not in res[1]
    assert ws.DispatchState(ctx.state_path).done(DAY, *REFRESH)     # so the Worker stops asking


def test_no_credits_spent_while_prop_tracker_is_down(tmp_path, pulls):
    ws.dispatch(flow_ctx(tmp_path, (12, 5), alerts=False), "auto")
    st = ws.DispatchState(tmp_path / "state" / "dispatched_runs.json")
    st.annotate(DAY, "slate", "morning_slate", prop_tracker={"status": "error", "http_status": 500})
    r = [r for r in ws.dispatch(flow_ctx(tmp_path, (16, 1), alerts=False), "auto") if r["status"] == "ok"][0]
    assert r["note"].startswith("Prop Tracker did not take") and len(pulls) == 1
    ws.dispatch(flow_ctx(tmp_path, (16, 10), alerts=False, force=True), "afternoon_refresh")
    assert len(pulls) == 2


def test_exported_rows_show_logged_stakes_without_rebooking_them():
    row = {"eventId": "e1", "market": "player_points", "player": "Jalen Brunson", "selection": "over", "line": 24.5,
           "american": 105, "stake": 4.0}
    eid = lg.entry_id("2026-11-27", "e1", "player_points", "Jalen Brunson", "over", 24.5)
    led = pd.DataFrame([{"entry_id": eid, "slate_date": "2026-11-27", "event_id": "e1", "market": "player_points",
                         "player": "Jalen Brunson", "selection": "over", "line": 24.5, "stake": 10.0,
                         "status": "OPEN", "american": -110}])
    led = pd.concat([lg.empty_ledger(), led], ignore_index=True)
    same, dropped, moved, new = ws.keep_logged_bets(
        [row, {**row, "stake": 0.0}, {**row, "line": 25.5}, {**row, "player": "Josh Hart"}], led, "2026-11-27")
    assert (same["stake"], same["entryId"], same["american"]) == (10.0, eid, 105)
    assert dropped["stake"] == 10.0                                 # the bet stands though the edge is gone
    assert moved["stake"] == new["stake"] == 0.0
    assert not any(r["ledgerCommitted"] for r in (same, dropped, moved, new))
