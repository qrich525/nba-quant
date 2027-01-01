"""``afternoon_refresh``: one 4 PM ET odds pull that only refreshes what Prop Tracker shows. Offline."""

from __future__ import annotations

import json
from dataclasses import replace

import pandas as pd
import pytest

from nba_quant.export import prop_tracker_sync as pts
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


D = "2026-12-14"


def _scored(line, sel="over", american=105, edge=0.03, **kw):
    return {"event_id": "e1", "market": "player_points", "market_type": "prop", "player": "Jalen Brunson",
            "team": "NYK", "selection": sel, "line": line, "stake": 0.0, "best_book": "FanDuel",
            "best_american": american, "best_decimal": 2.05, "novig_p": 0.5, "model_p": 0.53, "edge": edge,
            "hybrid_score": 71.0, "matchup_grade": "A", **kw}


def _booked():
    led, n, _ = lg.log_entries(None, pd.DataFrame([{**_scored(24.5, american=-110, edge=0.06), "stake": 10.0}]),
                               slate_date=D, wave_id="tip_1900", event_ids=["e1"], placed_at=et(12, 0),
                               odds_source="live")
    assert n == 1
    return led, led.iloc[0]["entry_id"]


def _export(rows, fn=ws.refresh_export, min_score=50.0):
    led, eid = _booked()
    scored = pd.DataFrame(rows)
    out = fn(pts.select_props(scored, min_score=min_score), scored, led, D)
    mine = [r for r in out if r["entryId"] == eid]
    assert len(mine) == 1 and mine[0]["stake"] == 10.0 and mine[0]["ledgerCommitted"] is False
    return mine[0], [r for r in out if r["entryId"] != eid]


def _as_booked(r):
    return (r["line"], r["american"], r["selection"], r["edge"]) == (24.5, -110, "over", 0.06)


def test_same_line_with_an_edge_shows_the_new_price_and_the_logged_stake():
    r, rest = _export([_scored(24.5)])
    assert (r["line"], r["american"], r["edge"]) == (24.5, 105, 0.03) and "bookedNote" not in r and rest == []


def test_moved_line_keeps_the_booked_row_next_to_the_new_line():
    r, (new,) = _export([_scored(25.5, american=-112)])
    assert _as_booked(r) and r["roleBumpText"] == "BOOKED 24.5 (-110) · line now 25.5 (-112)"
    assert (r["hybridScore"], r["matchupGrade"]) == (71.0, "A")
    assert (new["line"], new["stake"]) == (25.5, 0.0)


def test_flipped_lean_keeps_the_booked_row():
    # our side scores too low to be exported any more; only the other side is
    r, (other,) = _export([_scored(24.5, american=-104, edge=-0.02, hybrid_score=20.0),
                           _scored(24.5, sel="under", american=-136)])
    assert _as_booked(r) and r["roleBumpText"] == \
        "BOOKED 24.5 (-110) · now -104, model no longer likes this side"
    assert other["selection"] == "under" and other["stake"] == 0.0


def test_guarded_game_or_missing_price_keeps_the_booked_row():
    r, _ = _export([_scored(24.5, guarded=True, guard_reason="LINEUP GUARD: Brunson OUT")])
    assert _as_booked(r) and r["status"] == "GUARDED"
    assert r["roleBumpText"] == "BOOKED 24.5 (-110) · game now guarded, no new bets: Brunson OUT"
    r, _ = _export([_scored(8.5, market="player_rebounds")])
    assert _as_booked(r) and r["roleBumpText"] == "BOOKED 24.5 (-110) · no current price"


def test_pretip_export_keeps_booked_rows_too():
    def pretip(props, scored, led, d):
        return ws.keep_booked_picks(ws.reconcile_export(props, led, d), scored, led, d)
    r, _ = _export([_scored(25.5, american=-112)], fn=pretip)
    assert _as_booked(r)
    # a pick this run staked itself is still committed at reconcile_export's word
    led, eid = _booked()
    scored = pd.DataFrame([{**_scored(24.5), "stake": 12.0}])
    (row,) = pretip(pts.select_props(scored), scored, led, D)
    assert (row["entryId"], row["stake"], row["ledgerCommitted"]) == (eid, 12.0, True)


def test_games_the_payload_does_not_cover_are_left_alone():
    led, _ = _booked()
    scored = pd.DataFrame([_scored(24.5, event_id="e2")])
    assert [r["eventId"] for r in ws.refresh_export(pts.select_props(scored), scored, led, D)] == ["e2"]
    assert ws.refresh_export([], scored, led, D) == []
    held = led.assign(status=lg.HELD, stake=0.0)
    scored = pd.DataFrame([_scored(25.5)])
    assert len(ws.refresh_export(pts.select_props(scored), scored, held, D)) == 1       # a $0 hold is not a pick


def test_role_refresh_keeps_the_booked_note():
    note = "BOOKED 24.5 (-110) · line now 25.5 (-112)"
    row = {"roleBumpText": note, "bookedNote": note}
    assert lr.with_booked_note(row, "Hart OUT") == f"{note} · Hart OUT"
    assert lr.with_booked_note(row, "") == note
    assert lr.with_booked_note({"roleBumpText": "x"}, None) is None
