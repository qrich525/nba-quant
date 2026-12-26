"""3-stage daily flow: ``morning_slate`` (full slate, ~12 PM ET) -> ``pretip_delta`` (T-35m .. T-30m per
tip cluster) -> ``lineup_close`` (T-20m .. T-10m per tip cluster: starting fives + true tip-off close).

Fully offline: the Phase 4 fixtures / fakes (3 games: 7:00, 7:30 and 8:30 PM ET), a fake Telegram
session and a fake Prop Tracker session. No Odds API credit is spent.
"""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import pandas as pd
import pytest

from nba_quant.alerts import telegram_notifier as tg
from nba_quant.data import starting_lineups as sl
from nba_quant.export import prop_tracker_sync as pts
from nba_quant.pipeline import ledger as lg
from nba_quant.pipeline import lineup_refresh as lr
from nba_quant.pipeline import wave_scheduler as ws
from nba_quant.pricing.confluence import ConfluenceConfig
from test_phase4_pipeline import DAY, FIX, et, make_ctx  # noqa: E402  (shared Phase 4 fakes)

ET = "America/New_York"
FAKE_TOKEN = "unit-test-tok"
FAKE_SECRET = "unit-test-pt"
TIP_1930 = "401909327"            # MIL @ DET, 7:30 PM: the only fixture game with stakes
TIP_1900 = "401909326"            # 7:00 PM, guarded (Bam Adebayo OUT)
TIP_2030 = "401909331"


class FakeTelegram:
    def __init__(self):
        self.calls = []

    def post(self, url, json=None, timeout=None):
        self.calls.append(json)
        return SimpleNamespace(status_code=200, headers={}, text="", json=lambda: {"ok": True})


class FakePost:
    def __init__(self):
        self.calls = []

    def post(self, url, json=None, headers=None, timeout=None):
        self.calls.append(json)
        return SimpleNamespace(status_code=200, headers={}, text="")


def flow_ctx(tmp_path, now, **kw):
    base = dict(confluence=ConfluenceConfig(enabled=False), alerts=True,
                telegram=tg.TelegramSettings(token=FAKE_TOKEN, chat_id="-100", dashboard_url="https://x.test"),
                telegram_session=FakeTelegram(), alert_sleep=lambda s: None, prop_tracker=True,
                prop_tracker_settings=pts.PropTrackerSettings(url="https://pt.test", secret=FAKE_SECRET),
                prop_tracker_session=FakePost(), lineups_fn=lambda c, g, i: sl.StartingLineups())
    base.update(kw)
    return make_ctx(tmp_path, et(*now) if isinstance(now, tuple) else now, **base)


def games4():
    return pd.DataFrame([
        {"event_id": "g1", "tip_utc": et(19, 0), "home": "DET", "away": "MIL"},
        {"event_id": "g2", "tip_utc": et(19, 30), "home": "MIN", "away": "MEM"},
        {"event_id": "g3", "tip_utc": et(19, 30), "home": "BOS", "away": "NYK"},
        {"event_id": "g4", "tip_utc": et(22, 0), "home": "LAL", "away": "SAC"},
    ])


def due(now, games=None):
    g, waves = ws.group_waves(games if games is not None else games4())
    return ws.due_runs(waves, now, tips=ws.group_tips(g))


# --------------------------------------------------------------------------- #
# Scheduling
# --------------------------------------------------------------------------- #
def test_morning_window_opens_at_noon_et_or_earlier_for_a_matinee():
    assert ws.morning_window(et(19, 0)) == (et(12, 0), et(18, 25))
    # holiday matinee: a 12:00 PM ET first tip opens it 2h early, closing at the first T-35m
    assert ws.morning_window(et(12, 0)) == (et(10, 0), et(11, 25))
    # daylight time (October): still 12:00 PM ET, i.e. 16:00 UTC
    oct_tip = pd.Timestamp(2026, 10, 27, 19, 30, tz=ET).tz_convert("UTC")
    assert ws.morning_window(oct_tip)[0] == pd.Timestamp("2026-10-27 16:00", tz="UTC")
    assert due(et(11, 55)) == [] and due(et(12, 0)) == [("slate", "morning_slate")]
    assert due(et(18, 25)) == [("slate", "morning_slate"), ("tip_1900", "pretip_delta")]
    assert due(et(18, 26)) == [("tip_1900", "pretip_delta")]          # morning over once Stage 2 opens


def test_cluster_windows_late_grace_and_most_urgent_first():
    tips = ws.group_tips(ws.group_waves(games4())[0]).set_index("wave_id")
    t = tips.loc["tip_1930"].to_dict()
    assert ws.run_window(t, "pretip_delta") == (et(18, 55), et(19, 0))
    assert ws.run_window(t, "lineup_close") == (et(19, 10), et(19, 20))
    assert due(et(18, 27)) == [("tip_1900", "pretip_delta")]
    assert due(et(18, 40)) == [("tip_1900", "pretip_delta"), ("tip_1900", "lineup_close")]   # grace end
    assert due(et(18, 41)) == [("tip_1900", "lineup_close")]
    # 6:56 PM: tip_1900's close (deadline 6:59) runs before tip_1930's pre-tip wave (deadline 7:10)
    assert due(et(18, 56)) == [("tip_1900", "lineup_close"), ("tip_1930", "pretip_delta")]
    assert due(et(19, 29)) == [("tip_1930", "lineup_close")]          # late start, still pre-tip
    assert due(et(19, 30)) == []                                      # tipped: never a live price
    assert ("wave_1900", "grade_clv") in due(et(9, 0, day=28))         # grading stays per wave
    for m in ws.LEGACY_MODES:
        assert all(mode != m for _, mode in due(et(18, 45)))          # auto never schedules legacy modes


def test_a_five_minute_cron_lands_inside_every_stage():
    """Worker ticks land ~45 s after each 5-minute mark; every stage gets at least two tries."""
    g, waves = ws.group_waves(games4())
    tips = ws.group_tips(g)
    day_ticks = pd.date_range(et(10, 0) + pd.Timedelta(seconds=45), et(23, 0), freq="5min")
    for t in tips.to_dict(orient="records"):
        for m in ("pretip_delta", "lineup_close"):
            a, b = ws.run_window(t, m)
            deadline = b + ws.LATE_GRACE[m]
            assert sum(a <= x <= b for x in day_ticks) >= 1, (t["wave_id"], m)       # one inside the window
            assert sum(a <= x <= deadline for x in day_ticks) >= 2, (t["wave_id"], m)
    a, b = ws.morning_window(waves["first_tip"].min())
    assert sum(a <= x <= b for x in day_ticks) >= 2


# --------------------------------------------------------------------------- #
# Picks + delta
# --------------------------------------------------------------------------- #
def priced(**kw):
    base = {"event_id": "g1", "market": "player_points", "market_type": "prop", "player": "A One", "team": "DET",
            "selection": "over", "line": 20.5, "stake": 10.0, "edge": 0.05, "best_book": "fanduel",
            "best_american": 110, "confluence_score": 5.0, "confluence_tier": "🔥 HIGH CONFLUENCE",
            "confluence_badge": "5.0/5 🔥", "role_status": "REGULAR", "game_label": "MIL @ DET"}
    base.update(kw)
    return base


def test_qualifying_picks_are_core_5_of_5_or_diamond_80():
    final = pd.DataFrame([priced(),
                          priced(player="B Two", confluence_score=4.5, confluence_badge="4.5/5 🔥"),
                          priced(player="C Three", stake=0.0),                       # 5.0 but not staked
                          priced(player="D Four", market="h2h", market_type="mainline", selection="home",
                                 line=None)])
    scored = pd.DataFrame([{**priced(player="B Two", stake=0.0), "hybrid_score": 86.0, "hybrid_tier": "DIAMOND_HYBRID"},
                           {**priced(), "hybrid_score": 81.0, "hybrid_tier": "DIAMOND_HYBRID"},
                           {**priced(player="E Five"), "hybrid_score": 79.0, "hybrid_tier": "STRONG_CONFLUENCE"},
                           {**priced(player="F Six"), "hybrid_score": 90.0, "hybrid_tier": "WATCH_LOW"}])   # blocked
    picks = ws.qualifying_picks(final, scored)
    assert [(p["player"], p["why"]) for p in picks] == [("A One", ["core", "diamond"]), ("D Four", ["core"]),
                                                        ("B Two", ["diamond"])]
    assert picks[0]["key"] == "g1|player_points|A One|over" and picks[0]["hybrid_score"] == 81.0
    assert ws.qualifying_picks(None, None) == []


def test_delta_flags_new_picks_and_out_or_demoted_morning_picks():
    morning = ws.qualifying_picks(pd.DataFrame([priced(), priced(player="G Seven"), priced(player="H Eight")]), None)
    # the line moved (same pick), G Seven is now OUT, H Eight's role is DEMOTED, I Nine is new
    now = pd.DataFrame([priced(line=21.5), priced(player="H Eight", role_status="⬇️ DEMOTED", stake=0.0),
                        priced(player="I Nine")])
    current = ws.qualifying_picks(now, None)
    inj = pd.DataFrame([{"team": "DET", "player": "G Seven", "status": "OUT", "note": "ankle"},
                        {"team": "DET", "player": "A One", "status": "QUESTIONABLE", "note": ""}])
    d = ws.pretip_delta(morning, current, inj, now)
    assert [p["player"] for p in d["new"]] == ["I Nine"]
    assert [(p["player"], p["status"]) for p in d["downgrades"]] == [("G Seven", "OUT"), ("H Eight", "DEMOTED")]
    assert ws.pretip_delta(morning, morning, None, None) == {"new": [], "downgrades": []}


def test_morning_store_keeps_three_dates(tmp_path):
    path = tmp_path / "morning_slate.json"
    for d in ("2026-11-24", "2026-11-25", "2026-11-26", "2026-11-27"):
        ws.save_morning(path, d, {"picks": []})
    assert sorted(ws.load_morning(path)["dates"]) == ["2026-11-25", "2026-11-26", "2026-11-27"]
    assert ws.load_morning(tmp_path / "missing.json") == {"dates": {}}


def test_dashboard_merge_keeps_other_games():
    prev = {"meta": {"slate_iso": "2026-11-27", "generated_utc": "T0"},
            "board": [{"event_id": "a", "v": "old"}, {"event_id": "b", "v": "old"}],
            "singles": [{"id": 0, "eid": "a", "v": "old"}, {"id": 1, "eid": "b", "v": "old"}],
            "guards": [{"event_id": "b", "reason": "old"}]}
    new = {"meta": {"slate_iso": "2026-11-27"}, "board": [{"event_id": "a", "v": "new"}, {"event_id": "b", "v": "new"}],
           "singles": [{"id": 0, "eid": "a", "v": "new"}], "guards": [{"event_id": "a", "reason": "new"}]}
    m = ws.merge_dashboard_payload(prev, new, ["a"])
    assert [r["v"] for r in m["board"]] == ["new", "old"]
    assert [(r["id"], r["eid"], r["v"]) for r in m["singles"]] == [(0, "b", "old"), (1, "a", "new")]
    assert [g["event_id"] for g in m["guards"]] == ["b", "a"] and m["meta"]["merged"]["refreshed_events"] == ["a"]
    other_day = {**prev, "meta": {"slate_iso": "2026-11-26"}}
    assert ws.merge_dashboard_payload(other_day, new, ["a"]) is new


def test_prop_tracker_wire_mode_is_one_the_receiver_accepts():
    for mode in ("morning_slate", "pretip_delta", "lineup_close", "closing_snapshot", "full_slate"):
        body = pts.build_payload(slate_date="2026-11-27", mode=mode, wave_id="tip_1900", props=[], shadow=None)
        assert body["mode"] == "full_slate" and body["runKey"] == f"2026-11-27|tip_1900|{mode}"
    assert pts.build_payload(slate_date="2026-11-27", mode="grade_clv", wave_id="wave_1900", props=[],
                             shadow=None)["mode"] == "grade_clv"


# --------------------------------------------------------------------------- #
# Stage 1 -> 2 -> 3 end to end (fixtures)
# --------------------------------------------------------------------------- #
def test_morning_slate_loads_and_logs_every_game_once(tmp_path, monkeypatch):
    seen = []
    real = ws._odds_snapshot
    monkeypatch.setattr(ws, "_odds_snapshot", lambda ctx, g, wid, rt, ids: seen.append((wid, rt, list(ids)))
                        or real(ctx, g, wid, rt, ids))
    ctx = flow_ctx(tmp_path, (13, 0))
    assert ws.due_runs(ws.group_waves(ws.fetch_schedule(DAY, fixture_dir=FIX))[1], ctx.now) == \
        [("slate", "morning_slate")]
    r = ws.dispatch(ctx, "auto")[0]
    assert (r["status"], r["mode"], r["wave_id"], r["games"]) == ("ok", "morning_slate", "slate", 3)
    # one batch for the whole day, guarded game included so Prop Tracker lists every game
    assert seen == [("slate", "morning_slate", [TIP_1900, TIP_1930, TIP_2030])]
    assert r["props_skipped_guarded"] == [] and TIP_1900 in r["guarded"]
    # the whole day's picks are logged here, each under its tip cluster (guarded 7 PM game: $0, nothing)
    led = lg.load_ledger(ctx.ledger_path)
    assert r["ledger_new"] > 0 and r["ledger_new"] + r["ledger_held"] == len(led)
    assert set(led["wave_id"]) <= {"tip_1930", "tip_2030"} and TIP_1900 not in set(led["event_id"])
    assert dict(zip(led["event_id"], led["wave_id"])) == {e: w for e, w in zip(led["event_id"], led["wave_id"])
                                                          if (e, w) in {(TIP_1930, "tip_1930"), (TIP_2030, "tip_2030")}}
    store = ws.load_morning(tmp_path / "state" / "morning_slate.json")["dates"]["2026-11-27"]
    assert store["event_ids"] == [TIP_1900, TIP_1930, TIP_2030] and "picks" in store
    payload = json.loads(ctx.payload_path.read_text(encoding="utf-8"))
    assert {s["eid"] for s in payload["singles"]} >= {TIP_1930, TIP_2030}      # full-day dashboard
    # Telegram: one slate summary, deduplicated per slate date
    tele = ctx.telegram_session
    assert len(tele.calls) == 1 and r["alert"]["key"] == "2026-11-27|slate|morning_slate"
    text = tele.calls[0]["text"]
    assert "Morning slate" in text and "TIP CLUSTERS" in text and "7:30 PM ET" in text and tg.html_ok(text)
    # Prop Tracker: the full slate as a full_slate upsert
    body = ctx.prop_tracker_session.calls[0]
    assert body["mode"] == "full_slate" and body["runKey"] == "2026-11-27|slate|morning_slate"
    assert FAKE_SECRET not in json.dumps(body)
    # repeated tick: skipped; forced re-run: priced again but the summary is never re-sent
    assert ws.dispatch(replace(ctx, now=et(13, 5).to_pydatetime()), "auto")[0]["status"] == "skipped"
    ws.dispatch(replace(ctx, force=True), "morning_slate")
    assert len(tele.calls) == 1


def test_guarded_props_morning_off_restores_the_credit_saving_skip(tmp_path, monkeypatch):
    seen = []
    real = ws._odds_snapshot
    monkeypatch.setattr(ws, "_odds_snapshot", lambda ctx, g, wid, rt, ids: seen.append(list(ids))
                        or real(ctx, g, wid, rt, ids))
    r = ws.dispatch(flow_ctx(tmp_path, (13, 0), alerts=False, guarded_props_morning=False), "morning_slate")[0]
    assert seen == [[TIP_1930, TIP_2030]] and r["props_skipped_guarded"] == [TIP_1900]


@pytest.mark.parametrize("on,ids", [(True, [TIP_1900]), (False, [])])
def test_pretip_delta_refreshes_a_guarded_clusters_props(tmp_path, monkeypatch, on, ids):
    seen = []
    real = ws._odds_snapshot
    monkeypatch.setattr(ws, "_odds_snapshot", lambda ctx, g, wid, rt, i: seen.append((wid, rt, list(i)))
                        or real(ctx, g, wid, rt, i))
    ctx = flow_ctx(tmp_path, (18, 27), alerts=False, guarded_props_morning=on)
    r = ws.dispatch(ctx, "pretip_delta", "tip_1900")[0]
    assert seen == [("tip_1900", "pretip_delta", ids)] and TIP_1900 in r["guarded"]
    assert r["ledger_new"] == 0 and r["ledger_held"] == 0                     # guarded: nothing staked or held


def test_pretip_delta_prices_only_its_cluster_and_alerts_only_on_changes(tmp_path, monkeypatch):
    ws.dispatch(flow_ctx(tmp_path, (13, 0), alerts=False), "morning_slate")
    # morning surfaced Giannis (now OUT) and Myles Turner; tonight Isaiah Joe newly qualifies
    base = ws.load_morning(tmp_path / "state" / "morning_slate.json")
    picks = [{"key": f"{TIP_1930}|player_points|Giannis Antetokounmpo|over", "event_id": TIP_1930,
              "player": "Giannis Antetokounmpo", "team": "MIL", "market": "player_points", "selection": "over",
              "label": "Giannis Antetokounmpo Over 30.5 Points", "game": "MIL @ DET", "why": ["core"]},
             {"key": f"{TIP_1930}|player_points|Myles Turner|under", "event_id": TIP_1930, "player": "Myles Turner",
              "team": "MIL", "market": "player_points", "selection": "under", "label": "Myles Turner Under 9.5 Points",
              "game": "MIL @ DET", "why": ["diamond"], "hybrid_score": 82.0}]
    ws.save_morning(tmp_path / "state" / "morning_slate.json", "2026-11-27", {**base["dates"]["2026-11-27"],
                                                                              "picks": picks})
    real_q = ws.qualifying_picks
    joe = {"key": f"{TIP_1930}|player_points|Isaiah Joe|over", "event_id": TIP_1930, "player": "Isaiah Joe",
           "team": "DET", "market": "player_points", "selection": "over", "label": "Isaiah Joe Over 14.5 Points",
           "game": "MIL @ DET", "book": "FanDuel", "american": 115, "edge": 0.07, "stake": 12.0, "why": ["core"],
           "confluence_badge": "5.0/5 🔥"}
    monkeypatch.setattr(ws, "qualifying_picks", lambda f, s, g=None: real_q(f, s, g) + [picks[1], joe])
    seen = []
    real = ws._odds_snapshot
    monkeypatch.setattr(ws, "_odds_snapshot", lambda ctx, g, wid, rt, ids: seen.append((wid, rt, list(ids)))
                        or real(ctx, g, wid, rt, ids))

    # the fixture's morning export carried the same (empty) props as this cluster's, which the no-change
    # export check would skip; forget it so this test still sees the cluster's payload
    st = ws.DispatchState(tmp_path / "state" / "dispatched_runs.json")
    st.export_hashes = {}
    st.save()
    ctx = flow_ctx(tmp_path, (18, 57))
    res = ws.dispatch(ctx, "auto")
    assert [(r["wave_id"], r["mode"]) for r in res] == [("tip_1900", "lineup_close"), ("tip_1930", "pretip_delta")]
    r = res[1]
    assert seen == [("tip_1930", "pretip_delta", [TIP_1930])]          # props for this cluster only
    led = lg.load_ledger(ctx.ledger_path)
    mine = led[led["event_id"] == TIP_1930]
    assert set(mine["wave_id"]) == {"tip_1930"}
    # the morning run already logged this cluster's picks: pretip_delta adds none twice
    assert r["ledger_new"] == 0 and r["ledger_dup"] > 0
    assert not mine.duplicated(["market", "player", "selection"]).any()
    assert r["delta"]["baseline"] == "morning_slate" and r["delta"]["new"] == ["Isaiah Joe Over 14.5 Points"]
    assert r["delta"]["downgrades"] == ["Giannis Antetokounmpo Over 30.5 Points (OUT)"]
    tele = ctx.telegram_session.calls
    assert len(tele) == 1 and r["alert"]["key"] == "2026-11-27|tip_1930|pretip_delta"
    text = tele[0]["text"]
    assert "Pre-tip update" in text and "NEW QUALIFYING PICKS" in text and "Isaiah Joe" in text
    assert "DOWNGRADES" in text and "Giannis Antetokounmpo" in text and "Myles Turner" not in text
    assert tg.html_ok(text)
    # Prop Tracker gets this cluster's games; the dashboard keeps the morning's other games
    body = ctx.prop_tracker_session.calls[-1]
    assert body["runKey"] == "2026-11-27|tip_1930|pretip_delta" and body["mode"] == "full_slate"
    assert all(p["eventId"] == TIP_1930 for p in body["props"])
    payload = json.loads(ctx.payload_path.read_text(encoding="utf-8"))
    assert payload["meta"]["merged"]["refreshed_events"] == [TIP_1930]
    assert TIP_2030 in {s["eid"] for s in payload["singles"]}
    # role snapshot for Stage 3
    assert "2026-11-27|tip_1930|pretip_delta" in lr.load_store(tmp_path / "state" / lr.SNAPSHOT_NAME)["waves"]


def test_pretip_delta_without_changes_stays_silent(tmp_path):
    ws.dispatch(flow_ctx(tmp_path, (13, 0), alerts=False), "morning_slate")
    ctx = flow_ctx(tmp_path, (18, 27))
    r = ws.dispatch(ctx, "pretip_delta", "tip_1900")[0]
    assert r["status"] == "ok" and r["games"] == 1 and "alert" not in r
    assert ctx.telegram_session.calls == []


def test_lineup_close_retiers_and_takes_the_true_tipoff_close(tmp_path):
    ws.dispatch(flow_ctx(tmp_path, (13, 0), alerts=False), "morning_slate")
    ws.dispatch(flow_ctx(tmp_path, (18, 57), alerts=False), "pretip_delta", "tip_1930")
    n_open = len(lg.live_entries(lg.load_ledger(tmp_path / "ledger" / "predictions_ledger.jsonl")))
    calls = []

    def lineups_fn(ctx, g, inj):
        calls.append(sorted(g["event_id"]))
        return sl.StartingLineups(confirmed={"DET": ["Isaiah Joe", "Cade Cunningham", "Ausar Thompson",
                                                     "Tobias Harris", "Jalen Duren"]}, sources={"DET": "nba_cdn"})

    ctx = flow_ctx(tmp_path, (19, 15), lineups_fn=lineups_fn)
    assert ws.due_runs(ws.group_waves(ws.fetch_schedule(DAY, fixture_dir=FIX))[1], ctx.now,
                       tips=ws.group_tips(ws.group_waves(ws.fetch_schedule(DAY, fixture_dir=FIX))[0])) == \
        [("tip_1930", "lineup_close")]
    r = ws.dispatch(ctx, "auto")[0]
    assert (r["status"], r["mode"], r["wave_id"]) == ("ok", "lineup_close", "tip_1930")
    rf = r["role_refresh"]
    assert rf["status"] == "ok" and rf["odds_credits"] == 0 and rf["snapshot"] == "tip_1930|pretip_delta"
    assert "DET" in rf["confirmed_teams"] and calls == [[TIP_1930]]      # fixture already had DET's five
    assert r["closed"] + r["no_quote"] == n_open and r["closed"] > 0 and r["mins_to_tip"] == pytest.approx(15.0)
    led = lg.load_ledger(ctx.ledger_path)
    closed = led[led["close_novig_p"].notna()]
    assert (closed["close_kind"] == "tipoff").all() and (closed["close_mins_to_tip"] == 15.0).all()
    assert closed["clv_prob"].notna().all()
    assert (tmp_path / "raw" / "odds" / "2026-11-27_tip_1930_lineup_close.json").exists()


def test_lineup_close_falls_back_to_the_morning_role_snapshot(tmp_path):
    ws.dispatch(flow_ctx(tmp_path, (13, 0), alerts=False), "morning_slate")
    ctx = flow_ctx(tmp_path, (19, 15), alerts=False)
    r = ws.dispatch(ctx, "lineup_close", "tip_1930")[0]
    assert r["role_refresh"]["snapshot"] == "slate|morning_slate"
    assert r["closed"] > 0                                                # morning picks get the tip-off close


def test_manual_morning_slate_and_cli_modes():
    assert set(ws.MODES) == {"morning_slate", "afternoon_refresh", "pretip_delta", "lineup_close", "grade_clv"}
    assert set(ws.LEGACY_MODES) == {"full_slate", "closing_snapshot", "tipoff_close"}
    assert all(m in ws.RUNNERS for m in ws.ALL_MODES)


# --------------------------------------------------------------------------- #
# One pick, one bet: morning_slate logs it, pretip_delta never logs it twice
# --------------------------------------------------------------------------- #
def _priced(line, stake=10.0, **kw):
    return pd.DataFrame([{"event_id": "e1", "market": "player_points", "market_type": "prop", "player": "Jalen Brunson",
                          "team": "NYK", "selection": "over", "line": line, "stake": stake, "best_book": "FanDuel",
                          "best_american": -110, "best_decimal": 1.91, "novig_p": 0.5, "edge": 0.05, **kw}])


def test_log_entries_keeps_one_bet_per_pick_across_a_line_move():
    led, n, d = lg.log_entries(None, _priced(25.5), slate_date="2026-12-14", wave_id="tip_1900", event_ids=["e1"],
                               placed_at=et(12, 0), odds_source="live")
    assert (n, d) == (1, 0)
    led, n, d = lg.log_entries(led, _priced(26.5), slate_date="2026-12-14", wave_id="tip_1900", event_ids=["e1"],
                               placed_at=et(18, 30), odds_source="live")
    assert (n, d, len(led)) == (0, 1, 1) and led.iloc[0]["line"] == 25.5
    # another date is another bet
    _, n, _ = lg.log_entries(led, _priced(26.5), slate_date="2026-12-15", wave_id="tip_1900", event_ids=["e1"],
                             placed_at=et(18, 30), odds_source="live")
    assert n == 1


def test_a_morning_hold_becomes_the_bet_when_pretip_stakes_it():
    held = _priced(25.5, stake=0.0)
    led = lg._append(lg.empty_ledger(), [{**lg._entry_row(held.iloc[0].to_dict(), lg.entry_id(
        "2026-12-14", "e1", "player_points", "Jalen Brunson", "over", 25.5), slate_date="2026-12-14",
        wave_id="tip_1900", placed_at=et(12, 0), odds_source="live"), "stake": 0.0, "status": lg.HELD}])
    led, n, _ = lg.log_entries(led, _priced(25.5), slate_date="2026-12-14", wave_id="tip_1900", event_ids=["e1"],
                               placed_at=et(18, 30), odds_source="live")
    assert n == 1 and len(led) == 1 and led.iloc[0]["status"] == "open" and led.iloc[0]["stake"] == 10.0
    # a staked pick is never re-logged as HELD later
    led2, k = lg.log_held(led, _priced(26.5, stake=0.0), slate_date="2026-12-14", wave_id="tip_1900",
                          event_ids=["e1"], placed_at=et(18, 45), odds_source="live")
    assert k == 0 and len(led2) == 1


def test_reconcile_export_ties_staked_rows_to_the_ledger():
    led, _, _ = lg.log_entries(None, _priced(25.5), slate_date="2026-12-14", wave_id="tip_1900", event_ids=["e1"],
                               placed_at=et(12, 0), odds_source="live")
    row = {"eventId": "e1", "market": "player_points", "player": "Jalen Brunson", "selection": "over", "stake": 10.0,
           "entryId": None, "roleBumpText": None}
    same, moved, unstaked = ws.reconcile_export(
        [{**row, "line": 25.5}, {**row, "line": 26.5}, {**row, "line": 27.5, "stake": 0.0}], led, "2026-12-14")
    assert same["entryId"] == led.iloc[0]["entry_id"] and same["stake"] == 10.0 and same["ledgerCommitted"] is True
    assert moved["stake"] == 0.0 and moved["entryId"] is None and "another line" in moved["roleBumpText"]
    assert moved["ledgerCommitted"] is False
    assert unstaked["stake"] == 0.0 and unstaked["entryId"] is None and "ledgerCommitted" not in unstaked


def test_reconcile_export_zeroes_staked_rows_never_written_to_the_ledger():
    # a staked prop the ledger never logged (e.g. a priced-only run) never reaches Prop Tracker's Core book,
    # even when it already carries an entryId
    led, _, _ = lg.log_entries(None, _priced(25.5), slate_date="2026-12-14", wave_id="tip_1900", event_ids=["e1"],
                               placed_at=et(12, 0), odds_source="live")
    ghost = {"eventId": "e1", "market": "player_rebounds", "player": "Josh Hart", "selection": "under", "line": 9.5,
             "stake": 12.0, "entryId": "deadbeefdeadbeef", "roleBumpText": "REGULAR"}
    (out,) = ws.reconcile_export([ghost], led, "2026-12-14")
    assert out["stake"] == 0.0 and out["ledgerCommitted"] is False
    assert out["roleBumpText"] == "REGULAR · Not in the ledger, $0 here"
    (none_logged,) = ws.reconcile_export([ghost], lg.empty_ledger(), "2026-12-14")
    assert none_logged["stake"] == 0.0 and none_logged["ledgerCommitted"] is False


def test_select_props_always_sends_staked_props_past_the_cap():
    scored = pd.DataFrame([{"event_id": "e1", "market": "player_points", "player": f"P{i}", "selection": "over",
                            "line": 10.5, "hybrid_score": 90 - i, "stake": 0.0} for i in range(5)]
                          + [{"event_id": "e1", "market": "player_points", "player": "Low", "selection": "under",
                              "line": 10.5, "hybrid_score": 20, "stake": 5.0}])
    rows = pts.select_props(scored, max_props=3)
    assert [r["player"] for r in rows] == ["P0", "P1", "Low"]           # staked first, then by score
