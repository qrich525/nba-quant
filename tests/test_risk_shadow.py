"""Shadow auto-betting risk simulator: correlation caps, calibrated slate cap, drawdown breaker,
and proof that the main Core Quant stakes and MAX_SLATE_EXPOSURE are untouched."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pandas as pd
import pytest

from nba_quant.pipeline import ledger as lg
from nba_quant.pipeline import risk_shadow as rs
from nba_quant.pipeline import wave_scheduler as ws
from nba_quant.pricing import ontario_pricer as op
from nba_quant.pricing.ontario_pricer import PricingConfig

NOW = datetime(2026, 12, 8, 23, 0, tzinfo=timezone.utc)
DATE = "2026-12-08"
_n = iter(range(10_000))


def pick(*, player="", team="AAA", event="g1", market="player_points", selection="over", edge=0.08,
         stake=15.0, wave="wave_1900", date=DATE, decimal=1.91, line=20.5, eid=None):
    i = next(_n)
    return {"entry_id": eid or f"e{i:04d}", "slate_date": date, "wave_id": wave, "event_id": event,
            "game_label": "AAA @ BBB", "market": market, "market_type": "prop" if player else "mainline",
            "player": player, "team": team, "selection": selection, "line": line, "edge": edge,
            "stake": stake, "entry_decimal": decimal, "placed_at": f"{date}T{wave[-4:-2]}:00:00+00:00",
            "status": "open"}


def df(*rows):
    return pd.DataFrame(list(rows))


def by_id(evals):
    return {k: (v["risk_shadow_stake"], v["risk_shadow_blocked_reason"]) for k, v in evals.items()}


# --------------------------------------------------------------------------- #
# Correlation / concentration caps
# --------------------------------------------------------------------------- #
def test_player_cap_keeps_highest_edge_prop_across_waves():
    st = rs.empty_state()
    early = df(pick(player="Star A", edge=0.06, eid="a_low", wave="wave_1900"),
               pick(player="Star A", edge=0.09, eid="a_high", wave="wave_1900", market="player_rebounds"))
    ev = by_id(rs.evaluate_wave(st, early))
    assert ev["a_high"] == (7.5, None)                      # 0.5x of $15
    assert ev["a_low"] == (0.0, rs.PLAYER_CAP)
    late = df(pick(player="Star A", edge=0.20, eid="a_late", wave="wave_2130", event="g1",
                   market="player_assists"))
    assert by_id(rs.evaluate_wave(st, late))["a_late"] == (0.0, rs.PLAYER_CAP)   # wave_1900 already took him


def test_game_cap_two_bets_per_game_across_waves():
    st = rs.empty_state()
    first = df(pick(player="P1", team="AAA", event="g1", edge=0.10, eid="g_1", selection="over"),
               pick(player="P2", team="BBB", event="g1", edge=0.09, eid="g_2", selection="under"),
               pick(player="P3", team="CCC", event="g1", edge=0.08, eid="g_3", selection="over"))
    ev = by_id(rs.evaluate_wave(st, first))
    assert ev["g_1"][1] is None and ev["g_2"][1] is None
    assert ev["g_3"] == (0.0, rs.GAME_CAP)
    later = df(pick(event="g1", market="h2h", selection="home", eid="g_4", edge=0.30, wave="wave_2130"),
               pick(event="g2", market="h2h", selection="home", eid="g_5", edge=0.05, wave="wave_2130"))
    ev2 = by_id(rs.evaluate_wave(st, later))
    assert ev2["g_4"] == (0.0, rs.GAME_CAP) and ev2["g_5"][1] is None


def test_team_direction_cap_two_same_direction_per_team():
    st = rs.empty_state()
    rows = df(pick(player="T1", team="AAA", event="g1", selection="under", edge=0.10, eid="t1"),
              pick(player="T2", team="AAA", event="g2", selection="under", edge=0.09, eid="t2"),
              pick(player="T3", team="AAA", event="g3", selection="under", edge=0.08, eid="t3"),
              pick(player="T4", team="AAA", event="g4", selection="over", edge=0.07, eid="t4"))
    ev = by_id(rs.evaluate_wave(st, rows))
    assert ev["t1"][1] is None and ev["t2"][1] is None
    assert ev["t3"] == (0.0, rs.TEAM_DIR_CAP)
    assert ev["t4"][1] is None                              # OVER is a separate bucket
    late = df(pick(player="T5", team="AAA", event="g5", selection="under", edge=0.5, eid="t5", wave="wave_2200"))
    assert by_id(rs.evaluate_wave(st, late))["t5"] == (0.0, rs.TEAM_DIR_CAP)


def test_blocked_picks_do_not_consume_caps_and_rerun_is_idempotent():
    st = rs.empty_state()
    rows = df(pick(player="X", event="g1", edge=0.10, eid="x1"),
              pick(player="X", event="g1", edge=0.09, eid="x2"),            # player cap
              pick(player="Y", event="g1", edge=0.08, eid="y1"))            # 2nd in game: allowed
    ev = by_id(rs.evaluate_wave(st, rows))
    assert ev["x2"][1] == rs.PLAYER_CAP and ev["y1"][1] is None
    assert rs.evaluate_wave(st, rows) == {}                 # forced re-run: nothing re-evaluated
    assert set(st["picks"]) == {"x1", "x2", "y1"}


# --------------------------------------------------------------------------- #
# Calibrated slate exposure (15%)
# --------------------------------------------------------------------------- #
def test_calibrated_slate_cap_ranks_by_edge_and_carries_across_waves():
    assert rs.CALIBRATED_SLATE_EXPOSURE == op.CALIBRATED_SLATE_EXPOSURE == 0.15
    st = rs.empty_state()
    # 25 independent $15 picks -> $7.50 shadow each; $150 room holds 20
    early = df(*[pick(player=f"E{i}", team=f"T{i}", event=f"ge{i}", edge=0.05 + i / 1000, eid=f"early{i:02d}")
                 for i in range(25)])
    ev = rs.evaluate_wave(st, early)
    taken = sorted((k for k, v in ev.items() if v["risk_shadow_eligible"]))
    assert len(taken) == 20 and sum(v["risk_shadow_stake"] for v in ev.values()) == pytest.approx(150.0)
    assert taken == [f"early{i:02d}" for i in range(5, 25)]          # highest edges kept
    assert all(ev[f"early{i:02d}"]["risk_shadow_blocked_reason"] == rs.SLATE_CAP for i in range(5))
    late = df(pick(player="L", team="TL", event="gl", edge=0.40, eid="late_best", wave="wave_2130"))
    assert by_id(rs.evaluate_wave(st, late))["late_best"] == (0.0, rs.SLATE_CAP)   # early wave used the room
    other_day = df(pick(player="L", team="TL", event="gx", edge=0.06, eid="next_day", date="2026-12-09"))
    assert by_id(rs.evaluate_wave(st, other_day))["next_day"] == (7.5, None)        # cap is per slate date


def test_slate_cap_priority_within_a_wave_and_trim():
    st = rs.empty_state()
    early = df(*[pick(player=f"E{i}", team=f"T{i}", event=f"ge{i}", edge=0.05, eid=f"e{i}") for i in range(18)])
    rs.evaluate_wave(st, early)                                       # $135 used, $15 room
    late = df(pick(player="La", team="TA", event="la", edge=0.06, eid="late_low", wave="wave_2130"),
              pick(player="Lb", team="TB", event="lb", edge=0.12, eid="late_high", wave="wave_2130"),
              pick(player="Lc", team="TC", event="lc", edge=0.09, eid="late_mid", wave="wave_2130"))
    ev = by_id(rs.evaluate_wave(st, late))
    assert ev["late_high"] == (7.5, None) and ev["late_mid"] == (7.5, None)
    assert ev["late_low"] == (0.0, rs.SLATE_CAP)
    st2 = rs.empty_state()
    rs.evaluate_wave(st2, df(*[pick(player=f"E{i}", team=f"T{i}", event=f"ge{i}", eid=f"f{i}") for i in range(19)]))
    trim = rs.evaluate_wave(st2, df(pick(player="Z", team="TZ", event="gz", eid="trim", wave="wave_2130")))
    assert by_id(trim)["trim"] == (7.5, None)
    tiny = rs.evaluate_wave(st2, df(pick(player="Z2", team="TZ2", event="gz2", eid="none", wave="wave_2200")))
    assert by_id(tiny)["none"] == (0.0, rs.SLATE_CAP)


def test_quarter_kelly_scaling_and_single_bet_ceiling():
    st = rs.empty_state()
    ev = by_id(rs.evaluate_wave(st, df(pick(player="Q", stake=15.0, eid="q1"),
                                        pick(player="R", event="g2", stake=4.37, eid="q2"),
                                        pick(player="S", team="CCC", event="g3", stake=40.0, eid="q3"))))
    assert ev["q1"][0] == 7.5 and ev["q2"][0] == 2.18
    assert ev["q3"][0] == 7.5                                # 0.75% of $1,000 ceiling


# --------------------------------------------------------------------------- #
# Drawdown circuit breaker
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("prev,dd,expected", [
    (rs.NORMAL, 0.0, rs.NORMAL), (rs.NORMAL, 0.0799, rs.NORMAL), (rs.NORMAL, 0.08, rs.THROTTLED),
    (rs.THROTTLED, 0.149, rs.THROTTLED), (rs.THROTTLED, 0.15, rs.PAUSED), (rs.NORMAL, 0.20, rs.PAUSED),
    (rs.THROTTLED, 0.05, rs.NORMAL), (rs.PAUSED, 0.12, rs.PAUSED), (rs.PAUSED, 0.10, rs.THROTTLED),
    (rs.PAUSED, 0.02, rs.THROTTLED)])
def test_regime_transitions(prev, dd, expected):
    assert rs.next_regime(prev, dd) == expected


def graded_ledger(evals_rows, grades, decimal=2.0):
    led = df(*evals_rows)
    led["status"] = "graded"
    led["grade"] = [grades[e] for e in led["entry_id"]]
    led["entry_decimal"] = decimal
    led["graded_at"] = [f"{DATE}T23:{i:02d}:00+00:00" for i in range(len(led))]
    return led


def test_yellow_throttle_halves_stake_and_raises_min_edge():
    st = rs.empty_state()
    st.update(peak_equity=1000.0, current_equity=910.0, regime=rs.THROTTLED, drawdown_pct=0.09)
    cfg = PricingConfig()
    floor = cfg.min_edge_prop
    ev = by_id(rs.evaluate_wave(st, df(pick(player="A", stake=15.0, edge=floor + 0.02, eid="ok"),
                                        pick(player="B", event="g2", stake=15.0, edge=floor + 0.005,
                                             eid="thin"))))
    assert ev["ok"] == (3.75, None)                          # 15 * 0.5 * 0.5
    assert ev["thin"] == (0.0, rs.THROTTLE_EDGE)
    assert all(e["risk_shadow_regime"] == rs.THROTTLED for e in st["picks"].values())


def test_red_pause_blocks_then_recovers_at_half_size():
    st = rs.empty_state()
    # a $1,000 bankroll and $7.50 shadow bets: drive equity down with losses at a stake the
    # simulator records (stake set directly, as if many waves had been taken)
    losers = [pick(player=f"L{i}", team=f"T{i}", event=f"gl{i}", eid=f"loss{i}", date="2026-12-01") for i in range(20)]
    rs.evaluate_wave(st, df(*losers))
    for i in range(20):
        st["picks"][f"loss{i}"]["risk_shadow_stake"] = 8.0                 # 20 x $8 = $160 loss -> 16% DD
    led = graded_ledger(losers, {f"loss{i}": "LOSS" for i in range(20)})
    assert rs.settle(st, led, now=NOW) == 20
    assert st["current_equity"] == 840.0 and st["peak_equity"] == 1000.0
    assert st["drawdown_pct"] == pytest.approx(0.16) and st["max_drawdown_pct"] == pytest.approx(0.16)
    assert st["regime"] == rs.PAUSED
    # the 8% crossing throttled first, then 15% paused
    regimes = [st["picks"][f"loss{i}"]["regime_after"] for i in range(20)]
    assert regimes[9] == rs.THROTTLED and regimes[18] == rs.PAUSED

    # paused: every pick is blocked at $0 by the circuit breaker, paper-traded at the 0.5x resume size
    paused = [pick(player=f"W{i}", team=f"U{i}", event=f"gw{i}", eid=f"win{i}", stake=15.0,
                   date="2026-12-02") for i in range(20)]
    ev = rs.evaluate_wave(st, df(*paused))
    assert all(e["risk_shadow_stake"] == 0.0 and e["risk_shadow_blocked_reason"] == rs.BREAKER
               and not e["risk_shadow_eligible"] and e["risk_shadow_regime"] == rs.PAUSED for e in ev.values())
    assert all(e["risk_shadow_paper_stake"] == 3.75 for e in ev.values())
    taken_before = st["n_taken"]
    # paper wins at even money: +$3.75 each; need equity >= $900 (10% DD) -> 16 wins
    led2 = graded_ledger(paused[:15], {f"win{i}": "WIN" for i in range(15)})
    rs.settle(st, led2, now=NOW)
    assert st["current_equity"] == pytest.approx(896.25) and st["regime"] == rs.PAUSED
    led3 = graded_ledger(paused[15:16], {"win15": "WIN"})
    rs.settle(st, led3, now=NOW)
    assert st["current_equity"] == pytest.approx(900.0) and st["regime"] == rs.THROTTLED   # resumed at 0.5x
    assert st["n_taken"] == taken_before                     # paper picks never count as taken
    assert st["paper_pnl"] == pytest.approx(60.0)
    resumed = rs.evaluate_wave(st, df(pick(player="New", event="gn", stake=15.0, edge=0.10, eid="fresh",
                                           date="2026-12-03")))
    assert by_id(resumed)["fresh"] == (3.75, None)


# --------------------------------------------------------------------------- #
# Settlement + comparison line
# --------------------------------------------------------------------------- #
def test_settle_tracks_both_bankrolls_and_line():
    st = rs.empty_state()
    rows = [pick(player="A", eid="s1", stake=10.0), pick(player="A", eid="s2", stake=10.0, edge=0.05),
            pick(player="B", event="g2", eid="s3", stake=10.0)]
    rs.evaluate_wave(st, df(*rows))
    led = graded_ledger(rows, {"s1": "WIN", "s2": "LOSS", "s3": "LOSS"})
    assert rs.settle(st, led, now=NOW) == 3
    assert rs.settle(st, led, now=NOW) == 0                  # already settled
    c = rs.comparison(st)
    assert c["uncapped"]["picks"] == 3 and c["uncapped"]["roi"] == pytest.approx(-10 / 30, abs=1e-4)
    assert c["shadow"]["picks"] == 2 and c["shadow"]["roi"] == 0.0           # s2 blocked by player cap
    line = rs.comparison_line(st)
    assert line.startswith("Uncapped Core Quant: 3 picks") and "Risk-Guarded Shadow: 2 picks" in line
    assert "\n" not in line


# --------------------------------------------------------------------------- #
# Main Core Quant ledger untouched
# --------------------------------------------------------------------------- #
def test_main_exposure_constants_untouched():
    assert op.MAX_SLATE_EXPOSURE == 1.0
    assert PricingConfig().max_slate_exposure == 1.0 and PricingConfig().max_stake == 0.015


def test_annotate_ledger_never_changes_stakes():
    st = rs.empty_state()
    rows = [pick(player="A", eid="m1", stake=15.0), pick(player="A", eid="m2", stake=12.34)]
    led = df(*rows)
    before = led.copy()
    ev = rs.evaluate_wave(st, led)
    out = rs.annotate_ledger(led, ev)
    pd.testing.assert_frame_equal(led, before)                # input untouched
    pd.testing.assert_frame_equal(out[before.columns], before)
    assert list(out["risk_shadow_stake"]) == [7.5, 0.0]
    assert list(out["risk_shadow_blocked_reason"]) == [None, rs.PLAYER_CAP]
    assert list(out["risk_shadow_regime"]) == [rs.NORMAL, rs.NORMAL]


def test_pipeline_stakes_identical_with_and_without_shadow(tmp_path):
    from test_phase4_pipeline import et, make_ctx, replace_ctx
    from nba_quant.pricing.confluence import ConfluenceConfig

    on = make_ctx(tmp_path / "on", et(18, 20), confluence=ConfluenceConfig(enabled=False))
    off = make_ctx(tmp_path / "off", et(18, 20), confluence=ConfluenceConfig(enabled=False), risk_shadow=False)
    r_on = ws.dispatch(on, "full_slate", "wave_1900")[0]
    r_off = ws.dispatch(off, "full_slate", "wave_1900")[0]
    assert r_on["stake_total"] == r_off["stake_total"] and r_on["staked"] == r_off["staked"]
    l_on, l_off = lg.load_ledger(on.ledger_path), lg.load_ledger(off.ledger_path)
    assert list(l_on["stake"]) == list(l_off["stake"]) and list(l_on["entry_id"]) == list(l_off["entry_id"])
    assert set(rs.LEDGER_FIELDS) <= set(l_on.columns) and not set(rs.LEDGER_FIELDS) & set(l_off.columns)
    assert r_on["risk_shadow"]["evaluated"] == len(lg.live_entries(l_on)) and r_off.get("risk_shadow") is None
    state_path = ws.risk_shadow_path(on)
    assert state_path.name == "risk_shadow_ledger.json" and state_path.parent == on.state_path.parent
    state = json.loads(state_path.read_text(encoding="utf-8"))
    live_on = lg.live_entries(l_on)                               # $0 game-line shadow rows are never sized
    assert set(state["picks"]) == set(live_on["entry_id"])
    assert (pd.to_numeric(live_on["risk_shadow_stake"]) <= pd.to_numeric(live_on["stake"]) * 0.5 + 1e-9).all()

    g = ws.dispatch(replace_ctx(on, now=et(9, 0, day=28).to_pydatetime()), "grade_clv", "wave_1900")[0]
    assert g["risk_shadow"]["settled"] == len(live_on)
    assert g["risk_shadow"]["summary"].startswith("Uncapped Core Quant:")
    assert lg.load_ledger(on.ledger_path)["stake"].tolist() == l_on["stake"].tolist()
    runs = json.loads(on.state_path.read_text(encoding="utf-8"))["runs"]
    assert "Risk-Guarded Shadow" in runs["2026-11-27|wave_1900|grade_clv"]["summary"]["risk_shadow"]["summary"]


def test_prop_tracker_payload_schema_unchanged_by_shadow_fields():
    from nba_quant.export.prop_tracker_sync import prop_row
    base = pick(player="A", eid="p1")
    tagged = {**base, "risk_shadow_eligible": True, "risk_shadow_stake": 7.5, "risk_shadow_blocked_reason": None,
              "risk_shadow_regime": rs.NORMAL}
    assert prop_row(tagged) == prop_row(base)
