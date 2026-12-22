"""True pre-tipoff closing odds (``tipoff_close``, T-15m .. T-5m per tip time) and
Risk-Gate HELD (``stake = 0``) ledger logging / grading."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nba_quant.alerts import telegram_notifier as tg
from nba_quant.pipeline import ledger as lg
from nba_quant.pipeline import wave_scheduler as ws
from nba_quant.pricing import clv_maturity as cm
from nba_quant.pricing.confluence import ROLE_DEMOTED, ROLE_PROMOTED, ROLE_REGULAR, ROLE_UNCONFIRMED
from nba_quant.pricing.ontario_pricer import FLAG_LOW, FLAG_OK, OFFER_COLS, no_vig_from_american

ET = "America/New_York"


def et(h, m=0, day=27):
    return pd.Timestamp(2026, 11, day, h, m, tz=ET).tz_convert("UTC")


def games():
    return pd.DataFrame([
        {"event_id": "g1", "tip_utc": et(19, 0), "home": "DET", "away": "MIL"},
        {"event_id": "g2", "tip_utc": et(19, 30), "home": "MIN", "away": "MEM"},   # same wave, later tip
        {"event_id": "g3", "tip_utc": et(19, 30), "home": "BOS", "away": "NYK"},
        {"event_id": "g4", "tip_utc": et(22, 0), "home": "LAL", "away": "SAC"},
    ])


def entry(**kw):
    base = {"entry_id": "e1", "slate_date": "2026-11-27", "wave_id": "wave_1900", "placed_at": et(18, 20).isoformat(),
            "event_id": "g2", "game_label": "MEM @ MIN", "market": "h2h", "market_type": "mainline", "player": "",
            "team": "MIN", "selection": "home", "line": None, "book": "betmgm", "entry_american": -155,
            "entry_decimal": 1.64516, "entry_novig_p": 0.60, "stake": 10.0, "status": "open", "odds_source": "live"}
    base.update(kw)
    row = {c: None for c in lg.ENTRY_COLS}
    row.update(base)
    return row


def ml_offers(event_id, home_american, away_american, books=("pinnacle", "fanduel", "betmgm")):
    rows = []
    for b in books:
        rows += [{"event_id": event_id, "market": "h2h", "player": "", "line": np.nan, "selection": "home",
                  "book": b, "american": home_american},
                 {"event_id": event_id, "market": "h2h", "player": "", "line": np.nan, "selection": "away",
                  "book": b, "american": away_american}]
    return pd.DataFrame(rows, columns=OFFER_COLS)


def novig(a, b):
    return float(no_vig_from_american([a, b])[0])


# --------------------------------------------------------------------------- #
# Scheduling: one final snapshot per tip time, T-15m .. T-5m
# --------------------------------------------------------------------------- #
def test_tipoff_close_is_scheduled_per_tip_time_in_the_final_window():
    g, waves = ws.group_waves(games())
    tips = ws.group_tips(g)
    assert list(tips["wave_id"]) == ["tip_1900", "tip_1930", "tip_2200"]
    assert sorted(tips.set_index("wave_id").loc["tip_1930", "event_ids"]) == ["g2", "g3"]
    t = tips.set_index("wave_id").loc["tip_1930"].to_dict()
    assert ws.run_window(t, "tipoff_close") == (et(19, 15), et(19, 25))
    # g2/g3 sit in wave_1900, whose closing_snapshot (T-20..T-10 of 7:00 PM) is 40-50 min before their tip
    assert list(waves["wave_id"]) == ["wave_1900", "wave_2200"]
    legacy = ("closing_snapshot", "tipoff_close")                              # manual-only since the 3-stage flow
    assert ws.due_runs(waves, et(19, 20), modes=legacy, tips=tips) == [("tip_1930", "tipoff_close")]
    assert ws.due_runs(waves, et(18, 50), modes=legacy, tips=tips) == [("wave_1900", "closing_snapshot"),
                                                                       ("tip_1900", "tipoff_close")]
    assert ws.due_runs(waves, et(19, 10), modes=legacy, tips=tips) == []       # between windows
    assert ws.due_runs(waves, et(19, 28), modes=legacy, tips=tips) == [("tip_1930", "tipoff_close")]  # late start
    assert ws.due_runs(waves, et(19, 30), modes=legacy, tips=tips) == []       # tipped: never a live price
    assert ws.due_runs(waves, et(19, 20), modes=legacy) == []                  # no tips frame -> wave modes only


def test_a_10_minute_cron_always_lands_one_tick_inside_the_window():
    tips = ws.group_tips(ws.group_waves(games())[0])
    for t in tips.to_dict(orient="records"):
        a, b = ws.run_window(t, "tipoff_close")
        ticks = pd.date_range(a.floor("10min"), b, freq="10min")
        assert sum(a <= x <= b for x in ticks) >= 1


# --------------------------------------------------------------------------- #
# close_entries: true tip-off CLV
# --------------------------------------------------------------------------- #
def test_tipoff_close_recomputes_clv_pct_and_records_minutes_to_tip():
    led = pd.DataFrame([entry(entry_id="a"), entry(entry_id="b", event_id="g3", team="BOS")])
    # provisional close ~T-40m (old wave-level closing_snapshot)
    led, n, _ = lg.close_entries(led, ml_offers("g2", -150, 135), event_ids=["g2"], now=et(18, 50),
                                 kind=lg.CLOSE_PROVISIONAL, tips={"g2": et(19, 30)})
    a = led.set_index("entry_id").loc["a"]
    assert n == 1 and a["close_kind"] == "provisional" and a["close_mins_to_tip"] == 40.0
    # the line moves in the last half hour: the tipoff snapshot (T-8m) replaces the close and the CLV
    led, n, miss = lg.close_entries(led, ml_offers("g2", -175, 155), event_ids=["g2", "g3"], now=et(19, 22),
                                    kind=lg.CLOSE_TIPOFF, tips={"g2": et(19, 30), "g3": et(19, 30)})
    a = led.set_index("entry_id").loc["a"]
    p = novig(-175, 155)
    assert (n, miss) == (1, 1)                                                 # g3 has no quote
    assert a["close_kind"] == "tipoff" and a["close_mins_to_tip"] == 8.0 and a["status"] == "closed"
    assert a["close_novig_p"] == pytest.approx(p)
    assert a["clv_prob"] == pytest.approx(p - 0.60)
    assert a["clv_pct"] == pytest.approx(1.64516 * p - 1)
    assert a["close_at"] == et(19, 22).isoformat()
    # a later provisional pull never overrides the true close
    led2, n, _ = lg.close_entries(led, ml_offers("g2", -120, 100), event_ids=["g2"], now=et(19, 24),
                                  kind=lg.CLOSE_PROVISIONAL)
    assert n == 0 and led2.set_index("entry_id").loc["a", "clv_pct"] == pytest.approx(1.64516 * p - 1)


def test_tipoff_snapshot_without_a_quote_keeps_the_earlier_close():
    led = pd.DataFrame([entry()])
    led, _, _ = lg.close_entries(led, ml_offers("g2", -150, 135), event_ids=["g2"], now=et(18, 50),
                                 kind=lg.CLOSE_PROVISIONAL)
    before = led.iloc[0][["close_novig_p", "clv_pct", "close_kind"]].tolist()
    empty = pd.DataFrame(columns=OFFER_COLS)
    led, n, miss = lg.close_entries(led, empty, event_ids=["g2"], now=et(19, 22), kind=lg.CLOSE_TIPOFF)
    assert (n, miss) == (0, 1) and led.iloc[0][["close_novig_p", "clv_pct", "close_kind"]].tolist() == before


def test_tipoff_close_run_pulls_only_events_with_open_props(tmp_path, monkeypatch):
    led = pd.DataFrame([entry(entry_id="ml"),
                        entry(entry_id="pp", event_id="g3", market="player_points", market_type="prop",
                              player="Jaylen Brown", selection="over", line=24.5, team="BOS", entry_decimal=1.91,
                              entry_novig_p=0.5),
                        entry(entry_id="held", event_id="g3", market="player_points", market_type="prop",
                              player="Jrue Holiday", selection="over", line=12.5, team="BOS", stake=0.0,
                              status=lg.HELD, gate_reason=lg.GATE_DEMOTED, entry_decimal=1.91, entry_novig_p=0.5)])
    path = tmp_path / "ledger" / "predictions_ledger.jsonl"
    lg.save_ledger(led, path)
    calls = {}

    def fake_snapshot(ctx, g, wave_id, run_type, prop_ids):
        calls.update(wave_id=wave_id, run_type=run_type, prop_ids=list(prop_ids))
        return {"credits": [{"last": 6}, {"last": 10}]}

    offers = pd.concat([ml_offers("g2", -175, 155),
                        pd.DataFrame([{"event_id": "g3", "market": "player_points", "player": pl, "line": ln,
                                       "selection": s, "book": b, "american": a}
                                      for pl, ln in (("Jaylen Brown", 24.5), ("Jrue Holiday", 12.5))
                                      for b in ("pinnacle", "fanduel")
                                      for s, a in (("over", -125), ("under", 105))])], ignore_index=True)
    monkeypatch.setattr(ws, "_odds_snapshot", fake_snapshot)
    monkeypatch.setattr(ws.oa, "parse_snapshot", lambda snap, g, player_names=None: (offers, {"credits_remaining": 900}))
    monkeypatch.setattr(ws, "_rerender_clv", lambda ctx, led: None)
    g, _ = ws.group_waves(games())
    tip = ws.group_tips(g).set_index("wave_id").loc["tip_1930"].to_dict() | {"wave_id": "tip_1930"}
    ctx = ws.RunContext(day=pd.Timestamp("2026-11-27"), now=et(19, 20).to_pydatetime(), ledger_path=path,
                        state_path=tmp_path / "state" / "dispatched_runs.json", risk_shadow=False)
    res = ws.run_tipoff_close(ctx, g, tip)
    assert calls == {"wave_id": "tip_1930", "run_type": "tipoff_close", "prop_ids": ["g3"]}   # HELD-only events never pulled
    assert res["closed"] == 2 and res["credits_used"] == 16 and res["mins_to_tip"] == 10.0
    out = lg.load_ledger(path).set_index("entry_id")
    assert (out.loc[["ml", "pp"], "close_kind"] == "tipoff").all()
    assert out.loc["pp", "clv_pct"] == pytest.approx(1.91 * novig(-125, 105) - 1)
    # the HELD row in a pulled event gets CLV for the gate audit but stays HELD
    assert out.loc["held", "status"] == lg.HELD and out.loc["held", "clv_pct"] == pytest.approx(1.91 * novig(-125, 105) - 1)


def test_closing_snapshot_no_longer_spends_credits_unless_provisional(tmp_path, monkeypatch):
    path = tmp_path / "ledger" / "predictions_ledger.jsonl"
    lg.save_ledger(pd.DataFrame([entry()]), path)
    monkeypatch.setattr(ws, "refresh_roles", lambda ctx, g, w: {"summary": {"status": "ok"}})
    monkeypatch.setattr(ws, "_odds_snapshot", lambda *a, **k: pytest.fail("no odds pull at closing_snapshot"))
    g, waves = ws.group_waves(games())
    w = waves.set_index("wave_id").loc["wave_1900"].to_dict() | {"wave_id": "wave_1900"}
    ctx = ws.RunContext(day=pd.Timestamp("2026-11-27"), now=et(18, 45).to_pydatetime(), ledger_path=path)
    res = ws.run_closing_snapshot(ctx, g, w)
    assert res["closed"] == 0 and "tipoff_close" in res["note"]
    assert lg.load_ledger(path).iloc[0]["status"] == "open"


# --------------------------------------------------------------------------- #
# HELD (stake = 0) logging
# --------------------------------------------------------------------------- #
def role_check(label, block):
    return [{"key": "sharp", "icon": "✅", "label": "Pinnacle", "points": 1.0, "detail": "", "block": False},
            {"key": "role", "icon": "❌" if block else "✅", "label": label, "points": 0.0, "detail": "",
             "block": block}]


def priced_row(**kw):
    base = {"event_id": "g2", "market": "player_points", "market_type": "prop", "player": "P", "team": "MIN",
            "selection": "over", "line": 20.5, "best_book": "fanduel", "best_american": -110, "best_decimal": 1.909,
            "novig_p": 0.5, "novig_source": "pinnacle", "model_p": 0.58, "model_p_raw": 0.62, "edge": 0.08,
            "stake": 0.0, "stake_pre_confluence": 12.0, "edge_flag": FLAG_OK, "role_status": ROLE_REGULAR,
            "role_hold": False, "confluence_checks": role_check("Role", False), "game_label": "MEM @ MIN"}
    base.update(kw)
    return base


def held_priced():
    return pd.DataFrame([
        priced_row(player="Unconfirmed Guy", role_status=ROLE_UNCONFIRMED, role_hold=True,
                   confluence_checks=role_check("Role unknown", False)),
        priced_row(player="Demoted Guy", role_status=ROLE_DEMOTED, confluence_checks=role_check("OVER on DEMOTED", True)),
        priced_row(player="Promoted Guy", selection="under", role_status=ROLE_PROMOTED,
                   confluence_checks=role_check("UNDER on PROMOTED", True)),
        priced_row(player="Staked Guy", stake=12.0),                                   # live bet, not HELD
        priced_row(player="Low Confluence Guy"),                                       # other $0 reason: not logged
        priced_row(player="Below Floor Guy", role_status=ROLE_DEMOTED, edge_flag=FLAG_LOW, stake_pre_confluence=0.0,
                   confluence_checks=role_check("OVER on DEMOTED", True)),             # never a candidate
        priced_row(player="Other Game Guy", event_id="g4", role_status=ROLE_UNCONFIRMED, role_hold=True),
        priced_row(market="h2h", market_type="mainline", player="", selection="home", line=np.nan),
    ])


def test_held_candidates_take_only_role_gate_holds_with_reason_and_theoretical_stake():
    h = lg.held_candidates(held_priced()).set_index("player")
    assert set(h.index) == {"Unconfirmed Guy", "Demoted Guy", "Promoted Guy", "Other Game Guy"}
    assert h.loc["Unconfirmed Guy", "gate_reason"] == "ROLE UNCONFIRMED"
    assert h.loc["Demoted Guy", "gate_reason"] == "DEMOTED"
    assert h.loc["Promoted Guy", "gate_reason"] == "PROMOTED"
    assert (h["theoretical_stake"] == 12.0).all()


def test_log_held_writes_stake_zero_HELD_rows_and_dedupes(tmp_path):
    priced = held_priced()
    led, n_new, _ = lg.log_entries(lg.empty_ledger(), priced, slate_date="2026-11-27", wave_id="wave_1900",
                                   event_ids=["g2"], placed_at=et(18, 20), odds_source="live")
    led, n_held = lg.log_held(led, priced, slate_date="2026-11-27", wave_id="wave_1900", event_ids=["g2"],
                              placed_at=et(18, 20), odds_source="live")
    assert (n_new, n_held) == (1, 3)                       # the g4 hold belongs to another wave
    held = led[lg.is_held(led)].set_index("player")
    assert (held["stake"] == 0.0).all() and (held["status"] == "HELD").all()
    assert held.loc["Demoted Guy", "gate_reason"] == "DEMOTED" and held.loc["Demoted Guy", "theoretical_stake"] == 12.0
    assert held.loc["Demoted Guy", "entry_decimal"] == pytest.approx(1.909)
    # survives a save / load round trip and a forced re-run never doubles it
    path = tmp_path / "l.jsonl"
    lg.save_ledger(led, path)
    led = lg.load_ledger(path)
    led, again = lg.log_held(led, priced, slate_date="2026-11-27", wave_id="wave_1900", event_ids=["g2"],
                             placed_at=et(18, 25), odds_source="live")
    assert again == 0 and len(led) == 4
    # HELD stakes never count against the slate cap
    assert lg.committed_stake(led, "2026-11-27") == pytest.approx(12.0)


FINAL = {"completed": True, "home": "MIN", "away": "MEM", "home_pts": 110.0, "away_pts": 100.0,
         "players": {"demoted guy": {"team": "MIN", "MIN": 20, "DNP": 0, "PTS": 15, "REB": 2, "AST": 1, "FG3M": 1},
                     "promoted guy": {"team": "MIN", "MIN": 36, "DNP": 0, "PTS": 25, "REB": 5, "AST": 4, "FG3M": 3},
                     "staked guy": {"team": "MIN", "MIN": 30, "DNP": 0, "PTS": 22, "REB": 3, "AST": 2, "FG3M": 2}}}


def graded_ledger():
    priced = held_priced()
    led, _, _ = lg.log_entries(lg.empty_ledger(), priced, slate_date="2026-11-27", wave_id="wave_1900",
                               event_ids=["g2"], placed_at=et(18, 20), odds_source="live")
    led, _ = lg.log_held(led, priced, slate_date="2026-11-27", wave_id="wave_1900", event_ids=["g2"],
                         placed_at=et(18, 20), odds_source="live")
    led, n = lg.grade_entries(led, {"g2": FINAL}, now=et(9, 0, day=28))
    return led, n


def test_HELD_rows_are_graded_for_their_theoretical_outcome_and_stay_HELD():
    led, n = graded_ledger()
    assert n == 4
    o = led.set_index("player")
    assert o.loc["Staked Guy", "status"] == "graded" and o.loc["Staked Guy", "grade"] == "WIN"      # 22 > 20.5
    assert o.loc["Demoted Guy", "grade"] == "LOSS" and o.loc["Demoted Guy", "status"] == "HELD"     # gate was right
    assert o.loc["Promoted Guy", "grade"] == "LOSS" and o.loc["Promoted Guy", "actual"] == 25       # UNDER 20.5
    assert o.loc["Unconfirmed Guy", "grade"] == "VOID"                                              # did not play
    assert o["graded_at"].notna().all()
    # graded HELD rows are done: a second pass grades nothing
    _, again = lg.grade_entries(led, {"g2": FINAL}, now=et(10, 0, day=28))
    assert again == 0


def test_HELD_rows_never_touch_live_roi_win_rate_or_counts():
    led, _ = graded_ledger()
    counts = lg.ledger_counts(led)
    assert counts == {"n": 1, "open": 0, "closed": 0, "graded": 1, "held": 3, "held_graded": 3}
    assert len(lg.live_entries(led)) == 1
    mat = cm.maturity(led)
    assert mat["n"] == 1
    recap = tg.grade_recap_data(led, "2026-11-27", bankroll=1000.0, live_target=10)
    assert recap["record"] == {"WIN": 1, "LOSS": 0, "PUSH": 0, "VOID": 0} and recap["n_graded"] == 1
    assert recap["risked"] == pytest.approx(12.0) and recap["pnl"] == pytest.approx(round(12.0 * 0.909, 2))
    # CLV tab: HELD rows with a close never enter the live table
    led["close_novig_p"] = 0.55
    tab = lg.ledger_for_clv_tab(led)
    assert len(tab) == 1 and tab["stake"].iloc[0] == 12.0


def test_shadow_correlation_cap_tags_gate_reason_without_touching_the_live_stake():
    led = pd.DataFrame([entry(entry_id="a"), entry(entry_id="b"), entry(entry_id="c")])
    evals = {"a": {"risk_shadow_blocked_reason": "player_cap"}, "b": {"risk_shadow_blocked_reason": None},
             "c": {"risk_shadow_blocked_reason": "slate_cap"}}
    out = lg.tag_shadow_gate(led, evals).set_index("entry_id")
    assert out.loc["a", "gate_reason"] == "SHADOW player_cap"
    assert out.loc["b", "gate_reason"] is None and out.loc["c", "gate_reason"] is None
    assert (out["stake"] == 10.0).all() and (out["status"] == "open").all()


# --------------------------------------------------------------------------- #
# Game lines: $0 shadow picks (300-pick audit: 5-18, -40% ROI)
from datetime import datetime, timezone  # noqa: E402
# --------------------------------------------------------------------------- #
def _mainline_priced():
    from nba_quant.pricing.ontario_pricer import FLAG_OK
    base = {"event_id": "g1", "game_label": "A @ B", "player": "", "team": "B", "line": None, "best_book": "fanduel",
            "best_american": 120.0, "best_decimal": 2.2, "novig_p": 0.45, "novig_source": "pinnacle",
            "model_p_raw": 0.55, "model_p": 0.48, "edge": 0.056, "kelly_frac": 0.01, "edge_flag": FLAG_OK,
            "risk_flag": "", "approved": True, "role_status": ""}
    return pd.DataFrame([
        {**base, "market": "h2h", "market_type": "mainline", "selection": "home", "stake": 9.5},
        {**base, "market": "totals", "market_type": "mainline", "selection": "over", "line": 221.5, "stake": 0.0},
        {**base, "market": "player_points", "market_type": "prop", "player": "P One", "selection": "under",
         "line": 20.5, "stake": 12.0, "role_status": "REGULAR"},
    ])


def test_game_lines_are_staked_at_zero_as_shadow_picks():
    from nba_quant.pricing import risk_gate as rg
    from nba_quant.pricing.ontario_pricer import PricingConfig
    out = rg.apply_mainline_shadow(_mainline_priced(), PricingConfig())
    h2h, total, prop = out.iloc[0], out.iloc[1], out.iloc[2]
    assert h2h["stake"] == 0.0 and h2h["kelly_frac"] == 0.0 and not h2h["approved"]
    assert h2h["mainline_shadow"] and h2h["stake_pre_shadow"] == 9.5 and h2h["risk_flag"] == rg.MAINLINE_SHADOW_FLAG
    assert not total["mainline_shadow"]                       # never staked: not a shadow pick
    assert prop["stake"] == 12.0 and not prop["mainline_shadow"]  # props untouched
    live = rg.apply_mainline_shadow(_mainline_priced(), PricingConfig(mainline_live=True))
    assert live.iloc[0]["stake"] == 9.5 and not live["mainline_shadow"].any()


def test_game_line_shadow_is_logged_held_graded_and_never_live():
    from nba_quant.pricing import parlays as par
    from nba_quant.pricing import risk_gate as rg
    priced = rg.apply_mainline_shadow(_mainline_priced())
    assert "h2h" not in set(par.eligible_legs(priced.assign(guarded=False, hybrid_tier="DIAMOND_HYBRID"))["market"])   # never parlayed
    led, n_new, _ = lg.log_entries(None, priced, slate_date="2026-12-17", wave_id="tip_1900", event_ids=["g1"],
                                   placed_at=datetime(2026, 12, 17, 17, tzinfo=timezone.utc), odds_source="live")
    led, n_held = lg.log_held(led, priced, slate_date="2026-12-17", wave_id="tip_1900", event_ids=["g1"],
                              placed_at=datetime(2026, 12, 17, 17, tzinfo=timezone.utc), odds_source="live")
    assert n_new == 1 and n_held == 1
    sh = led[lg.is_mainline_shadow(led)].iloc[0]
    assert sh["market"] == "h2h" and sh["stake"] == 0.0 and sh["status"] == lg.HELD
    assert sh["gate_reason"] == lg.GATE_MAINLINE_SHADOW and sh["theoretical_stake"] == 9.5
    assert list(lg.live_entries(led)["market"]) == ["player_points"]
    assert lg.ledger_counts(led)["n"] == 1 and lg.ledger_counts(led)["held"] == 1
    # guarded games: the guard's $0, not a shadow pick
    _, n_guarded = lg.log_held(None, priced.assign(guarded=True), slate_date="2026-12-17", wave_id="tip_1900",
                               event_ids=["g1"], placed_at=datetime(2026, 12, 17, 17, tzinfo=timezone.utc),
                               odds_source="live")
    assert n_guarded == 0
    final = {"g1": {"away": "A", "home": "B", "away_pts": 100.0, "home_pts": 110.0, "completed": True,
                    "players": {}}}
    graded, n = lg.grade_entries(led, final, now=datetime(2026, 12, 18, 5, tzinfo=timezone.utc))
    sh = graded[lg.is_mainline_shadow(graded)].iloc[0]
    assert sh["grade"] == "WIN" and sh["status"] == lg.HELD and sh["graded_at"] is not None
