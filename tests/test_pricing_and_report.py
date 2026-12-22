"""Phase 3: Ontario pricer, risk gate / lineup guard, parlays, CLV and the HTML report."""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from nba_quant import PROCESSED_DIR
from nba_quant.pricing import clv as clv_mod
from nba_quant.pricing import ontario_pricer as op
from nba_quant.pricing import parlays as par
from nba_quant.pricing import risk_gate as rg
from nba_quant.report import build_html_report as rep

NOW = datetime(2026, 11, 27, 22, 0, tzinfo=timezone.utc)
ON = list(op.ON_BOOKS)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def offers_for(eid, market, line, prices: dict, player="") -> list[dict]:
    """prices: book -> {selection: american}."""
    return [{"event_id": eid, "market": market, "player": player, "line": line, "selection": s, "book": b,
             "american": a} for b, q in prices.items() for s, a in q.items()]


def mp_row(eid, market, line, sel, p, player="", team=""):
    return {"event_id": eid, "market": market, "player": player, "line": line, "selection": sel,
            "model_p_raw": p, "team": team, "game_label": f"G{eid}"}


def two_way_model(eid, market, line, p_first, player=""):
    a, b = op.MARKET_SELECTIONS[market]
    return [mp_row(eid, market, line, a, p_first, player), mp_row(eid, market, line, b, 1 - p_first, player)]


NO_SHRINK = op.PricingConfig(alpha_mainline=1.0, alpha_prop=1.0)


# --------------------------------------------------------------------------- #
# Odds math and no-vig
# --------------------------------------------------------------------------- #
def test_american_decimal_roundtrip():
    assert op.american_to_decimal(-110) == pytest.approx(1.909090909)
    assert op.american_to_decimal(+150) == pytest.approx(2.5)
    assert op.american_to_decimal(100) == pytest.approx(2.0)
    for a in (-400, -110, 100, 135, 600):
        assert op.decimal_to_american(op.american_to_decimal(a)) == a
    with pytest.raises(ValueError):
        op.american_to_decimal(50)


def test_no_vig_two_way_proportional():
    p = op.no_vig_from_american([-110, -110])
    assert p == pytest.approx([0.5, 0.5])
    p = op.no_vig_from_american([-150, +130])
    q = np.array([0.6, 1 / 2.3])
    assert p == pytest.approx(q / q.sum())
    assert p.sum() == pytest.approx(1.0)


def test_no_vig_multi_way_and_methods():
    implied = [1 / 2.6, 1 / 3.4, 1 / 3.1]            # 3-way, ~9% overround
    for m in ("proportional", "shin", "power"):
        p = op.no_vig(implied, m)
        assert p.sum() == pytest.approx(1.0) and np.all(p > 0)
    # favourite-longshot: Shin and power take more margin off the longshot than proportional
    q = [1 / 1.25, 1 / 4.2]
    prop, shin, power = op.no_vig(q, "proportional"), op.no_vig(q, "shin"), op.no_vig(q, "power")
    assert shin[1] < prop[1] and power[1] < prop[1]
    assert op.overround(implied) == pytest.approx(sum(implied) - 1)
    with pytest.raises(ValueError):
        op.no_vig([0.5])


def test_shrinkage_blends_toward_market():
    assert float(op.shrink_to_market(0.60, 0.50, 0.0)) == pytest.approx(0.50)
    assert float(op.shrink_to_market(0.60, 0.50, 1.0)) == pytest.approx(0.60)
    mid = float(op.shrink_to_market(0.60, 0.50, 0.25))
    assert 0.50 < mid < 0.60
    # log-odds blend: logit(mid) = 0.25 * logit(0.6)
    assert np.log(mid / (1 - mid)) == pytest.approx(0.25 * np.log(0.6 / 0.4))
    assert float(op.shrink_to_market(0.60, np.nan, 0.25)) == pytest.approx(0.60)   # no market -> raw
    with pytest.raises(ValueError):
        op.shrink_to_market(0.6, 0.5, 1.5)


# --------------------------------------------------------------------------- #
# Consensus filtering
# --------------------------------------------------------------------------- #
def test_consensus_prefers_pinnacle_then_two_on_books():
    sels = ("home", "away")
    q = {"pinnacle": {"home": -120, "away": +110}, "fanduel": {"home": -130, "away": +110}}
    nv, src, n = op.consensus_benchmark(q, sels)
    assert src == op.SRC_PINNACLE and n == 1
    assert nv["home"] == pytest.approx(op.no_vig_from_american([-120, 110])[0])

    q = {"fanduel": {"home": -130, "away": +110}, "draftkings": {"home": -120, "away": +100},
         "betmgm": {"home": -125, "away": +105}}
    nv, src, n = op.consensus_benchmark(q, sels)
    assert src == op.SRC_CONSENSUS and n == 3
    assert sum(nv.values()) == pytest.approx(1.0)

    nv, src, n = op.consensus_benchmark({"fanduel": {"home": -130, "away": +110}}, sels)
    assert src == op.SRC_SINGLE
    nv, src, n = op.consensus_benchmark({"fanduel": {"home": -130}}, sels)    # incomplete quote
    assert src == op.SRC_NONE


def test_single_book_is_never_staked_but_two_books_are():
    # model 0.54 vs fair ~0.47 -> big edge; one book only
    single = offers_for("1", "h2h", np.nan, {"fanduel": {"home": +105, "away": -125}})
    mp = pd.DataFrame(two_way_model("1", "h2h", np.nan, 0.54))
    p = op.price_offers(pd.DataFrame(single), mp, NO_SHRINK)
    home = p[p.selection == "home"].iloc[0]
    assert home.novig_source == op.SRC_SINGLE
    assert home.risk_flag == op.RISK_SINGLE_BOOK and home.stake == 0
    two = single + offers_for("1", "h2h", np.nan, {"draftkings": {"home": +100, "away": -120}})
    p = op.price_offers(pd.DataFrame(two), mp, NO_SHRINK)
    home = p[p.selection == "home"].iloc[0]
    assert home.novig_source == op.SRC_CONSENSUS and home.n_consensus_books == 2
    assert home.best_book == "fanduel" and home.best_american == 105
    assert home.edge == pytest.approx(0.54 * 2.05 - 1)
    assert home.stake > 0 and home.risk_flag == ""


def test_pinnacle_is_benchmark_not_bettable_and_off_line_books_dropped():
    o = offers_for("2", "spreads", -4.5, {"pinnacle": {"home": -105, "away": -105},
                                         "fanduel": {"home": -110, "away": -110},
                                         "betmgm": {"home": +120, "away": -140}})
    o += offers_for("2", "spreads", -3.5, {"draftkings": {"home": -150, "away": +130}})   # off the market line
    mp = pd.DataFrame(two_way_model("2", "spreads", -4.5, 0.55))
    p = op.price_offers(pd.DataFrame(o), mp, NO_SHRINK)
    assert set(p["line"]) == {-4.5}
    home = p[p.selection == "home"].iloc[0]
    assert home.best_book == "betmgm" and home.n_books_off_line == 1
    assert home.novig_source == op.SRC_PINNACLE
    assert {d["book"] for d in home.ladder} == {"pinnacle", "fanduel", "betmgm"}
    assert home.ladder[0]["book"] == "pinnacle"


# --------------------------------------------------------------------------- #
# Edge floors, Kelly and caps
# --------------------------------------------------------------------------- #
def _book_pair(price_first, price_second, books=("fanduel", "draftkings")):
    return {b: {"x": price_first, "y": price_second} for b in books}


def test_min_edge_floors_differ_for_mainlines_and_props():
    # ~4% EV at +100 (decimal 2.00) with p = 0.52 => edge 0.04: mainline yes (3.5%), prop no (4.5%)
    ml = offers_for("3", "h2h", np.nan, {b: {"home": +100, "away": -120} for b in ("fanduel", "draftkings")})
    pr = offers_for("3", "player_points", 20.5, {b: {"over": +100, "under": -120} for b in ("fanduel", "draftkings")},
                    player="A Player")
    mp = pd.DataFrame(two_way_model("3", "h2h", np.nan, 0.52) + two_way_model("3", "player_points", 20.5, 0.52, "A Player"))
    p = op.price_offers(pd.DataFrame(ml + pr), mp, NO_SHRINK)
    home = p[(p.market == "h2h") & (p.selection == "home")].iloc[0]
    over = p[(p.market == "player_points") & (p.selection == "over")].iloc[0]
    assert home.edge == pytest.approx(0.04) and over.edge == pytest.approx(0.04)
    assert home.edge_flag == op.FLAG_OK and home.stake > 0
    assert over.edge_flag == op.FLAG_LOW and over.stake == 0
    cfg = op.PricingConfig(alpha_mainline=1.0, alpha_prop=1.0, min_edge_prop=0.035)
    assert op.price_offers(pd.DataFrame(ml + pr), mp, cfg).query("market == 'player_points' and selection == 'over'") \
        .stake.iloc[0] > 0


def test_stale_edge_cap_blocks_stake():
    o = offers_for("4", "h2h", np.nan, {b: {"home": +100, "away": -120} for b in ("fanduel", "draftkings")})
    p = op.price_offers(pd.DataFrame(o), pd.DataFrame(two_way_model("4", "h2h", np.nan, 0.70)), NO_SHRINK)
    home = p[p.selection == "home"].iloc[0]
    assert home.edge_pts > 0.08 and home.edge_flag == op.FLAG_STALE and home.stake == 0


def test_kelly_fraction_and_single_bet_cap():
    assert float(op.kelly_fraction(0.55, 2.0, 1.0, 1.0)) == pytest.approx(0.10)
    assert float(op.kelly_fraction(0.55, 2.0, 0.25, 1.0)) == pytest.approx(0.025)
    assert float(op.kelly_fraction(0.55, 2.0, 0.25, 0.015)) == pytest.approx(0.015)
    assert float(op.kelly_fraction(0.40, 2.0)) == 0.0
    o = offers_for("5", "h2h", np.nan, {b: {"home": +110, "away": -130} for b in ("fanduel", "draftkings")})
    p = op.price_offers(pd.DataFrame(o), pd.DataFrame(two_way_model("5", "h2h", np.nan, 0.52)), NO_SHRINK)
    assert p[p.selection == "home"].stake.iloc[0] == pytest.approx(15.00)     # 1.5% of $1,000


def test_slate_cap_holds_total_to_15_percent_pinnacle_first():
    rows, mps = [], []
    for i in range(12):
        eid = f"E{i}"
        books = {b: {"home": +110, "away": -130} for b in ("fanduel", "draftkings")}
        if i == 11:
            books["pinnacle"] = {"home": +102, "away": -112}
        rows += offers_for(eid, "h2h", np.nan, books)
        mps += two_way_model(eid, "h2h", np.nan, 0.52 if i != 11 else 0.53)
    # the cap mechanism at the post-calibration 15% (the default is uncapped while the CLV sample builds)
    from dataclasses import replace as dc_replace
    cfg = dc_replace(NO_SHRINK, max_slate_exposure=op.CALIBRATED_SLATE_EXPOSURE)
    p = op.price_offers(pd.DataFrame(rows), pd.DataFrame(mps), cfg)
    assert p.stake.sum() == pytest.approx(12 * 15.0)
    assert op.apply_slate_cap(p, NO_SHRINK).stake.sum() == pytest.approx(12 * 15.0)   # default: uncapped
    c = op.apply_slate_cap(p, cfg)
    assert c.stake.sum() == pytest.approx(150.0)
    assert c.stake.max() <= 15.0 + 1e-9
    pin = c[(c.event_id == "E11") & (c.selection == "home")].iloc[0]
    assert pin.novig_source == op.SRC_PINNACLE and pin.stake == pytest.approx(15.0)
    assert (c.risk_flag == op.RISK_SLATE_CAP).sum() == 2 and c.slate_capped.sum() == 2


# --------------------------------------------------------------------------- #
# Lineup / injury guard
# --------------------------------------------------------------------------- #
def player_history(n_games=10):
    """Team AAA: Star (key, high minutes + usage), Role (bench); team BBB: Big (key), Hurt (missed last 4)."""
    rows = []
    for g in range(n_games):
        d = pd.Timestamp("2026-11-01") + pd.Timedelta(days=g)
        for team, pid, name, mins, start, fga in (("AAA", 1, "Star Player", 36, 1, 22), ("AAA", 2, "Role Guy", 14, 0, 4),
                                                  ("AAA", 3, "Other Starter", 26, 1, 2),
                                                  ("BBB", 4, "Big Man", 33, 1, 14), ("BBB", 5, "Hurt Wing", 34, 1, 15),
                                                  ("BBB", 6, "Bench Guy", 18, 0, 6)):
            if pid == 5 and g >= n_games - 4:
                continue
            rows.append({"PLAYER_ID": pid, "PLAYER_NAME": name, "TEAM_ABBREVIATION": team, "GAME_ID": f"{team}{g}",
                         "GAME_DATE": d, "MIN": mins, "FGA": fga, "FTA": 4, "TOV": 2, "STARTER": start, "DNP": 0})
    return pd.DataFrame(rows)


def test_identify_key_players_and_known_absence():
    kp = rg.identify_key_players(player_history()).set_index("player")
    assert kp.at["Star Player", "is_key"] and kp.at["Big Man", "is_key"]
    assert not kp.at["Role Guy", "is_key"] and not kp.at["Bench Guy", "is_key"]
    assert not kp.at["Other Starter", "is_key"]          # starter but low minutes and low usage
    assert kp.at["Hurt Wing", "known_absence"] and not kp.at["Hurt Wing", "is_key"]


GAMES = pd.DataFrame([{"event_id": "G1", "home": "AAA", "away": "BBB"}])


@pytest.mark.parametrize("status,guarded", [("OUT", True), ("DOUBTFUL", True), ("QUESTIONABLE", False),
                                            ("PROBABLE", False)])
def test_guard_on_key_starter_status(status, guarded):
    kp = rg.identify_key_players(player_history())
    inj = pd.DataFrame([{"team": "AAA", "player": "Star Player", "status": status}])
    g = rg.lineup_guard(GAMES, kp, inj, None)
    assert bool(g.guarded.iloc[0]) is guarded
    if guarded:
        assert g.reason.iloc[0].startswith(rg.GUARD_LABEL) and "Star Player" in g.reason.iloc[0]


def test_guard_ignores_bench_player_and_flags_missing_from_lineup():
    kp = rg.identify_key_players(player_history())
    inj = pd.DataFrame([{"team": "AAA", "player": "Role Guy", "status": "OUT"}])
    assert not rg.lineup_guard(GAMES, kp, inj, None).guarded.iloc[0]
    lineups = {"AAA": ["Star Player", "Other Starter"], "BBB": ["Bench Guy"]}      # Big Man missing
    g = rg.lineup_guard(GAMES, kp, None, lineups)
    assert g.guarded.iloc[0] and "Big Man (BBB) missing from expected lineup" in g.reason.iloc[0]
    # a team with no lineup feed is reported, not guarded
    g = rg.lineup_guard(GAMES, kp, None, {"AAA": ["Star Player"]})
    assert not g.guarded.iloc[0] and g.teams_without_lineup_feed.iloc[0] == ["BBB"]


def guarded_slate():
    o = offers_for("G1", "h2h", np.nan, {b: {"home": +110, "away": -130} for b in ("fanduel", "draftkings")})
    o += offers_for("G1", "player_points", 25.5, {b: {"over": +110, "under": -130} for b in ("fanduel", "draftkings")},
                    player="Big Man")
    o += offers_for("G2", "h2h", np.nan, {b: {"home": +110, "away": -130} for b in ("fanduel", "draftkings")})
    mp = (two_way_model("G1", "h2h", np.nan, 0.52) + two_way_model("G1", "player_points", 25.5, 0.52, "Big Man")
          + two_way_model("G2", "h2h", np.nan, 0.52))
    return op.price_offers(pd.DataFrame(o), pd.DataFrame(mp), NO_SHRINK)


def test_guard_zeroes_every_market_in_the_game_and_blocks_parlays():
    priced = guarded_slate()
    assert priced[priced.event_id == "G1"].stake.sum() > 0
    guards = pd.DataFrame([{"event_id": "G1", "guarded": True, "reason": "⚠️ GUARDED: Star Player (AAA) OUT",
                            "details": [], "teams_without_lineup_feed": []},
                           {"event_id": "G2", "guarded": False, "reason": "", "details": [],
                            "teams_without_lineup_feed": []}])
    out = rg.apply_guards(priced, guards)
    g1 = out[out.event_id == "G1"]
    assert (g1.stake == 0).all() and g1.guarded.all() and g1.risk_flag.str.contains("GUARDED").all()
    assert out[out.event_id == "G2"].stake.sum() > 0
    legs = par.eligible_legs(out)
    assert "G1" not in set(legs.event_id)


# --------------------------------------------------------------------------- #
# Risk gate
# --------------------------------------------------------------------------- #
TEAM_OK = pd.DataFrame([{"pred_home_pts": 114.0, "pred_away_pts": 109.0, "p_home_win": 0.64}])
PROPS_OK = pd.DataFrame([{"proj_min": 34.0}])


def gate(priced, fetched_minutes_ago=5, **kw):
    kw.setdefault("team_proj", TEAM_OK)
    kw.setdefault("prop_proj", PROPS_OK)
    return rg.finalize_slate(priced, cfg=NO_SHRINK, odds_fetched_at=NOW - timedelta(minutes=fetched_minutes_ago),
                             now=NOW, **kw)


def test_gate_pass_warn_fail():
    priced = guarded_slate()
    out, res = gate(priced)
    assert res["status"] == rg.PASS and out.stake.sum() > 0
    assert {c["name"] for c in res["checks"]} == {"exposure", "odds_freshness", "sharp_coverage", "model_outputs",
                                                  "lineup_guard"}
    _, res = gate(priced, fetched_minutes_ago=30)
    assert res["status"] == rg.WARN
    _, res = gate(priced, sample_odds=True)
    assert res["status"] == rg.WARN
    out, res = gate(priced, fetched_minutes_ago=90)
    assert res["status"] == rg.FAIL
    assert out.stake.sum() == 0 and (out.risk_flag == rg.RISK_GATE_FAIL).any()


def test_gate_fails_on_invalid_model_outputs_and_low_coverage():
    priced = guarded_slate()
    bad = TEAM_OK.assign(pred_home_pts=np.nan)
    out, res = gate(priced, team_proj=bad)
    assert res["status"] == rg.FAIL and out.stake.sum() == 0
    out, res = gate(priced, prop_proj=pd.DataFrame([{"proj_min": 55.0}]))
    assert res["status"] == rg.FAIL
    single = op.price_offers(pd.DataFrame(offers_for("S", "h2h", np.nan, {"fanduel": {"home": -110, "away": -110}})),
                             pd.DataFrame(two_way_model("S", "h2h", np.nan, 0.5)), NO_SHRINK)
    _, res = gate(single)
    cov = next(c for c in res["checks"] if c["name"] == "sharp_coverage")
    assert cov["status"] == rg.FAIL and res["status"] == rg.FAIL


def test_gate_warns_on_guard_and_exposure_trim():
    priced = guarded_slate()
    guards = pd.DataFrame([{"event_id": "G1", "guarded": True, "reason": "⚠️ GUARDED: X", "details": [],
                            "teams_without_lineup_feed": []}])
    out, res = gate(priced, guards=guards)
    lg = next(c for c in res["checks"] if c["name"] == "lineup_guard")
    assert lg["status"] == rg.WARN and res["status"] == rg.WARN
    assert out[out.event_id == "G1"].stake.sum() == 0
    res = rg.evaluate_slate(out.assign(stake=20.0), cfg=NO_SHRINK, odds_fetched_at=NOW, now=NOW,
                            team_proj=TEAM_OK, prop_proj=PROPS_OK)
    assert next(c for c in res["checks"] if c["name"] == "exposure")["status"] == rg.FAIL   # $20 > 1.5% cap


# --------------------------------------------------------------------------- #
# Parlays and CLV
# --------------------------------------------------------------------------- #
def test_parlays_cross_game_common_book_and_hedge():
    rows, mps = [], []
    for i in range(3):
        rows += offers_for(f"P{i}", "h2h", np.nan, {"fanduel": {"home": +120, "away": -140},
                                                   "draftkings": {"home": +115, "away": -135}})
        mps += two_way_model(f"P{i}", "h2h", np.nan, 0.50)
    priced = op.price_offers(pd.DataFrame(rows), pd.DataFrame(mps), NO_SHRINK).assign(hybrid_tier="DIAMOND_HYBRID")
    t = par.build_parlays(priced, NO_SHRINK, room=150.0)
    assert list(t.n_legs) == [2]                              # three legs: one 2-leg ticket, the third sits out
    top = t.iloc[0]
    assert top.book == "fanduel" and top.decimal == pytest.approx(2.2 ** 2)
    assert top.joint_prob == pytest.approx(0.25) and top.ev == pytest.approx(0.25 * 2.2 ** 2 - 1)
    assert len(set(top.event_ids)) == 2
    assert (t.stake <= 0.005 * 1000 + 1e-9).all()
    assert par.build_parlays(priced, NO_SHRINK, room=0.0).stake.sum() == 0
    h = par.hedge_calculator(10, 6.0, 1.91)
    assert h["lock_stake"] == pytest.approx(60 / 1.91)
    assert h["lock_profit"] == pytest.approx(60 - 10 - 60 / 1.91)
    rr = par.round_robin([2.0, 2.0, 2.0], 2, 1.0, probs=[0.5, 0.5, 0.5])
    assert rr["n_combos"] == 3 and rr["tiers"][3]["return_max"] == pytest.approx(12.0)
    assert rr["ev"] == pytest.approx(0.0)


def test_clv_table_math():
    ledger = pd.DataFrame([
        {"placed_at": "2026-11-01", "event_id": "1", "label": "A ML", "market": "h2h", "book": "fanduel",
         "entry_decimal": 2.10, "entry_novig_p": 0.48, "close_novig_p": 0.52, "stake": 10.0, "result": 1},
        {"placed_at": "2026-11-02", "event_id": "2", "label": "B ML", "market": "h2h", "book": "betmgm",
         "entry_decimal": 1.80, "entry_novig_p": 0.55, "close_novig_p": 0.53, "stake": 5.0, "result": 0},
    ])
    t = clv_mod.clv_table(ledger)
    assert t.clv_pct.tolist() == pytest.approx([2.10 * 0.52 - 1, 1.80 * 0.53 - 1])
    assert t.beat_close.tolist() == [True, False]
    assert t.realized_pnl.tolist() == pytest.approx([11.0, -5.0])
    assert t.cum_realized_pnl.iloc[-1] == pytest.approx(6.0)
    assert t.cum_expected_clv.iloc[-1] == pytest.approx(10 * (2.10 * 0.52 - 1) + 5 * (1.80 * 0.53 - 1))
    s = clv_mod.clv_summary(t)
    assert s["n"] == 2 and s["beat_close_rate"] == 0.5 and s["roi"] == pytest.approx(6 / 15)


# --------------------------------------------------------------------------- #
# HTML report
# --------------------------------------------------------------------------- #
def fake_slate():
    games = pd.DataFrame([
        {"event_id": "G1", "game_date": pd.Timestamp("2026-11-27"), "home": "AAA", "away": "BBB", "is_neutral": 0,
         "is_cup": 1, "home_rest": 2, "away_rest": 1, "home_b2b": 0, "away_b2b": 1, "pred_pace": 99.0,
         "pred_home_pts": 115.2, "pred_away_pts": 108.4, "pred_spread": 6.8, "pred_total": 223.6,
         "p_home_win": 0.71, "game_label": "BBB @ AAA"},
        {"event_id": "G2", "game_date": pd.Timestamp("2026-11-27"), "home": "CCC", "away": "DDD", "is_neutral": 0,
         "is_cup": 0, "home_rest": 1, "away_rest": 2, "home_b2b": 1, "away_b2b": 0, "pred_pace": 101.0,
         "pred_home_pts": 110.0, "pred_away_pts": 112.5, "pred_spread": -2.5, "pred_total": 222.5,
         "p_home_win": 0.42, "game_label": "DDD @ CCC"}])
    players = pd.DataFrame([{"row": 0, "event_id": "G2", "player_id": 9, "player": "Prop Guy", "team": "CCC",
                             "starter": 1, "proj_min": 33.5, "proj_pts": 24.1, "avg10_pts": 23.0,
                             "sim_pts_p10": 15.0, "sim_pts_p50": 24.0, "sim_pts_p90": 33.0, "opp": "DDD"}])
    return SimpleNamespace(date=pd.Timestamp("2026-11-27"), games=games, players=players, n_sims=10_000)


def report_payload(gate_status_minutes=5):
    slate = fake_slate()
    o = offers_for("G1", "h2h", np.nan, {"pinnacle": {"home": -200, "away": +180},
                                        **{b: {"home": -190, "away": +200} for b in ON[:3]}})
    o += offers_for("G1", "totals", 225.5, {b: {"over": -110, "under": -110} for b in ON[:4]})
    o += offers_for("G2", "h2h", np.nan, {b: {"home": +130, "away": -150} for b in ON[:4]})
    o += offers_for("G2", "player_points", 23.5, {b: {"over": +105, "under": -125} for b in ON[:3]}, player="Prop Guy")
    mp = (two_way_model("G1", "h2h", np.nan, 0.75) + two_way_model("G1", "totals", 225.5, 0.45)
          + two_way_model("G2", "h2h", np.nan, 0.47) + two_way_model("G2", "player_points", 23.5, 0.56, "Prop Guy"))
    for r in mp:
        if r["market"] == "h2h":
            r["team"] = {"G1": {"home": "AAA", "away": "BBB"}, "G2": {"home": "CCC", "away": "DDD"}}[r["event_id"]][r["selection"]]
    cfg = op.PricingConfig()
    priced = op.price_offers(pd.DataFrame(o), pd.DataFrame(mp), cfg)
    guards = pd.DataFrame([{"event_id": "G1", "guarded": True, "reason": "⚠️ GUARDED: Star Player (AAA) OUT",
                            "details": [], "teams_without_lineup_feed": []},
                           {"event_id": "G2", "guarded": False, "reason": "", "details": [],
                            "teams_without_lineup_feed": []}])
    final, gate_res = rg.finalize_slate(priced, cfg=cfg, guards=guards, team_proj=slate.games,
                                        prop_proj=slate.players, odds_fetched_at=NOW - timedelta(minutes=gate_status_minutes),
                                        now=NOW, sample_odds=True)
    legs = par.eligible_legs(final)
    tickets = par.build_parlays(final, cfg, room=150 - final.stake.sum())
    kp = pd.DataFrame([{"team": "AAA", "player": "Star Player", "starter_rate": 1.0, "avg_min": 35.0,
                        "usage_share": 0.3, "missed_last": 0, "known_absence": False, "is_key": True}])
    ledger = pd.DataFrame([{"placed_at": pd.Timestamp("2026-11-20"), "event_id": "X", "label": "EEE ML",
                            "market": "h2h", "book": "fanduel", "entry_decimal": 2.2, "entry_novig_p": 0.46,
                            "close_novig_p": 0.48, "stake": 8.0, "result": 1}])
    backtest = {"note": "candidate lines", "config": {"refit_every_days": 14, "warmup_games": 15},
                "team": {"n_games": 1035, "date_range": ["2025-11-20", "2026-11-25"], "spread_mae": 11.75,
                         "spread_rmse": 14.9, "total_mae": 15.38, "pace_mae": 3.2, "home_pts_mae": 9.9,
                         "away_pts_mae": 9.4, "winner_accuracy": 0.6396,
                         "win_prob": {"n": 1035, "brier": 0.2177, "log_loss": 0.63, "ece": 0.043,
                                      "calibration": [{"bucket": "0.5-0.6", "n": 241, "mean_pred": 0.55, "obs_rate": 0.53}]},
                         "baselines": {"spread_mae_prior_mean_margin": 13.3}, "by_season": {}},
                "props": {"n_player_games": 21654, "proj_min_mae": 4.67, "by_stat": {},
                          "all_stats_all_lines": {"n": 606312, "brier": 0.128, "ece": 0.0059, "calibration": []}}}
    return rep.build_payload(slate=slate, priced=final, gate=gate_res, guards=guards, key_players=kp,
                             injuries=pd.DataFrame([{"team": "AAA", "player": "Star Player", "status": "OUT"}]),
                             tickets=tickets, legs=legs, backtest=backtest, ledger=ledger,
                             odds_meta={"sample": True, "label": "SAMPLE fixture odds", "fetched_at": NOW.isoformat(),
                                        "n_offers": len(o)}, cfg=cfg, now=NOW, source_label="test")


def test_html_report_renders_all_four_tabs():
    payload = report_payload()
    html_text = rep.render_html(payload)
    for label in rep.TAB_LABELS.values():
        assert label.replace("&", "&amp;") in html_text
    for tab in ("games", "props", "backtest", "parlays"):
        assert f'id="tab-{tab}"' in html_text and f'data-tab="{tab}"' in html_text
    assert not re.search(r"__[A-Z_]+__", html_text), "unreplaced template token"
    # gate banner, sample labelling, theme toggle
    assert 'id="gate-banner"' in html_text and "Risk Gate: WARN" in html_text
    assert "SAMPLE ODDS" in html_text and "SAMPLE DATA" in html_text
    assert 'id="theme-btn"' in html_text and 'prefers-color-scheme: dark' in html_text
    # tab 1: board with projected total (market) and raw win %, guard badge, edges and matrix containers
    assert "AAA (71.0%)" in html_text and "223.6 (225.5)" in html_text
    assert "⚠️ GUARDED: Star Player (AAA) OUT" in html_text
    assert 'id="game-edges"' in html_text and 'id="game-matrix"' in html_text
    # tab 2: server-rendered prop edge row; tab 3: backtest metrics + CLV; tab 4: parlay + hedge containers
    assert "Prop Guy Over 23.5 Points" in html_text
    assert "11.75" in html_text and "64.0%" in html_text and "EEE ML" in html_text
    assert 'id="rr"' in html_text and 'id="hedge"' in html_text and 'id="tickets"' in html_text
    # embedded JSON is valid and cannot break out of its script tag
    m = re.search(r'<script id="report-data" type="application/json">(.*?)</script>', html_text, re.S)
    data = json.loads(m.group(1))
    assert data["gate"]["status"] == "WARN" and len(data["board"]) == 2
    assert {s["mk"] for s in data["singles"]} == {"h2h", "totals", "player_points"}
    g1 = [s for s in data["singles"] if s["eid"] == "G1"]
    assert all(s["stake"] == 0 and "GUARDED" in s["risk"] for s in g1)
    prop = next(s for s in data["singles"] if s["mk"] == "player_points" and s["sel"] == "over")
    assert prop["pmin"] == 33.5 and prop["p_over"] == pytest.approx(0.56) and prop["p_under"] == pytest.approx(0.44)
    assert all(t["legs"] and "G1" not in [l["event_id"] for l in t["legs"]] for t in data["parlays"]["tickets"])
    assert data["clv"]["summary"]["n"] == 1


def test_html_report_fail_banner_and_escaping(tmp_path):
    payload = report_payload(gate_status_minutes=120)
    assert payload["gate"]["status"] == "FAIL"
    assert all(s["stake"] == 0 for s in payload["singles"])
    payload["board"][0]["Matchup"] = "</script><script>alert(1)</script>"
    html_text = rep.render_html(payload)
    assert "Risk Gate: FAIL" in html_text and "every stake is $0.00" in html_text
    assert "</script><script>alert(1)" not in html_text            # neither in the table nor the JSON
    assert "&lt;/script&gt;&lt;script&gt;alert(1)" in html_text    # escaped in the server-rendered board


@pytest.mark.skipif(not (PROCESSED_DIR / "team_games_featured.parquet").exists()
                    or not (PROCESSED_DIR.parent.parent / "models" / "team_model.joblib").exists(),
                    reason="needs processed data and fitted models")
def test_sample_dry_run_end_to_end(tmp_path):
    parts = rep.build_sample(now=NOW, n_sims=400, write_fixtures=False)
    path = rep.write_report(parts, tmp_path)
    text = path.read_text(encoding="utf-8")
    assert "SAMPLE ODDS" in text and "Risk Gate:" in text
    pr = parts["priced"]
    assert pr["stake"].sum() <= op.MAX_SLATE_EXPOSURE * 1000.0 + 1e-6 and pr["stake"].max() <= 15.0 + 1e-6
    assert parts["gate"]["status"] in (rg.WARN, rg.FAIL)            # sample odds are never PASS
    guarded = pr[pr["guarded"]]
    assert (guarded["stake"] == 0).all()
    assert not set(parts["legs"]["event_id"] if len(parts["legs"]) else []) & set(guarded["event_id"])


def _small_slate(n_games):
    teams = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG", "HHH", "III", "JJJ"][: 2 * n_games]
    games = pd.DataFrame({"event_id": [f"G{i}" for i in range(n_games)],
                          "home": teams[0::2], "away": teams[1::2]})
    players = pd.DataFrame([{"team": t, "player": f"{t} {r}", "proj_min": m}
                            for t in teams for r, m in (("Star", 35.0), ("Bench", 12.0))])
    key_players = pd.DataFrame({"team": teams, "player": [f"{t} Star" for t in teams],
                                "is_key": True, "usage_share": 0.3})
    return SimpleNamespace(games=games, players=players), key_players


@pytest.mark.parametrize("n_games", [1, 2, 3, 4, 5])
def test_generate_sample_injuries_handles_small_slates(n_games):
    from nba_quant.pricing import sample_odds as so
    slate, kp = _small_slate(n_games)
    injuries, lineups = so.generate_sample_injuries(slate, kp)
    assert list(injuries.columns) == ["team", "player", "status", "note"]
    assert set(injuries["team"]) <= set(slate.players["team"])
    assert len(injuries) <= min(n_games, 3)
    assert set(lineups) <= set(slate.players["team"])


def test_build_sample_on_three_game_slate(tmp_path, monkeypatch):
    from nba_quant import slate as slate_mod
    tf_path = PROCESSED_DIR / "team_games_featured.parquet"
    if not tf_path.exists():
        pytest.skip("team_games_featured.parquet not built")
    tf = pd.read_parquet(tf_path)
    sched = slate_mod.load_schedule()
    date = slate_mod.next_slate_date(sched, pd.to_datetime(tf["GAME_DATE"]).max())
    if date is None:
        pytest.skip("no unplayed games in the schedule")
    played = set(tf["GAME_ID"].astype(str))
    day = sched[(sched["GAME_DATE"] == date) & ~sched["GAME_ID"].isin(played)].sort_values("GAME_ID")
    if len(day) < 3:
        pytest.skip("next slate has fewer than 3 games")
    trimmed = sched[~sched["GAME_ID"].isin(day["GAME_ID"].iloc[3:])]
    orig = slate_mod.project_slate
    monkeypatch.setattr(slate_mod, "project_slate",
                        lambda *a, **kw: orig(date, team_featured=tf, schedule=trimmed, **kw))

    parts = rep.build_sample(now=NOW, n_sims=400, write_fixtures=False)
    assert len(parts["slate"].games) == 3
    assert list(parts["injuries"].columns) == ["team", "player", "status", "note"]
    assert "SAMPLE ODDS" in rep.write_report(parts, tmp_path).read_text(encoding="utf-8")


@pytest.mark.skipif(not (PROCESSED_DIR / "team_games_featured.parquet").exists()
                    or not (PROCESSED_DIR.parent.parent / "models" / "team_model.joblib").exists(),
                    reason="needs processed data and fitted models")
def test_build_sample_falls_back_when_schedule_has_no_future_games(tmp_path):
    """Schedule exhausted (every scheduled date already in team_featured): build_sample re-projects
    the latest played date from strictly earlier history instead of raising."""
    from nba_quant import slate as slate_mod
    tf = pd.read_parquet(PROCESSED_DIR / "team_games_featured.parquet")
    pg = pd.read_parquet(PROCESSED_DIR / "player_games.parquet")
    latest = pd.to_datetime(tf["GAME_DATE"]).max().normalize()
    sched = slate_mod.load_schedule()
    sched = sched[sched["GAME_ID"].isin(set(tf["GAME_ID"].astype(str)))]
    assert set(sched["GAME_DATE"]) <= set(pd.to_datetime(tf["GAME_DATE"]).dt.normalize())
    assert slate_mod.next_slate_date(sched, latest) is None
    with pytest.raises(ValueError, match="no unplayed games in the schedule"):
        slate_mod.project_slate(team_featured=tf, player_games=pg, schedule=sched, n_sims=50)

    parts = rep.build_sample(now=NOW, n_sims=400, write_fixtures=False,
                             team_featured=tf, player_games=pg, schedule=sched)
    slate = parts["slate"]
    assert slate.date == latest
    expected = set(sched.loc[sched["GAME_DATE"] == latest, "GAME_ID"])
    assert set(slate.games["event_id"]) == expected and len(slate.players)
    assert "schedule has no future games" in parts["source_label"]
    assert "SAMPLE ODDS" in rep.write_report(parts, tmp_path).read_text(encoding="utf-8")


def test_build_sample_reraises_other_slate_errors(monkeypatch):
    from nba_quant import slate as slate_mod

    def boom(*a, **kw):
        raise ValueError("no unplayed games on 2026-12-06")
    monkeypatch.setattr(slate_mod, "project_slate", boom)
    with pytest.raises(ValueError, match="on 2026-12-06"):
        rep.build_sample(now=NOW, n_sims=50, write_fixtures=False)


# --------------------------------------------------------------------------- #
# Role defaults and form features (ledger forensic audit fixes)
# --------------------------------------------------------------------------- #
def test_missing_last_game_started_never_reads_as_promoted():
    """No prior game this season: a confirmed start is REGULAR (not PROMOTED), unconfirmed is held."""
    from nba_quant.models.prop_model import ROLE_PROMOTED, ROLE_REGULAR, ROLE_UNCONFIRMED, assign_role_status
    from nba_quant.pricing import confluence as cf
    frame = pd.DataFrame({"team": ["AAA"] * 4, "player": ["New Starter", "New Unknown", "New Bench", "Spot Start"],
                          "TODAY_STARTER": [True, None, False, True],
                          "LAST_GAME_STARTED": [np.nan, np.nan, np.nan, 0.0]})
    roles = assign_role_status(frame).set_index("player")
    assert roles.at["New Starter", "ROLE_STATUS"] == ROLE_REGULAR
    assert roles.at["New Unknown", "ROLE_STATUS"] == ROLE_UNCONFIRMED
    assert roles.at["New Bench", "ROLE_STATUS"] == ROLE_REGULAR
    assert roles.at["Spot Start", "ROLE_STATUS"] == ROLE_PROMOTED      # a real bench -> start still promotes
    # no LAST_GAME_STARTED column at all behaves the same (never a silent 0 = bench)
    nocol = assign_role_status(frame.drop(columns="LAST_GAME_STARTED")).set_index("player")
    assert nocol.at["New Starter", "ROLE_STATUS"] == ROLE_REGULAR
    # so a valid UNDER on that starter is not hard-blocked as "UNDER on PROMOTED"
    c = cf.pillar_role_prop({"selection": "under", "role_status": roles.at["New Starter", "ROLE_STATUS"]})
    assert not c["block"] and c["points"] == 1.0


def _form_frame():
    """One player: 6 games last season, then 7 this season (PTS 10 last season, 20 this season)."""
    last = pd.date_range("2026-03-01", periods=6, freq="2D")
    this = pd.date_range("2026-10-25", periods=7, freq="2D")
    dates = list(last) + list(this)
    pts = [10.0] * 6 + [20.0] * 7
    return pd.DataFrame({"PLAYER_ID": 1, "GAME_ID": [f"g{i}" for i in range(13)], "GAME_DATE": dates,
                         "STARTER": [1] * 6 + [0] + [1] * 6, "MIN": [30.0] * 13, "PTS": pts, "REB": 5.0,
                         "AST": 3.0, "FG3M": 1.0})


def test_last_game_started_is_season_scoped():
    from nba_quant.models.prop_model import BASE_STATS, add_role_baselines, season_key
    df = _form_frame()
    df["SEASON_KEY"] = season_key(df["GAME_DATE"])
    for c in ("FGA", "FTA", "TOV"):
        df[c] = 0.0
    for st in BASE_STATS:
        df[f"RATE_{st}"] = df[f"LG_RATE_{st}"] = 0.4
    df = add_role_baselines(df)
    assert list(df["SEASON_KEY"].unique()) == [2025, 2026]
    assert np.isnan(df.loc[6, "LAST_GAME_STARTED"])          # first game of 2026-27: no prior game this season
    assert df.loc[7, "LAST_GAME_STARTED"] == 0.0


def test_form_features_switch_to_current_season_after_five_games():
    from nba_quant.models.prop_model import add_form_features, season_key
    df = _form_frame()
    df["SEASON_KEY"] = season_key(df["GAME_DATE"])
    out = add_form_features(df)
    # game 4 of the season (3 prior): still cross-season, so last season's 10s pull the averages down
    early = out.iloc[9]
    assert early["FORM_SCOPE"] == "all" and early["FORM_BASE_PTS"] < 20.0
    # 6th game of the season (5 prior): current season only, unshrunk
    late = out.iloc[11]
    assert late["FORM_SCOPE"] == "season" and late["GP_SEASON_PLAYER"] == 5
    assert late["FORM_L5_PTS"] == 20.0 and late["FORM_L10_PTS"] == 20.0 and late["FORM_BASE_PTS"] == 20.0
    assert late["FORM_L5_PRA"] == 28.0 and late["FORM_L5_MIN"] == 30.0
    # strictly pre-game: the first row of the history has no form
    assert np.isnan(out.iloc[0]["FORM_L5_PTS"])
