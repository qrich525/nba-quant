"""Parlay Builder v2: tier gate, win-probability ranking, 2-leg cross-game structure, no leg reuse and
the role-bump / limited-minutes filter. Offline."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from nba_quant.pipeline import ledger as lg
from nba_quant.pipeline import wave_scheduler as ws
from nba_quant.pricing import hybrid_score as hs
from nba_quant.pricing import ontario_pricer as op
from nba_quant.pricing import parlays as par
from test_three_stage_flow import flow_ctx

CFG = op.PricingConfig()


def leg(eid, player, p=0.56, *, tier=hs.DIAMOND, conf=5.0, dec=2.0, books=("fanduel", "draftkings"), **kw):
    row = {"event_id": eid, "market": "player_points", "market_type": "prop", "player": player, "team": "BOS",
           "selection": "under", "line": 20.5, "model_p": p, "edge": p * dec - 1, "novig_source": op.SRC_PINNACLE,
           "edge_flag": op.FLAG_OK, "best_decimal": dec, "guarded": False, "game_label": eid,
           "hybrid_tier": tier, "hybrid_score": 85.0, "confluence_score": conf, "role_tier": "STARTER",
           "ladder": [{"book": b, "decimal": dec} for b in books]}
    return {**row, **kw}


def pairs(tickets):
    return [tuple(l["player"] for l in legs) for legs in tickets["legs"]]


# --------------------------------------------------------------------------- #
# Tier gate
# --------------------------------------------------------------------------- #
def test_tier_gate_takes_s_tier_then_diamond_and_never_filler():
    priced = pd.DataFrame([leg("G1", "Strong", 0.70, tier=hs.STRONG), leg("G2", "Watch", 0.70, tier=hs.WATCH_LOW),
                           leg("G3", "Diamond", 0.60, conf=4.5), leg("G4", "S Tier", 0.55)])
    legs = par.eligible_legs(priced)
    assert list(legs["player"]) == ["S Tier", "Diamond"]           # S-Tier first despite the lower probability
    assert list(legs["leg_tier"]) == [par.TIER_S, par.TIER_DIAMOND]
    t = par.build_parlays(priced, CFG)
    assert pairs(t) == [("S Tier", "Diamond")]
    assert [l["tier"] for l in t.iloc[0]["legs"]] == ["S_TIER", "DIAMOND"]


def test_fewer_than_two_qualifying_legs_means_no_parlay():
    one = pd.DataFrame([leg("G1", "Diamond")] + [leg(f"G{i}", f"Filler {i}", 0.7, tier=hs.STRONG) for i in range(2, 6)])
    assert par.build_parlays(one, CFG).empty
    assert par.build_parlays(one.drop(columns=["hybrid_tier"]), CFG).empty       # unscored slate: no tickets
    assert par.build_parlays(pd.DataFrame(), CFG).empty


def test_straight_bet_gates_still_apply_to_top_tier_legs():
    bad = [leg("G1", "Guarded", guarded=True), leg("G2", "Held", role_hold=True),
           leg("G3", "Blocked", confluence_tier="⛔ BLOCKED"), leg("G4", "Stale", edge_flag=op.FLAG_STALE),
           leg("G5", "Thin", edge=0.01), leg("G6", "One book", novig_source="single_book")]
    priced = pd.DataFrame(bad + [leg("G7", "Good")])
    priced["role_hold"] = priced["role_hold"].eq(True)
    assert list(par.eligible_legs(priced)["player"]) == ["Good"]


# --------------------------------------------------------------------------- #
# Ranking and structure
# --------------------------------------------------------------------------- #
def test_legs_rank_by_win_probability_not_edge():
    priced = pd.DataFrame([leg("G1", "Big edge", 0.45, dec=2.6), leg("G2", "Likely", 0.62, dec=1.75),
                           leg("G3", "Middle", 0.58, dec=1.9), leg("G4", "Next", 0.54, dec=2.0)])
    assert priced["edge"].idxmax() == 0
    assert list(par.eligible_legs(priced)["player"]) == ["Likely", "Middle", "Next", "Big edge"]
    assert set(pairs(par.build_parlays(priced, CFG))) == {("Likely", "Middle"), ("Next", "Big edge")}


def test_tickets_are_two_leg_and_cross_game_only():
    priced = pd.DataFrame([leg("G1", "A", 0.60), leg("G1", "B", 0.59), leg("G2", "C", 0.58), leg("G3", "D", 0.57)])
    t = par.build_parlays(priced, CFG)
    assert pairs(t) == [("A", "C")]                                  # D has no partner left; never a 3-leg
    assert (t["n_legs"] == 2).all() and all(len(set(e)) == 2 for e in t["event_ids"])
    same_game = pd.DataFrame([leg("G1", "A", 0.60), leg("G1", "B", 0.59)])
    assert par.build_parlays(same_game, CFG).empty


# --------------------------------------------------------------------------- #
# No reuse
# --------------------------------------------------------------------------- #
def test_each_leg_is_on_at_most_one_ticket():
    priced = pd.DataFrame([leg(f"G{i}", f"P{i}", 0.62 - i / 100) for i in range(7)])
    t = par.build_parlays(priced, CFG)
    used = [p for pair in pairs(t) for p in pair]
    assert len(t) == 3 and len(used) == len(set(used)) == 6 and "P6" not in used


def test_leg_without_a_common_book_pairs_with_the_next_one():
    priced = pd.DataFrame([leg("G1", "A", 0.60, books=("betmgm",)), leg("G2", "B", 0.59, books=("fanduel",)),
                           leg("G3", "C", 0.58, books=("betmgm", "fanduel")), leg("G4", "D", 0.57, books=("fanduel",))])
    assert set(pairs(par.build_parlays(priced, CFG))) == {("A", "C"), ("B", "D")}


def test_legs_used_earlier_in_the_slate_are_skipped_even_at_a_moved_line():
    first = pd.DataFrame([leg("G1", "A", 0.60), leg("G2", "B", 0.59)])
    used = par.used_leg_keys(par.build_parlays(first, CFG).to_dict(orient="records"))
    later = pd.DataFrame([leg("G1", "A", 0.60, line=21.5), leg("G2", "B", 0.59), leg("G3", "C", 0.58),
                          leg("G4", "D", 0.57)])
    assert pairs(par.build_parlays(later, CFG, used_legs=used)) == [("C", "D")]


# --------------------------------------------------------------------------- #
# Role-bump / minutes filter
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("side, role, kept", [
    ("under", "ROLE_BUMP", False), ("under", "SPOT_START", False), ("under", "LIMITED", True),
    ("over", "LIMITED", False), ("over", "ROLE_BUMP", True), ("over", "SPOT_START", True),
    ("under", "STARTER", True), ("over", "ROTATION", True), ("under", "", True), ("under", None, True)])
def test_role_filter(side, role, kept):
    legs = par.eligible_legs(pd.DataFrame([leg("G1", "A", selection=side, role_tier=role)]))
    assert len(legs) == int(kept)


def test_leg_context_joins_scores_by_exact_prop_and_roles_by_player():
    base = [{k: v for k, v in leg(e, p).items() if k not in ("hybrid_tier", "hybrid_score", "role_tier")}
            for e, p in (("G1", "A"), ("G2", "B"))]
    base.append({**base[0], "line": 18.5})
    base.append({**base[0], "market": "h2h", "market_type": "mainline", "player": None, "line": float("nan")})
    scored = pd.DataFrame([{**base[0], "hybrid_score": 88.0, "hybrid_tier": hs.DIAMOND}])
    players = pd.DataFrame([{"event_id": "G1", "player": "A", "role_tier": "ROLE_BUMP"}])
    out = par.with_leg_context(pd.DataFrame(base), scored, players)
    assert list(out["hybrid_tier"]) == [hs.DIAMOND, "", "", ""] and out.at[0, "hybrid_score"] == 88.0
    assert list(out["role_tier"]) == ["ROLE_BUMP", "", "ROLE_BUMP", ""]
    assert par.eligible_legs(out).empty                              # the one Diamond is an UNDER on a bump
    assert set(par.with_leg_context(pd.DataFrame(base), None)["hybrid_tier"]) == {""}


# --------------------------------------------------------------------------- #
# Staking (unchanged)
# --------------------------------------------------------------------------- #
def test_stake_formula_cap_and_room_are_unchanged():
    priced = pd.DataFrame([leg(f"G{i}", f"P{i}", 0.62 - i / 100) for i in range(4)])
    t = par.build_parlays(priced, CFG)
    for r in t.itertuples():
        kelly = 0.10 * (r.joint_prob * r.decimal - 1) / (r.decimal - 1)
        assert r.stake == pytest.approx(math.floor(min(kelly, 0.005) * CFG.bankroll * 100 + 1e-9) / 100)
    assert t["stake"].max() == 5.0
    capped = par.build_parlays(priced, CFG, room=7.0)
    assert list(capped["stake"]) == [5.0, 2.0]                       # best EV first
    assert par.build_parlays(priced, CFG, room=0.0)["stake"].sum() == 0


# --------------------------------------------------------------------------- #
# Scheduler wiring
# --------------------------------------------------------------------------- #
def test_scheduler_builds_from_hybrid_tiers_and_never_reuses_a_leg_across_runs(tmp_path, monkeypatch):
    real_score, real_context = hs.score_props, par.with_leg_context
    tier = {"value": hs.STRONG}
    monkeypatch.setattr(hs, "score_props", lambda *a, **k: real_score(*a, **k).assign(hybrid_tier=tier["value"]))

    def with_second_game(priced, scored, players=None):
        """The fixtures are low-confluence with +EV props in one game only: clear the confluence and guard
        gates (tested above) and give the 8:30 PM game's prop an edge too."""
        out = real_context(priced, scored, players).assign(guarded=False, confluence_tier="✅ CONFIRMED")
        out.loc[out["player"].eq("Ayo Dosunmu") & out["selection"].eq("under"), ["model_p", "edge"]] = [0.62, 0.15]
        return out
    monkeypatch.setattr(par, "with_leg_context", with_second_game)
    ctx = flow_ctx(tmp_path, (13, 0), alerts=False, hybrid=True, force=True,
                   profiles_fn=lambda *a: {"source": "test", "players": {}})

    r = ws.dispatch(ctx, "morning_slate")[0]
    assert r["status"] == "ok" and r["parlays"] == 0                 # Strong Confluence is filler

    tier["value"] = hs.DIAMOND
    r = ws.dispatch(ctx, "morning_slate")[0]
    led = lg.load_parlays(ws.parlay_ledger_path(ctx))
    assert r["parlays"] == r["parlays_logged"] == len(led) == 1
    legs = led.iloc[0]["legs"]
    assert len({l["event_id"] for l in legs}) == 2 and "Ayo Dosunmu" in {l["player"] for l in legs}
    assert {l["tier"] for l in legs} <= {par.TIER_S, par.TIER_DIAMOND}

    r = ws.dispatch(ctx, "morning_slate")[0]                         # same slate again: both legs are taken
    assert r["parlays"] == 0 and len(lg.load_parlays(ws.parlay_ledger_path(ctx))) == 1
