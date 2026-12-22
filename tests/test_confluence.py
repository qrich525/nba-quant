"""Pre-alert confluence checklist and second-confirmation gate (``nba_quant.pricing.confluence``).

Fully offline: hand-built priced rows / slate context, plus one wave run on the
Phase 4 fixtures and fakes.
"""

from __future__ import annotations

import pandas as pd
import pytest

from nba_quant.alerts import telegram_notifier as tg
from nba_quant.pipeline import ledger as lg
from nba_quant.pipeline import wave_scheduler as ws
from nba_quant.pricing import confluence as cf
from nba_quant.pricing import parlays as par
from nba_quant.report import build_html_report as rep
from test_phase4_pipeline import et, fake_slate, make_ctx  # noqa: E402  (shared Phase 4 fakes)

# --------------------------------------------------------------------------- #
# fixtures
# --------------------------------------------------------------------------- #
LG_RTG, LG_PACE = 114.0, 99.0


def game(**kw) -> dict:
    """AAA (home) vs BBB (away): rested, league-average teams, 20 games each."""
    g = {"event_id": "G1", "home": "AAA", "away": "BBB", "game_label": "BBB @ AAA",
         "home_rest": 2, "away_rest": 2, "home_b2b": 0, "away_b2b": 0, "home_3in4": 0, "away_3in4": 0,
         "home_4in6": 0, "away_4in6": 0, "home_alt_away": 0, "away_alt_away": 0,
         "home_drtg": LG_RTG, "away_drtg": LG_RTG, "home_pace": LG_PACE, "away_pace": LG_PACE,
         "home_gp": 20, "away_gp": 20, "lg_rtg": LG_RTG, "lg_pace": LG_PACE, "min_season_gp": 20}
    g.update(kw)
    return g


def player(**kw) -> dict:
    p = {"event_id": "G1", "player": "Pat Guard", "team": "AAA", "starter": 1, "today_starter": True,
         "role_basis": "", "role_status": "REGULAR", "n_starter": 8, "n_bench": 1,
         "r36_l10_pts": 20.0, "r36_ewm_pts": 20.0, "form_scope": "season", "gp_season": 12,
         "l5_pts": 20.0, "l10_pts": 20.0, "base_pts": 20.0, "l5_min": 32.0, "l10_min": 32.0, "base_min": 32.0}
    p.update(kw)
    return p


def row(**kw) -> dict:
    """An actionable, staked priced row (defaults: Pinnacle-anchored home moneyline)."""
    r = {"event_id": "G1", "market": "h2h", "player": "", "line": float("nan"), "selection": "home",
         "market_type": "mainline", "team": "AAA", "role_status": "", "novig_source": "pinnacle",
         "n_consensus_books": 1, "edge": 0.05, "edge_pts": 0.03, "edge_flag": "actionable", "risk_flag": "",
         "stake": 12.0, "kelly_frac": 0.012, "approved": True, "model_p_raw": 0.56, "model_p": 0.55, "best_decimal": 1.95,
         "game_label": "BBB @ AAA", "ladder": [{"book": "fanduel", "american": -105, "decimal": 1.95, "novig": 0.5}]}
    r.update(kw)
    return r


def prop(**kw) -> dict:
    base = dict(market="player_points", player="Pat Guard", line=18.5, selection="over", market_type="prop",
                team="AAA", role_status="REGULAR")
    base.update(kw)
    return row(**base)


def score(rows, games=None, players=None, **kw) -> pd.DataFrame:
    games = pd.DataFrame(games if games is not None else [game()])
    players = pd.DataFrame(players if players is not None else [player()])
    return cf.evaluate_confluence(pd.DataFrame(rows), games=games, players=players, **kw)


def checks(scored, i=0) -> dict:
    return {c["key"]: c for c in scored["confluence_checks"].iloc[i]}


INJ_Q = pd.DataFrame([{"team": "AAA", "player": "Big Wing", "status": "QUESTIONABLE"}])
KP = pd.DataFrame([{"team": "AAA", "player": "Big Wing", "avg_min": 31.0, "is_key": False, "known_absence": False},
                   {"team": "AAA", "player": "Bench Guy", "avg_min": 14.0, "is_key": False, "known_absence": False}])


# --------------------------------------------------------------------------- #
# Pillar 1: sharp anchor
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("src,pts,icon", [("pinnacle", 1.0, "✅"), ("on_consensus", 0.5, "⚠️"),
                                          ("single_book", 0.0, "❌"), ("none", 0.0, "❌")])
def test_pillar1_sharp_anchor(src, pts, icon):
    c = checks(score([row(novig_source=src, n_consensus_books=3)]))["sharp"]
    assert c["points"] == pts and c["icon"] == icon
    if src == "on_consensus":
        assert c["label"] == "ON consensus (3)"


# --------------------------------------------------------------------------- #
# Pillar 2: injury & lineup cleanliness
# --------------------------------------------------------------------------- #
def test_pillar2_clean_game_scores_and_guard_or_unconfirmed_role_hard_blocks():
    s = score([row(), prop()])
    assert checks(s, 0)["lineup"]["points"] == 1.0 and checks(s, 1)["lineup"]["points"] == 1.0
    guards = pd.DataFrame([{"event_id": "G1", "guarded": True, "reason": "⚠️ GUARDED: Star (AAA) OUT"}])
    g = score([row(), prop()], guards=guards)
    assert g["confluence_block"].all() and (g["confluence_tier"] == cf.TIER_BLOCKED).all()
    assert checks(g)["lineup"]["icon"] == "❌" and "OUT" in checks(g)["lineup"]["detail"]
    u = score([prop(role_status=cf.ROLE_UNCONFIRMED)])
    assert bool(u["confluence_block"].iloc[0]) and checks(u)["lineup"]["label"] == "Role unconfirmed"


# --------------------------------------------------------------------------- #
# Pillar 3: role direction (props) / rotation questionable (mainlines)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("sel,role,pts,block", [
    ("over", cf.ROLE_PROMOTED, 1.0, False), ("over", cf.ROLE_REGULAR, 1.0, False),
    ("under", cf.ROLE_DEMOTED, 1.0, False), ("under", cf.ROLE_REGULAR, 1.0, False),
    ("over", cf.ROLE_DEMOTED, 0.0, True), ("under", cf.ROLE_PROMOTED, 0.0, True)])
def test_pillar3_prop_role_direction(sel, role, pts, block):
    s = score([prop(selection=sel, role_status=role)], players=[player(role_status=role)])
    c = checks(s)["role"]
    assert c["points"] == pts and c["block"] is block and bool(s["confluence_block"].iloc[0]) is block
    if block:
        assert s["confluence_tier"].iloc[0] == cf.TIER_BLOCKED


def test_pillar3_mainline_rotation_questionable_only_counts_backed_side_and_24_mpg():
    s = score([row(selection="home"), row(selection="away", team="BBB"), row(market="totals", selection="over",
               line=224.5, team="")], key_players=KP, injuries=INJ_Q)
    assert checks(s, 0)["role"]["points"] == 0.0 and "Big Wing (AAA)" in checks(s, 0)["role"]["detail"]
    assert checks(s, 1)["role"]["points"] == 1.0          # questionable player is on the other side
    assert checks(s, 2)["role"]["points"] == 0.0          # totals: either side counts
    bench_q = pd.DataFrame([{"team": "AAA", "player": "Bench Guy", "status": "QUESTIONABLE"}])
    assert checks(score([row()], key_players=KP, injuries=bench_q))["role"]["points"] == 1.0   # < 24 MPG


# --------------------------------------------------------------------------- #
# Pillar 4: matchup, pace & fatigue
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("g_kw,sel,team,spot", [
    ({"away_b2b": 1}, "away", "BBB", "road B2B"), ({"home_3in4": 1}, "home", "AAA", "3-in-4"),
    ({"away_4in6": 1}, "away", "BBB", "4-in-6"), ({"away_alt_away": 1}, "away", "BBB", "altitude away")])
def test_pillar4_fatigue_penalizes_backing_the_tired_side(g_kw, sel, team, spot):
    c = checks(score([row(selection=sel, team=team)], games=[game(**g_kw)]))["matchup"]
    assert c["points"] == -0.5 and c["icon"] == "❌" and spot in c["label"]


def test_pillar4_home_b2b_is_not_a_road_b2b():
    c = checks(score([row(selection="home")], games=[game(home_b2b=1, home_rest=1, away_rest=1)]))["matchup"]
    assert c["points"] == 0.0


def test_pillar4_rest_opponent_fatigue_defense_and_pace_reinforce():
    assert checks(score([row()], games=[game(home_rest=3, away_rest=1)]))["matchup"]["points"] == 1.0
    assert checks(score([row()], games=[game(away_b2b=1)]))["matchup"]["points"] == 1.0
    assert checks(score([row()], games=[game(away_drtg=LG_RTG + 3)]))["matchup"]["points"] == 1.0
    assert checks(score([row()]))["matchup"]["points"] == 0.0                                   # neutral
    over = row(market="totals", selection="over", line=224.5, team="")
    under = row(market="totals", selection="under", line=224.5, team="")
    fast = [game(home_pace=LG_PACE + 2, away_pace=LG_PACE + 1)]
    assert checks(score([over], games=fast))["matchup"]["points"] == 1.0
    assert checks(score([under], games=fast))["matchup"]["points"] == 0.0


def test_pillar4_props_over_penalized_under_reinforced_by_fatigue():
    tired = [game(home_3in4=1)]
    assert checks(score([prop(selection="over")], games=tired))["matchup"]["points"] == -0.5
    assert checks(score([prop(selection="under")], games=tired))["matchup"]["points"] == 1.0
    weak_d = [game(away_drtg=LG_RTG + 2.5)]
    assert checks(score([prop(selection="over")], games=weak_d))["matchup"]["points"] == 1.0


def test_pillar4_missing_context_is_neutral():
    c = checks(score([prop()], games=[{"event_id": "G1", "home": "AAA", "away": "BBB"}]))["matchup"]
    assert c["points"] == 0.0 and c["icon"] == "⚠️"


# --------------------------------------------------------------------------- #
# Pillar 5: role sample depth & form
# --------------------------------------------------------------------------- #
def test_pillar5_props_need_three_games_in_tonights_role_and_stable_form():
    assert checks(score([prop()]))["depth"]["points"] == 1.0
    thin = checks(score([prop()], players=[player(n_starter=2)]))["depth"]
    assert thin["points"] == 0.0 and thin["label"] == "<3 role games"
    # tonight off the bench: N_BENCH decides
    assert checks(score([prop()], players=[player(today_starter=False, n_bench=1)]))["depth"]["points"] == 0.0
    assert checks(score([prop()], players=[player(today_starter=False, n_bench=5)]))["depth"]["points"] == 1.0
    fading = [player(l5_pts=17.0, l10_pts=18.0)]               # both < 0.92 x 20, minutes flat
    assert checks(score([prop(selection="over", line=16.5)], players=fading))["depth"]["label"] == "Form fading"
    assert checks(score([prop(selection="under", line=16.5)], players=fading))["depth"]["points"] == 1.0
    hot = [player(l5_pts=24.0, l10_pts=22.0)]                  # L5 > L10 > avg
    assert checks(score([prop(selection="over")], players=hot))["depth"]["points"] == 1.0
    u = checks(score([prop(selection="under", line=22.5)], players=hot))["depth"]
    assert u["points"] == 0.0 and u["label"] == "Form surging"
    nodata = checks(score([prop()], players=[player(l5_pts=None, l10_pts=None, base_pts=None)]))["depth"]
    assert nodata["points"] == 0.0 and nodata["label"] == "No form data"


@pytest.mark.parametrize("missing", [None, "", float("nan")])
def test_missing_role_status_is_unconfirmed_not_regular(missing):
    """No role badge on the row or the slate: no free Lineup / Role points, hard block, $0.00 stake."""
    rows = [prop(role_status=missing), prop(selection="under", role_status=missing)]
    s = score(rows, players=[player(role_status=missing)])
    for i in range(2):
        c = checks(s, i)
        assert c["lineup"]["points"] == 0.0 and c["lineup"]["label"] == "Role unconfirmed"
        assert c["role"]["points"] == 0.0
    assert s["confluence_block"].all() and (s["role_status"] == cf.ROLE_UNCONFIRMED).all()
    staked = cf.apply_confluence(pd.DataFrame(rows), games=pd.DataFrame([game()]),
                                 players=pd.DataFrame([player(role_status=missing)]))
    assert (staked["stake"] == 0.0).all() and (staked["confluence_tier"] == cf.TIER_BLOCKED).all()
    # the slate's badge still fills a row that arrives without one
    filled = score([prop(role_status=missing)])
    assert filled["role_status"].iloc[0] == cf.ROLE_REGULAR and not filled["confluence_block"].iloc[0]


def test_form_check_is_apples_to_apples_and_rising_minutes_are_not_fading():
    """Unshrunk L5 / L10 vs the unshrunk current-season average; the shrunk per-36 EWM is ignored."""
    # old raw-vs-shrunk inputs would read "fading" (15 vs 20 per-36); the counting form is steady
    steady = [player(r36_l10_pts=15.0, r36_ewm_pts=20.0, l5_pts=20.5, l10_pts=19.5, base_pts=20.0)]
    assert checks(score([prop(selection="over")], players=steady))["depth"]["points"] == 1.0
    # production below 0.92x the season average but minutes rising (L5 34 vs L10 30): not fading
    rising = [player(l5_pts=17.0, l10_pts=18.0, base_pts=20.0, l5_min=34.0, l10_min=30.0)]
    c = checks(score([prop(selection="over", line=16.5)], players=rising))["depth"]
    assert c["points"] == 1.0 and c["label"] != "Form fading"
    # only one of L5 / L10 below 0.92x: not fading
    one = [player(l5_pts=17.0, l10_pts=19.5, base_pts=20.0)]
    assert checks(score([prop(selection="over", line=16.5)], players=one))["depth"]["points"] == 1.0


def test_over_guardrail_l5_below_line_blocks_unless_promoted():
    cold = [player(l5_pts=15.0, l10_pts=19.0, base_pts=20.0)]          # 15 < 0.90 x 18.5
    s = score([prop(selection="over", line=18.5)], players=cold)
    assert bool(s["confluence_block"].iloc[0]) and checks(s)["guard"]["label"] == "L5 below line"
    ok = score([prop(selection="over", line=16.5)], players=cold)       # 15 >= 0.90 x 16.5
    assert "guard" not in checks(ok)
    promo = score([prop(selection="over", line=18.5, role_status=cf.ROLE_PROMOTED)],
                  players=[player(l5_pts=15.0, l10_pts=19.0, base_pts=20.0, role_status=cf.ROLE_PROMOTED)])
    assert "guard" not in checks(promo) and not promo["confluence_block"].iloc[0]


def test_under_guardrail_blocks_hot_l5_only_with_rising_minutes():
    hot_rising = [player(l5_pts=24.0, l10_pts=20.0, base_pts=20.0, l5_min=35.5, l10_min=32.0)]
    s = score([prop(selection="under", line=20.5)], players=hot_rising)     # 24 >= 1.15 x 20.5, +3.5 MPG
    assert bool(s["confluence_block"].iloc[0]) and checks(s)["guard"]["label"] == "L5 over line, min rising"
    flat = [player(l5_pts=24.0, l10_pts=20.0, base_pts=20.0, l5_min=33.0, l10_min=32.0)]
    assert "guard" not in checks(score([prop(selection="under", line=20.5)], players=flat))


def test_rebound_over_needs_one_point_more_edge():
    from nba_quant.pricing.ontario_pricer import PricingConfig
    c = PricingConfig()
    assert c.min_edge("player_rebounds", "over") == pytest.approx(c.min_edge_prop + 0.01)
    assert c.min_edge("player_rebounds", "under") == pytest.approx(c.min_edge_prop)
    assert c.min_edge("player_points", "over") == pytest.approx(c.min_edge_prop)
    assert c.min_edge("totals", "over") == pytest.approx(c.min_edge_mainline)


def test_ledger_persists_confluence_and_role_fields(tmp_path):
    scored = cf.apply_confluence(pd.DataFrame([row(), prop()]), games=pd.DataFrame([game()]),
                                 players=pd.DataFrame([player()]))
    assert (scored["stake"] > 0).all()
    led, n_new, _ = lg.log_entries(lg.empty_ledger(), scored, slate_date="2026-12-07", wave_id="wave_1900",
                                   event_ids=["G1"], placed_at=pd.Timestamp("2026-12-07T23:00Z"), odds_source="live")
    assert n_new == 2
    path = lg.save_ledger(led, tmp_path / "predictions_ledger.jsonl")
    import json
    recs = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    back = lg.load_ledger(path).set_index("market")
    for rec in recs:
        assert {"confluence_score", "confluence_tier", "confluence_checks", "role_status"} <= set(rec)
        assert rec["confluence_score"] >= 3.0 and rec["confluence_tier"] in (cf.TIER_HIGH, cf.TIER_CONFIRMED)
        assert [c["key"] for c in rec["confluence_checks"]] == ["sharp", "lineup", "role", "matchup", "depth"]
    assert back.loc["player_points", "role_status"] == cf.ROLE_REGULAR and back.loc["h2h", "role_status"] == ""


def test_pillar5_mainlines_need_ten_season_games_for_both_teams():
    assert checks(score([row()]))["depth"]["points"] == 1.0
    c = checks(score([row()], games=[game(min_season_gp=6)]))["depth"]
    assert c["points"] == 0.0 and c["label"] == "<10 GP"


# --------------------------------------------------------------------------- #
# Tiers and staking
# --------------------------------------------------------------------------- #
def test_tiers_badge_and_summary():
    s = score([row(), row(novig_source="on_consensus", n_consensus_books=2)])
    assert list(s["confluence_score"]) == [4.0, 3.5]                  # neutral matchup: 1+1+1+0+1 / 0.5+...
    assert list(s["confluence_tier"]) == [cf.TIER_HIGH, cf.TIER_CONFIRMED]
    assert s["confluence_badge"].iloc[0] == "4.0/5 🔥" and s["confluence_badge"].iloc[1] == "3.5/5 ✅"
    assert s["confluence_summary"].iloc[0] == "✅ Pinnacle · ✅ Lineup · ✅ Rotation · ⚠️ Neutral matchup · ✅ Sample"
    five = score([row()], games=[game(away_drtg=LG_RTG + 3)])
    assert five["confluence_score"].iloc[0] == 5.0 and five["confluence_badge"].iloc[0] == "5.0/5 🔥"
    assert cf.tier_for(2.5) == cf.TIER_LOW and cf.tier_for(3.0) == cf.TIER_CONFIRMED and cf.tier_for(4.5) == cf.TIER_HIGH


def test_score_is_clamped_to_zero_and_five():
    bad = score([row(novig_source="none", selection="away", team="BBB")],
                games=[game(away_b2b=1, min_season_gp=4)], key_players=KP.assign(team="BBB"),
                injuries=INJ_Q.assign(team="BBB"))
    assert bad["confluence_score"].iloc[0] == 0.5          # 0 + 1 + 0 - 0.5 + 0
    assert 0.0 <= bad["confluence_score"].min() and bad["confluence_score"].max() <= 5.0


def test_low_confluence_and_blocks_are_zeroed_high_and_confirmed_keep_full_stake():
    rows = [row(), row(novig_source="on_consensus", n_consensus_books=2),                       # 4.0 / 3.5
            row(selection="away", team="BBB", novig_source="single_book"),                        # 2.5 (fatigue)
            prop(selection="over", role_status=cf.ROLE_DEMOTED)]                                  # hard block
    out = cf.apply_confluence(pd.DataFrame(rows), games=pd.DataFrame([game(away_b2b=1)]),
                              players=pd.DataFrame([player(role_status=cf.ROLE_DEMOTED)]))
    assert list(out["stake"]) == [12.0, 12.0, 0.0, 0.0]
    assert list(out["confluence_mult"]) == [1.0, 1.0, 0.0, 0.0]
    assert list(out["risk_flag"]) == ["", "", cf.RISK_LOW, cf.RISK_BLOCK]
    assert list(out["confluence_watch"]) == [False, False, True, True]
    assert list(out["approved"]) == [True, True, False, False]
    assert list(out["stake_pre_confluence"]) == [12.0] * 4
    # existing risk reasons are kept
    kept = cf.apply_confluence(pd.DataFrame([row(novig_source="none", risk_flag="No Sharp/Consensus Market",
                                                 stake=0.0)]), games=pd.DataFrame([game(min_season_gp=3)]))
    assert kept["risk_flag"].iloc[0] == "No Sharp/Consensus Market"


def test_disabled_gate_scores_but_never_changes_stakes():
    out = cf.apply_confluence(pd.DataFrame([prop(selection="over", role_status=cf.ROLE_DEMOTED)]),
                              games=pd.DataFrame([game()]), cfg=cf.ConfluenceConfig(enabled=False))
    assert out["stake"].iloc[0] == 12.0 and out["confluence_tier"].iloc[0] == cf.TIER_BLOCKED


def test_empty_slate_and_sort_order():
    assert cf.evaluate_confluence(pd.DataFrame()).empty
    s = score([row(edge=0.09, novig_source="on_consensus", n_consensus_books=2), row(edge=0.04)])
    srt = cf.sort_by_confluence(s)
    assert list(srt["confluence_score"]) == [4.0, 3.5]


def test_low_confluence_legs_are_kept_out_of_parlays():
    rows = [row(event_id="G1"), row(event_id="G2", selection="away", team="BBB", novig_source="on_consensus",
                                    n_consensus_books=2)]                     # 0.5 + 1 + 1 - 0.5 + 0 = 2.0
    games = [game(), game(event_id="G2", away_b2b=1, min_season_gp=5)]
    out = cf.apply_confluence(pd.DataFrame(rows), games=pd.DataFrame(games))
    legs = par.eligible_legs(out.assign(hybrid_tier="DIAMOND_HYBRID"))
    assert list(legs["event_id"]) == ["G1"]


# --------------------------------------------------------------------------- #
# Dashboard and Telegram rendering
# --------------------------------------------------------------------------- #
def _scored_priced():
    rows = [row(edge=0.04), row(selection="away", team="BBB", edge=0.09, novig_source="single_book"),
            prop(edge=0.06), prop(player="Bo Bench", edge=0.12, selection="over", role_status=cf.ROLE_DEMOTED)]
    players = [player(), player(player="Bo Bench", role_status=cf.ROLE_DEMOTED, today_starter=False, n_bench=1)]
    return cf.apply_confluence(pd.DataFrame(rows), games=pd.DataFrame([game(away_b2b=1)]),
                               players=pd.DataFrame(players))


def test_html_badges_checklist_and_watch_only_rows():
    singles = rep.singles_payload(_scored_priced(), None)
    assert {s["cbadge"] for s in singles} >= {"5.0/5 🔥"}   # AAA ML: opponent on a road B2B
    games_html = rep.static_edges_html(singles, "mainline")
    assert "Confluence" in games_html and "5.0/5 🔥" in games_html and "✅ Pinnacle · ✅ Lineup" in games_html
    assert games_html.index("5.0/5 🔥") < games_html.index("2.5/5")       # highest confluence first, not edge
    assert "watch only" in games_html and "LOW CONFLUENCE" in games_html   # low row stays visible at $0
    props_html = rep.static_props_html(singles)
    assert "Confluence" in props_html and "OVER on DEMOTED" in props_html and "⛔" in props_html
    tpl = rep.TEMPLATE.read_text(encoding="utf-8")
    assert '"⚠️ LOW CONFLUENCE"' in tpl and "confCell" in tpl and "r.cscore>=3" in tpl


def test_telegram_sorts_by_confluence_and_suppresses_low():
    plays = [{"label": "BBB ML", "book": "FanDuel ON", "american": 120, "edge": 0.09, "stake": 15.0,
              "confluence_score": 3.0, "confluence_tier": cf.TIER_CONFIRMED, "confluence_badge": "3.0/5 ✅",
              "confluence_summary": "✅ Pinnacle · ✅ Lineup · ✅ Rotation · ⚠️ Neutral matchup · ⚠️ <10 GP"},
             {"label": "AAA ML", "book": "FanDuel ON", "american": -110, "edge": 0.04, "stake": 12.0,
              "confluence_score": 4.5, "confluence_tier": cf.TIER_HIGH, "confluence_badge": "4.5/5 🔥",
              "confluence_summary": "✅ Pinnacle · ✅ Lineup · ✅ Rotation · ✅ Rest/Matchup · ⚠️ ON consensus"},
             {"label": "CCC ML", "book": "FanDuel ON", "american": 150, "edge": 0.15, "stake": 10.0,
              "confluence_score": 2.5, "confluence_tier": cf.TIER_LOW, "confluence_badge": "2.5/5 ⚠️"}]
    msgs = tg.format_full_slate({"wave_id": "wave_1900", "date": "2026-11-27", "plays": plays,
                                 "gate": {"status": "PASS", "checks": []}})
    text = "\n".join(msgs)
    assert text.index("AAA ML") < text.index("BBB ML")
    assert "CCC ML" not in text
    assert "🧭 <b>4.5/5 🔥</b> · ✅ Pinnacle" in text
    assert tg.html_ok(msgs[0])
    assert not tg.alert_eligible(plays[2]) and tg.alert_eligible(plays[0])


def test_telegram_explains_when_every_edge_is_watch_only():
    msgs = tg.format_full_slate({"wave_id": "w", "plays": [], "watch_only": 3, "gate": {"status": "WARN"}})
    assert "3 edge(s) held watch-only by the confluence gate" in "\n".join(msgs)


# --------------------------------------------------------------------------- #
# End to end on the Phase 4 wave fixtures
# --------------------------------------------------------------------------- #
def test_wave_run_applies_gate_before_ledger_dashboard_and_alert(tmp_path):
    def slate(_ctx):
        s = fake_slate()
        s.players["last_started"] = [1.0 if p != "Myles Turner" else 0.0 for p in s.players["player"]]
        return s                                    # Turner came off the bench last game, starts tonight
    ctx = make_ctx(tmp_path, et(18, 20), slate_fn=slate)
    r = ws.dispatch(ctx, "full_slate", "wave_1900")[0]
    assert r["status"] == "ok"
    led = lg.load_ledger(ctx.ledger_path)
    # the fake slate has no schedule / matchup context and Ausar Thompson (34 MPG) is QUESTIONABLE, so every
    # edge scores < 3.0 / 5; Myles Turner UNDER on a PROMOTED role is a hard block
    assert led.empty or (pd.to_numeric(led["stake"]) > 0).sum() == 0
    html = (tmp_path / "dist" / "index.html").read_text(encoding="utf-8")
    assert "UNDER on PROMOTED" in html and "Rotation Q" in html and "LOW CONFLUENCE" in html
    import json
    payload = json.loads(ctx.payload_path.read_text(encoding="utf-8"))
    turner = [s for s in payload["singles"] if s["pl"] == "Myles Turner" and s["sel"] == "under"]
    assert turner and turner[0]["ctier"] == cf.TIER_BLOCKED and turner[0]["stake"] == 0.0


def test_dashboard_script_still_parses(tmp_path):
    """The template's inline script (with the confluence column) is valid JavaScript (needs Node)."""
    import re
    import shutil
    import subprocess
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    tpl = rep.TEMPLATE.read_text(encoding="utf-8")
    scripts = [s for s in re.findall(r"<script(?![^>]*application/json)[^>]*>(.*?)</script>", tpl, re.S) if s.strip()]
    js = tmp_path / "report.js"
    js.write_text(max(scripts, key=len), encoding="utf-8")
    res = subprocess.run([node, "--check", str(js)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_guarded_game_also_gets_an_as_if_unguarded_score_for_display():
    guards = pd.DataFrame([{"event_id": "G1", "guarded": True, "reason": "GUARDED: Star (AAA) OUT"}])
    clean, g = score([prop()]), score([prop()], guards=guards)
    assert bool(g["confluence_block"].iloc[0]) and g["confluence_tier"].iloc[0] == cf.TIER_BLOCKED
    assert g["confluence_score_ex_guard"].iloc[0] == clean["confluence_score"].iloc[0]
    assert g["confluence_tier_ex_guard"].iloc[0] == clean["confluence_tier"].iloc[0]
    assert not bool(g["confluence_block_ex_guard"].iloc[0])
    # an unguarded row's display score is its real score
    assert clean["confluence_score_ex_guard"].iloc[0] == clean["confluence_score"].iloc[0]
