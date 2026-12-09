"""Five-tier rotation role taxonomy (STARTER / ROTATION / SPOT_START / ROLE_BUMP / LIMITED),
its roleBumpText, and where it surfaces (slate, Prop Tracker payload, dashboard)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from nba_quant import slate as slate_mod
from nba_quant.export import prop_tracker_sync as pts
from nba_quant.models import prop_model as pm
from nba_quant.models import rotation_role as rr
from nba_quant.report import build_html_report as rep

TEAM = "BOS"


def _p(player, proj_min, rate10, today=None, l10_min=None, proj_pts=15.0, team=TEAM):
    return {"team": team, "player": player, "proj_min": proj_min, "starter_rate_l10": rate10,
            "today_starter": today, "l10_min": proj_min if l10_min is None else l10_min, "proj_pts": proj_pts}


def _kp(player, avg_min, usage_share, starter_rate, team=TEAM, missed_last=0):
    return {"team": team, "player": player, "avg_min": avg_min, "usage_share": usage_share,
            "starter_rate": starter_rate, "missed_last": missed_last}


def _classify(rows, kp=None, inj=None):
    players = pd.DataFrame(rows)
    out = rr.classify_rotation_roles(players, pd.DataFrame(kp) if kp else None, pd.DataFrame(inj) if inj else None)
    return out.set_index(players["player"])


def test_starter_and_rotation_are_the_normal_tiers():
    out = _classify([_p("Regular Starter", 33.0, 1.0, today=True), _p("Sixth Man", 24.0, 0.1, today=False),
                     _p("Even Split", 28.0, 0.5)])
    assert out.loc["Regular Starter", "ROLE"] == rr.ROLE_STARTER
    assert out.loc["Sixth Man", "ROLE"] == rr.ROLE_ROTATION
    assert out.loc["Even Split", "ROLE"] == rr.ROLE_STARTER          # >= 50% of last 10
    assert (out["ROLE_BUMP_TEXT"] == "").all()
    assert "REGULAR" not in set(out["ROLE"])


def test_limited_for_low_minutes_and_minutes_restriction():
    out = _classify([_p("Deep Bench", 11.5, 0.0), _p("Back From Injury", 26.0, 1.0, today=True),
                     _p("Questionable Normal", 26.0, 1.0)],
                    kp=[_kp("Back From Injury", 30.0, 0.2, 1.0, missed_last=4)],
                    inj=[{"team": TEAM, "player": "Back From Injury", "status": "AVAILABLE",
                          "note": "Will play on a minutes restriction in his return", "raw_status": ""},
                         {"team": TEAM, "player": "Questionable Normal", "status": "QUESTIONABLE",
                          "note": "ankle soreness", "raw_status": ""}])
    assert out.loc["Deep Bench", "ROLE"] == rr.ROLE_LIMITED
    assert "< 16" in out.loc["Deep Bench", "ROLE_TIER_REASON"]
    assert out.loc["Back From Injury", "ROLE"] == rr.ROLE_LIMITED
    assert "restriction" in out.loc["Back From Injury", "ROLE_TIER_REASON"]
    assert out.loc["Questionable Normal", "ROLE"] == rr.ROLE_STARTER   # no restriction wording -> normal tier
    # LIMITED outranks a spot start
    out2 = _classify([_p("Cold Spot Start", 14.0, 0.1, today=True)])
    assert out2.loc["Cold Spot Start", "ROLE"] == rr.ROLE_LIMITED


def test_spot_start_from_lineup_or_starter_minutes_with_starter_out():
    kp = [_kp("Jaylen Star", 34.0, 0.28, 1.0), _kp("Backup Wing", 22.0, 0.12, 0.1)]
    inj = [{"team": TEAM, "player": "Jaylen Star", "status": "OUT", "note": "knee", "raw_status": "Out"}]
    out = _classify([_p("Lineup Spot", 27.0, 0.2, today=True),
                     _p("Backup Wing", 28.5, 0.1, l10_min=22.0, proj_pts=13.0),
                     _p("Bench Low Minutes", 20.0, 0.0, l10_min=20.0)], kp=kp, inj=inj)
    assert out.loc["Lineup Spot", "ROLE"] == rr.ROLE_SPOT_START           # confirmed into tonight's five
    assert out.loc["Backup Wing", "ROLE"] == rr.ROLE_SPOT_START           # >= 24 min with a starter OUT
    assert out.loc["Backup Wing", "ROLE_BUMP_TEXT"].startswith("Star OUT · +")
    assert "+6.5 MIN" in out.loc["Backup Wing", "ROLE_BUMP_TEXT"]
    assert out.loc["Bench Low Minutes", "ROLE"] != rr.ROLE_SPOT_START     # < 24 min is not a spot start
    # without an OUT starter, starter-level minutes alone do not make a spot start
    out2 = _classify([_p("Backup Wing", 28.5, 0.1, l10_min=22.0)], kp=kp)
    assert out2.loc["Backup Wing", "ROLE"] == rr.ROLE_ROTATION


def test_role_bump_from_out_teammate_keeps_usual_tier_and_writes_bump_text():
    kp = [_kp("Jerome Guard", 32.0, 0.26, 1.0), _kp("Usual Starter", 34.0, 0.22, 1.0),
          _kp("Low Usage Big", 24.0, 0.07, 1.0), _kp("Minutes Riser", 20.0, 0.09, 0.0)]
    inj = [{"team": TEAM, "player": "Jerome Guard", "status": "OUT", "note": "hamstring", "raw_status": "Out"}]
    out = _classify([_p("Usual Starter", 34.0, 1.0, today=True, proj_pts=21.0),
                     _p("Low Usage Big", 24.0, 1.0, today=True, proj_pts=8.0),
                     _p("Minutes Riser", 22.0, 0.0, today=False, l10_min=20.0, proj_pts=9.0),
                     _p("Jerome Guard", 32.0, 1.0)], kp=kp, inj=inj)
    us = out.loc["Usual Starter"]
    assert us["ROLE"] == rr.ROLE_BUMP and us["USG_BUMP"] >= 2.0
    # 21 PTS x 0.35 x 0.26 / 0.74 = 2.6
    assert us["ROLE_BUMP_TEXT"] == "Guard OUT · +2.6 PTS split"
    assert "usual starter" in us["ROLE_TIER_REASON"]
    assert out.loc["Low Usage Big", "ROLE"] == rr.ROLE_STARTER            # small usage share: bump below 2.0%
    assert out.loc["Low Usage Big", "ROLE_BUMP_TEXT"] == ""
    mr = out.loc["Minutes Riser"]
    assert mr["ROLE"] == rr.ROLE_BUMP and mr["MIN_BUMP"] >= 1.5             # +2.0 projected min, usual ROTATION
    assert "+2.0 MIN" in mr["ROLE_BUMP_TEXT"]
    assert out.loc["Jerome Guard", "ROLE_BUMP_TEXT"] == ""                 # the OUT player gets no bump himself
    # a QUESTIONABLE teammate is not OUT: no bump
    inj_q = [dict(inj[0], status="QUESTIONABLE")]
    out_q = _classify([_p("Usual Starter", 34.0, 1.0, today=True, proj_pts=21.0)], kp=kp, inj=inj_q)
    assert out_q.loc["Usual Starter", "ROLE"] == rr.ROLE_STARTER


def test_all_five_tiers_on_one_team_and_role_status_untouched():
    kp = [_kp("Jerome Guard", 32.0, 0.26, 1.0), _kp("Usual Starter", 34.0, 0.22, 1.0)]
    inj = [{"team": TEAM, "player": "Jerome Guard", "status": "OUT", "note": "", "raw_status": "Out"}]
    out = _classify([_p("Usual Starter", 34.0, 1.0, today=True), _p("Plain Starter", 30.0, 0.9, today=True, team="NYK"),
                     _p("Bench Guy", 19.0, 0.0, today=False), _p("Spot Guy", 26.0, 0.3, today=True),
                     _p("Fringe", 9.0, 0.0)], kp=kp, inj=inj)
    assert set(out["ROLE"]) == set(rr.ROLE_TIERS)
    # the 5-tier role is additive: assign_role_status still emits its own badge set (and keeps UNCONFIRMED)
    frame = pd.DataFrame({"team": [TEAM], "player": ["Churn"], "TODAY_STARTER": [None], "LAST_GAME_STARTED": [1],
                          "STARTER_RATE_L5": [0.6], "STARTER_RATE_L10": [0.6], "MIN_LAST": [30.0],
                          "MIN_BENCH": [20.0]})
    assert pm.assign_role_status(frame)["ROLE_STATUS"].iloc[0] == pm.ROLE_UNCONFIRMED


def _fake_slate():
    players = pd.DataFrame([
        {"row": 0, "event_id": "E1", "player": "Usual Starter", "team": TEAM, "starter": 1, "proj_min": 34.0,
         "proj_pts": 21.0, "starter_rate_l10": 1.0, "l10_min": 34.0, "last_started": 1, "starter_rate_l5": 1.0,
         "min_last": 34.0, "min_bench": 0.0},
        {"row": 1, "event_id": "E1", "player": "Fringe", "team": TEAM, "starter": 0, "proj_min": 9.0,
         "proj_pts": 3.0, "starter_rate_l10": 0.0, "l10_min": 9.0, "last_started": 0, "starter_rate_l5": 0.0,
         "min_last": 9.0, "min_bench": 9.0}])
    return SimpleNamespace(players=players, feats=None, prop_model=None, sims=None)


def test_apply_role_context_writes_tier_columns_alongside_role_status():
    sl = _fake_slate()
    kp = pd.DataFrame([_kp("Jerome Guard", 32.0, 0.26, 1.0), _kp("Usual Starter", 34.0, 0.22, 1.0)])
    inj = pd.DataFrame([{"team": TEAM, "player": "Jerome Guard", "status": "OUT", "note": "", "raw_status": "Out"}])
    slate_mod.apply_role_context(sl, {TEAM: ["Usual Starter", "A", "B", "C", "D"]}, inj, kp)
    pl = sl.players.set_index("player")
    assert pl.loc["Usual Starter", "role_tier"] == rr.ROLE_BUMP
    assert pl.loc["Usual Starter", "role_bump_text"].startswith("Guard OUT")
    assert pl.loc["Fringe", "role_tier"] == rr.ROLE_LIMITED
    assert pl.loc["Usual Starter", "role_status"] == pm.ROLE_REGULAR       # stability badge unchanged
    # existing primary-backup rule still promotes him; the 9-minute projection keeps the tier LIMITED
    assert pl.loc["Fringe", "role_status"] == pm.ROLE_PROMOTED


def test_prop_tracker_payload_fields_are_additive_and_optional():
    base = {"event_id": "E1", "market": "player_points", "player": "Usual Starter", "selection": "over",
            "line": 20.5, "role_status": "REGULAR", "stake": 10.0}
    row = pts.prop_row({**base, "role_tier": "ROLE_BUMP", "role_bump_text": "Guard OUT · +2.6 PTS split"})
    assert row["role"] == "REGULAR"                                         # existing field unchanged
    assert row["roleTier"] == "ROLE_BUMP" and row["roleBumpText"] == "Guard OUT · +2.6 PTS split"
    plain = pts.prop_row(base)                                              # older rows: nulls, no KeyError
    assert plain["roleTier"] is None and plain["roleBumpText"] is None


def test_dashboard_tier_pills_and_bump_text():
    assert "tier-slate" in rep.role_badge_html("REGULAR", None, "STARTER")
    assert "tier-slate" in rep.role_badge_html("REGULAR", None, "ROTATION")
    assert "tier-amber" in rep.role_badge_html("⬆️ PROMOTED", None, "SPOT_START")
    assert "tier-cyan" in rep.role_badge_html("REGULAR", None, "ROLE_BUMP")
    assert "tier-rose" in rep.role_badge_html("REGULAR", None, "LIMITED")
    assert ">REGULAR<" not in rep.role_badge_html("REGULAR", None, "STARTER")   # generic label replaced
    both = rep.role_badge_html("⚠️ ROLE UNCONFIRMED", "lineup not posted", "ROTATION")
    assert "ROTATION" in both and "ROLE UNCONFIRMED" in both                  # $0 hold stays visible
    assert rep.role_badge_html("⬇️ DEMOTED").count("pill") == 1             # no tier: status badge alone
    lab = rep.pick_label_html({"label": "Usual Starter Over 20.5 PTS", "bump": "Guard OUT · +2.6 PTS split"})
    assert "role-bump" in lab and "Guard OUT · +2.6 PTS split" in lab
    single = {"type": "prop", "flag": "actionable", "game": "NYK @ BOS", "label": "Usual Starter Over 20.5 PTS",
              "role": "REGULAR", "role_reason": "", "tier": "ROLE_BUMP", "tier_reason": "usual starter",
              "bump": "Guard OUT · +2.6 PTS split", "cbadge": "", "pmin": 34.0, "p": 0.56, "nv": 0.5,
              "book": "fanduel", "am": -110, "edge": 0.05, "risk": "", "stake": 10.0, "cscore": None}
    html = rep.static_props_html([single])
    assert "tier-cyan" in html and "Guard OUT" in html
    tpl = (Path(rep.__file__).parent / "report_template.html").read_text(encoding="utf-8")
    for cls in ("tier-slate", "tier-amber", "tier-cyan", "tier-rose", "role-bump"):
        assert f".pill.{cls}" in tpl or f".note.{cls}" in tpl
