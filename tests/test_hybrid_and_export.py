"""Matchup profiles, 0-100 hybrid scoring, the shadow ledger and the Prop Tracker webhook exporter.

Everything runs offline: synthetic box scores stand in for ``player_games`` /
``team_games_featured``, stats.nba.com is never contacted (live sources are
fakes), and HTTP goes through fake sessions.
"""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests

from nba_quant.data import matchup_profiles as mp
from nba_quant.export import prop_tracker_sync as pts
from nba_quant.pipeline import hybrid_ledger as hl
from nba_quant.pipeline import ledger as lg
from nba_quant.pipeline import wave_scheduler as ws
from nba_quant.pricing import hybrid_score as hs

FAKE_SECRET = "unit-test-s3"            # short on purpose: never looks like a real credential
FAKE_URL = "https://tracker.example.test/"
TEAMS = ["AAA", "BBB", "CCC", "DDD"]


# --------------------------------------------------------------------------- #
# Synthetic box scores
# --------------------------------------------------------------------------- #
def synth_data(n_rounds: int = 12):
    """Round robin between four teams. AAA allows the most, DDD the least; Guard Star (AAA) is an
    assist-heavy creator, Wing Shooter (AAA) a spot-up shooter, Big Man (AAA) a rebounder who sits
    the last 4 games, so Guard Star has With / Without splits."""
    allow = {"AAA": 1.25, "BBB": 1.10, "CCC": 0.95, "DDD": 0.80}     # how generous each defense is
    pace = {"AAA": 104.0, "BBB": 100.0, "CCC": 98.0, "DDD": 95.0}
    tg_rows, pg_rows = [], []
    day = pd.Timestamp("2026-10-25")
    gid = 1000
    pairs = [("AAA", "BBB"), ("CCC", "DDD"), ("AAA", "CCC"), ("BBB", "DDD"), ("AAA", "DDD"), ("BBB", "CCC")]
    for rnd in range(n_rounds):
        for h, a in pairs:
            gid += 1
            day = day + pd.Timedelta(days=1)
            for team, opp, home in ((h, a, True), (a, h, False)):
                f = allow[opp]
                poss = (pace[team] + pace[opp]) / 2
                pts_ = round(110 * f)
                tg_rows.append({"SEASON_ID": "22026", "TEAM_ID": TEAMS.index(team), "TEAM_ABBREVIATION": team,
                                "GAME_ID": str(gid), "GAME_DATE": day,
                                "MATCHUP": f"{team} vs. {opp}" if home else f"{team} @ {opp}",
                                "PTS": pts_, "FGM": round(40 * f), "FGA": 88, "FG3M": round(13 * f), "FG3A": 36,
                                "FTA": 20, "AST": round(25 * f), "REB": 44, "OREB": 10, "TOV": 13, "POSS": poss,
                                "OPP_PTS": round(110 * allow[team])})
                late = rnd >= n_rounds - 4
                roster = [(f"{team} Guard", 32, (18, 4, 8, 2, 6, 14, 4)), (f"{team} Wing", 30, (14, 4, 2, 3, 8, 11, 2)),
                          (f"{team} Big", 30, (12, 11, 2, 0, 0, 9, 4))]
                if team == "AAA":
                    roster = [("Guard Star", 34, (24, 5, 9, 2, 6, 18, 6)), ("Wing Shooter", 31, (15, 4, 2, 4, 9, 11, 2)),
                              ("Big Man", 30, (13, 12, 2, 0, 0, 9, 5))]
                for name, mins, (p, r, a_, t3, t3a, fga, fta) in roster:
                    dnp = name == "Big Man" and late
                    bump = 1.3 if (name == "Guard Star" and late) else 1.0
                    pg_rows.append({"PLAYER_ID": hash(name) % 10_000, "PLAYER_NAME": name, "TEAM_ID": TEAMS.index(team),
                                    "TEAM_ABBREVIATION": team, "GAME_ID": str(gid), "GAME_DATE": day,
                                    "MATCHUP": f"{team} vs. {opp}" if home else f"{team} @ {opp}",
                                    "MIN": 0.0 if dnp else float(mins), "PTS": 0.0 if dnp else round(p * f * bump),
                                    "REB": 0.0 if dnp else float(r), "AST": 0.0 if dnp else float(a_),
                                    "FG3M": 0.0 if dnp else float(t3), "FG3A": 0.0 if dnp else float(t3a),
                                    "FGA": 0.0 if dnp else float(fga), "FTA": 0.0 if dnp else float(fta),
                                    "TOV": 2.0, "SEASON_ID": "22026", "STARTER": 1, "DNP": int(dnp)})
    return pd.DataFrame(pg_rows), pd.DataFrame(tg_rows), day + pd.Timedelta(days=1)


@pytest.fixture(scope="module")
def data():
    return synth_data()


def slate_players():
    return pd.DataFrame([{"player": "Guard Star", "team": "AAA", "opp": "", "event_id": "g1"},
                         {"player": "Wing Shooter", "team": "AAA", "opp": "", "event_id": "g1"},
                         {"player": "DDD Guard", "team": "DDD", "opp": "", "event_id": "g1"}])


SLATE_GAMES = pd.DataFrame([{"event_id": "g1", "home": "AAA", "away": "DDD", "pred_spread": 4.0}])
INJ = pd.DataFrame([{"team": "AAA", "player": "Big Man", "status": "OUT"},
                    {"team": "AAA", "player": "Wing Shooter", "status": "QUESTIONABLE"}])


def build(data, tmp_path, **kw):
    pg, tg, day = data
    return mp.build_profiles(day, slate_players(), SLATE_GAMES, player_games=pg, team_games=tg, injuries=INJ,
                             cache_dir=tmp_path / "cache", live=False, **kw)


# --------------------------------------------------------------------------- #
# Matchup profiles
# --------------------------------------------------------------------------- #
def test_defensive_ranks_order_teams_from_best_to_worst(data):
    _, tg, day = data
    ranks = mp.offline_team_ranks(tg, as_of=day)
    assert set(ranks) == set(TEAMS)
    # DDD allows the least everywhere -> #1; AAA the most -> #4 (weakest)
    for key in ("drtg", "fg3m_100", "allow_PTS", "Spot Up", "Corner 3", "Restricted Area", "PnR Ball Handler"):
        assert ranks["DDD"][key] == 1 and ranks["AAA"][key] == 4, key
    assert all(1 <= v <= 4 for r in ranks.values() for v in r.values())


def test_profiles_pair_top_play_types_and_zones_with_opponent_ranks(data, tmp_path):
    out = build(data, tmp_path)
    assert out["source"] == mp.SRC_OFFLINE and out["n_teams"] == 4
    gs = out["players"][mp.player_key("Guard Star", "AAA")]
    assert gs["opp"] == "DDD" and gs["source"] == mp.SRC_OFFLINE
    assert len(gs["dpt"]) == 2 and gs["dpt"][0]["name"] == "PnR Ball Handler"      # creator profile
    assert gs["dpt"][0]["share"] >= gs["dpt"][1]["share"] > 0
    assert all(d["opp_def_rank"] == 1 for d in gs["dpt"] if d["name"] in mp.PROXY_METRIC)
    assert gs["dpt"][0]["label"].startswith("PnR Ball Handler (") and gs["dpt"][0]["label"].endswith("vs #1")
    kinds = [d["kind"] for d in gs["dsz"]]
    assert kinds == ["zone", "zone", "shot_type", "shot_type"]
    assert all(d["name"] in mp.ZONES for d in gs["dsz"][:2]) and all(d["name"] in mp.SHOT_TYPES for d in gs["dsz"][2:])
    ws_ = out["players"][mp.player_key("Wing Shooter", "AAA")]
    assert "Spot Up" in [d["name"] for d in ws_["dpt"]]                         # 3PA volume without creation
    # facing the #1 defense everywhere -> bottom grade; DDD's guard faces the #4 defense -> top grade
    assert gs["grade"] == "F" and gs["grade_score"] < 33
    dd = out["players"][mp.player_key("DDD Guard", "DDD")]
    assert dd["opp"] == "AAA" and dd["grade"] == "A+" and dd["grade_score"] >= 85
    assert dd["opp_allow_rank"]["PTS"] == 4 and dd["opp_pace_drtg_rank"] == 4


def test_game_log_and_with_without_splits(data, tmp_path):
    gs = build(data, tmp_path)["players"][mp.player_key("Guard Star", "AAA")]
    log = gs["game_log"]
    assert len(log) == 20 and log[0]["date"] > log[-1]["date"]                   # newest first, last 20
    assert set(log[0]) == {"date", "opp", "home", "min", "pts", "reb", "ast", "fg3m", "pra", "pr", "pa", "ra", "spread", "started"}
    assert all(g["pra"] == g["pts"] + g["reb"] + g["ast"] for g in log)
    assert all(g["pr"] == g["pts"] + g["reb"] and g["pa"] == g["pts"] + g["ast"] and g["ra"] == g["reb"] + g["ast"] for g in log)
    assert all(isinstance(g["spread"], float) for g in log) and log[0]["started"] is True
    # Big Man (30 MPG) OUT -> split; Wing Shooter is QUESTIONABLE -> no split
    assert [s["teammate"] for s in gs["splits"]] == ["Big Man"]
    s = gs["splits"][0]
    assert s["games_without"] == 12 and s["games_with"] == 24 and s["mpg"] == 30.0
    assert s["delta"]["pts"] > 0 and s["delta"]["pts"] == pytest.approx(s["without"]["pts"] - s["with"]["pts"], abs=0.11)


def test_offline_profiles_are_deterministic_and_cached_daily(data, tmp_path):
    a = build(data, tmp_path)
    p = mp.cache_path(data[2], tmp_path / "cache")
    assert p.exists() and p.name == f"profiles_{data[2]:%Y-%m-%d}.json"
    b = build(data, tmp_path / "other")
    assert json.dumps(a["players"], sort_keys=True) == json.dumps(b["players"], sort_keys=True)
    # same day: the cached base is reused even if the processed data changes underneath
    pg, tg, day = data
    tg2 = tg.assign(PTS=tg["PTS"][::-1].to_numpy())
    c = mp.build_profiles(day, slate_players(), SLATE_GAMES, player_games=pg, team_games=tg2, injuries=INJ,
                          cache_dir=tmp_path / "cache", live=False)
    assert c["players"][mp.player_key("Guard Star", "AAA")]["dpt"] == a["players"][mp.player_key("Guard Star", "AAA")]["dpt"]


def test_live_source_failure_falls_back_offline_and_env_switch(data, tmp_path, monkeypatch):
    class DeadSource:
        calls = 0

        def fetch_all(self):
            DeadSource.calls += 1
            return None

    pg, tg, day = data
    out = mp.build_profiles(day, slate_players(), SLATE_GAMES, player_games=pg, team_games=tg,
                            cache_dir=tmp_path / "c1", live=True, live_source=DeadSource())
    assert out["source"] == mp.SRC_OFFLINE and DeadSource.calls == 1
    monkeypatch.setenv(mp.LIVE_ENV, "0")
    assert not mp.live_enabled()
    monkeypatch.setenv(mp.LIVE_ENV, "1")
    assert mp.live_enabled()


def test_live_source_probe_failure_stops_after_one_endpoint(monkeypatch):
    import nba_api.stats.endpoints.synergyplaytypes as syn

    calls = []

    class Boom:
        def __init__(self, **kw):
            calls.append(kw.get("play_type_nullable"))
            raise requests.ConnectionError("blocked")

    monkeypatch.setattr(syn, "SynergyPlayTypes", Boom)
    src = mp.LiveSource("2026-27", sleep=lambda s: None, attempts=2)
    assert src.fetch_all() is None
    assert calls == ["PRBallHandler", "PRBallHandler"]                  # probe retried once, nothing else


def test_live_parsers_map_synergy_and_shot_location_payloads():
    off = {"Spotup": pd.DataFrame([{"PLAYER_NAME": "Wing Shooter", "TEAM_ABBREVIATION": "AAA", "POSS_PCT": 0.40}]),
           "Cut": pd.DataFrame([{"PLAYER_NAME": "Wing Shooter", "TEAM_ABBREVIATION": "AAA", "POSS_PCT": 0.10}])}
    dfn = {"Spotup": pd.DataFrame({"TEAM_ABBREVIATION": ["AAA", "BBB", "CCC"], "PPP": [1.20, 0.90, 1.00]})}
    shares, ranks = mp.parse_live_play_types(off, dfn)
    assert shares["wing shooter|AAA"] == pytest.approx({"Spot Up": 0.8, "Cut": 0.2})
    assert ranks == {"AAA": {"Spot Up": 3}, "BBB": {"Spot Up": 1}, "CCC": {"Spot Up": 2}}
    groups = ["Restricted Area", "In The Paint (Non-RA)", "Mid-Range", "Left Corner 3", "Right Corner 3",
              "Above the Break 3", "Backcourt"]
    raw = {"resultSets": {"headers": [
        {"name": "SHOT_CATEGORY", "columnsToSkip": 5, "columnSpan": 3, "columnNames": groups},
        {"name": "columns", "columnSpan": 1, "columnNames": ["PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "TEAM_ABBREVIATION",
                                                            "AGE"] + ["FGM", "FGA", "FG_PCT"] * 7}],
        "rowSet": [[1, "Wing Shooter", 1, "AAA", 25, 1, 2, .5, 0, 0, 0, 1, 2, .5, 1, 2, .5, 1, 2, .5, 2, 4, .5, 0, 0, 0]]}}
    frame = mp._result_frame(raw)
    zs, _ = mp.parse_live_zones(frame, None)
    assert zs["wing shooter|AAA"]["Corner 3"] == pytest.approx(4 / 12)
    assert zs["wing shooter|AAA"]["Above-the-Break 3"] == pytest.approx(4 / 12)


def test_rank_helpers():
    assert mp.rank_goodness(30) == 1.0 and mp.rank_goodness(1) == 0.0 and mp.rank_goodness(None) == 0.5
    assert [mp.letter_grade(s) for s in (95, 80, 70, 60, 55, 45, 35, 10)] == ["A+", "A", "B+", "B", "C+", "C", "D", "F"]


# --------------------------------------------------------------------------- #
# Hybrid score
# --------------------------------------------------------------------------- #
def prop(**kw):
    base = {"event_id": "g1", "market": "player_points", "market_type": "prop", "player": "Guard Star", "team": "AAA",
            "selection": "over", "line": 20.5, "best_book": "fanduel", "best_american": -110, "best_decimal": 1.909,
            "novig_p": 0.52, "novig_source": "pinnacle", "n_consensus_books": 3, "model_p_raw": 0.66,
            "model_p": 0.57, "edge": 0.10, "stake": 12.0, "role_status": "⬆️ PROMOTED", "guarded": False,
            "confluence_block": False, "confluence_checks": [], "confluence_score": 4.5,
            "confluence_tier": "🔥 HIGH CONFLUENCE", "game_label": "DDD @ AAA"}
    base.update(kw)
    return base


def strong_profile(sel="over"):
    hi = 28 if sel == "over" else 3
    log = [{"min": 33.0, "pts": 26.0 if sel == "over" else 15.0} for _ in range(10)]
    return {"players": {mp.player_key("Guard Star", "AAA"): {
        "grade": "A+" if sel == "over" else "F",
        "dpt": [{"name": "PnR Ball Handler", "kind": "play_type", "share": 0.4, "opp_def_rank": hi, "label": "x"}],
        "dsz": [{"name": "Restricted Area", "kind": "zone", "share": 0.4, "opp_def_rank": hi, "label": "y"}],
        "game_log": log,
        "splits": [{"teammate": "Big Man", "games_without": 4, "delta": {"pts": 3.0 if sel == "over" else -3.0}}]}}}


PLAYERS = pd.DataFrame([{"event_id": "g1", "player": "Guard Star", "team": "AAA", "proj_min": 33.0, "l5_pts": 24.0}])


def test_hybrid_maxed_over_is_diamond_with_pillar_caps():
    out = hs.score_props(pd.DataFrame([prop()]), strong_profile(), players=PLAYERS, games=SLATE_GAMES)
    r = out.iloc[0]
    pillars = {p["key"]: p for p in r["hybrid_pillars"]}
    assert pillars["quant"]["points"] == pytest.approx(45) and pillars["role"]["points"] == 20
    assert pillars["narrative"]["points"] == 20 and pillars["gamelog"]["points"] == 15
    assert r["hybrid_score"] == 100.0 and r["hybrid_tier"] == hs.DIAMOND
    assert all(p["points"] <= p["max"] for p in r["hybrid_pillars"])


def test_hybrid_under_mirrors_against_top_ten_defenses():
    row = prop(selection="under", role_status="⬇️ DEMOTED", line=20.5)
    pl = PLAYERS.assign(l5_pts=17.0)
    r = hs.score_props(pd.DataFrame([row]), strong_profile("under"), players=pl, games=SLATE_GAMES).iloc[0]
    pillars = {p["key"]: p["points"] for p in r["hybrid_pillars"]}
    assert pillars["narrative"] == 20 and pillars["role"] == 20 and pillars["gamelog"] == 15
    # the same UNDER into a bottom-12 defense earns no narrative points
    r2 = hs.score_props(pd.DataFrame([row]), strong_profile("over"), players=pl, games=SLATE_GAMES).iloc[0]
    assert {p["key"]: p["points"] for p in r2["hybrid_pillars"]}["narrative"] == 0


@pytest.mark.parametrize("score,tier", [(100, hs.DIAMOND), (80, hs.DIAMOND), (79.9, hs.STRONG), (65, hs.STRONG),
                                        (64.9, hs.MODEL_ONLY), (50, hs.MODEL_ONLY), (49.9, hs.WATCH_LOW)])
def test_hybrid_tier_cutoffs(score, tier):
    assert hs.tier_for(score) == tier


def test_hybrid_blocks_blowouts_and_weak_signals():
    # 5-pillar hard block caps the tier but keeps the score
    r = hs.score_props(pd.DataFrame([prop(confluence_block=True)]), strong_profile(), players=PLAYERS,
                       games=SLATE_GAMES).iloc[0]
    assert r["hybrid_score"] > 80 and r["hybrid_tier"] == hs.WATCH_LOW and r["hybrid_block"]
    # blowout market spread (home -11.5) takes the 3 blowout points off an OVER
    final = pd.DataFrame([prop(), {"event_id": "g1", "market": "spreads", "market_type": "mainline",
                                   "selection": "home", "line": -11.5}])
    r = hs.score_props(final, strong_profile(), players=PLAYERS, games=SLATE_GAMES).iloc[0]
    assert {p["key"]: p["points"] for p in r["hybrid_pillars"]}["gamelog"] == 12
    assert len(hs.score_props(final, None)) == 1                                  # mainlines are not scored
    # sub-floor edge, single book, unconfirmed role, no profile -> WATCH_LOW
    weak = prop(edge=0.01, novig_source="single_book", model_p_raw=0.48, role_status="")
    r = hs.score_props(pd.DataFrame([weak]), None).iloc[0]
    assert r["hybrid_score"] < 50 and r["hybrid_tier"] == hs.WATCH_LOW
    q = hs.pillar_quant(prop(edge=0.045))
    assert q["points"] == pytest.approx(12 + 12 + 9 + 4)                           # floor edge = 12 edge points


def test_band_hit_rate_uses_minutes_band():
    log = [{"min": 33, "pts": 25}, {"min": 34, "pts": 22}, {"min": 31, "pts": 18}, {"min": 15, "pts": 5}]
    rate, n, n_band = hs.band_hit_rate(log, "PTS", 20.5, "over", 33.0)
    assert (rate, n, n_band) == (pytest.approx(2 / 3), 3, 3)
    assert hs.band_hit_rate(log, "PTS", 20.5, "under", None)[0] == pytest.approx(0.5)


# --------------------------------------------------------------------------- #
# Shadow ledger
# --------------------------------------------------------------------------- #
def scored_rows():
    return pd.DataFrame([
        prop(hybrid_score=88.0, hybrid_tier=hs.DIAMOND, hybrid_pillars=[{"key": "quant", "points": 40.0, "max": 45}],
             matchup_grade="A", dpt=["PnR Ball Handler (40%) vs #28"], dsz=[]),
        prop(player="Wing Shooter", line=12.5, hybrid_score=70.0, hybrid_tier=hs.STRONG, hybrid_pillars=[],
             matchup_grade="B", dpt=[], dsz=[]),
        prop(player="Big Man", line=10.5, selection="under", hybrid_score=55.0, hybrid_tier=hs.MODEL_ONLY,
             hybrid_pillars=[], matchup_grade="C", dpt=[], dsz=[]),
        prop(player="Nobody", line=9.5, hybrid_score=90.0, hybrid_tier=hs.DIAMOND, best_decimal=None,
             hybrid_pillars=[], matchup_grade=None, dpt=[], dsz=[])])


FINALS = {"g1": {"completed": True, "home": "AAA", "away": "DDD", "home_pts": 110.0, "away_pts": 100.0,
                 "players": {"guard star": {"team": "AAA", "MIN": 34, "DNP": 0, "PTS": 25, "REB": 5, "AST": 9, "FG3M": 2},
                             "wing shooter": {"team": "AAA", "MIN": 30, "DNP": 0, "PTS": 10, "REB": 3, "AST": 1,
                                              "FG3M": 2}}}}


def test_shadow_ledger_logs_diamond_and_strong_then_grades(tmp_path):
    now = pd.Timestamp("2026-11-27T23:20:00Z")
    sh, n = hl.log_shadow(None, scored_rows(), slate_date="2026-11-27", wave_id="wave_1900", event_ids=["g1"],
                          placed_at=now, odds_source="mock")
    assert n == 2 and list(sh["hybrid_tier"]) == [hs.DIAMOND, hs.STRONG]          # MODEL_ONLY / unpriced skipped
    assert sh.iloc[0]["entry_id"] == lg.entry_id("2026-11-27", "g1", "player_points", "Guard Star", "over", 20.5)
    path = tmp_path / "hybrid_props_ledger.jsonl"
    hl.save_shadow(sh, path)
    sh2, n2 = hl.log_shadow(hl.load_shadow(path), scored_rows(), slate_date="2026-11-27", wave_id="wave_1900",
                            event_ids=["g1"], placed_at=now, odds_source="mock")
    assert n2 == 0 and len(sh2) == 2                                                # forced re-run: no dupes
    graded, g = hl.grade_shadow(hl.load_shadow(path), FINALS, now=now + pd.Timedelta(hours=4))
    assert g == 2 and list(graded["grade"]) == ["WIN", "LOSS"]
    assert graded.iloc[0]["units"] == pytest.approx(0.909) and graded.iloc[1]["units"] == -1.0
    summ = hl.shadow_summary(graded, "2026-11-27")
    assert summ["slate"]["wins"] == 1 and summ["slate"]["losses"] == 1 and summ["slate"]["hitRate"] == 0.5
    assert summ["byTier"][hs.DIAMOND]["wins"] == 1 and summ["allTime"]["units"] == pytest.approx(-0.09)
    # a player who sat is VOID (refunded, 0u)
    sat = {"g1": {**FINALS["g1"], "players": {}}}
    v, _ = hl.grade_shadow(hl.load_shadow(path), sat, now=now)
    assert set(v["grade"]) == {"VOID"} and set(v["units"]) == {0.0}


# --------------------------------------------------------------------------- #
# Payload + transport
# --------------------------------------------------------------------------- #
class FakeResp:
    def __init__(self, status, headers=None):
        self.status_code = status
        self.headers = headers or {}


class FakeSession:
    def __init__(self, codes):
        self.codes = list(codes)
        self.calls = []

    def post(self, url, json=None, headers=None, timeout=None):
        self.calls.append({"url": url, "json": json, "headers": headers})
        code = self.codes.pop(0)
        if isinstance(code, Exception):
            raise code
        return FakeResp(*code) if isinstance(code, tuple) else FakeResp(code)


SETTINGS = pts.PropTrackerSettings(url=FAKE_URL, secret=FAKE_SECRET)


def test_payload_schema_is_clean_json(tmp_path):
    sh, _ = hl.log_shadow(None, scored_rows(), slate_date="2026-11-27", wave_id="wave_1900", event_ids=["g1"],
                          placed_at=pd.Timestamp("2026-11-27T23:20:00Z"), odds_source="mock")
    scored = scored_rows().assign(edge=[0.1, np.nan, np.inf, 0.0])
    props = pts.select_props(scored)
    assert [p["player"] for p in props] == ["Nobody", "Guard Star", "Wing Shooter", "Big Man"]
    payload = pts.build_payload(slate_date="2026-11-27", mode="full_slate", wave_id="wave_1900", props=props,
                                shadow=sh, generated_at="2026-11-27T23:20:00Z")
    assert {"slateDate", "mode", "props", "shadowSummary", "shadowPicks"} <= set(payload)
    assert payload["slateDate"] == "2026-11-27" and payload["mode"] == "full_slate"
    assert payload["runKey"] == "2026-11-27|wave_1900|full_slate" and payload["schemaVersion"] == 1
    json.dumps(payload, allow_nan=False)                                    # NaN / inf scrubbed
    p = props[1]
    assert set(p) >= {"entryId", "eventId", "player", "team", "market", "stat", "selection", "line", "book",
                      "american", "decimal", "noVigProb", "modelProb", "edge", "stake", "role", "hybridScore",
                      "hybridTier", "matchupGrade", "playTypes", "zones", "status", "grade"}
    assert p["stat"] == "PTS" and p["hybridTier"] == hs.DIAMOND and p["playTypes"] == ["PnR Ball Handler (40%) vs #28"]
    assert [s["player"] for s in payload["shadowPicks"]] == ["Guard Star", "Wing Shooter"]
    assert payload["shadowPicks"][0]["pillars"][0] == {"key": "quant", "points": 40.0, "max": 45, "detail": None}
    assert set(payload["shadowSummary"]) == {"allTime", "byTier", "slate", "guarded"}
    # watch-only props below the export floor stay out
    low = scored_rows().assign(hybrid_score=10.0, stake=0.0)
    assert pts.select_props(low) == []


def test_post_retries_5xx_and_429_with_exponential_backoff_and_bearer_auth(caplog):
    caplog.set_level(logging.DEBUG)
    sess, sleeps = FakeSession([503, (429, {"Retry-After": "7"}), 200]), []
    res = pts.post_payload({"mode": "full_slate", "props": [1, 2]}, SETTINGS, session=sess, sleep=sleeps.append)
    assert res["status"] == "sent" and res["attempts"] == 3 and res["http_status"] == 200
    assert sleeps[0] == pytest.approx(2.0, abs=0.51) and sleeps[1] == 7.0         # backoff, then Retry-After
    assert sess.calls[0]["url"] == "https://tracker.example.test/api/quant/ingest"
    assert sess.calls[0]["headers"]["Authorization"] == f"Bearer {FAKE_SECRET}"
    assert FAKE_SECRET not in caplog.text


def test_post_gives_up_on_4xx_and_after_max_attempts():
    sess, sleeps = FakeSession([401]), []
    res = pts.post_payload({}, SETTINGS, session=sess, sleep=sleeps.append)
    assert res["status"] == "error" and res["http_status"] == 401 and res["attempts"] == 1 and sleeps == []
    sess = FakeSession([500, requests.ConnectionError(f"boom {FAKE_SECRET}"), 502, 504])
    res = pts.post_payload({}, SETTINGS, session=sess, sleep=sleeps.append)
    assert res["status"] == "error" and res["attempts"] == 4 and len(sleeps) == 3
    assert sleeps == sorted(sleeps)                                                 # exponential, non-decreasing


def test_secret_redaction_and_missing_settings(caplog, monkeypatch, tmp_path):
    caplog.set_level(logging.DEBUG)
    assert pts.redact(f"x {FAKE_SECRET} y", FAKE_SECRET) == "x [REDACTED] y"
    assert FAKE_SECRET not in repr(SETTINGS) and FAKE_SECRET not in str(SETTINGS)
    sess = FakeSession([RuntimeError(f"weird {FAKE_SECRET}")])
    res = pts.post_payload({}, SETTINGS, session=sess, sleep=lambda s: None)
    assert res["status"] == "error" and FAKE_SECRET not in json.dumps(res) and "[REDACTED]" in res["error"]
    assert FAKE_SECRET not in caplog.text
    # unset -> skipped and logged without values
    no_env = tmp_path / "missing.env"
    assert pts.load_settings(env_file=no_env, environ={}) is None
    assert "PROP_TRACKER_URL / PROP_TRACKER_SECRET not set" in caplog.text
    assert pts.load_settings(env_file=no_env, environ={pts.URL_ENV: FAKE_URL}) is None
    assert pts.load_settings(env_file=no_env, environ={pts.URL_ENV: "tracker.test", pts.SECRET_ENV: FAKE_SECRET}) is None
    s = pts.load_settings(env_file=no_env, environ={pts.URL_ENV: FAKE_URL, pts.SECRET_ENV: FAKE_SECRET})
    assert s.ingest_url == "https://tracker.example.test/api/quant/ingest"
    assert FAKE_SECRET not in caplog.text
    monkeypatch.delenv(pts.URL_ENV, raising=False)
    monkeypatch.delenv(pts.SECRET_ENV, raising=False)
    assert pts.sync(slate_date="2026-11-27", mode="full_slate", wave_id=None, props=[], shadow=None,
                    load=False)["status"] == "skipped"


# --------------------------------------------------------------------------- #
# Wave scheduler wiring (offline replay of the Phase 4 fixtures)
# --------------------------------------------------------------------------- #
def test_full_slate_and_grade_clv_feed_shadow_ledger_and_post(tmp_path, monkeypatch):
    from test_phase4_pipeline import et, make_ctx

    # every scored prop counts as a shadow pick here so the plumbing has something to carry
    monkeypatch.setattr(hl, "SHADOW_TIERS", (hs.DIAMOND, hs.STRONG, hs.MODEL_ONLY, hs.WATCH_LOW))

    def profiles(ctx, slate, feed):
        return {"source": "test", "players": {}}

    sess = FakeSession([200, 200])
    ctx = make_ctx(tmp_path, et(18, 20), hybrid=True, profiles_fn=profiles, prop_tracker=True,
                   prop_tracker_settings=SETTINGS, prop_tracker_session=sess, alert_sleep=lambda s: None)
    r = ws.dispatch(ctx, "full_slate", "wave_1900")[0]
    assert r["status"] == "ok" and "export_data" not in r
    assert r["hybrid"]["scored"] > 0 and r["hybrid"]["shadow_new"] > 0 and r["hybrid"]["profiles_source"] == "test"
    assert r["prop_tracker"]["status"] == "sent"
    path = ws.hybrid_ledger_path(ctx)
    assert path.name == "hybrid_props_ledger.jsonl" and path.parent == Path(ctx.ledger_path).parent
    shadow = hl.load_shadow(path)
    assert len(shadow) == r["hybrid"]["shadow_new"] and set(shadow["event_id"]) == {"401909327"}
    body = sess.calls[0]["json"]
    assert body["mode"] == "full_slate" and body["slateDate"] == "2026-11-27" and body["waveId"] == "wave_1900"
    assert len(body["shadowPicks"]) == len(shadow) and body["shadowSummary"]["slate"]["open"] == len(shadow)
    json.dumps(body, allow_nan=False)
    state = json.loads(ctx.state_path.read_text(encoding="utf-8"))["runs"]["2026-11-27|wave_1900|full_slate"]
    assert "export_data" not in state["summary"]
    logged = state["prop_tracker"]                       # delivery outcome saved in the run log
    assert logged["status"] == "sent" and logged["http_status"] == 200 and logged["attempts"] == 1
    assert logged["n_props"] == len(body["props"]) and logged["n_shadow"] == len(shadow) and logged["error"] is None

    g = ws.dispatch(replace(ctx, now=et(9, 0, day=28).to_pydatetime()), "grade_clv", "wave_1900")[0]
    assert g["status"] == "ok" and g["hybrid"]["shadow_graded"] == len(shadow)
    assert g["prop_tracker"]["status"] == "sent"
    graded = hl.load_shadow(path)
    assert (graded["status"] == "graded").all()
    body = sess.calls[1]["json"]
    assert body["mode"] == "grade_clv" and body["shadowSummary"]["slate"]["graded"] == len(shadow)
    assert all(p["grade"] in ("WIN", "LOSS", "PUSH", "VOID") for p in body["shadowPicks"])
    for f in tmp_path.rglob("*"):
        if f.is_file():
            assert FAKE_SECRET not in f.read_text(encoding="utf-8", errors="ignore")


def test_unconfigured_export_is_skipped_and_hybrid_off_by_default(tmp_path, monkeypatch):
    from test_phase4_pipeline import et, make_ctx
    monkeypatch.delenv(pts.URL_ENV, raising=False)
    monkeypatch.delenv(pts.SECRET_ENV, raising=False)
    monkeypatch.setattr(pts, "load_settings", lambda *a, **k: None)
    ctx = make_ctx(tmp_path, et(18, 20), prop_tracker=True)
    r = ws.dispatch(ctx, "full_slate", "wave_1900")[0]
    assert r["status"] == "ok" and r["prop_tracker"]["status"] == "skipped" and r["hybrid"] is None
    logged = json.loads(ctx.state_path.read_text(encoding="utf-8"))["runs"]["2026-11-27|wave_1900|full_slate"]
    assert logged["prop_tracker"]["status"] == "skipped" and logged["prop_tracker"]["attempts"] == 0
    assert set(logged["prop_tracker"]) >= {"status", "http_status", "attempts", "n_props", "n_shadow", "error", "at"}


def test_failed_export_error_is_logged_without_the_secret(tmp_path):
    from test_phase4_pipeline import et, make_ctx
    sess = FakeSession([401])
    ctx = make_ctx(tmp_path, et(18, 20), prop_tracker=True, prop_tracker_settings=SETTINGS,
                   prop_tracker_session=sess, alert_sleep=lambda s: None)
    ws.dispatch(ctx, "full_slate", "wave_1900")
    raw = ctx.state_path.read_text(encoding="utf-8")
    logged = json.loads(raw)["runs"]["2026-11-27|wave_1900|full_slate"]["prop_tracker"]
    assert logged["status"] == "error" and logged["http_status"] == 401 and logged["error"] == "HTTP 401"
    assert FAKE_SECRET not in raw


def test_slate_exposure_is_uncapped_during_calibration(tmp_path):
    from test_phase4_pipeline import et, make_ctx
    from nba_quant.pricing import ontario_pricer as op
    cfg = op.PricingConfig()
    assert cfg.max_slate_exposure == op.MAX_SLATE_EXPOSURE == 1.0 and op.CALIBRATED_SLATE_EXPOSURE == 0.15
    assert cfg.max_stake == 0.015 and cfg.min_edge_prop == 0.045
    # 20 max-size singles = 30% of bankroll: nothing trimmed now (the old 15% cap would have cut half)
    priced = pd.DataFrame({"stake": [15.0] * 20, "novig_source": ["pinnacle"] * 20, "edge": [0.06] * 20})
    out = op.apply_slate_cap(priced, cfg)
    assert out["stake"].sum() == 300.0 and not out["slate_capped"].any()
    assert op.apply_slate_cap(priced, replace(cfg, max_slate_exposure=op.CALIBRATED_SLATE_EXPOSURE))["stake"].sum() == 150.0
    # a later wave is not throttled to 0 after an earlier wave committed 15% of bankroll
    ctx = make_ctx(tmp_path, et(18, 20))
    led = pd.DataFrame([{**{c: None for c in lg.ENTRY_COLS}, "entry_id": f"e{i}", "slate_date": "2026-11-27",
                         "wave_id": "wave_2200", "stake": 15.0} for i in range(10)])
    lg.save_ledger(led, ctx.ledger_path)
    r = ws.dispatch(ctx, "full_slate", "wave_1900")[0]
    assert r["slate_room_pct"] == pytest.approx(0.85) and r["unprojected_games"] == []
    assert not ws.hybrid_ledger_path(ctx).exists()


def test_workflow_and_new_files_pass_the_secrets_scan():
    from nba_quant import PROJECT_ROOT
    from nba_quant.secrets_check import scan
    wf = (PROJECT_ROOT / ".github" / "workflows" / "nba_quant_pipeline.yml").read_text(encoding="utf-8")
    assert "PROP_TRACKER_URL: ${{ secrets.PROP_TRACKER_URL }}" in wf
    assert "PROP_TRACKER_SECRET: ${{ secrets.PROP_TRACKER_SECRET }}" in wf
    files = ["src/nba_quant/data/matchup_profiles.py", "src/nba_quant/pricing/hybrid_score.py",
             "src/nba_quant/pipeline/hybrid_ledger.py", "src/nba_quant/export/prop_tracker_sync.py",
             "src/nba_quant/pipeline/wave_scheduler.py", ".github/workflows/nba_quant_pipeline.yml",
             "tests/test_hybrid_and_export.py"]
    assert scan(files=files) == []


def test_guarded_prop_keeps_watch_low_but_exports_its_unguarded_diamond_rank():
    row = prop(guarded=True, guard_reason="⚠️ GUARDED: Big Man (AAA) OUT", confluence_block=True,
               confluence_block_ex_guard=False, confluence_score=4.0, confluence_tier="BLOCKED",
               confluence_score_ex_guard=5.0, confluence_tier_ex_guard="HIGH", stake=0.0)
    r = hs.score_props(pd.DataFrame([row]), strong_profile(), players=PLAYERS, games=SLATE_GAMES).iloc[0]
    assert r["hybrid_tier"] == hs.WATCH_LOW and r["hybrid_score"] == 80.0          # role pillar 0, blocked
    assert r["hybrid_score_ex_guard"] == 100.0 and r["hybrid_tier_ex_guard"] == hs.DIAMOND
    out = pts.prop_row(r.to_dict())
    assert out["stake"] == 0.0 and out["status"] == "GUARDED"
    assert out["hybridScore"] == 100.0 and out["hybridTier"] == hs.DIAMOND
    assert out["confluenceScore"] == 5.0 and out["confluenceTier"] == "HIGH"
    assert out["roleBumpText"].startswith("GUARDED, $0 stake: Big Man (AAA) OUT")


def test_select_props_ranks_guarded_rows_by_their_unguarded_score():
    rows = pd.DataFrame([prop(player="A", guarded=True, stake=0.0, hybrid_score=40.0, hybrid_score_ex_guard=85.0),
                         prop(player="B", guarded=False, stake=0.0, hybrid_score=60.0, hybrid_score_ex_guard=60.0),
                         prop(player="C", guarded=True, stake=0.0, hybrid_score=20.0, hybrid_score_ex_guard=30.0)])
    assert [p["player"] for p in pts.select_props(rows)] == ["A", "B"]


def test_guarded_diamond_is_logged_and_graded_apart_from_the_main_record():
    from nba_quant.pipeline import hybrid_ledger as hl
    from nba_quant.pipeline import ledger as lg
    base = dict(event_id="g1", market="player_points", selection="over", line=20.5, best_decimal=1.91,
                best_book="fanduel", best_american=-110, stake=0.0)
    scored = pd.DataFrame([
        {**base, "player": "Clean", "hybrid_tier": hs.DIAMOND, "hybrid_score": 85.0, "guarded": False},
        {**base, "player": "Guarded", "hybrid_tier": hs.WATCH_LOW, "hybrid_score": 70.0, "guarded": True,
         "hybrid_tier_ex_guard": hs.DIAMOND, "hybrid_score_ex_guard": 90.0},
        {**base, "player": "GuardedLow", "hybrid_tier": hs.WATCH_LOW, "hybrid_score": 30.0, "guarded": True,
         "hybrid_tier_ex_guard": hs.WATCH_LOW, "hybrid_score_ex_guard": 40.0}])
    shadow, n = hl.log_shadow(None, scored, slate_date="2026-12-14", wave_id="tip_1900", event_ids=["g1"],
                              placed_at=pd.Timestamp("2026-12-14T23:00Z"), odds_source="live")
    assert n == 2
    g = shadow.set_index("player")
    assert g.loc["Guarded", "hybrid_tier"] == hs.DIAMOND and bool(g.loc["Guarded", "guarded"])
    assert g.loc["Guarded", "hybrid_score"] == 90.0 and not g.loc["Clean", "guarded"]
    shadow["status"], shadow["grade"], shadow["units"] = "graded", [lg.WIN, lg.LOSS], [0.91, -1.0]
    s = hl.shadow_summary(shadow, "2026-12-14")
    assert (s["byTier"][hs.DIAMOND]["wins"], s["byTier"][hs.DIAMOND]["losses"]) == (1, 0)
    assert s["allTime"]["n"] == 1 and s["slate"]["n"] == 1
    assert (s["guarded"]["byTier"][hs.DIAMOND]["wins"], s["guarded"]["byTier"][hs.DIAMOND]["losses"]) == (0, 1)
    # Prop Tracker's HYBRID_ANALYZER book gets only the clean pick
    body = pts.build_payload(slate_date="2026-12-14", mode="grade_clv", wave_id="wave_1900", props=[], shadow=shadow)
    assert [p["player"] for p in body["shadowPicks"]] == ["Clean"]
    # old ledger rows without the column count as unguarded
    assert hl.shadow_summary(shadow.drop(columns="guarded"))["allTime"]["n"] == 2


def test_guarded_rows_are_not_logged_as_risk_gate_holds():
    from nba_quant.pipeline import ledger as lg
    p = pd.DataFrame([{"market_type": "prop", "stake": 0.0, "stake_pre_confluence": 10.0, "edge_flag": "actionable",
                       "role_hold": True, "guarded": True, "confluence_checks": []}])
    assert lg.held_candidates(p).empty
    assert len(lg.held_candidates(p.assign(guarded=False))) == 1
