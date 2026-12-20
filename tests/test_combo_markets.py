"""P+R / P+A / R+A combo prop markets: market maps, grading, export, and the closing pull. Offline."""

from __future__ import annotations

import pandas as pd

from nba_quant.export import prop_tracker_sync as pts
from nba_quant.feeds import odds_api as oa
from nba_quant.models.prop_model import COMBO_STATS, FORM_COLS, PROP_STATS
from nba_quant.pipeline import ledger as lg
from nba_quant.pricing.hybrid_score import STAT_KEY
from nba_quant.pricing.ontario_pricer import MARKET_LABEL, MARKET_SELECTIONS, PROP_MARKET_STAT

COMBOS = {"player_points_rebounds": ("PR", "P+R"), "player_points_assists": ("PA", "P+A"),
          "player_rebounds_assists": ("RA", "R+A")}


def test_combo_markets_are_wired_everywhere():
    for mk, (stat, label) in COMBOS.items():
        assert PROP_MARKET_STAT[mk] == stat and MARKET_LABEL[mk] == label
        assert MARKET_SELECTIONS[mk] == ("over", "under")
        assert mk in oa.PROP_MARKETS and mk in oa.PROP_MARKET_PARAM.split(",")
        assert stat in PROP_STATS and stat in FORM_COLS and stat in COMBO_STATS and stat in STAT_KEY
    assert len(oa.PROP_MARKETS) == 8


def test_combo_props_grade_from_the_box_score():
    final = {"completed": True, "home_pts": 110, "away_pts": 100,
             "players": {lg.norm_name("Derrick White"): {"PTS": 23, "REB": 4, "AST": 9, "FG3M": 3, "MIN": 34,
                                                         "DNP": False}}}
    g = lambda mk, sel, line: lg.grade_selection(mk, sel, line, final, "Derrick White")
    assert g("player_points_rebounds", "over", 26.5) == (lg.WIN, 27.0)
    assert g("player_points_assists", "under", 31.5) == (lg.LOSS, 32.0)
    assert g("player_rebounds_assists", "over", 13) == (lg.PUSH, 13.0)
    assert g("player_points_rebounds_assists", "over", 35.5) == (lg.WIN, 36.0)


def test_combo_prop_row_exports_with_its_label():
    row = pts.prop_row({"market": "player_rebounds_assists", "player": "A", "team": "BOS", "selection": "over",
                        "line": 10.5})
    assert row["stat"] == "RA" and row["marketLabel"] == "R+A"


def test_closing_pull_asks_only_for_open_markets(tmp_path):
    class Client:
        regions = "us,eu"
        remaining = 400
        credit_log: list = []

        def __init__(self):
            self.calls = []

        def mainlines(self, start, end):
            return [{"id": "o1", "home_team": "Boston Celtics", "away_team": "Washington Wizards",
                     "commence_time": "2026-12-14T00:30:00Z", "bookmakers": []}], None

        def event_props(self, oid, markets=oa.PROP_MARKETS):
            self.calls.append((oid, list(markets)))
            return {"id": oid, "bookmakers": []}, None

    games = pd.DataFrame([{"event_id": "401910107", "home": "BOS", "away": "WAS",
                           "tip_utc": pd.Timestamp("2026-12-14T00:30:00Z")}])
    c = Client()
    emap, _ = oa.build_event_map(c.mainlines(None, None)[0], games)
    assert emap == {"o1": "401910107"}
    oa.fetch_snapshot(c, "2026-12-13", games, wave_id="tip_1930", run_type="lineup_close",
                      prop_event_ids={"401910107": ["player_points_rebounds"]}, cache_dir=tmp_path)
    assert c.calls == [("o1", ["player_points_rebounds"])]
