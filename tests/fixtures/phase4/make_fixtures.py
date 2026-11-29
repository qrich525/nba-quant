"""Regenerate the small Phase 4 test fixtures (run from the repo root):

    .venv/Scripts/python.exe tests/fixtures/phase4/make_fixtures.py

* ``espn_scoreboard_20261127.json`` and ``espn_summary_{id}.json``: real ESPN
  responses for 2026-11-27, trimmed by ``nba_quant.feeds.fixture_tools``
  (copied from ``data/raw/fixtures/2026-11-27`` after recording it).
* ``espn_injuries.json``: hand-written in ESPN's injuries shape.
* ``odds_full_slate.json`` / ``odds_closing_snapshot.json``: hand-written prices
  in The Odds API v4 wire format (not real prices).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RECORDED = ROOT / "data" / "raw" / "fixtures" / "2026-11-27"
GAMES = ("401909326", "401909327", "401909331")      # MIA@NYK 7:00, MIL@DET 7:30, MEM@MIN 8:30 ET
TEAM = {"NYK": "New York Knicks", "MIA": "Miami Heat", "DET": "Detroit Pistons", "MIL": "Milwaukee Bucks",
        "MIN": "Minnesota Timberwolves", "MEM": "Memphis Grizzlies"}
EVENTS = {"401909326": ("NYK", "MIA", "2026-11-28T00:00:00Z"), "401909327": ("DET", "MIL", "2026-11-28T00:30:00Z"),
          "401909331": ("MIN", "MEM", "2026-11-28T01:30:00Z")}


def h2h(home, away, ph, pa):
    return {"key": "h2h", "outcomes": [{"name": TEAM[home], "price": ph}, {"name": TEAM[away], "price": pa}]}


def spread(home, away, home_line, ph, pa):
    return {"key": "spreads", "outcomes": [{"name": TEAM[home], "price": ph, "point": home_line},
                                           {"name": TEAM[away], "price": pa, "point": -home_line}]}


def total(line, po, pu):
    return {"key": "totals", "outcomes": [{"name": "Over", "price": po, "point": line},
                                          {"name": "Under", "price": pu, "point": line}]}


def prop(market, player, line, po, pu):
    return {"key": market, "outcomes": [{"name": "Over", "description": player, "price": po, "point": line},
                                        {"name": "Under", "description": player, "price": pu, "point": line}]}


def event(eid, books, ts="2026-11-27T23:10:00Z"):
    home, away, tip = EVENTS[eid]
    return {"id": f"oa{eid}", "sport_key": "basketball_nba", "commence_time": tip, "home_team": TEAM[home],
            "away_team": TEAM[away],
            "bookmakers": [{"key": k, "title": k, "last_update": ts, "markets": ms} for k, ms in books.items()]}


def entry_snapshot():
    mains = [
        event("401909326", {"pinnacle": [h2h("NYK", "MIA", -180, 165)],
                            "fanduel": [h2h("NYK", "MIA", -190, 160)], "draftkings": [h2h("NYK", "MIA", -185, 155)]}),
        event("401909327", {
            "fanduel": [h2h("DET", "MIL", -160, 135), spread("DET", "MIL", -4.5, -110, -110), total(222.5, -110, -110)],
            "draftkings": [h2h("DET", "MIL", -165, 140), spread("DET", "MIL", -4.5, -108, -112), total(222.5, -112, -108)],
            "betmgm": [h2h("DET", "MIL", -155, 130), spread("DET", "MIL", -4.5, -110, -110), total(222.5, -110, -110)],
            "pinnacle": [spread("DET", "MIL", -4.5, -104, -106), total(222.5, -105, -105)],
            "pointsbetus": [h2h("DET", "MIL", -150, 130)], "williamhill_us": [h2h("DET", "MIL", -150, 128)]}),
        event("401909331", {"fanduel": [h2h("MIN", "MEM", -200, 170)], "draftkings": [h2h("MIN", "MEM", -210, 175)]}),
    ]
    props = {
        "oa401909327": event("401909327", {
            "fanduel": [prop("player_points", "Isaiah Joe", 14.5, 110, -140), prop("player_points", "Myles Turner", 10.5, -115, -115)],
            "draftkings": [prop("player_points", "Isaiah Joe", 14.5, 105, -135), prop("player_points", "Myles Turner", 10.5, -110, -120)],
            "betmgm": [prop("player_points", "Jaime Jaquez", 17.5, -110, -120)]}),
        # wave_2000 event: present in the recording but never priced by the wave_1900 run
        "oa401909331": event("401909331", {"fanduel": [prop("player_points", "Ayo Dosunmu", 20.5, -110, -120)],
                                           "draftkings": [prop("player_points", "Ayo Dosunmu", 20.5, -115, -115)]}),
    }
    return {"fetched_at": "2026-11-27T23:10:00Z", "mock": True, "mainlines": mains, "props": props,
            "credits": [{"path": "sports/basketball_nba/odds", "status": 200, "remaining": 4980, "used": 20, "last": 6}]}


def closing_snapshot():
    mains = [
        event("401909327", {
            "fanduel": [h2h("DET", "MIL", -185, 155), spread("DET", "MIL", -5.5, -110, -110), total(223.5, -110, -110)],
            "draftkings": [h2h("DET", "MIL", -190, 160), spread("DET", "MIL", -5.5, -110, -110), total(223.5, -110, -110)],
            "betmgm": [h2h("DET", "MIL", -180, 150), spread("DET", "MIL", -5.5, -110, -110), total(223.5, -110, -110)],
            "pinnacle": [h2h("DET", "MIL", -178, 163), spread("DET", "MIL", -4.5, -118, 108), total(223.5, -104, -106)]},
            ts="2026-11-28T00:20:00Z"),
    ]
    props = {"oa401909327": event("401909327", {
        "fanduel": [prop("player_points", "Isaiah Joe", 14.5, -105, -125)],
        "draftkings": [prop("player_points", "Isaiah Joe", 14.5, -110, -120)]}, ts="2026-11-28T00:20:00Z")}
    return {"fetched_at": "2026-11-28T00:20:00Z", "mock": True, "mainlines": mains, "props": props,
            "credits": [{"path": "sports/basketball_nba/odds", "status": 200, "remaining": 4950, "used": 50, "last": 6}]}


def injuries():
    def inj(name, status, fantasy, comment):
        return {"status": status, "date": "2026-11-27T18:00Z", "shortComment": comment,
                "athlete": {"displayName": name}, "details": {"fantasyStatus": {"description": fantasy}}}
    return {"timestamp": "2026-11-27T22:30Z", "injuries": [
        {"displayName": "Miami Heat", "injuries": [inj("Bam Adebayo", "Out", "OUT", "Adebayo (back) is out Friday.")]},
        {"displayName": "Detroit Pistons", "injuries": [
            inj("Ausar Thompson", "Day-To-Day", "GTD", "Thompson (ankle) is questionable for Friday."),
            inj("Tolu Smith", "Out", "OUT", "Smith (foot) is out.")]},
        {"displayName": "Milwaukee Bucks", "injuries": [
            inj("Giannis Antetokounmpo", "Out", "OUT", "Antetokounmpo (calf) will miss a fifth straight game.")]},
        {"displayName": "Minnesota Timberwolves", "injuries": [
            inj("Rudy Gobert", "Day-To-Day", "GTD", "Gobert (knee) is probable for Friday.")]},
    ]}


def main():
    for name in ["espn_scoreboard_20261127.json"] + [f"espn_summary_{g}.json" for g in GAMES]:
        if (RECORDED / name).exists():
            shutil.copy(RECORDED / name, HERE / name)
    sb = json.loads((HERE / "espn_scoreboard_20261127.json").read_text(encoding="utf-8"))
    sb["events"] = [e for e in sb["events"] if e["id"] in GAMES]
    (HERE / "espn_scoreboard_20261127.json").write_text(json.dumps(sb, indent=1), encoding="utf-8")
    for name, obj in (("odds_full_slate.json", entry_snapshot()), ("odds_closing_snapshot.json", closing_snapshot()),
                      ("espn_injuries.json", injuries())):
        (HERE / name).write_text(json.dumps(obj, indent=1), encoding="utf-8")
    print("fixtures written to", HERE)


if __name__ == "__main__":
    main()
