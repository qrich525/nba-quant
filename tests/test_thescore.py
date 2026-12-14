"""theScore (api.thescore.com) alongside ESPN: parsers, the 15 s throttle, the ESPN merge, the extra
starting-five source and the out / bench / starting moves in the lineup refresh. Never hits the network."""

from __future__ import annotations

import pandas as pd
import pytest

from nba_quant.alerts import telegram_notifier as tg
from nba_quant.data import starting_lineups as sl
from nba_quant.feeds import injuries_lineups as il
from nba_quant.feeds import thescore as ts
from nba_quant.pipeline import lineup_refresh as lr

TIP = pd.Timestamp("2026-12-14 00:00", tz="UTC")             # 7 pm ET on Dec 13
NOW = TIP - pd.Timedelta(minutes=20)
FIVE_SAS = ["Harrison Barnes", "Julian Champagnie", "Victor Wembanyama", "Stephon Castle", "Devin Vassell"]
FIVE_LAC = ["Rui Hachimura", "Derrick Jones", "Brook Lopez", "Darius Garland", "Brandon Ingram"]
GAMES = pd.DataFrame([{"event_id": "E1", "home": "SAS", "away": "LAC", "tip_utc": TIP}])


def rec(name, side, started=False, dnp=None, reason=None):
    return {"alignment": side, "started_game": started, "dnp_type": dnp, "dnp_reason": reason,
            "updated_at": "Sun, 13 Dec 2026 23:37:05 -0000", "player": {"full_name": name}}


def records():
    return ([rec(n, "home", True) for n in FIVE_SAS] + [rec(n, "away", True) for n in FIVE_LAC]
            + [rec("Tobias Harris", "home"), rec("Kris Dunn", "away"), rec("Alperen Şengün", "away"),
               rec("De'Aaron Fox", "home", dnp="Injury", reason="Right Hamstring Soreness"),
               rec("Maliq Brown", "home", dnp="G League Team", reason="G League Team")])


def team(abbr, tid):
    return {"abbreviation": abbr, "id": tid}


SCHEDULE = {"current_season": [
    {"id": "2026-12-13", "event_ids": [11]},
    {"id": "2026-12-14", "event_ids": [2462993, 2462994]}]}
EVENTS = [{"id": 2462993, "event_status": "pre_game", "game_date": "Mon, 14 Dec 2026 00:00:00 -0000",
           "away_team": team("LAC", 17), "home_team": team("SAS", 25), "box_score": {"id": 251916}},
          {"id": 2462994, "event_status": "pre_game", "game_date": "Mon, 14 Dec 2026 02:00:00 -0000",
           "away_team": team("NOP", 24), "home_team": team("SAC", 20), "box_score": {"id": 251918}}]


def injuries_payload(*rows):
    return [{"status": st, "note": note, "detail": None, "side": None, "updated_at": upd, "return_date": ret,
             "player": {"full_name": name}} for name, st, note, upd, ret in rows]


class Router:
    def __init__(self, routes):
        self.routes, self.calls = routes, []

    def __call__(self, url, params=None):
        self.calls.append(url)
        hit = self.routes.get(url)
        if hit is None:
            raise ts.FeedUnavailable("HTTP 404", 404)
        return hit


def routes():
    return {ts.SCHEDULE_URL: SCHEDULE, ts.EVENTS_URL: EVENTS,
            ts.PLAYER_RECORDS_URL.format(box_id="251916"): records(),
            ts.TEAM_INJURIES_URL.format(team_id="25"): injuries_payload(
                ("De'Aaron Fox", "OUT", "Hamstring", "Sat, 12 Dec 2026 23:40:03 -0000", "2026-12-15"),
                ("Keldon Johnson", "OUT", "Hamstring", "Thu, 10 Dec 2026 16:20:04 -0000", "2027-01-01"),
                ("Old News", "OUT", "Ankle", "Thu, 10 Dec 2026 16:20:04 -0000", "2026-12-11")),
            ts.TEAM_INJURIES_URL.format(team_id="17"): injuries_payload(
                ("Yanic Konan Niederhäuser", "GTD", "Toe", "Fri, 11 Dec 2026 06:10:03 -0000", "2026-12-13"))}


# --------------------------------------------------------------------------- #
# Parsers
# --------------------------------------------------------------------------- #
def test_parsers_starters_bench_inactive_and_injuries():
    pr = ts.parse_player_records(records(), "SAS", "LAC")
    assert pr["starters"] == {"SAS": FIVE_SAS, "LAC": FIVE_LAC}
    assert pr["bench"] == {"SAS": ["Tobias Harris"], "LAC": ["Kris Dunn", "Alperen Sengun"]}  # ASCII; G League DNP is not bench
    assert [(r["player"], r["status"], r["raw_status"]) for r in pr["inactive"]] == \
        [("De'Aaron Fox", "OUT", "thescore:inactive")]
    # before the lock (or a partial list) there is no five
    assert ts.parse_player_records([], "SAS", "LAC")["starters"] == {}
    assert ts.parse_player_records(records()[:4], "SAS", "LAC")["starters"] == {}
    inj = ts.parse_team_injuries(routes()[ts.TEAM_INJURIES_URL.format(team_id="25")], "SAS", "2026-12-13")
    assert [r["player"] for r in inj] == ["De'Aaron Fox", "Keldon Johnson"]          # stale return date dropped
    gtd = ts.parse_team_injuries(routes()[ts.TEAM_INJURIES_URL.format(team_id="17")], "LAC", "2026-12-13")
    assert gtd[0]["status"] == "QUESTIONABLE" and gtd[0]["raw_status"] == "thescore:GTD"
    assert gtd[0]["player"] == "Yanic Konan Niederhauser"
    assert ts.parse_schedule(SCHEDULE, {"2026-12-14"}) == ["2462993", "2462994"]
    ev = ts.parse_events(EVENTS)
    assert ev[("LAC", "SAS")][0]["box_id"] == "251916" and ("NOP", "SAC") in ev
    assert ts._pick_event(ev[("LAC", "SAS")], TIP)["event_id"] == "2462993"
    assert ts._pick_event(ev[("LAC", "SAS")], TIP + pd.Timedelta(days=2)) is None    # a different meeting


def test_fetch_matches_by_utc_day_and_skips_records_far_from_tip():
    get = Router(routes())
    snap = ts.fetch_thescore(GAMES, get_json=get, now=NOW)
    assert snap.starters == {"SAS": FIVE_SAS, "LAC": FIVE_LAC} and snap.events["E1"]["event_id"] == "2462993"
    st = snap.injuries.set_index("player")
    assert st.loc["De'Aaron Fox", "raw_status"] == "thescore:inactive"            # box score beats team list
    assert st.loc["Keldon Johnson", "status"] == "OUT" and "Old News" not in st.index
    assert snap.n_requests == 5 and not snap.errors
    far = Router(routes())
    snap2 = ts.fetch_thescore(GAMES, get_json=far, now=TIP - pd.Timedelta(hours=5))
    assert snap2.starters == {} and not any("box_scores" in c for c in far.calls)   # no records call hours out
    capped = ts.fetch_thescore(GAMES, get_json=Router(routes()), now=NOW, max_requests=2)
    assert capped.n_requests == 2 and any("request cap" in e for e in capped.errors)
    down = ts.fetch_thescore(GAMES, get_json=Router({}), now=NOW)
    assert down.starters == {} and down.injuries.empty and down.errors              # never raises


class _Resp:
    status_code = 200

    def json(self):
        return {"ok": 1}


class _Sess:
    def __init__(self):
        self.n = 0

    def get(self, url, params=None, headers=None, timeout=None):
        self.n += 1
        return _Resp()


def test_http_client_never_polls_a_url_faster_than_15s_and_spaces_requests():
    ts.clear_cache()
    clock, slept, sess = [1000.0], [], _Sess()
    real = ts._real_http_get_json                    # conftest swaps http_get_json for an offline stub
    get = real(sess, clock=lambda: clock[0], sleep=lambda s: slept.append(s))
    assert get(ts.SCHEDULE_URL) == {"ok": 1} and sess.n == 1
    clock[0] += 14.0
    assert get(ts.SCHEDULE_URL) == {"ok": 1} and sess.n == 1                     # cached inside 15 s
    clock[0] += 1.5
    get(ts.SCHEDULE_URL)
    assert sess.n == 2
    get(ts.EVENTS_URL, {"id.in": "1"})                                            # a new URL right away waits
    assert sess.n == 3 and slept and slept[-1] == pytest.approx(ts.REQUEST_GAP_S)
    with pytest.raises(ts.FeedUnavailable):
        get("https://example.com/x")
    ts.clear_cache()


# --------------------------------------------------------------------------- #
# Merge with ESPN
# --------------------------------------------------------------------------- #
def test_merge_injuries_inactive_starting_and_newer_update_rules():
    espn = pd.DataFrame([
        {"team": "SAS", "player": "De'Aaron Fox", "status": "QUESTIONABLE", "updated": "2026-12-13T20:00Z", "source": "espn"},
        {"team": "SAS", "player": "Victor Wembanyama", "status": "OUT", "updated": "2026-12-13T18:00Z", "source": "espn"},
        {"team": "LAC", "player": "Bradley Beal", "status": "OUT", "updated": "2026-12-13T21:00Z", "source": "espn"},
        {"team": "LAC", "player": "Kris Dunn", "status": "QUESTIONABLE", "updated": "2026-12-13T21:00Z", "source": "espn"}])
    tsdf = pd.DataFrame([
        {"team": "SAS", "player": "De'Aaron Fox", "status": "OUT", "raw_status": "thescore:inactive",
         "updated": "2026-12-13T19:00Z", "source": "thescore"},
        {"team": "LAC", "player": "Bradley Beal", "status": "QUESTIONABLE", "raw_status": "thescore:GTD",
         "updated": "2026-12-11T06:00Z", "source": "thescore"},                     # older: ESPN keeps OUT
        {"team": "LAC", "player": "Kris Dunn", "status": "OUT", "raw_status": "thescore:OUT",
         "updated": "2026-12-13T23:00Z", "source": "thescore"},                     # newer: theScore wins
        {"team": "SAS", "player": "Only TheScore", "status": "OUT", "raw_status": "thescore:OUT",
         "updated": None, "source": "thescore"}])
    m = ts.merge_injuries(espn, tsdf, {"SAS": FIVE_SAS}).set_index("player")
    assert m.loc["De'Aaron Fox", "status"] == "OUT"                                 # inactive list wins
    assert m.loc["Victor Wembanyama", "status"] == "AVAILABLE"                      # out -> starting
    assert m.loc["Victor Wembanyama", "raw_status"] == "thescore:starting"
    assert m.loc["Bradley Beal", "status"] == "OUT" and m.loc["Bradley Beal", "source"] == "espn"
    assert m.loc["Kris Dunn", "status"] == "OUT" and m.loc["Kris Dunn", "source"] == "thescore"
    assert m.loc["Only TheScore", "status"] == "OUT"
    assert ts.merge_injuries(espn, None, None) is espn and ts.merge_injuries(None, None, {"SAS": FIVE_SAS}) is None


def test_starting_lineups_use_thescore_and_cross_check_cdn():
    r = routes()
    lu = sl.fetch_starting_lineups(GAMES, get_json=Router(r), now=NOW, use_depth=False, use_thescore=True)
    assert lu.confirmed == {"SAS": FIVE_SAS, "LAC": FIVE_LAC}
    assert lu.sources == {"SAS": "thescore", "LAC": "thescore"}
    # cdn.nba.com already has SAS (with a different five): it stays, theScore is a cross-check
    other = ["Someone Else"] + FIVE_SAS[1:]
    r[sl.NBA_CDN_SCOREBOARD] = {"scoreboard": {"games": [{"gameId": "G1", "homeTeam": {"teamTricode": "SAS"},
                                                          "awayTeam": {"teamTricode": "LAC"}}]}}
    r[sl.NBA_CDN_BOXSCORE.format(game_id="G1")] = {"game": {
        "homeTeam": {"teamTricode": "SAS", "players": [{"name": n, "starter": "1"} for n in other]},
        "awayTeam": {"teamTricode": "LAC", "players": [{"name": n, "starter": "1"} for n in FIVE_LAC]}}}
    lu2 = sl.fetch_starting_lineups(GAMES, get_json=Router(r), now=NOW, use_depth=False, use_thescore=True)
    assert lu2.confirmed["SAS"] == other and lu2.sources["SAS"] == "nba_cdn"
    assert lu2.cross_check == {"SAS": "differ", "LAC": "agree"} and lu2.meta()["cross_check"]["SAS"] == "differ"
    off = sl.fetch_starting_lineups(GAMES, get_json=Router(routes()), now=NOW, use_depth=False, use_thescore=False)
    assert off.confirmed == {}


def test_injury_feed_merges_thescore_alongside_espn():
    class FakeEspn:
        def get_json(self, url, params):
            return {"injuries": [{"displayName": "San Antonio Spurs", "injuries": [
                {"athlete": {"displayName": "Victor Wembanyama"}, "status": "Out", "shortComment": "",
                 "date": "2026-12-13T18:00Z"}]}]}

        def summary(self, eid):
            return {"boxscore": {"players": []}}

    feed = il.load_injuries_lineups(GAMES, client=FakeEspn(), use_nba_api=False, use_thescore=True,
                                    thescore_get=Router(routes()), now=NOW)
    st = feed.injuries.set_index("player")["status"]
    assert st["Victor Wembanyama"] == "AVAILABLE" and st["De'Aaron Fox"] == "OUT"
    assert feed.lineups == {"SAS": FIVE_SAS, "LAC": FIVE_LAC}
    assert feed.sources["lineups_thescore"] == ["LAC", "SAS"] and feed.sources["thescore"]["requests"] == 5
    plain = il.load_injuries_lineups(GAMES, client=FakeEspn(), use_nba_api=False, use_thescore=False)
    assert plain.injuries.set_index("player")["status"]["Victor Wembanyama"] == "OUT"


# --------------------------------------------------------------------------- #
# Lineup refresh: out / bench / starting moves
# --------------------------------------------------------------------------- #
def _rec(players, injuries=(), projected=None):
    rows = [{"event_id": "E1", "team": "SAS", "player": p, "proj_min": 24.0, "proj_pts": 10.0,
             "starter_rate_l10": rate, "l10_min": 22.0, "today_starter": None, "projected_starter": proj,
             "role_tier": "", "role_bump_text": ""} for p, rate, proj in players]
    tracked = {lr.player_key("SAS", p): {"team": "SAS", "player": p, "stake": 10.0, "hybrid_score": 82.0,
                                         "props": ["PTS Over 9.5"]} for p, _, _ in players}
    return {"players": rows, "injuries": list(injuries), "key_players": [],
            "lineups": {"confirmed": {}, "projected": projected or {}}, "tracked": tracked, "export_props": []}


def test_refresh_reports_bench_to_starting_and_out_to_starting_moves():
    five = ["Tobias Harris"] + FIVE_SAS[1:]                   # Harris replaces Barnes in the real five
    r = _rec([("Tobias Harris", 0.1, False), ("Harrison Barnes", 0.9, True), ("Victor Wembanyama", 1.0, None)],
             injuries=[{"team": "SAS", "player": "Victor Wembanyama", "status": "OUT"}],
             projected={"SAS": FIVE_SAS})
    inj = pd.DataFrame([{"team": "SAS", "player": "Victor Wembanyama", "status": "AVAILABLE"}])
    out = lr.refresh(r, confirmed={"SAS": five}, projected=None, injuries=inj)
    moves = {m["player"]: (m["from"], m["to"]) for m in out["moves"]}
    assert moves == {"Tobias Harris": ("BENCH", "STARTING"), "Harrison Barnes": ("STARTING", "BENCH"),
                     "Victor Wembanyama": ("OUT", "STARTING")}
    by = {a["player"]: a for a in out["alerts"]}
    assert by["Victor Wembanyama"]["move"] == "out → starting"
    # a tracked player who moves without a tier change still gets an alert line
    r2 = _rec([("Victor Wembanyama", 1.0, None)], injuries=[{"team": "SAS", "player": "Victor Wembanyama",
                                                              "status": "OUT"}])
    first = lr.refresh(r2, confirmed={"SAS": FIVE_SAS}, projected=None, injuries=inj)
    r2["players"][0]["role_tier"] = first["changes"][0]["new_tier"] if first["changes"] else ""
    r2["players"][0]["role_bump_text"] = first["changes"][0]["new_text"] if first["changes"] else ""
    again = lr.refresh(r2, confirmed={"SAS": FIVE_SAS}, projected=None, injuries=inj)
    assert again["changes"] == [] and len(again["alerts"]) == 1 and again["alerts"][0]["move"] == "out → starting"
    msg = "\n".join(tg.format_role_update({"wave_id": "wave_1900", "alerts": again["alerts"]}))
    assert "Victor Wembanyama" in msg and "out → starting" in msg and tg.html_ok(msg)
    # nothing known before and after -> no move
    quiet = lr.refresh(_rec([("Tobias Harris", 0.1, None)]), confirmed=None, projected=None, injuries=None)
    assert quiet["moves"] == []
