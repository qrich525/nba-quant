"""Official / projected starting fives (cdn.nba.com + ESPN, never stats.nba.com), the SPOT_START wiring,
and the zero-credit T-20m closing_snapshot role refresh (Prop Tracker re-push + Telegram delta)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import requests

sys.path.insert(0, str(Path(__file__).parent))

from nba_quant import slate as slate_mod                                     # noqa: E402
from nba_quant.alerts import telegram_notifier as tg                         # noqa: E402
from nba_quant.data import starting_lineups as sl                            # noqa: E402
from nba_quant.export import prop_tracker_sync as pts                        # noqa: E402
from nba_quant.models import rotation_role as rr                             # noqa: E402
from nba_quant.pipeline import lineup_refresh as lr                          # noqa: E402
from nba_quant.pipeline import wave_scheduler as ws                          # noqa: E402
from test_phase4_pipeline import DAY, FIX, et                                # noqa: E402

FAKE_TOKEN = "123456:TEST-token-not-real"
FAKE_SECRET = "pt-test-secret-not-real"


# --------------------------------------------------------------------------- #
# Recorded-shape payloads
# --------------------------------------------------------------------------- #
def nba_player(name, starter, pos=""):
    first, _, last = name.partition(" ")
    return {"name": name, "firstName": first, "familyName": last, "starter": "1" if starter else "0",
            "position": pos, "status": "ACTIVE"}


def nba_box(home, away, home_starters, away_starters, bench=("Bench One", "Bench Two")):
    def team(tri, five):
        return {"teamTricode": tri, "players": [nba_player(n, True) for n in five] +
                [nba_player(f"{tri} {b}", False) for b in bench]}
    return {"game": {"gameId": "0022600001", "homeTeam": team(home, home_starters),
                     "awayTeam": team(away, away_starters)}}


def nba_board(*games):
    return {"scoreboard": {"gameDate": "2026-11-27", "games": [
        {"gameId": gid, "homeTeam": {"teamTricode": h}, "awayTeam": {"teamTricode": a}} for gid, a, h in games]}}


def espn_summary(team_ids: dict, starters: dict | None = None):
    comps = [{"team": {"abbreviation": t, "id": i}} for t, i in team_ids.items()]
    players = [{"team": {"abbreviation": t}, "statistics": [{"athletes": [
        {"athlete": {"displayName": n}, "starter": True} for n in five]}]} for t, five in (starters or {}).items()]
    return {"header": {"competitions": [{"competitors": comps}]}, "boxscore": {"players": players}}


def espn_depth(rows: dict):
    """``rows``: position -> [(name, injury status or None), ...]."""
    return {"depthchart": [{"positions": {
        pos: {"athletes": [{"displayName": n, "injuries": [{"status": s}] if s else []} for n, s in ath]}
        for pos, ath in rows.items()}}]}


FIVE_BOS = ["Jrue Holiday", "Derrick White", "Jaylen Brown", "Sam Hauser", "Kristaps Porzingis"]
FIVE_MIA = ["Tyler Herro", "Terry Rozier", "Andrew Wiggins", "Nikola Jovic", "Bam Adebayo"]
FIVE_LAL = ["Austin Reaves", "Luka Doncic", "LeBron James", "Rui Hachimura", "Deandre Ayton"]
GAMES = pd.DataFrame([{"event_id": "E1", "home": "BOS", "away": "MIA"},
                      {"event_id": "E2", "home": "LAL", "away": "PHX"}])


class Router:
    """Fake ``get_json``: URL -> payload, or an exception to raise. Records every call."""

    def __init__(self, routes):
        self.routes = routes
        self.calls: list[str] = []

    def __call__(self, url, params=None):
        key = url + (f"?event={params['event']}" if params and "event" in params else "")
        self.calls.append(key)
        hit = self.routes.get(key)
        if hit is None:
            raise sl.FeedUnavailable("HTTP 404", 404)
        if isinstance(hit, Exception):
            raise hit
        return hit


def routes_pre_lock():
    """BOS/MIA locked on cdn.nba.com; LAL/PHX box score not posted, ESPN has LAL only, PHX from depth chart."""
    return {
        sl.NBA_CDN_SCOREBOARD: nba_board(("0022600001", "MIA", "BOS"), ("0022600002", "PHX", "LAL")),
        sl.NBA_CDN_BOXSCORE.format(game_id="0022600001"): nba_box("BOS", "MIA", FIVE_BOS, FIVE_MIA),
        sl.ESPN_SUMMARY + "?event=E2": espn_summary({"LAL": "13", "PHX": "21"}, {"LAL": FIVE_LAL}),
        sl.ESPN_DEPTH.format(team_id="21"): espn_depth({
            "pg": [("Collin Gillespie", None)], "sg": [("Devin Booker", None)],
            "sf": [("Jalen Green", "Out"), ("Royce O'Neale", None)],          # ESPN-listed Out: skipped
            "pf": [("Dillon Brooks", None), ("Ryan Dunn", None)],
            "c": [("Mark Williams", None), ("Oso Ighodaro", None)]}),
    }


# --------------------------------------------------------------------------- #
# Parsers + fetcher
# --------------------------------------------------------------------------- #
def test_parse_nba_boxscore_official_starters_and_pre_lock_empty():
    out = sl.parse_nba_boxscore(nba_box("BOS", "MIA", FIVE_BOS, FIVE_MIA))
    assert out == {"BOS": FIVE_BOS, "MIA": FIVE_MIA}
    pre = nba_box("BOS", "MIA", [], [])                       # before the T-30m lock nobody has starter "1"
    assert sl.parse_nba_boxscore(pre) == {}
    assert sl.parse_nba_boxscore({}) == {} and sl.parse_nba_boxscore(None) == {}
    assert sl.parse_nba_scoreboard(nba_board(("0022600009", "GSW", "NYK"))) == {("GSW", "NYK"): "0022600009"}


def test_depth_chart_projection_skips_out_and_doubtful_and_needs_five():
    d = routes_pre_lock()[sl.ESPN_DEPTH.format(team_id="21")]
    assert sl.parse_espn_depth_chart(d) == ["Collin Gillespie", "Devin Booker", "Royce O'Neale", "Dillon Brooks",
                                            "Mark Williams"]
    from nba_quant.pricing.risk_gate import norm_name
    assert sl.parse_espn_depth_chart(d, {norm_name("Mark Williams")})[-1] == "Oso Ighodaro"
    short = espn_depth({"pg": [("A B", None)], "sg": [("A B", None)]})
    assert sl.parse_espn_depth_chart(short) == []


def test_fetch_prefers_cdn_then_espn_summary_then_depth_projection():
    get = Router(routes_pre_lock())
    inj = pd.DataFrame([{"team": "PHX", "player": "Dillon Brooks", "status": "DOUBTFUL"}])
    lu = sl.fetch_starting_lineups(GAMES, injuries=inj, get_json=get)
    assert lu.confirmed == {"BOS": FIVE_BOS, "MIA": FIVE_MIA, "LAL": FIVE_LAL}
    assert lu.sources == {"BOS": "nba_cdn", "MIA": "nba_cdn", "LAL": "espn_summary", "PHX": "espn_depth"}
    assert lu.projected == {"PHX": ["Collin Gillespie", "Devin Booker", "Royce O'Neale", "Ryan Dunn",
                                    "Mark Williams"]}                # doubtful Brooks skipped
    assert lu.status("BOS") == sl.CONFIRMED and lu.status("PHX") == sl.PROJECTED and lu.status("XXX") == ""
    assert lu.projected_flag("PHX", "Ryan Dunn") is True and lu.projected_flag("PHX", "Dillon Brooks") is False
    assert any("boxscore 0022600002" in e for e in lu.errors)            # pre-game file missing: logged, no raise
    assert sl.ESPN_SUMMARY + "?event=E1" not in get.calls                # BOS/MIA locked + depth not needed there
    assert not any("stats.nba.com" in c for c in get.calls)


def test_blocked_cdn_and_timeouts_never_fail_and_cost_one_cdn_request():
    routes = {sl.NBA_CDN_SCOREBOARD: sl.FeedUnavailable("HTTP 403", 403)}
    get = Router(routes)
    lu = sl.fetch_starting_lineups(GAMES, get_json=get)
    assert lu.confirmed == {} and lu.projected == {}
    assert sum("cdn.nba.com" in c for c in get.calls) == 1               # refused scoreboard: no box score calls
    boom = Router({k: requests.Timeout("slow") for k in routes_pre_lock()})
    lu2 = sl.fetch_starting_lineups(GAMES, get_json=boom)                # unexpected exception types too
    assert lu2.confirmed == {} and lu2.errors
    assert sl.fetch_starting_lineups(pd.DataFrame(), get_json=boom).meta()["confirmed"] == []


class _Resp:
    def __init__(self, code, payload=None, text=""):
        self.status_code, self._p, self.text = code, payload, text

    def json(self):
        if self._p is None:
            raise ValueError("not json")
        return self._p


class _Sess:
    def __init__(self, resp):
        self.resp, self.urls = resp, []

    def get(self, url, params=None, headers=None, timeout=None):
        self.urls.append(url)
        if isinstance(self.resp, Exception):
            raise self.resp
        return self.resp


def test_http_get_json_fails_soft_and_refuses_stats_nba_com():
    with pytest.raises(sl.FeedUnavailable, match="403"):
        sl.http_get_json(_Sess(_Resp(403, text="<HTML>Access Denied</HTML>")))(sl.NBA_CDN_SCOREBOARD)
    with pytest.raises(sl.FeedUnavailable, match="Timeout"):
        sl.http_get_json(_Sess(requests.Timeout("t")))(sl.NBA_CDN_SCOREBOARD)
    with pytest.raises(sl.FeedUnavailable, match="not JSON"):
        sl.http_get_json(_Sess(_Resp(200)))(sl.ESPN_SUMMARY, {"event": "1"})
    sess = _Sess(_Resp(200, {"ok": 1}))
    with pytest.raises(sl.FeedUnavailable, match="stats.nba.com"):
        sl.http_get_json(sess)("https://stats.nba.com/stats/boxscoretraditionalv3")
    assert sess.urls == []
    assert sl.http_get_json(sess)(sl.ESPN_SUMMARY, {"event": "1"}) == {"ok": 1}


def test_fixture_mode_replays_files_offline(tmp_path):
    (tmp_path / "nba_todays_scoreboard.json").write_text(json.dumps(nba_board(("0022600001", "MIA", "BOS"))))
    (tmp_path / "nba_boxscore_0022600001.json").write_text(json.dumps(nba_box("BOS", "MIA", FIVE_BOS, FIVE_MIA)))
    lu = sl.fetch_starting_lineups(GAMES.iloc[:1], fixture_dir=tmp_path)
    assert lu.confirmed == {"BOS": FIVE_BOS, "MIA": FIVE_MIA}
    assert sl.merge_confirmed({"BOS": ["Kept", "A", "B", "C", "D"]}, lu)["BOS"][0] == "Kept"
    assert sl.merge_confirmed(None, sl.StartingLineups()) is None


# --------------------------------------------------------------------------- #
# Rotation role wiring
# --------------------------------------------------------------------------- #
def _p(player, rate10, today=None, projected=None, proj_min=26.0):
    return {"team": "BOS", "player": player, "proj_min": proj_min, "starter_rate_l10": rate10,
            "today_starter": today, "projected_starter": projected, "l10_min": 20.0, "proj_pts": 11.0}


def test_confirmed_or_projected_spot_start_gets_amber_tier_and_bump_text():
    df = pd.DataFrame([_p("Confirmed Spot", 0.2, today=True), _p("Projected Spot", 0.3, projected=True),
                       _p("Projected But Benched", 0.2, today=False, projected=True),
                       _p("Usual Starter", 0.9, today=True), _p("Bench Guy", 0.1)])
    out = rr.classify_rotation_roles(df).set_index(df["player"])
    assert out.loc["Confirmed Spot", "ROLE"] == rr.ROLE_SPOT_START
    assert out.loc["Confirmed Spot", "ROLE_BUMP_TEXT"] == "Confirmed starter · started 2/10 L10"
    assert out.loc["Projected Spot", "ROLE"] == rr.ROLE_SPOT_START
    assert out.loc["Projected Spot", "ROLE_BUMP_TEXT"] == "Projected starter · started 3/10 L10"
    assert "projected starting five" in out.loc["Projected Spot", "ROLE_TIER_REASON"]
    assert out.loc["Projected But Benched", "ROLE"] == rr.ROLE_ROTATION     # a confirmed five beats a projection
    assert out.loc["Usual Starter", "ROLE"] == rr.ROLE_STARTER
    assert out.loc["Bench Guy", "ROLE_BUMP_TEXT"] == ""


def test_projected_lineups_label_tiers_but_never_set_today_starter():
    players = pd.DataFrame([{"team": "BOS", "player": "Sam Hauser", "proj_min": 25.0, "starter_rate_l10": 0.2,
                             "l10_min": 21.0, "proj_pts": 9.0, "last_started": 0, "starter_rate_l5": 0.2,
                             "min_last": 20.0, "min_bench": 20.0}])
    s = SimpleNamespace(players=players, feats=None, prop_model=None, sims=None)
    slate_mod.apply_role_context(s, None, None, None, projected_lineups={"BOS": FIVE_BOS})
    row = s.players.iloc[0]
    assert row["today_starter"] is None and row["projected_starter"] is True
    assert row["lineup_status"] == "projected" and row["role_tier"] == rr.ROLE_SPOT_START
    assert row["role_bump_text"].startswith("Projected starter")


# --------------------------------------------------------------------------- #
# closing_snapshot: surprise T-20m starter -> SPOT_START, re-push, Telegram delta, 0 credits
# --------------------------------------------------------------------------- #
DET_FIVE = ["Cade Cunningham", "Isaiah Joe", "Ausar Thompson", "Tobias Harris", "Jalen Duren"]


class _NoOdds:
    def __getattr__(self, name):
        raise AssertionError(f"Odds API touched: {name}")


class _PostSession:
    def __init__(self):
        self.calls = []

    def post(self, url, json=None, headers=None, timeout=None):
        self.calls.append({"url": url, "json": json, "headers": headers})
        return SimpleNamespace(status_code=200, headers={}, text="")


def _seed_full_slate(state_path: Path, wave: dict) -> dict:
    """What full_slate saved at T-40m: Isaiah Joe a bench ROTATION player with a staked DIAMOND prop."""
    players = pd.DataFrame([
        {"event_id": "401909327", "team": "DET", "player": "Isaiah Joe", "proj_min": 24.0, "proj_pts": 11.5,
         "starter_rate_l10": 0.2, "l10_min": 21.0, "today_starter": None, "projected_starter": None,
         "role_status": "ROLE UNCONFIRMED", "role_tier": rr.ROLE_ROTATION, "role_bump_text": ""},
        {"event_id": "401909327", "team": "DET", "player": "Cade Cunningham", "proj_min": 35.0, "proj_pts": 26.0,
         "starter_rate_l10": 1.0, "l10_min": 35.0, "today_starter": None, "projected_starter": None,
         "role_tier": rr.ROLE_STARTER, "role_bump_text": ""},
        {"event_id": "401909327", "team": "DET", "player": "Ron Holland", "proj_min": 20.0, "proj_pts": 8.0,
         "starter_rate_l10": 0.0, "l10_min": 20.0, "today_starter": None, "projected_starter": None,
         "role_tier": rr.ROLE_ROTATION, "role_bump_text": ""},
        {"event_id": "401909999", "team": "XXX", "player": "Other Wave", "proj_min": 30.0,
         "starter_rate_l10": 0.0, "role_tier": rr.ROLE_ROTATION}])
    final = pd.DataFrame([{"market_type": "prop", "market": "player_points", "selection": "over", "line": 10.5,
                           "player": "Isaiah Joe", "team": "DET", "stake": 12.5, "event_id": "401909327"},
                          {"market_type": "prop", "market": "player_points", "selection": "over", "line": 6.5,
                           "player": "Ron Holland", "team": "DET", "stake": 0.0, "event_id": "401909327"}])
    export = [pts.prop_row({"entry_id": "e-joe", "event_id": "401909327", "market": "player_points",
                            "player": "Isaiah Joe", "team": "DET", "selection": "over", "line": 10.5, "stake": 12.5,
                            "role_tier": rr.ROLE_ROTATION, "hybrid_score": 84.0, "hybrid_tier": "DIAMOND_HYBRID"}),
              pts.prop_row({"entry_id": "e-holland", "event_id": "401909327", "market": "player_points",
                            "player": "Ron Holland", "team": "DET", "selection": "over", "line": 6.5, "stake": 0.0,
                            "role_tier": rr.ROLE_ROTATION, "hybrid_score": 61.0})]
    return lr.save_snapshot(state_path, day=DAY, wave=wave, slate_players=players, key_players=None,
                            injuries=pd.DataFrame([{"team": "DET", "player": "Jaden Ivey", "status": "OUT",
                                                    "note": "", "raw_status": "Out"}]),
                            confirmed={}, projected={}, final=final, export_props=export,
                            now=et(18, 20).to_pydatetime())


def test_surprise_t20_starter_triggers_spot_start_repush_and_telegram_delta(tmp_path):
    games = ws.fetch_schedule(DAY, fixture_dir=FIX)
    g, waves = ws.group_waves(games)
    wave = waves.set_index("wave_id").loc["wave_1900"].to_dict() | {"wave_id": "wave_1900"}
    state_path = tmp_path / "state" / "dispatched_runs.json"
    rec = _seed_full_slate(state_path, wave)
    assert rec["tracked"] and set(rec["tracked"]) == {lr.player_key("DET", "Isaiah Joe")}
    assert [p["player"] for p in rec["players"]] == ["Isaiah Joe", "Cade Cunningham", "Ron Holland"]  # wave only

    calls = []

    def lineups_fn(ctx, games_, injuries):
        calls.append(sorted(games_["event_id"]))
        return sl.StartingLineups(confirmed={"DET": DET_FIVE}, sources={"DET": "nba_cdn"})

    tele, prop_sess = _PostSession(), _PostSession()
    empty_fix = tmp_path / "fix"
    empty_fix.mkdir()
    ctx = ws.RunContext(day=DAY, now=et(18, 42).to_pydatetime(), fixtures=empty_fix, mock_odds=None,
                        ledger_path=tmp_path / "ledger" / "predictions_ledger.jsonl", state_path=state_path,
                        payload_path=tmp_path / "state" / "last_report_payload.json", dist_dir=tmp_path / "dist",
                        odds_client=_NoOdds(), lineups_fn=lineups_fn, alerts=True,
                        telegram=tg.TelegramSettings(token=FAKE_TOKEN, chat_id="-100", dashboard_url="https://x.test"),
                        telegram_session=tele, alert_sleep=lambda s: None, prop_tracker=True,
                        prop_tracker_settings=pts.PropTrackerSettings(url="https://pt.test", secret=FAKE_SECRET),
                        prop_tracker_session=prop_sess)
    assert ws.due_runs(waves, ctx.now, modes=("closing_snapshot",)) == [("wave_1900", "closing_snapshot")]
    res = ws.dispatch(ctx, "closing_snapshot", "wave_1900", games=games)     # legacy manual mode
    r = [x for x in res if x.get("mode") == "closing_snapshot"][0]
    rf = r["role_refresh"]
    assert rf["status"] == "ok" and rf["odds_credits"] == 0 and rf["new_confirmed"] == ["DET"]
    assert rf["tracked_alerts"] == 1 and rf["props_changed"] == 1
    assert "Isaiah Joe (DET) ROTATION->SPOT_START" in rf["changes"]
    assert r["note"].startswith("role refresh only")                              # no odds pulled at closing_snapshot
    assert calls == [["401909326", "401909327"]]

    # Prop Tracker re-push: same entryId, updated roleTier / roleBumpText; the receiver only knows
    # full_slate / grade_clv, so it goes out as a full_slate upsert (runKey keeps the real mode)
    assert len(prop_sess.calls) == 1 and r["prop_tracker"]["status"] == "sent"
    body = prop_sess.calls[0]["json"]
    assert body["mode"] == "full_slate" and body["runKey"] == "2026-11-27|wave_1900|closing_snapshot"
    joe = [p for p in body["props"] if p["entryId"] == "e-joe"][0]
    assert joe["roleTier"] == rr.ROLE_SPOT_START
    assert joe["roleBumpText"] == "Confirmed starter · started 2/10 L10"
    holland = [p for p in body["props"] if p["entryId"] == "e-holland"][0]
    assert holland["roleTier"] == rr.ROLE_ROTATION                                 # benched: unchanged
    assert FAKE_SECRET not in json.dumps(body)

    # Telegram delta: one concise message naming the tracked player
    assert r["alert"]["alert"] == "sent" and len(tele.calls) == 1
    text = tele.calls[0]["json"]["text"]
    assert "Lineup update" in text and "Isaiah Joe" in text and "ROTATION → <b>SPOT_START</b>" in text
    assert "$12.50 staked" in text and "Hybrid 84" in text and "Official starters in: DET" in text
    assert "Ron Holland" not in text and "Cade Cunningham" not in text
    assert tg.html_ok(text)

    st = json.loads(state_path.read_text())
    assert st["alerts"]["2026-11-27|wave_1900|role_update"]["status"] == "sent"
    assert st["runs"]["2026-11-27|wave_1900|closing_snapshot"]["prop_tracker"]["status"] == "sent"
    saved = json.loads((tmp_path / "state" / lr.SNAPSHOT_NAME).read_text())
    assert saved["waves"]["2026-11-27|wave_1900|full_slate"]["refreshed"]["alerts"] == 1


def test_refresh_without_tracked_change_sends_nothing(tmp_path):
    games = ws.fetch_schedule(DAY, fixture_dir=FIX)
    _, waves = ws.group_waves(games)
    wave = waves.set_index("wave_id").loc["wave_1900"].to_dict() | {"wave_id": "wave_1900"}
    state_path = tmp_path / "state" / "dispatched_runs.json"
    _seed_full_slate(state_path, wave)
    holland_five = ["Cade Cunningham", "Ron Holland", "Ausar Thompson", "Tobias Harris", "Jalen Duren"]
    ctx = ws.RunContext(day=DAY, now=et(18, 45).to_pydatetime(), fixtures=tmp_path, mock_odds=None,
                        ledger_path=tmp_path / "ledger" / "l.jsonl", state_path=state_path,
                        lineups_fn=lambda c, g, i: sl.StartingLineups(confirmed={"DET": holland_five}))
    out = ws.refresh_roles(ctx, games, wave)
    assert out["summary"]["tier_changes"] == 1 and out["summary"]["tracked_alerts"] == 0
    assert "alert_data" not in out                       # untracked Holland -> SPOT_START: no Telegram
    assert out["export_props"][1]["roleTier"] == rr.ROLE_SPOT_START                 # but the badge is re-pushed
    # no snapshot / lineup failure: logged, never raised
    ctx2 = ws.RunContext(day=DAY, now=ctx.now, fixtures=tmp_path, state_path=tmp_path / "other" / "d.json",
                         lineups_fn=lambda *a: 1 / 0)
    assert ws.refresh_roles(ctx2, games, wave)["summary"]["status"] == "no_snapshot"
    ctx3 = ws.RunContext(day=DAY, now=ctx.now, fixtures=tmp_path, state_path=state_path,
                         lineups_fn=lambda *a: 1 / 0)
    assert ws.refresh_roles(ctx3, games, wave)["summary"]["status"] == "ok"        # saved lineups only


def test_full_slate_saves_role_snapshot_and_window_is_t20_to_t10(tmp_path):
    from test_phase4_pipeline import make_ctx, fake_slate

    def slate_fn(ctx):
        s = fake_slate()
        s.players["starter_rate_l10"] = 0.2
        s.players["l10_min"] = 24.0
        return s

    seen = []
    ctx = make_ctx(tmp_path, et(18, 20), slate_fn=slate_fn,
                   lineups_fn=lambda c, g, i: seen.append(sorted(g["event_id"])) or
                   sl.StartingLineups(projected={"DET": ["Isaiah Joe", "A B", "C D", "E F", "G H"]}))
    r = ws.dispatch(ctx, "full_slate", "wave_1900")[0]
    assert seen == [["401909326", "401909327"]]
    assert r["lineups"]["projected"] == ["DET"] and r["role_snapshot"]["players"] == 3
    rec = lr.load_store(tmp_path / "state" / lr.SNAPSHOT_NAME)["waves"]["2026-11-27|wave_1900|full_slate"]
    tiers = {p["player"]: p for p in rec["players"]}
    # the recorded fixture already has DET's confirmed five, which beats the projection
    assert tiers["Isaiah Joe"]["today_starter"] is False and tiers["Isaiah Joe"]["role_tier"] == rr.ROLE_ROTATION
    _, waves = ws.group_waves(ws.fetch_schedule(DAY, fixture_dir=FIX))
    w = waves.iloc[0].to_dict()
    assert ws.run_window(w, "closing_snapshot") == (et(18, 40), et(18, 50))
    cs = ("closing_snapshot",)
    assert ws.due_runs(waves, et(18, 39), modes=cs) == [] and ws.due_runs(waves, et(18, 51), modes=cs) == []
