"""Phase 4: live Odds API / injury feeds, wave scheduler, idempotency and the CLV ledger.

Every test runs offline: Odds API and ESPN responses come from recorded JSON
fixtures in ``tests/fixtures/phase4`` (see ``make_fixtures.py``) served through
fake HTTP sessions / clients, and the Phase 2 slate is a small stand-in.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from nba_quant.feeds import injuries_lineups as il
from nba_quant.feeds import odds_api as oa
from nba_quant.pipeline import ledger as lg
from nba_quant.pipeline import wave_scheduler as ws
from nba_quant.pricing import risk_gate as rg
from nba_quant.pricing.confluence import ConfluenceConfig
from nba_quant.pricing.ontario_pricer import PricingConfig
from nba_quant.report import build_html_report as rep

FIX = Path(__file__).parent / "fixtures" / "phase4"
DAY = pd.Timestamp("2026-11-27")
FAKE_KEY = "unit-test-k9"           # short on purpose: never looks like a real credential
ET = oa.ET


def et(h, m=0, day=27):
    return pd.Timestamp(datetime(2026, 11, day, h, m, tzinfo=ET)).tz_convert("UTC")


def load(name):
    return json.loads((FIX / name).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# Fakes
# --------------------------------------------------------------------------- #
class FakeResp:
    def __init__(self, status=200, payload=None, headers=None, text=""):
        self.status_code = status
        self._payload = payload
        self.headers = headers or {}
        self.text = text or json.dumps(payload or {})

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


class FakeOddsSession:
    """Serves the recorded snapshot as if it were The Odds API."""

    def __init__(self, snapshot: dict, *, remaining=4980, fail_first: list[int] | None = None):
        self.snap = snapshot
        self.remaining = remaining
        self.fail_first = list(fail_first or [])
        self.calls: list[tuple[str, dict]] = []

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, dict(params or {})))
        if self.fail_first:
            code = self.fail_first.pop(0)
            return FakeResp(code, None, {"Retry-After": "0", "x-requests-remaining": str(self.remaining)},
                            text=f"throttled {url}?apiKey={params.get('apiKey')}")
        if "/events/" in url:
            oid = url.split("/events/")[1].split("/")[0]
            payload, cost = self.snap["props"][oid], 10
        else:
            payload, cost = self.snap["mainlines"], 6
        self.remaining -= cost
        return FakeResp(200, payload, {"x-requests-remaining": str(self.remaining),
                                       "x-requests-used": str(5000 - self.remaining), "x-requests-last": str(cost)})


class FakeEspn:
    def __init__(self, fixture_dir=FIX):
        self.dir = Path(fixture_dir)

    def _read(self, name):
        return json.loads((self.dir / name).read_text(encoding="utf-8"))

    def get_json(self, url, params):
        assert url == il.INJURIES_URL
        return self._read("espn_injuries.json")

    def summary(self, eid):
        return self._read(f"espn_summary_{eid}.json")

    def scoreboard(self, day):
        return self._read(f"espn_scoreboard_{day.strftime('%Y%m%d')}.json")


class FakeSlate(SimpleNamespace):
    """Minimal stand-in for ``nba_quant.slate.Slate`` (normal approximations)."""

    def _g(self, eid):
        return self.games.set_index("event_id").loc[str(eid)]

    def home_win_prob(self, eid):
        return float(self._g(eid)["p_home_win"])

    def home_cover_prob(self, eid, home_line):
        g = self._g(eid)
        return float(norm.sf((-home_line - g["pred_spread"]) / 12.0))

    def over_prob(self, eid, line):
        return float(norm.sf((line - self._g(eid)["pred_total"]) / 17.0))

    def prop_probs(self, row, stat, line):
        p = self.players.loc[row]
        o = float(norm.sf((line - p[f"proj_{stat.lower()}"]) / p["sd_pts"]))
        return o, 1 - o


def fake_slate():
    sb = ws.fetch_schedule(DAY, fixture_dir=FIX)
    pred = {"401909326": (0.60, 3.0, 224.0), "401909327": (0.80, 8.0, 230.0), "401909331": (0.70, 5.0, 226.0)}
    games = []
    for r in sb.itertuples(index=False):
        ph, sp, tot = pred[r.event_id]
        games.append({"event_id": r.event_id, "game_date": DAY, "home": r.home, "away": r.away, "is_neutral": 0,
                      "is_cup": 0, "home_rest": 1, "away_rest": 1, "home_b2b": 0, "away_b2b": 0, "pred_pace": 99.0,
                      "pred_home_pts": (tot + sp) / 2, "pred_away_pts": (tot - sp) / 2, "pred_spread": sp,
                      "pred_total": tot, "p_home_win": ph, "game_label": f"{r.away} @ {r.home}"})
    pl = [("401909327", "Isaiah Joe", "DET", 16.0, 4.8), ("401909327", "Myles Turner", "MIL", 8.0, 4.0),
          ("401909327", "Jaime Jaquez Jr.", "MIL", 17.0, 4.5), ("401909331", "Ayo Dosunmu", "MIN", 21.0, 5.0)]
    players = pd.DataFrame([{"row": i, "event_id": e, "player_id": 100 + i, "player": n, "team": t, "starter": 1,
                             "proj_min": 30.0, "gp": 20, "opp": "", "proj_pts": m, "avg10_pts": m, "sd_pts": s,
                             "sim_pts_p10": m - 6, "sim_pts_p50": m, "sim_pts_p90": m + 6}
                            for i, (e, n, t, m, s) in enumerate(pl)])
    return FakeSlate(date=DAY, games=pd.DataFrame(games), players=players, n_sims=10_000)


def fake_key_players(*_):
    rows = [("MIA", "Bam Adebayo", True, False, 0), ("DET", "Ausar Thompson", True, False, 0),
            ("MIL", "Giannis Antetokounmpo", False, True, 4)]
    return pd.DataFrame([{"team": t, "player_id": i, "player": p, "games": 10, "team_games": 10, "starter_rate": 1.0,
                          "avg_min": 34.0, "usage_share": 0.28, "missed_last": m, "known_absence": ka, "is_key": k}
                         for i, (t, p, k, ka, m) in enumerate(rows)])


def make_ctx(tmp_path, now, *, live=False, **kw):
    base = dict(day=DAY, now=now.to_pydatetime() if hasattr(now, "to_pydatetime") else now,
                ledger_path=tmp_path / "ledger" / "predictions_ledger.jsonl",
                state_path=tmp_path / "state" / "dispatched_runs.json",
                payload_path=tmp_path / "state" / "last_report_payload.json", dist_dir=tmp_path / "dist",
                odds_cache_dir=tmp_path / "raw" / "odds", slate_fn=lambda ctx: fake_slate(),
                key_players_fn=fake_key_players, sigma={"spreads": 12.0, "totals": 17.0})
    if live:
        base.update(espn_client=FakeEspn(), fixtures=None, mock_odds=None)
    else:
        base.update(fixtures=FIX, mock_odds=FIX)
    base.update(kw)
    return ws.RunContext(**base)


# --------------------------------------------------------------------------- #
# Odds API: key hygiene, credits, backoff, parsing
# --------------------------------------------------------------------------- #
def test_api_key_from_env_or_dotenv_and_redaction(tmp_path, monkeypatch):
    monkeypatch.delenv(oa.ENV_VAR, raising=False)
    env = tmp_path / ".env"
    assert oa.load_api_key(env) is None
    env.write_text(f"# comment\nexport {oa.ENV_VAR}='{FAKE_KEY}'\nOTHER=1\n", encoding="utf-8")
    assert oa.load_api_key(env) == FAKE_KEY
    monkeypatch.setenv(oa.ENV_VAR, "from-env-k1")
    assert oa.load_api_key(env) == "from-env-k1"
    assert oa.redact(f"GET /odds?apiKey={FAKE_KEY}&regions=us", FAKE_KEY) == "GET /odds?apiKey=***&regions=us"
    assert FAKE_KEY not in repr(oa.OddsApiClient(FAKE_KEY, session=FakeOddsSession(load("odds_full_slate.json"))))
    monkeypatch.delenv(oa.ENV_VAR)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(oa.OddsApiError, match="not set"):
        oa.OddsApiClient(api_key="", session=FakeOddsSession({}))


def test_client_logs_credit_headers_and_backs_off_on_429_and_5xx(caplog):
    sess = FakeOddsSession(load("odds_full_slate.json"), fail_first=[429, 503])
    sleeps = []
    c = oa.OddsApiClient(FAKE_KEY, session=sess, sleep_fn=sleeps.append)
    with caplog.at_level(logging.INFO, logger="nba_quant.feeds.odds_api"):
        data, rec = c.mainlines(*oa.slate_window_utc(DAY))
    assert len(data) == 3 and rec["remaining"] == 4974 and rec["used"] == 26 and rec["last"] == 6
    assert len(sess.calls) == 3 and sleeps == [0.0, 0.0]          # Retry-After: 0 honoured twice
    assert [r["status"] for r in c.credit_log] == [429, 503, 200]
    assert "x-requests-remaining=4974" in caplog.text and "x-requests-used=26" in caplog.text
    assert FAKE_KEY not in caplog.text
    url, params = sess.calls[-1]
    assert url.endswith("/sports/basketball_nba/odds")
    assert params["regions"] == "us,eu" and params["markets"] == "h2h,spreads,totals"
    assert params["commenceTimeFrom"] == "2026-11-27T11:00:00Z" and params["commenceTimeTo"] == "2026-11-28T11:00:00Z"


def test_client_backoff_is_exponential_and_errors_never_leak_the_key():
    sleeps = []
    sess = FakeOddsSession({}, fail_first=[500] * 5)
    sess.get_orig = sess.get

    def no_retry_after(url, params=None, timeout=None):
        r = sess.get_orig(url, params, timeout)
        r.headers.pop("Retry-After", None)
        return r
    sess.get = no_retry_after
    c = oa.OddsApiClient(FAKE_KEY, session=sess, sleep_fn=sleeps.append, backoff_base=1.0, max_attempts=5)
    with pytest.raises(oa.OddsApiError) as e:
        c.mainlines()
    assert sleeps == [1.0, 2.0, 4.0, 8.0] and FAKE_KEY not in str(e.value)

    class Unauthorized:
        def get(self, url, params=None, timeout=None):
            return FakeResp(401, None, {}, text=f"invalid key {params['apiKey']} for {url}?apiKey={params['apiKey']}")
    c = oa.OddsApiClient(FAKE_KEY, session=Unauthorized(), sleep_fn=sleeps.append)
    with pytest.raises(oa.OddsApiError) as e:
        c.mainlines()
    assert "HTTP 401" in str(e.value) and FAKE_KEY not in str(e.value)

    import requests

    class Down:
        def get(self, url, params=None, timeout=None):
            raise requests.ConnectionError(f"failed {url}?apiKey={params['apiKey']}")
    c = oa.OddsApiClient(FAKE_KEY, session=Down(), sleep_fn=lambda s: None, max_attempts=2)
    with pytest.raises(oa.OddsApiError) as e:
        c.mainlines()
    assert FAKE_KEY not in str(e.value)


def test_parse_recorded_snapshot_maps_books_lines_and_players():
    slate = fake_slate()
    snap = load("odds_full_slate.json")
    offers, meta = oa.parse_snapshot(snap, slate.games, player_names=slate.players["player"])
    assert meta["dropped_books"] == ["pointsbetus", "williamhill_us"] and meta["credits_remaining"] == 4980
    assert meta["mock"] and not meta["live"] and meta["n_events"] == 3 and not meta["unmatched_events"]
    assert set(offers["book"]) == {"pinnacle", "fanduel", "draftkings", "betmgm"}
    sp = offers[(offers.event_id == "401909327") & (offers.market == "spreads") & (offers.book == "fanduel")]
    assert set(sp["selection"]) == {"home", "away"} and (sp["line"] == -4.5).all()     # home-line convention
    ml = offers[(offers.event_id == "401909327") & (offers.market == "h2h") & (offers.book == "fanduel")]
    assert dict(zip(ml.selection, ml.american)) == {"home": -160, "away": 135}
    # "Jaime Jaquez" (Odds API) -> "Jaime Jaquez Jr." (slate / ESPN)
    assert "Jaime Jaquez Jr." in set(offers["player"]) and not meta["unmatched_players"]
    assert set(offers.loc[offers.market == "player_points", "event_id"]) == {"401909327", "401909331"}


def test_fetch_snapshot_pulls_props_only_for_the_wave_and_caches_without_key(tmp_path):
    slate = fake_slate()
    sess = FakeOddsSession(load("odds_full_slate.json"))
    c = oa.OddsApiClient(FAKE_KEY, session=sess, sleep_fn=lambda s: None)
    snap = oa.fetch_snapshot(c, DAY, slate.games, wave_id="wave_1900", run_type="full_slate",
                             prop_event_ids=["401909327"], cache_dir=tmp_path)
    prop_calls = [u for u, _ in sess.calls if "/events/" in u]
    assert prop_calls == [f"{oa.BASE_URL}/sports/basketball_nba/events/oa401909327/odds"]
    assert sess.calls[1][1]["markets"] == ",".join(oa.PROP_MARKETS)
    path = tmp_path / "2026-11-27_wave_1900_full_slate.json"
    assert path.exists() and FAKE_KEY not in path.read_text(encoding="utf-8")
    assert list(snap["props"]) == ["oa401909327"] and snap["credits"][-1]["remaining"] == 4964
    # credits nearly spent -> props skipped, mainlines still cached
    sess = FakeOddsSession(load("odds_full_slate.json"), remaining=20)
    c = oa.OddsApiClient(FAKE_KEY, session=sess, sleep_fn=lambda s: None)
    snap = oa.fetch_snapshot(c, DAY, slate.games, wave_id="wave_1900", run_type="full_slate",
                             prop_event_ids=["401909327"], cache_dir=tmp_path)
    assert snap["props"] == {} and snap["props_skipped"] == ["401909327"]


def test_offers_to_wire_round_trips_through_the_parser():
    slate = fake_slate()
    offers, _ = oa.parse_snapshot(load("odds_full_slate.json"), slate.games, player_names=slate.players["player"])
    wire = oa.offers_to_wire(offers[oa.OFFER_COLS], slate.games)
    back, meta = oa.parse_snapshot(wire, slate.games, player_names=slate.players["player"])
    key = ["event_id", "market", "player", "selection", "book"]
    a = offers[oa.OFFER_COLS].sort_values(key).reset_index(drop=True)
    b = back[oa.OFFER_COLS].sort_values(key).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b, check_dtype=False)


# --------------------------------------------------------------------------- #
# Injuries / lineups -> guard
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("status,fantasy,comment,expected", [
    ("Out", "OUT", "", "OUT"), ("Out", "OFS", "", "OUT"), ("Day-To-Day", "GTD", "is questionable", "QUESTIONABLE"),
    ("Day-To-Day", "GTD", "X (knee) is doubtful for Friday.", "DOUBTFUL"),
    ("Day-To-Day", "GTD", "X is probable to play.", "PROBABLE"), ("Questionable", None, None, "QUESTIONABLE"),
    ("Available", None, None, "AVAILABLE"), ("Mystery", None, None, None)])
def test_injury_status_normalization(status, fantasy, comment, expected):
    assert il.normalize_status(status, fantasy, comment) == expected


def player_history(n_games=10):
    """AAA: Star (key); BBB: Big Man (key), Hurt Wing (key starter who missed the last 4)."""
    rows = []
    for g in range(n_games):
        d = pd.Timestamp("2026-11-01") + pd.Timedelta(days=g)
        for team, pid, name, mins, start, fga in (("AAA", 1, "Star Player", 36, 1, 22), ("AAA", 2, "Role Guy", 14, 0, 4),
                                                  ("BBB", 4, "Big Man", 33, 1, 14), ("BBB", 5, "Hurt Wing", 34, 1, 15)):
            if pid == 5 and g >= n_games - 4:
                continue
            rows.append({"PLAYER_ID": pid, "PLAYER_NAME": name, "TEAM_ABBREVIATION": team, "GAME_ID": f"{team}{g}",
                         "GAME_DATE": d, "MIN": mins, "FGA": fga, "FTA": 4, "TOV": 2, "STARTER": start, "DNP": 0})
    return pd.DataFrame(rows)


def espn_injuries(entries):
    teams = {}
    for team, name, status, fantasy, comment in entries:
        teams.setdefault(team, []).append({"status": status, "shortComment": comment, "athlete": {"displayName": name},
                                           "details": {"fantasyStatus": {"description": fantasy}}})
    return {"injuries": [{"displayName": f"Fake {t}", "abbreviation": t, "injuries": v} for t, v in teams.items()]}


def test_live_injuries_trigger_or_bypass_the_three_game_known_absence_rule():
    kp = rg.identify_key_players(player_history())
    games = pd.DataFrame([{"event_id": "G1", "home": "AAA", "away": "BBB"}])
    # Hurt Wing OUT but already missed the last 4 -> known absence, no guard
    inj = il.parse_espn_injuries(espn_injuries([("BBB", "Hurt Wing", "Out", "OUT", "")]))
    g = rg.lineup_guard(games, kp, inj, None)
    assert not g.guarded.iloc[0] and g.warnings.iloc[0] == []
    # a new absence of a key starter guards the whole game
    inj = il.parse_espn_injuries(espn_injuries([("BBB", "Hurt Wing", "Out", "OUT", ""),
                                                ("AAA", "Star Player", "Day-To-Day", "GTD", "Star is doubtful.")]))
    assert inj.set_index("player").at["Star Player", "status"] == "DOUBTFUL"
    g = rg.lineup_guard(games, kp, inj, None)
    assert g.guarded.iloc[0] and "Star Player (AAA) DOUBTFUL" in g.reason.iloc[0] and "Hurt Wing" not in g.reason.iloc[0]
    # QUESTIONABLE key starter -> WARN note only, unless configured to guard
    inj = il.parse_espn_injuries(espn_injuries([("BBB", "Big Man", "Day-To-Day", "GTD", "questionable")]))
    g = rg.lineup_guard(games, kp, inj, None)
    assert not g.guarded.iloc[0] and g.warnings.iloc[0] == ["Big Man (BBB) QUESTIONABLE"]
    g2 = rg.lineup_guard(games, kp, inj, None, rg.GateConfig(guard_questionable=True))
    assert g2.guarded.iloc[0] and g2.warnings.iloc[0] == []
    priced = pd.DataFrame([{"event_id": "G1", "market": "h2h", "player": "", "novig_source": "pinnacle", "stake": 0.0,
                            "model_p_raw": 0.5, "slate_capped": False}])
    res = rg.evaluate_slate(priced, odds_fetched_at=datetime.now(timezone.utc), guards=g,
                            team_proj=pd.DataFrame([{"pred_home_pts": 110, "pred_away_pts": 108, "p_home_win": 0.55}]))
    lgc = next(c for c in res["checks"] if c["name"] == "lineup_guard")
    assert lgc["status"] == rg.WARN and "QUESTIONABLE" in lgc["detail"]


def test_injury_lineup_feed_live_vs_fixture_and_starters():
    games = ws.fetch_schedule(DAY, fixture_dir=FIX)
    fx = il.load_injuries_lineups(games, fixture_dir=FIX)
    assert not fx.live and fx.injuries is not None and fx.sources["injuries"] == "fixture:espn"
    live = il.load_injuries_lineups(games, client=FakeEspn(), nba_starters_fn=lambda teams: {})
    assert live.live and live.injuries_live and live.lineups_live
    st = live.injuries.set_index("player")["status"]
    assert st["Bam Adebayo"] == "OUT" and st["Ausar Thompson"] == "QUESTIONABLE" and st["Rudy Gobert"] == "PROBABLE"
    assert set(live.lineups) == {"NYK", "MIA", "DET", "MIL", "MIN", "MEM"}
    assert "Ausar Thompson" in live.lineups["DET"] and len(live.lineups["DET"]) == 5

    class Broken(FakeEspn):
        def get_json(self, url, params):
            raise ConnectionError("down")

        def summary(self, eid):
            return {"boxscore": {"players": []}}
    calls = []
    down = il.load_injuries_lineups(games, client=Broken(), nba_starters_fn=lambda t: calls.append(t) or {})
    assert down.injuries is None and not down.live and down.lineups is None and down.errors
    assert calls and calls[0] == {"NYK", "MIA", "DET", "MIL", "MIN", "MEM"}        # nba_api fallback tried


# --------------------------------------------------------------------------- #
# Waves
# --------------------------------------------------------------------------- #
def ten_game_slate():
    tips = [(19, 0), (19, 0), (19, 30), (19, 30), (19, 30), (20, 0), (20, 0), (21, 0), (22, 0), (22, 30)]
    return pd.DataFrame([{"event_id": f"E{i}", "home": f"H{i}", "away": f"A{i}", "tip_utc": et(h, m)}
                         for i, (h, m) in enumerate(tips)])


def test_group_waves_splits_a_ten_game_slate():
    games, waves = ws.group_waves(ten_game_slate())
    assert list(waves.wave_id) == ["wave_1900", "wave_2000", "wave_2100", "wave_2200"]
    assert list(waves.n_games) == [5, 2, 1, 2]
    assert games.set_index("event_id").at["E9", "wave_id"] == "wave_2200"
    # anchored to the wave's first tip: 7:00 / 7:45 together, 8:00 starts a new wave (60 > 45 min)
    g = pd.DataFrame([{"event_id": "a", "tip_utc": et(19)}, {"event_id": "b", "tip_utc": et(19, 45)},
                      {"event_id": "c", "tip_utc": et(20)}])
    assert list(ws.group_waves(g)[0].wave_id) == ["wave_1900", "wave_1900", "wave_2000"]
    # recorded ESPN scoreboard: 7:00, 7:30 -> wave_1900; 8:30 -> wave_2030
    real, w = ws.group_waves(ws.fetch_schedule(DAY, fixture_dir=FIX))
    assert dict(zip(real.event_id, real.wave_id)) == {"401909326": "wave_1900", "401909327": "wave_1900",
                                                       "401909331": "wave_2030"}


def test_run_windows_and_due_runs():
    _, waves = ws.group_waves(ten_game_slate())
    w = waves.iloc[0].to_dict()
    assert ws.run_window(w, "full_slate") == (et(18, 15), et(18, 30))
    assert ws.run_window(w, "closing_snapshot") == (et(18, 40), et(18, 50))
    assert ws.run_window(w, "grade_clv") == (et(22, 30), None)
    legacy = ("full_slate", "closing_snapshot", "grade_clv")      # manual-only modes keep their wave windows
    assert ws.due_runs(waves, et(18, 20), modes=legacy) == [("wave_1900", "full_slate")]
    assert ws.due_runs(waves, et(18, 50), modes=legacy) == [("wave_1900", "closing_snapshot")]
    assert ws.due_runs(waves, et(18, 35), modes=legacy) == []
    assert ("wave_1900", "grade_clv") in ws.due_runs(waves, et(9, 0, day=28))
    assert ws.due_runs(waves, et(21, 20), modes=legacy) == [("wave_2200", "full_slate")]
    # --mode auto schedules the 3-stage flow only (no tips frame -> morning_slate + wave modes)
    assert ws.due_runs(waves, et(18, 20)) == [("slate", "morning_slate")]


# --------------------------------------------------------------------------- #
# Ledger: grading and CLV math
# --------------------------------------------------------------------------- #
FINAL = {"completed": True, "home": "DET", "away": "MIL", "home_pts": 113.0, "away_pts": 98.0,
         "players": {"isaiah joe": {"team": "DET", "MIN": 27, "DNP": 0, "PTS": 22, "REB": 1, "AST": 3, "FG3M": 5},
                     "tolu smith": {"team": "DET", "MIN": 0, "DNP": 1, "PTS": 0, "REB": 0, "AST": 0, "FG3M": 0}}}


@pytest.mark.parametrize("market,sel,line,player,expected", [
    ("h2h", "home", None, "", "WIN"), ("h2h", "away", None, "", "LOSS"),
    ("spreads", "home", -14.5, "", "WIN"), ("spreads", "home", -15.0, "", "PUSH"), ("spreads", "home", -15.5, "", "LOSS"),
    ("spreads", "away", -15.0, "", "PUSH"), ("spreads", "away", -14.5, "", "LOSS"), ("spreads", "away", -16.5, "", "WIN"),
    ("totals", "over", 210.5, "", "WIN"), ("totals", "under", 210.5, "", "LOSS"), ("totals", "under", 211.0, "", "PUSH"),
    ("player_points", "over", 21.5, "Isaiah Joe", "WIN"), ("player_points", "under", 22.0, "Isaiah Joe", "PUSH"),
    ("player_threes", "under", 4.5, "Isaiah Joe", "LOSS"),
    ("player_points_rebounds_assists", "over", 26.5, "Isaiah Joe", "LOSS"),
    ("player_points", "over", 3.5, "Tolu Smith", "VOID"), ("player_points", "over", 3.5, "Nobody", "VOID")])
def test_grade_win_loss_push_void(market, sel, line, player, expected):
    g, _ = lg.grade_selection(market, sel, line, FINAL, player)
    assert g == expected
    assert lg.grade_selection(market, sel, line, {**FINAL, "completed": False}, player) == (None, None)


def ledger_entry(**kw):
    base = {"entry_id": "e1", "slate_date": "2026-11-27", "wave_id": "wave_1900", "placed_at": "2026-11-27T23:20:00Z",
            "event_id": "401909327", "game_label": "MIL @ DET", "market": "h2h", "market_type": "mainline",
            "player": "", "team": "DET", "selection": "home", "line": None, "book": "betmgm", "entry_american": -155,
            "entry_decimal": 1.64516, "entry_novig_p": 0.60, "stake": 10.0, "status": "open"}
    base.update(kw)
    return base


def test_closing_snapshot_matching_exact_line_shift_and_missing():
    slate = fake_slate()
    close, _ = oa.parse_snapshot(load("odds_closing_snapshot.json"), slate.games, player_names=slate.players["player"])
    led = pd.DataFrame([ledger_entry(entry_id="ml"),
                        ledger_entry(entry_id="tot", market="totals", selection="over", line=222.5, entry_novig_p=0.5,
                                     entry_decimal=1.90909),
                        ledger_entry(entry_id="sp", market="spreads", selection="home", line=-4.5, entry_novig_p=0.5),
                        ledger_entry(entry_id="joe", market="player_points", market_type="prop", player="Isaiah Joe",
                                     selection="over", line=14.5, entry_novig_p=0.455, entry_decimal=2.1),
                        ledger_entry(entry_id="turner", market="player_points", market_type="prop",
                                     player="Myles Turner", selection="under", line=10.5, entry_novig_p=0.5),
                        ledger_entry(entry_id="other", event_id="401909331")])
    for c in lg.ENTRY_COLS:
        if c not in led:
            led[c] = None
    out, n_ok, n_miss = lg.close_entries(led, close, event_ids=["401909327"], now=et(19, 20),
                                         sigma={"totals": 17.0, "spreads": 12.0})
    o = out.set_index("entry_id")
    assert (n_ok, n_miss) == (4, 1)
    pin = oa_novig(-178, 163)
    assert o.at["ml", "close_method"] == "exact_line" and o.at["ml", "close_novig_source"] == "pinnacle"
    assert o.at["ml", "close_novig_p"] == pytest.approx(pin)
    assert o.at["ml", "clv_prob"] == pytest.approx(pin - 0.60)
    assert o.at["ml", "clv_pct"] == pytest.approx(1.64516 * pin - 1)
    # Pinnacle still hangs -4.5 although the Ontario books moved to -5.5 -> exact line at Pinnacle
    assert o.at["sp", "close_method"] == "exact_line" and o.at["sp", "close_novig_p"] == pytest.approx(oa_novig(-118, 108))
    # total moved 222.5 -> 223.5 everywhere -> fair price shifted back to the entry line
    p_close_line = oa_novig(-104, -106)
    assert o.at["tot", "close_method"] == "line_shift_normal" and o.at["tot", "close_line"] == 223.5
    mu = 223.5 + 17 * norm.ppf(p_close_line)
    assert o.at["tot", "close_novig_p"] == pytest.approx(norm.cdf((mu - 222.5) / 17)) and o.at["tot", "close_novig_p"] > p_close_line
    assert o.at["joe", "close_novig_source"] == "on_consensus" and o.at["joe", "status"] == "closed"
    assert o.at["turner", "close_method"] == "no_close_quote" and o.at["turner", "status"] == "open"
    assert o.at["other", "status"] == "open" and o.at["other", "close_novig_p"] is None


def oa_novig(a_first, a_second):
    from nba_quant.pricing.ontario_pricer import no_vig_from_american
    return float(no_vig_from_american([a_first, a_second])[0])


def test_line_shift_helper_is_monotone_and_identity_at_same_line():
    assert lg.shift_prob_normal(0.55, "totals", 223.5, 223.5, 17) == pytest.approx(0.55)
    assert lg.shift_prob_normal(0.50, "totals", 223.5, 222.5, 17) > 0.5        # over gets easier
    assert lg.shift_prob_normal(0.50, "spreads", -5.5, -4.5, 12) > 0.5          # home -4.5 easier than -5.5


def test_entry_ids_dedupe_forced_reruns():
    priced = pd.DataFrame([{"event_id": "401909327", "market": "h2h", "player": "", "line": np.nan, "selection": "home",
                            "stake": 9.5, "best_book": "betmgm", "best_american": -155, "best_decimal": 1.645,
                            "novig_p": 0.6, "novig_source": "on_consensus", "model_p": 0.65, "model_p_raw": 0.8,
                            "edge": 0.07, "market_type": "mainline", "team": "DET", "game_label": "MIL @ DET"},
                           {"event_id": "401909331", "market": "h2h", "player": "", "line": np.nan, "selection": "home",
                            "stake": 5.0, "best_book": "fanduel", "best_american": -200, "best_decimal": 1.5,
                            "novig_p": 0.65, "novig_source": "on_consensus", "model_p": 0.7, "model_p_raw": 0.7,
                            "edge": 0.05, "market_type": "mainline", "team": "MIN", "game_label": "MEM @ MIN"}])
    led, n, d = lg.log_entries(lg.empty_ledger(), priced, slate_date="2026-11-27", wave_id="wave_1900",
                               event_ids=["401909327"], placed_at=et(18, 20), odds_source="mock")
    assert (n, d, len(led)) == (1, 0, 1)
    led2, n, d = lg.log_entries(led, priced.assign(best_american=-170), slate_date="2026-11-27", wave_id="wave_1900",
                                event_ids=["401909327"], placed_at=et(18, 25), odds_source="mock")
    assert (n, d, len(led2)) == (0, 1, 1) and led2.iloc[0]["entry_american"] == -155     # entry price kept
    assert lg.committed_stake(led2, "2026-11-27") == pytest.approx(9.5)
    assert lg.committed_stake(led2, "2026-11-27", exclude_wave="wave_1900") == 0.0


# --------------------------------------------------------------------------- #
# End to end: full_slate -> closing_snapshot -> grade_clv (+ idempotency)
# --------------------------------------------------------------------------- #
def test_wave_pipeline_end_to_end_with_dedup_and_force(tmp_path):
    # ledger / CLV / grading plumbing: the confluence gate only scores here (it is exercised end to end in
    # tests/test_confluence.py, where it holds these fake-slate picks at $0)
    ctx = make_ctx(tmp_path, et(18, 20), confluence=ConfluenceConfig(enabled=False))
    r = ws.dispatch(ctx, "full_slate", "wave_1900")[0]
    assert r["status"] == "ok" and r["sample"] and r["gate"] == rg.WARN and not r["outside_window"]
    assert r["guarded"] == ["401909326"]                          # Bam Adebayo OUT (new absence)
    assert r["questionable"] == ["Ausar Thompson (DET) QUESTIONABLE"]
    assert r["dropped_books"] == ["pointsbetus", "williamhill_us"]
    led = lg.load_ledger(ctx.ledger_path)
    assert set(led["event_id"]) == {"401909327"}                  # wave_1900 only; guarded game staked at $0
    picks = {(m, p, s) for m, p, s in zip(led.market, led.player, led.selection)}
    assert {("h2h", "", "home"), ("totals", "", "over"), ("player_points", "Isaiah Joe", "over"),
            ("player_points", "Myles Turner", "under")} <= picks
    assert ("player_points", "Jaime Jaquez Jr.", "over") not in picks          # single book is never staked
    # game lines are $0 shadow picks (HELD, GAME LINE SHADOW, pre-shadow stake kept); props are live
    shadow = led[lg.is_mainline_shadow(led)]
    assert set(shadow["market"]) == {"h2h", "totals"} and (shadow["stake"] == 0).all()
    assert (pd.to_numeric(shadow["theoretical_stake"]) > 0).all()
    live = lg.live_entries(led)
    assert (live["market_type"] == "prop").all() and (live["status"] == "open").all()
    assert (led["odds_source"] == "mock").all()
    assert (tmp_path / "raw" / "odds" / "2026-11-27_wave_1900_full_slate.json").exists()
    html = (tmp_path / "dist" / "index.html").read_text(encoding="utf-8")
    assert "SAMPLE ODDS" in html and "offline / fixture mode" in html and "LIVE FEEDS" not in html
    assert "Ausar Thompson (DET) QUESTIONABLE" in html and "Bam Adebayo: OUT" in html
    state = json.loads(ctx.state_path.read_text(encoding="utf-8"))["runs"]
    assert state["2026-11-27|wave_1900|full_slate"]["status"] == "ok"

    # repeated cron trigger: skipped, nothing re-logged
    again = ws.dispatch(ctx, "full_slate", "wave_1900")[0]
    assert again["status"] == "skipped" and "already dispatched" in again["note"]
    # forced: runs again, but the ledger keeps one row per bet
    forced = ws.dispatch(replace_ctx(ctx, force=True), "full_slate", "wave_1900")[0]
    assert forced["status"] == "ok" and forced["ledger_new"] == 0 and forced["ledger_dup"] == len(live)
    assert len(lg.load_ledger(ctx.ledger_path)) == len(led)
    assert json.loads(ctx.state_path.read_text())["runs"]["2026-11-27|wave_1900|full_slate"]["n_dispatches"] == 2

    # closing snapshot: role refresh only (no odds pulled, nothing closed)
    c = ws.dispatch(replace_ctx(ctx, now=et(18, 45).to_pydatetime()), "closing_snapshot", "wave_1900")[0]
    assert c["status"] == "ok" and c["closed"] == 0 and "tipoff_close" in c["note"]
    assert lg.load_ledger(ctx.ledger_path)["close_novig_p"].isna().all()
    # tipoff close per tip time: 401909327 tips 7:30 PM, so tip_1900 has nothing open and pulls no odds
    c = ws.dispatch(replace_ctx(ctx, now=et(18, 50).to_pydatetime()), "tipoff_close", "tip_1900")[0]
    assert c["closed"] == 0 and "no odds pulled" in c["note"]
    # the final pre-tipoff snapshot (T-10m of 7:30 PM) sets close + CLV
    c = ws.dispatch(replace_ctx(ctx, now=et(19, 20).to_pydatetime()), "tipoff_close", "tip_1930")[0]
    assert c["status"] == "ok" and c["closed"] == len(live) - 1 and c["no_quote"] == 1 and not c["outside_window"]
    assert c["mins_to_tip"] == pytest.approx(10.0)
    led = lg.load_ledger(ctx.ledger_path).set_index("player", drop=False)
    closed = led[led["close_novig_p"].notna()]
    assert (closed["close_kind"] == "tipoff").all() and (closed["close_mins_to_tip"] == 10.0).all()
    assert led.loc["Myles Turner", "close_method"] == "no_close_quote"
    ml = led[led.market == "h2h"].iloc[0]                         # the shadow game line still gets its close
    assert ml["status"] == lg.HELD and ml["close_novig_source"] == "pinnacle" and ml["clv_prob"] > 0
    assert ml["clv_prob"] == pytest.approx(ml["close_novig_p"] - ml["entry_novig_p"])

    # grade (next morning)
    g = ws.dispatch(replace_ctx(ctx, now=et(9, 0, day=28).to_pydatetime()), "grade_clv", "wave_1900")[0]
    assert g["status"] == "ok" and g["graded"] == len(led) and not g["not_final"]
    led = lg.load_ledger(ctx.ledger_path)
    grades = {(m, p, s): gr for m, p, s, gr in zip(led.market, led.player, led.selection, led.grade)}
    assert grades[("h2h", "", "home")] == "WIN"                   # DET 113-98
    assert grades[("totals", "", "over")] == "LOSS"               # 211 < 222.5
    assert grades[("player_points", "Isaiah Joe", "over")] == "WIN"       # 22 pts
    assert grades[("player_points", "Myles Turner", "under")] == "WIN"    # 7 pts
    assert (lg.live_entries(led)["status"] == "graded").all() and led["result"].notna().all()
    assert led["graded_at"].notna().all() and (led.loc[lg.is_mainline_shadow(led), "status"] == lg.HELD).all()
    # < 10 graded live bets -> CLV tab keeps the demo ledger, with a note
    payload = json.loads(ctx.payload_path.read_text(encoding="utf-8"))
    assert payload["clv"]["source"] == "demo" and f"+{len(led)} fixture/mock entries not counted" in payload["clv"]["note"]
    assert ws.dispatch(replace_ctx(ctx, now=et(10, 0, day=28).to_pydatetime()), "grade_clv", "wave_1900")[0]["status"] == "skipped"


def replace_ctx(ctx, **kw):
    from dataclasses import replace
    return replace(ctx, **kw)


def test_auto_mode_runs_only_what_is_due(tmp_path):
    ctx = make_ctx(tmp_path, et(18, 20))
    res = ws.dispatch(ctx, "auto")
    assert [(r["wave_id"], r["mode"]) for r in res] == [("slate", "morning_slate")]
    # 6:27 PM: tip_1900's pre-tip delta (T-35..T-30 of 7:00 PM); the morning window has closed
    res = ws.dispatch(make_ctx(tmp_path, et(18, 27)), "auto")
    assert [(r["wave_id"], r["mode"]) for r in res] == [("tip_1900", "pretip_delta")]
    ctx2 = make_ctx(tmp_path, et(18, 35))
    again = ws.dispatch(ctx2, "auto")                     # tip_1900 still in its late grace, already done
    assert [(r["wave_id"], r["status"]) for r in again] == [("tip_1900", "skipped")]
    assert ws.dispatch(ctx2, "full_slate")[0]["status"] == "skipped"          # no wave inside its window


def test_live_feeds_clear_the_sample_flag(tmp_path, monkeypatch):
    monkeypatch.setattr(il, "nba_api_starters", lambda teams, **k: {})
    sess = FakeOddsSession(load("odds_full_slate.json"))
    ctx = make_ctx(tmp_path, et(18, 20), live=True,
                   odds_client=oa.OddsApiClient(FAKE_KEY, session=sess, sleep_fn=lambda s: None))
    games = ws.fetch_schedule(DAY, client=FakeEspn())
    r = ws.dispatch(ctx, "full_slate", "wave_1900", games=games)[0]
    assert r["status"] == "ok" and not r["sample"] and r["credits_remaining"] == 4964
    assert [u for u, _ in sess.calls if "/events/" in u] == [f"{oa.BASE_URL}/sports/basketball_nba/events/oa401909327/odds"]
    html = (tmp_path / "dist" / "index.html").read_text(encoding="utf-8")
    assert "LIVE FEEDS" in html and "SAMPLE ODDS" not in html and "SAMPLE DATA" not in html
    payload = json.loads(ctx.payload_path.read_text(encoding="utf-8"))
    assert payload["meta"]["live"] and not payload["meta"]["sample"] and payload["meta"]["injury_feed"] == "live (espn)"
    led = lg.load_ledger(ctx.ledger_path)
    assert (led["odds_source"] == "live").all()
    for p in tmp_path.rglob("*.json*"):
        assert FAKE_KEY not in p.read_text(encoding="utf-8")


def test_clv_tab_switches_to_live_ledger_at_ten_graded(tmp_path):
    ctx = make_ctx(tmp_path, et(9, 0, day=28), demo_ledger_fn=lambda: pd.DataFrame())
    rows = []
    for i in range(10):
        rows.append(ledger_entry(entry_id=f"e{i}", status="graded" if i < 9 else "closed", close_novig_p=0.62,
                                 odds_source="live",
                                 clv_prob=0.02, result=1.0 if i % 2 else 0.0, grade="WIN" if i % 2 else "LOSS"))
    led = pd.DataFrame(rows)
    _, info = ws.clv_source(ctx, led)
    assert info["source"] == "demo" and info["live_counts"]["graded"] == 9
    led.loc[9, "status"] = "graded"
    tab, info = ws.clv_source(ctx, led)
    assert info["source"] == "live" and len(tab) == 10
    # the same ten bets from mock / fixture runs never unlock the live tab
    assert ws.clv_source(ctx, led.assign(odds_source="mock"))[1]["source"] == "demo"
    pay = rep.clv_payload(tab, False, info)
    assert not pay["sample"] and pay["summary"]["n"] == 10
    assert pay["summary"]["mean_clv_pts"] == pytest.approx(0.02) and pay["rows"][0]["clv_pts"] == pytest.approx(0.02)


def test_new_phase4_files_pass_the_secrets_scan():
    from nba_quant import PROJECT_ROOT
    from nba_quant.secrets_check import scan
    files = [str(p.relative_to(PROJECT_ROOT)).replace("\\", "/") for p in
             list((PROJECT_ROOT / "src" / "nba_quant" / "feeds").glob("*.py"))
             + list((PROJECT_ROOT / "src" / "nba_quant" / "pipeline").glob("*.py")) + list(FIX.glob("*"))
             + [Path(__file__)]]
    assert scan(files=files) == []
