"""Offline tests for the ESPN and local-file source adapters and the unified pipeline.

ESPN fixtures in tests/fixtures/espn are real 2025-26 payloads, trimmed to the
fields the adapter reads:
  401810164  ATL @ DET 2025-12-01 (regulation, several DNPs)
  401810054  WSH @ DET 2025-11-10 (overtime, 137-135)
  401809837  NY @ ORL 2025-12-13 (NBA Cup semifinal, neutral site in Las Vegas)
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests

from nba_quant import pipeline
from nba_quant.features.schedule_fatigue import ARENA_COORDS, add_schedule_fatigue_features
from nba_quant.ingest import espn_loader as E
from nba_quant.ingest import local_loader as L
from nba_quant.ingest import nba_loader as nl

FIX = Path(__file__).parent / "fixtures" / "espn"
NO_SLEEP = lambda s: None  # noqa: E731


def load_fixture(name: str) -> dict:
    return json.loads((FIX / name).read_text())


def schedule_for(day: str) -> pd.DataFrame:
    d = date(int(day[:4]), int(day[4:6]), int(day[6:]))
    return E.parse_scoreboard(load_fixture(f"scoreboard_{day}.json"), d)


def game_row(gid: str, gdate: str, neutral: int = 0, cup: int = 0) -> dict:
    return {"GAME_ID": gid, "GAME_DATE": pd.Timestamp(gdate), "IS_NEUTRAL": neutral, "IS_NBA_CUP": cup}


def parse(gid: str, gdate: str, **kw):
    t, p = E.parse_summary(load_fixture(f"summary_{gid}.json"), game_row(gid, gdate, **kw))
    return E.standardize_espn_team(pd.DataFrame(t)), E.standardize_espn_player(pd.DataFrame(p))


@pytest.fixture(scope="module")
def regular():
    return parse("401810164", "2025-12-01")


@pytest.fixture(scope="module")
def overtime():
    return parse("401810054", "2025-11-10")


@pytest.fixture(scope="module")
def cup_semi():
    return parse("401809837", "2025-12-13", neutral=1, cup=1)


# ---------------------------------------------------------------------------
# Abbreviations / ids
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("espn,ours", [("GS", "GSW"), ("NO", "NOP"), ("NY", "NYK"), ("SA", "SAS"),
                                        ("UTAH", "UTA"), ("WSH", "WAS"), ("PHO", "PHX"), ("BRK", "BKN"),
                                        ("CHO", "CHA"), ("bos", "BOS"), (" LAL ", "LAL")])
def test_normalize_abbr(espn, ours):
    assert E.normalize_abbr(espn) == ours


def test_team_tables_cover_same_30_franchises():
    assert set(E.NBA_TEAM_IDS) == set(ARENA_COORDS)
    assert len(set(E.NBA_TEAM_IDS.values())) == 30
    assert not set(E.ESPN_ABBR_MAP.values()) - set(ARENA_COORDS)


def test_season_helpers():
    assert E.season_to_espn_year("2025-26") == 2026
    assert E.season_id("2026-27") == "22026"
    days = E.season_dates("2026-27", today=date(2026, 11, 26))
    assert days[0] == date(2026, 10, 1) and days[-1] == date(2026, 11, 26)
    assert E.season_dates("2025-26", today=date(2026, 11, 26))[-1] == date(2026, 4, 30)


# ---------------------------------------------------------------------------
# Scoreboard
# ---------------------------------------------------------------------------

def test_scoreboard_cup_semis_neutral_and_abbrs():
    s = schedule_for("20251213")
    assert len(s) == 2
    assert s["IS_NEUTRAL"].tolist() == [1, 1] and s["IS_NBA_CUP"].tolist() == [1, 1]
    teams = set(s["HOME"]) | set(s["AWAY"])
    assert {"NYK", "SAS"} <= teams and not teams & {"NY", "SA"}
    assert (s["GAME_DATE"] == pd.Timestamp("2025-12-13")).all()  # ET query date, not UTC tip time
    assert len(E.regular_season_games(s, 2026)) == 2


def test_cup_championship_excluded_from_regular_season():
    s = schedule_for("20251216")
    assert s["COMP_TYPE"].tolist() == ["CC"]
    assert E.regular_season_games(s, 2026).empty


def test_scoreboard_skips_all_star_and_placeholder_teams():
    board = load_fixture("scoreboard_20251213.json")
    allstar = json.loads(json.dumps(board["events"][0]))
    allstar["id"] = "999"
    allstar["competitions"][0]["competitors"][0]["team"] = {"id": "-1"}            # no abbreviation
    allstar["competitions"][0]["competitors"][1]["team"]["abbreviation"] = "LEB"  # not a franchise
    s = E.parse_scoreboard({"events": board["events"] + [allstar]}, date(2025, 12, 13))
    assert len(s) == 3
    rs = E.regular_season_games(s, 2026)
    assert "999" not in set(rs["GAME_ID"]) and len(rs) == 2


def test_bad_scoreboard_day_does_not_sink_season(tmp_path):
    class Flaky(FakeEspn):
        def scoreboard(self, day):
            if day == date(2025, 11, 9):
                raise RuntimeError("bad payload")
            return super().scoreboard(day)

    team, _ = E.load_espn_season("2025-26", raw_dir=tmp_path, client=Flaky(), today=date(2025, 11, 14))
    assert set(team["GAME_ID"]) == {"401810054"}


def test_scoreboard_handles_empty_day():
    s = E.parse_scoreboard({"events": []}, date(2025, 12, 24))
    assert s.empty and list(s.columns) == E._SCHEDULE_COLS


# ---------------------------------------------------------------------------
# Box scores
# ---------------------------------------------------------------------------

def test_team_box_score_mapping(regular):
    team, _ = regular
    atl = team[team["TEAM_ABBREVIATION"] == "ATL"].iloc[0]
    det = team[team["TEAM_ABBREVIATION"] == "DET"].iloc[0]
    assert atl["MATCHUP"] == "ATL @ DET" and det["MATCHUP"] == "DET vs. ATL"
    assert (atl["PTS"], det["PTS"]) == (98, 99)
    assert (atl["FGM"], atl["FGA"], atl["FG3M"], atl["FG3A"], atl["FTM"], atl["FTA"]) == (38, 89, 14, 40, 8, 11)
    assert (atl["OREB"], atl["DREB"], atl["REB"], atl["AST"], atl["STL"], atl["BLK"], atl["PF"]) == (7, 27, 34, 27, 15, 4, 16)
    assert atl["TOV"] == 15  # totalTurnovers (13 player + 2 team), as nba.com reports
    assert atl["FG_PCT"] == pytest.approx(38 / 89)
    assert atl["WL"] == "L" and det["WL"] == "W"
    assert atl["PLUS_MINUS"] == -1 and det["PLUS_MINUS"] == 1
    assert atl["MIN"] == 240
    assert atl["TEAM_ID"] == 1610612737 and atl["ESPN_TEAM_ID"] == 1
    assert atl["SEASON_ID"] == "22025" and atl["SOURCE"] == "espn"
    assert atl["POSS"] == pytest.approx(0.96 * (89 + 15 + 0.44 * 11 - 7))


@pytest.mark.parametrize("fx", ["regular", "overtime", "cup_semi"])
def test_player_totals_reconcile_with_team_box(fx, request):
    team, players = request.getfixturevalue(fx)
    sums = players.groupby("TEAM_ABBREVIATION")[["PTS", "FGA", "FG3M", "FG3A", "FTA", "AST"]].sum()
    for _, t in team.iterrows():
        for col in sums.columns:
            assert sums.loc[t["TEAM_ABBREVIATION"], col] == t[col], (fx, t["TEAM_ABBREVIATION"], col)
    # Player turnovers exclude team turnovers, so they can only be <= team TOV
    tov = players.groupby("TEAM_ABBREVIATION")["TOV"].sum()
    assert all(tov[t] <= v for t, v in zip(team["TEAM_ABBREVIATION"], team["TOV"]))


def test_overtime_minutes(overtime):
    team, players = overtime
    assert set(team["TEAM_ABBREVIATION"]) == {"DET", "WAS"}  # WSH normalized
    assert team["MIN"].tolist() == [265.0, 265.0]
    assert sorted(team["PTS"]) == [135, 137]
    played = players[players["DNP"] == 0].groupby("TEAM_ABBREVIATION")["MIN"].sum()
    assert all(255 <= m <= 275 for m in played)  # ESPN rounds player minutes
    f = add_schedule_fatigue_features(team)
    r = f.iloc[0]
    assert r["PACE"] == pytest.approx(48 * ((r["POSS"] + r["OPP_POSS"]) / 2) / (265 / 5))


def test_dnp_parsing(regular):
    _, players = regular
    kp = players[players["PLAYER_NAME"] == "Kristaps Porzingis"].iloc[0]
    assert kp["DNP"] == 1 and kp["MIN"] == 0 and kp["DNP_REASON"] == "ILLNESS"
    assert kp["PTS"] == 0 and all(np.isnan(kp[c]) for c in nl.PLAYER_DERIVED)
    dnp = players[players["DNP"] == 1]
    assert len(dnp) >= 5 and (dnp["MIN"] == 0).all() and dnp["PTS_36"].isna().all()
    assert players[players["DNP"] == 0]["PTS_36"].notna().all()
    assert players.groupby("TEAM_ABBREVIATION")["STARTER"].sum().tolist() == [5, 5]
    assert not players.duplicated(["GAME_ID", "PLAYER_ID"]).any()


def test_athlete_without_id_is_skipped():
    payload = load_fixture("summary_401810164.json")
    athletes = payload["boxscore"]["players"][0]["statistics"][0]["athletes"]
    n = len(athletes)
    athletes.append({"athlete": {"links": [], "shortName": "Stub"}, "starter": False,
                     "didNotPlay": True, "reason": "COACH'S DECISION"})
    _, p_rows = E.parse_summary(payload, game_row("401810164", "2025-12-01"))
    team_abbr = E.normalize_abbr(payload["boxscore"]["players"][0]["team"]["abbreviation"])
    assert sum(r["TEAM_ABBREVIATION"] == team_abbr for r in p_rows) == n


def test_player_per36(regular):
    _, players = regular
    jj = players[players["PLAYER_NAME"] == "Jalen Johnson"].iloc[0]
    assert (jj["MIN"], jj["PTS"], jj["REB"], jj["AST"]) == (38, 29, 13, 7)
    assert jj["PTS_36"] == pytest.approx(29 * 36 / 38)
    assert jj["FG3A_36"] == pytest.approx(8 * 36 / 38)
    assert jj["PLUS_MINUS"] == 6


def test_neutral_cup_game(cup_semi):
    team, _ = cup_semi
    assert set(team["TEAM_ABBREVIATION"]) == {"NYK", "ORL"}
    assert team["IS_NEUTRAL"].tolist() == [1, 1] and team["IS_NBA_CUP"].tolist() == [1, 1]
    nyk = team[team["TEAM_ABBREVIATION"] == "NYK"].iloc[0]
    assert nyk["MATCHUP"] == "NYK @ ORL" and nyk["WL"] == "W"


@pytest.mark.parametrize("raw,expected", [("36", 36.0), ("34:30", 34.5), ("--", 0.0), ("", 0.0), (None, 0.0)])
def test_minutes_parser(raw, expected):
    assert E._minutes(raw) == pytest.approx(expected)


def test_made_attempted_parser():
    assert E._made_att("9-18") == (9, 18)
    assert all(np.isnan(x) for x in E._made_att("--"))


# ---------------------------------------------------------------------------
# Schema parity with nba_loader
# ---------------------------------------------------------------------------

def _nba_reference(kind: str) -> pd.DataFrame:
    if kind == "team":
        cols = nl.TEAM_COLUMNS
        raw = pd.DataFrame([{c: 1 for c in cols} | {"SEASON_ID": "22025", "TEAM_ABBREVIATION": "BOS",
                                                       "GAME_ID": "0022500001", "GAME_DATE": "2025-10-22",
                                                       "MATCHUP": "BOS vs. NYK", "WL": "W"}])
        return nl.standardize_team_gamelog(raw)
    cols = nl.PLAYER_COLUMNS
    raw = pd.DataFrame([{c: 1 for c in cols} | {"PLAYER_NAME": "X", "TEAM_ABBREVIATION": "BOS",
                                                   "GAME_ID": "0022500001", "GAME_DATE": "2025-10-22",
                                                   "MATCHUP": "BOS vs. NYK"}])
    return nl.standardize_player_gamelog(raw)


@pytest.mark.parametrize("kind", ["team", "player"])
def test_espn_schema_parity(kind, regular):
    ref = _nba_reference(kind)
    df = regular[0] if kind == "team" else regular[1]
    assert list(df.columns[: len(ref.columns)]) == list(ref.columns)
    pd.testing.assert_series_equal(df.dtypes[ref.columns], ref.dtypes, check_names=False)
    empty = E.standardize_espn_team(pd.DataFrame()) if kind == "team" else E.standardize_espn_player(pd.DataFrame())
    assert list(empty.columns[: len(ref.columns)]) == list(ref.columns)


def test_espn_rows_flow_through_feature_pipeline(regular, overtime, cup_semi):
    team = pd.concat([overtime[0], regular[0], cup_semi[0]], ignore_index=True)
    f = add_schedule_fatigue_features(team)
    assert len(f) == 6
    assert f["OPP_POSS"].notna().all() and f["TRAVEL_MILES"].notna().all()
    det = f[f["TEAM_ABBREVIATION"] == "DET"].sort_values("GAME_DATE")
    assert det["REST_DAYS"].tolist() == [7, 21]
    assert det["DRTG"].iloc[0] == pytest.approx(100 * 135 / det["OPP_POSS"].iloc[0])


# ---------------------------------------------------------------------------
# HTTP client + incremental cache (fake ESPN, no network)
# ---------------------------------------------------------------------------

class FakeResponse:
    def __init__(self, status: int, payload: dict | None = None):
        self.status_code = status
        self._payload = payload or {}

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.headers = {}
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, params, timeout))
        return self.responses.pop(0)


def test_client_retries_429_then_succeeds():
    sess = FakeSession([FakeResponse(429), FakeResponse(503), FakeResponse(200, {"events": []})])
    waits = []
    out = E.EspnClient(session=sess, sleep_fn=waits.append).scoreboard(date(2025, 12, 1))
    assert out == {"events": []} and len(sess.calls) == 3
    assert sess.calls[0][1] == {"dates": "20251201"} and sess.calls[0][2] == E.TIMEOUT_S
    assert 0.8 <= waits[0] <= 1.2  # polite delay before the request
    assert "User-Agent" in sess.headers


def test_client_does_not_retry_404():
    sess = FakeSession([FakeResponse(404)])
    with pytest.raises(requests.HTTPError):
        E.EspnClient(session=sess, sleep_fn=NO_SLEEP).summary("1")
    assert len(sess.calls) == 1


class FakeEspn:
    """Serves fixture scoreboards/summaries; every other date is an empty day."""

    def __init__(self, broken: set[str] | None = None):
        self.boards = {date(2025, 11, 10): load_fixture("scoreboard_20251110.json")}
        self.summaries = {"401810054": load_fixture("summary_401810054.json")}
        self.broken = broken or set()
        self.scoreboard_calls: list[date] = []
        self.summary_calls: list[str] = []

    def scoreboard(self, day):
        self.scoreboard_calls.append(day)
        return self.boards.get(day, {"events": []})

    def summary(self, gid):
        self.summary_calls.append(gid)
        if gid in self.broken or gid not in self.summaries:
            raise RuntimeError("upstream failure")
        return self.summaries[gid]


def test_incremental_cache_and_failed_games_not_cached(tmp_path):
    today = date(2025, 11, 14)
    fake = FakeEspn()  # 401810056 has no summary -> fails
    team, players = E.load_espn_season("2025-26", raw_dir=tmp_path, client=fake, today=today)
    assert set(team["GAME_ID"]) == {"401810054"} and len(team) == 2 and len(players) > 0
    assert len(fake.scoreboard_calls) == len(E.season_dates("2025-26", today))
    assert sorted(fake.summary_calls) == ["401810054", "401810056"]

    fake2 = FakeEspn()
    team2, players2 = E.load_espn_season("2025-26", raw_dir=tmp_path, client=fake2, today=today)
    assert fake2.summary_calls == ["401810056"]            # cached game not re-fetched; failed one retried
    assert date(2025, 11, 10) not in fake2.scoreboard_calls  # settled date served from cache
    pd.testing.assert_frame_equal(team, team2)
    pd.testing.assert_frame_equal(players, players2)

    fake3 = FakeEspn()
    E.load_espn_season("2025-26", raw_dir=tmp_path, client=fake3, today=today, force_refresh=True)
    assert "401810054" in fake3.summary_calls and date(2025, 11, 10) in fake3.scoreboard_calls


def test_empty_results_never_cached(tmp_path):
    class Empty(FakeEspn):
        def scoreboard(self, day):
            return {"events": []}

    team, players = E.load_espn_season("2026-27", raw_dir=tmp_path, client=Empty(), today=date(2026, 10, 5))
    assert team.empty and players.empty
    assert list(tmp_path.iterdir()) == []


def test_recent_dates_are_rescanned(tmp_path):
    # Day of the game is only 1 day old -> not settled yet -> scanned again next run
    fake = FakeEspn()
    E.load_espn_season("2025-26", raw_dir=tmp_path, client=fake, today=date(2025, 11, 11))
    fake2 = FakeEspn()
    E.load_espn_season("2025-26", raw_dir=tmp_path, client=fake2, today=date(2025, 11, 11))
    assert date(2025, 11, 10) in fake2.scoreboard_calls
    assert fake2.summary_calls == ["401810056"]


# ---------------------------------------------------------------------------
# Local loader
# ---------------------------------------------------------------------------

BBREF_TEAM = pd.DataFrame([
    dict(Date="2024-01-15", Tm="BRK", Opp="PHO", **{"Home": "home"}, FG=40, FGA=85, **{"3P": 12, "3PA": 33},
         FT=15, FTA=20, ORB=9, DRB=33, AST=24, STL=6, BLK=4, TOV=12, PF=18, PTS=107),
    dict(Date="2024-01-15", Tm="PHO", Opp="BRK", **{"Home": "@"}, FG=42, FGA=90, **{"3P": 10, "3PA": 30},
         FT=20, FTA=25, ORB=11, DRB=31, AST=26, STL=7, BLK=5, TOV=14, PF=17, PTS=114),
    dict(Date="2025-11-01", Tm="GS", Opp="NY", **{"Home": "1"}, FG=41, FGA=88, **{"3P": 15, "3PA": 40},
         FT=10, FTA=12, ORB=8, DRB=35, AST=30, STL=9, BLK=3, TOV=11, PF=20, PTS=107),
    dict(Date="2025-11-01", Tm="NY", Opp="GS", **{"Home": "0"}, FG=39, FGA=86, **{"3P": 11, "3PA": 31},
         FT=22, FTA=27, ORB=10, DRB=32, AST=21, STL=6, BLK=6, TOV=13, PF=15, PTS=111),
])


def test_local_team_normalization(tmp_path):
    std = L.normalize_local_team(BBREF_TEAM)
    ref = _nba_reference("team")
    assert list(std.columns) == list(ref.columns)
    pd.testing.assert_series_equal(std.dtypes, ref.dtypes)
    bkn = std[std["TEAM_ABBREVIATION"] == "BKN"].iloc[0]
    assert bkn["MATCHUP"] == "BKN vs. PHX" and bkn["TEAM_ID"] == E.NBA_TEAM_IDS["BKN"]
    assert bkn["SEASON_ID"] == "22023" and bkn["MIN"] == 240
    assert bkn["PLUS_MINUS"] == -7 and bkn["WL"] == "L"
    assert bkn["REB"] == 42 and bkn["FG3_PCT"] == pytest.approx(12 / 33)
    phx = std[std["TEAM_ABBREVIATION"] == "PHX"].iloc[0]
    assert phx["MATCHUP"] == "PHX @ BKN" and phx["GAME_ID"] == bkn["GAME_ID"] == "20240115_BKN_PHX"
    assert set(std["TEAM_ABBREVIATION"]) == {"BKN", "PHX", "GSW", "NYK"}
    f = add_schedule_fatigue_features(std)
    assert f["OPP_POSS"].notna().all() and f["TRAVEL_MILES"].notna().all()


def test_local_files_and_season_filter(tmp_path):
    BBREF_TEAM.to_csv(tmp_path / "bbref_team_logs.csv", index=False)
    BBREF_TEAM.iloc[2:].to_parquet(tmp_path / "team_extra.parquet", index=False)
    assert [p.name for p in L.find_local_files("team", tmp_path)] == ["bbref_team_logs.csv", "team_extra.parquet"]
    all_rows = L.load_local("team", local_dir=tmp_path)
    assert len(all_rows) == 6
    only_2526 = L.load_local("team", local_dir=tmp_path, seasons=["2025-26"])
    assert set(only_2526["SEASON_ID"]) == {"22025"} and len(only_2526) == 4
    assert L.load_local("player", local_dir=tmp_path).empty  # no player files


def test_local_player_normalization_with_mmss_minutes():
    raw = pd.DataFrame([
        dict(Player="A", PLAYER_ID=1, Date="2025-11-01", MATCHUP="GS vs. NY", MP="34:30", PTS=23,
             TRB=5, AST=7, **{"3P": 4, "3PA": 9}, FGA=17, FTA=3, TOV=2, **{"+/-": 6}),
        dict(Player="B", PLAYER_ID=2, Date="2025-11-01", MATCHUP="GS vs. NY", MP="0:00", PTS=0,
             TRB=0, AST=0, **{"3P": 0, "3PA": 0}, FGA=0, FTA=0, TOV=0, **{"+/-": 0}),
    ])
    std = L.normalize_local_player(raw)
    ref = _nba_reference("player")
    assert list(std.columns) == list(ref.columns)
    pd.testing.assert_series_equal(std.dtypes, ref.dtypes)
    a = std[std["PLAYER_ID"] == 1].iloc[0]
    assert a["MIN"] == pytest.approx(34.5) and a["MATCHUP"] == "GSW vs. NYK" and a["TEAM_ABBREVIATION"] == "GSW"
    assert a["PTS_36"] == pytest.approx(23 * 36 / 34.5) and a["PLUS_MINUS"] == 6
    assert np.isnan(std[std["PLAYER_ID"] == 2].iloc[0]["PTS_36"])


def test_local_requires_matchup_or_opponent_and_home():
    with pytest.raises(ValueError, match="MATCHUP"):
        L.normalize_local_team(pd.DataFrame([dict(Date="2025-11-01", Tm="BOS", PTS=100)]))


# ---------------------------------------------------------------------------
# Unified pipeline entrypoint
# ---------------------------------------------------------------------------

def test_pipeline_local_end_to_end(tmp_path, capsys):
    local = tmp_path / "local"
    local.mkdir()
    BBREF_TEAM.to_csv(local / "team.csv", index=False)
    out = tmp_path / "processed" / "team_games_featured.parquet"
    rc = pipeline.run("local", ["2023-24", "2025-26"], local_dir=local, out=out,
                      player_out=tmp_path / "processed" / "player_games.parquet", raw_dir=tmp_path)
    assert rc == 0 and out.exists()
    back = pd.read_parquet(out)
    assert len(back) == 4 and {"REST_DAYS", "TRAVEL_MILES", "DRTG", "PACE", "ORB_PCT"} <= set(back.columns)
    assert "team_games_featured" in capsys.readouterr().out


def test_pipeline_espn_uses_adapter(monkeypatch, tmp_path, regular):
    calls = {}

    def fake_load(seasons, **kw):
        calls["seasons"] = seasons
        return regular

    monkeypatch.setattr(E, "load_espn_seasons", fake_load)
    out = tmp_path / "f.parquet"
    pout = tmp_path / "p.parquet"
    assert pipeline.run("espn", ["2025-26"], out=out, player_out=pout, verbose=False) == 0
    assert calls["seasons"] == ["2025-26"] and len(pd.read_parquet(out)) == 2
    assert len(pd.read_parquet(pout)) == len(regular[1])


def test_pipeline_cli_default_source_is_espn(monkeypatch):
    seen = {}
    monkeypatch.setattr(pipeline, "run", lambda source, seasons, **kw: seen.update(source=source, seasons=seasons) or 0)
    assert pipeline.main([]) == 0
    assert seen == {"source": "espn", "seasons": ["2025-26", "2026-27"]}


def test_pipeline_rejects_bad_source():
    with pytest.raises(SystemExit):
        pipeline.main(["--source", "bogus"])
    with pytest.raises(ValueError):
        pipeline.load_source("bogus", ["2025-26"])
