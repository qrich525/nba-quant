"""Offline Phase 1 tests: synthetic fixtures only, no network access."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import requests

from nba_quant.features.schedule_fatigue import (
    ARENA_COORDS,
    add_schedule_fatigue_features,
    build_featured_dataset,
    haversine_miles,
)
from nba_quant.ingest import nba_loader as nl

SEASON = "22025"

BASE_BOX = dict(MIN=240, PTS=110, FGM=40, FGA=88, FG3M=12, FG3A=35, FTM=18, FTA=22,
                OREB=10, DREB=34, REB=44, AST=25, STL=7, BLK=5, TOV=13, PF=19)
ALT_BOX = dict(MIN=240, PTS=102, FGM=38, FGA=90, FG3M=10, FG3A=30, FTM=16, FTA=20,
               OREB=12, DREB=30, REB=42, AST=22, STL=8, BLK=4, TOV=15, PF=21)

TEAM_IDS = {"BOS": 1, "DEN": 2, "LAL": 3, "MIA": 4, "UTA": 5, "NYK": 6}


def _row(season, gid, date, team, opp, home, box, wl):
    sep = "vs." if home else "@"
    fg_pct = box["FGM"] / box["FGA"]
    return dict(
        SEASON_ID=season, TEAM_ID=TEAM_IDS[team], TEAM_ABBREVIATION=team, TEAM_NAME=team,
        GAME_ID=gid, GAME_DATE=date, MATCHUP=f"{team} {sep} {opp}", WL=wl,
        FG_PCT=fg_pct, FG3_PCT=box["FG3M"] / box["FG3A"], FT_PCT=box["FTM"] / box["FTA"],
        PLUS_MINUS=0, VIDEO_AVAILABLE=1, **box,
    )


def _game(gid, date, home, away, season=SEASON, home_box=BASE_BOX, away_box=ALT_BOX):
    hw = "W" if home_box["PTS"] > away_box["PTS"] else "L"
    aw = "L" if hw == "W" else "W"
    return [_row(season, gid, date, home, away, True, home_box, hw),
            _row(season, gid, date, away, home, False, away_box, aw)]


def raw_schedule() -> pd.DataFrame:
    """BOS schedule covering opener, home stand, B2B, 3-in-4, 4-in-6, altitude, long rest."""
    rows = []
    rows += _game("0022500001", "2025-10-22", "BOS", "MIA")   # BOS opener, home
    rows += _game("0022500002", "2025-10-24", "BOS", "LAL")   # home stand
    rows += _game("0022500003", "2025-10-25", "DEN", "BOS")   # BOS @ DEN, B2B, 3-in-4
    rows += _game("0022500004", "2025-10-27", "LAL", "BOS")   # BOS @ LAL, 3-in-4 & 4-in-6
    rows += _game("0022500005", "2025-11-05", "BOS", "DEN")   # long rest, back home
    rows += _game("0022500006", "2025-11-07", "UTA", "MIA")   # MIA @ UTA altitude
    return pd.DataFrame(rows)


@pytest.fixture
def team_std() -> pd.DataFrame:
    return nl.standardize_team_gamelog(raw_schedule())


@pytest.fixture
def featured(team_std) -> pd.DataFrame:
    return add_schedule_fatigue_features(team_std)


def _team_rows(df, team):
    return df[df["TEAM_ABBREVIATION"] == team].sort_values("GAME_DATE").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Standardization + possession metrics
# ---------------------------------------------------------------------------

def test_team_standardized_columns_and_types(team_std):
    for col in nl.TEAM_COLUMNS + nl.TEAM_DERIVED:
        assert col in team_std.columns
    assert "VIDEO_AVAILABLE" not in team_std.columns
    assert pd.api.types.is_datetime64_any_dtype(team_std["GAME_DATE"])
    assert team_std["GAME_ID"].iloc[0].startswith("00225")  # leading zeros preserved


def test_possessions_ortg_and_four_factors(team_std):
    r = team_std.iloc[0]
    b = BASE_BOX if r["TEAM_ABBREVIATION"] == "BOS" else ALT_BOX
    poss = 0.96 * (b["FGA"] + b["TOV"] + 0.44 * b["FTA"] - b["OREB"])
    assert r["POSS"] == pytest.approx(poss)
    assert r["ORTG"] == pytest.approx(100 * b["PTS"] / poss)
    assert r["EFG_PCT"] == pytest.approx((b["FGM"] + 0.5 * b["FG3M"]) / b["FGA"])
    assert r["TOV_PCT"] == pytest.approx(b["TOV"] / poss)
    assert r["FT_RATE"] == pytest.approx(b["FTA"] / b["FGA"])
    # Hand-computed anchor for the base box score
    assert 0.96 * (88 + 13 + 0.44 * 22 - 10) == pytest.approx(96.6528)


def test_zero_fga_yields_nan_not_inf():
    raw = raw_schedule().head(1).copy()
    raw.loc[:, ["FGA", "FGM", "FG3M", "FTA", "TOV", "OREB"]] = 0
    std = nl.standardize_team_gamelog(raw)
    assert np.isnan(std.loc[0, "EFG_PCT"]) and np.isnan(std.loc[0, "FT_RATE"])
    assert np.isnan(std.loc[0, "ORTG"])


def test_empty_raw_returns_typed_empty_frame():
    std = nl.standardize_team_gamelog(pd.DataFrame())
    assert std.empty and set(nl.TEAM_COLUMNS + nl.TEAM_DERIVED) <= set(std.columns)
    feats = add_schedule_fatigue_features(std)
    assert feats.empty and "TRAVEL_MILES" in feats.columns


def test_opponent_metrics_drtg_pace_orb(featured):
    bos = _team_rows(featured, "BOS").iloc[0]  # BOS (BASE) vs MIA (ALT)
    poss = 0.96 * (88 + 13 + 0.44 * 22 - 10)
    opp_poss = 0.96 * (90 + 15 + 0.44 * 20 - 12)
    assert bos["OPP_POSS"] == pytest.approx(opp_poss)
    assert bos["OPP_TEAM_ID"] == TEAM_IDS["MIA"]
    assert bos["DRTG"] == pytest.approx(100 * 102 / opp_poss)
    assert bos["PACE"] == pytest.approx(48 * ((poss + opp_poss) / 2) / (240 / 5))
    assert bos["ORB_PCT"] == pytest.approx(10 / (10 + 30))
    # Symmetry: my DRTG is the opponent's ORTG
    mia = featured[(featured["GAME_ID"] == bos["GAME_ID"]) & (featured["TEAM_ABBREVIATION"] == "MIA")].iloc[0]
    assert bos["DRTG"] == pytest.approx(mia["ORTG"])
    assert bos["PACE"] == pytest.approx(mia["PACE"])


def test_overtime_pace_uses_team_minutes():
    ot = dict(BASE_BOX, MIN=265)
    raw = pd.DataFrame(_game("0022500099", "2025-12-01", "BOS", "NYK", home_box=ot, away_box=dict(ALT_BOX, MIN=265)))
    f = add_schedule_fatigue_features(nl.standardize_team_gamelog(raw))
    r = f.iloc[0]
    assert r["PACE"] == pytest.approx(48 * ((r["POSS"] + r["OPP_POSS"]) / 2) / (265 / 5))


def test_single_sided_game_keeps_row_with_nan_opponent():
    raw = pd.DataFrame(_game("0022500100", "2025-12-02", "BOS", "NYK")[:1])
    f = add_schedule_fatigue_features(nl.standardize_team_gamelog(raw))
    assert len(f) == 1 and pd.isna(f.loc[0, "OPP_POSS"]) and pd.isna(f.loc[0, "DRTG"])


# ---------------------------------------------------------------------------
# Player logs
# ---------------------------------------------------------------------------

def test_player_per36_and_dnp():
    raw = pd.DataFrame([
        dict(SEASON_ID=SEASON, PLAYER_ID=10, PLAYER_NAME="A", TEAM_ID=1, TEAM_ABBREVIATION="BOS",
             GAME_ID="0022500001", GAME_DATE="2025-10-22", MATCHUP="BOS vs. MIA", MIN=30,
             PTS=24, REB=6, AST=3, FG3M=2, FG3A=9, FGA=18, FTA=4, TOV=2, PLUS_MINUS=5),
        dict(SEASON_ID=SEASON, PLAYER_ID=11, PLAYER_NAME="B", TEAM_ID=1, TEAM_ABBREVIATION="BOS",
             GAME_ID="0022500001", GAME_DATE="2025-10-22", MATCHUP="BOS vs. MIA", MIN=0,
             PTS=0, REB=0, AST=0, FG3M=0, FG3A=0, FGA=0, FTA=0, TOV=0, PLUS_MINUS=0),
    ])
    std = nl.standardize_player_gamelog(raw)
    a = std[std["PLAYER_ID"] == 10].iloc[0]
    assert a["PTS_36"] == pytest.approx(24 * 36 / 30)
    assert a["REB_36"] == pytest.approx(6 * 36 / 30)
    assert a["AST_36"] == pytest.approx(3 * 36 / 30)
    assert a["FG3A_36"] == pytest.approx(9 * 36 / 30)
    b = std[std["PLAYER_ID"] == 11].iloc[0]
    assert all(np.isnan(b[c]) for c in nl.PLAYER_DERIVED)
    assert set(nl.PLAYER_COLUMNS + nl.PLAYER_DERIVED) <= set(std.columns)


# ---------------------------------------------------------------------------
# Schedule / fatigue
# ---------------------------------------------------------------------------

def test_home_away_and_opponent_parsing(featured):
    bos = _team_rows(featured, "BOS")
    assert bos["IS_HOME"].tolist() == [1, 1, 0, 0, 1]
    assert bos["OPPONENT_ABBR"].tolist() == ["MIA", "LAL", "DEN", "LAL", "DEN"]


def test_rest_days_and_b2b(featured):
    bos = _team_rows(featured, "BOS")
    assert bos["REST_DAYS"].tolist() == [7, 2, 1, 2, 9]  # opener capped at 7
    assert bos["IS_B2B"].tolist() == [0, 0, 1, 0, 0]
    assert bos["REST_DAYS"].dtype.kind == "i"


def test_3_in_4_and_4_in_6(featured):
    bos = _team_rows(featured, "BOS")
    # Dates: 10/22, 10/24, 10/25, 10/27, 11/05
    assert bos["IS_3_IN_4"].tolist() == [0, 0, 1, 1, 0]
    assert bos["IS_4_IN_6"].tolist() == [0, 0, 0, 1, 0]


def test_window_edges_are_inclusive_of_exactly_n_days():
    rows = []
    # BOS plays 11/01, 11/02, 11/05 -> 3 games spanning 5 days: NOT 3-in-4
    rows += _game("0022500201", "2025-11-01", "BOS", "NYK")
    rows += _game("0022500202", "2025-11-02", "NYK", "BOS")
    rows += _game("0022500203", "2025-11-05", "BOS", "MIA")
    # ...then 11/06: only 11/05-11/06 fall in its 4-day window (not 3-in-4); 11/01-11/06 holds 4 games (4-in-6)
    rows += _game("0022500204", "2025-11-06", "MIA", "BOS")
    f = add_schedule_fatigue_features(nl.standardize_team_gamelog(pd.DataFrame(rows)))
    bos = _team_rows(f, "BOS")
    assert bos["IS_3_IN_4"].tolist() == [0, 0, 0, 0]
    assert bos["IS_4_IN_6"].tolist() == [0, 0, 0, 1]


def test_altitude_away(featured):
    bos = _team_rows(featured, "BOS")
    assert bos["IS_ALTITUDE_AWAY"].tolist() == [0, 0, 1, 0, 0]  # home vs DEN is not altitude-away
    mia = _team_rows(featured, "MIA")
    assert mia["IS_ALTITUDE_AWAY"].tolist() == [0, 1]           # MIA @ UTA
    den = _team_rows(featured, "DEN")
    assert den["IS_ALTITUDE_AWAY"].tolist() == [0, 0]            # DEN home game, then @ BOS


def test_haversine_known_values():
    # One degree of longitude at the equator = 2*pi*R/360
    assert haversine_miles(0, 0, 0, 1) == pytest.approx(2 * math.pi * 3958.8 / 360, rel=1e-9)
    assert haversine_miles(40.0, -75.0, 40.0, -75.0) == pytest.approx(0.0)
    # Symmetric
    assert haversine_miles(10, 20, 30, 40) == pytest.approx(haversine_miles(30, 40, 10, 20))
    # MSG -> Crypto.com is ~2,450 miles
    nyk, lal = ARENA_COORDS["NYK"], ARENA_COORDS["LAL"]
    assert 2400 < haversine_miles(*nyk, *lal) < 2500


def test_arena_table_covers_all_30_teams():
    assert len(ARENA_COORDS) == 30
    for lat, lon in ARENA_COORDS.values():
        assert 24 < lat < 50 and -125 < lon < -70


def test_travel_miles(featured):
    bos = _team_rows(featured, "BOS")
    c = ARENA_COORDS
    expected = [
        0.0,                                       # opener
        0.0,                                       # home stand BOS -> BOS
        haversine_miles(*c["BOS"], *c["DEN"]),     # BOS -> @DEN
        haversine_miles(*c["DEN"], *c["LAL"]),     # @DEN -> @LAL
        haversine_miles(*c["LAL"], *c["BOS"]),     # @LAL -> home
    ]
    assert bos["TRAVEL_MILES"].tolist() == pytest.approx(expected)
    assert 1500 < expected[2] < 1800


def test_season_boundary_resets_rest_and_travel():
    rows = _game("0022400500", "2025-04-13", "LAL", "BOS", season="22024")
    rows += _game("0022500001", "2025-10-22", "BOS", "MIA", season="22025")
    f = add_schedule_fatigue_features(nl.standardize_team_gamelog(pd.DataFrame(rows)))
    bos = _team_rows(f, "BOS")
    assert bos["REST_DAYS"].tolist() == [7, 7]
    assert bos["TRAVEL_MILES"].tolist() == [0.0, 0.0]


# ---------------------------------------------------------------------------
# Leakage / determinism
# ---------------------------------------------------------------------------

SCHEDULE_COLS = ["IS_HOME", "OPPONENT_ABBR", "REST_DAYS", "IS_B2B", "IS_3_IN_4",
                 "IS_4_IN_6", "IS_ALTITUDE_AWAY", "TRAVEL_MILES"]


def test_no_future_leakage_truncation(team_std):
    """Features for games up to a cutoff are identical whether or not later games exist."""
    cutoff = pd.Timestamp("2025-10-25")
    full = add_schedule_fatigue_features(team_std)
    past_only = add_schedule_fatigue_features(team_std[team_std["GAME_DATE"] <= cutoff])
    key = ["GAME_ID", "TEAM_ID"]
    a = full[full["GAME_DATE"] <= cutoff].set_index(key).sort_index()[SCHEDULE_COLS]
    b = past_only.set_index(key).sort_index()[SCHEDULE_COLS]
    pd.testing.assert_frame_equal(a, b)


def test_no_future_leakage_perturbing_future_games(team_std):
    """Adding a dense burst of future games must not change any earlier row."""
    extra = nl.standardize_team_gamelog(pd.DataFrame(
        _game("0022500301", "2025-11-06", "NYK", "BOS") + _game("0022500302", "2025-11-07", "BOS", "LAL")))
    base = add_schedule_fatigue_features(team_std)
    more = add_schedule_fatigue_features(pd.concat([team_std, extra], ignore_index=True))
    key = ["GAME_ID", "TEAM_ID"]
    a = base.set_index(key).sort_index()[SCHEDULE_COLS]
    b = more.set_index(key).loc[a.index].sort_index()[SCHEDULE_COLS]
    pd.testing.assert_frame_equal(a, b)
    # ...while the new future game itself does see the history (B2B after 11/06)
    bos = _team_rows(more, "BOS")
    assert bos.iloc[-1]["IS_B2B"] == 1 and bos.iloc[-1]["IS_3_IN_4"] == 1


def test_deterministic_regardless_of_input_order(team_std):
    a = add_schedule_fatigue_features(team_std)
    b = add_schedule_fatigue_features(team_std.sample(frac=1, random_state=7))
    pd.testing.assert_frame_equal(a, b)


def test_input_not_mutated(team_std):
    before = team_std.copy()
    add_schedule_fatigue_features(team_std)
    pd.testing.assert_frame_equal(team_std, before)


def test_build_featured_dataset_writes_parquet(team_std, tmp_path):
    out = tmp_path / "processed" / "team_games_featured.parquet"
    f = build_featured_dataset(team_std, out)
    assert out.exists()
    back = pd.read_parquet(out)
    assert len(back) == len(f) == len(team_std)
    for col in ["POSS", "ORTG", "DRTG", "PACE", "ORB_PCT", *SCHEDULE_COLS]:
        assert col in back.columns


# ---------------------------------------------------------------------------
# HTTP resilience + caching (all faked, no network)
# ---------------------------------------------------------------------------

def test_headers_are_browser_like():
    h = nl.NBA_STATS_HEADERS
    assert h["Referer"] == "https://www.nba.com/" and h["Origin"] == "https://www.nba.com"
    assert "Mozilla" in h["User-Agent"]


def test_polite_sleep_within_bounds():
    waits = []
    for _ in range(50):
        nl.polite_sleep(sleep_fn=waits.append)
    assert all(0.8 <= w <= 1.2 for w in waits)


def test_retry_recovers_from_transient_errors():
    calls, waits = [], []
    errors = [requests.Timeout("slow"), nl.RetryableNBAError("HTTP 429")]

    def flaky():
        calls.append(1)
        if errors:
            raise errors.pop(0)
        return pd.DataFrame({"x": [1]})

    out = nl.call_with_retry(flaky, sleep_fn=waits.append, backoff_base=1.0)
    assert len(calls) == 3 and len(out) == 1
    assert len(waits) == 2 and waits[1] > waits[0]  # exponential backoff


def test_retry_gives_up_after_three_attempts():
    calls = []

    def always_503():
        calls.append(1)
        raise nl.RetryableNBAError("HTTP 503")

    with pytest.raises(RuntimeError, match="after 3 attempts"):
        nl.call_with_retry(always_503, sleep_fn=lambda s: None)
    assert len(calls) == 3


def test_non_retryable_error_propagates_immediately():
    calls = []

    def bad():
        calls.append(1)
        raise KeyError("schema change")

    with pytest.raises(KeyError):
        nl.call_with_retry(bad, sleep_fn=lambda s: None)
    assert len(calls) == 1


def test_cache_hit_skips_network_and_force_refresh_refetches(tmp_path):
    calls = []

    def fake_fetch(season, code):
        calls.append((season, code))
        return raw_schedule()

    kw = dict(raw_dir=tmp_path, fetcher=fake_fetch, sleep_fn=lambda s: None)
    first = nl.load_team_gamelogs("2025-26", **kw)
    assert (tmp_path / "team_gamelogs_2025-26.parquet").exists()
    second = nl.load_team_gamelogs("2025-26", **kw)
    assert len(calls) == 1
    pd.testing.assert_frame_equal(first, second)
    nl.load_team_gamelogs("2025-26", force_refresh=True, **kw)
    assert len(calls) == 2 and calls[-1] == ("2025-26", "T")


def test_player_cache_path_and_code(tmp_path):
    calls = []

    def fake_fetch(season, code):
        calls.append(code)
        return pd.DataFrame()

    nl.load_player_gamelogs("2026-27", raw_dir=tmp_path, fetcher=fake_fetch, sleep_fn=lambda s: None)
    assert calls == ["P"]
    assert not (tmp_path / "player_gamelogs_2026-27.parquet").exists()  # empty pulls not cached


def test_load_seasons_skips_failed_season(tmp_path):
    def fake_fetch(season, code):
        if season == "2024-25":
            raise RuntimeError("boom")
        return raw_schedule()

    df = nl.load_seasons(["2024-25", "2025-26"], raw_dir=tmp_path, fetcher=fake_fetch,
                         sleep_fn=lambda s: None)
    assert len(df) == len(raw_schedule())
