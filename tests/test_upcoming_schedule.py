"""ESPN upcoming-schedule refresh: picks up newly published games once the cached schedule runs out."""

from __future__ import annotations

from datetime import date

import pandas as pd

from nba_quant.ingest import espn_loader as el
from nba_quant.pipeline import wave_scheduler as ws
from nba_quant.slate import load_schedule, next_slate_date


def _event(gid, home, away, completed=False, cup=False):
    return {"id": gid, "season": {"year": 2027, "type": 2},
            "competitions": [{"type": {"abbreviation": "STD"}, "neutralSite": cup,
                              "status": {"type": {"completed": completed}},
                              "notes": [{"headline": "NBA Cup - Quarterfinal"}] if cup else [],
                              "competitors": [{"homeAway": "home", "team": {"abbreviation": home}},
                                              {"homeAway": "away", "team": {"abbreviation": away}}]}]}


class FakeEspn:
    def __init__(self, by_day):
        self.by_day, self.calls = by_day, []

    def scoreboard(self, day):
        self.calls.append(day)
        if day == date(2026, 12, 8):
            raise RuntimeError("HTTP 503")
        return {"events": self.by_day.get(day, [])}


def _seed(raw_dir):
    seed = el.parse_scoreboard({"events": [_event("1", "BOS", "NYK", completed=True)]}, date(2026, 12, 6))
    seed.to_parquet(raw_dir / "espn_schedule_2026-27.parquet", index=False)


def test_refresh_merges_upcoming_games_into_cached_schedule(tmp_path):
    _seed(tmp_path)
    client = FakeEspn({date(2026, 12, 9): [_event("2", "LAL", "GS", cup=True)],
                       date(2026, 12, 10): [_event("3", "MIL", "NY", cup=True)]})
    up = el.refresh_upcoming_schedule(client=client, raw_dir=tmp_path, today=date(2026, 12, 7))
    assert len(client.calls) == 14 and set(up["GAME_ID"]) == {"2", "3"}
    sched = load_schedule(tmp_path)
    assert set(sched["GAME_ID"]) == {"1", "2", "3"}
    assert sched.set_index("GAME_ID").loc["2", "AWAY"] == "GSW" and sched["IS_NBA_CUP"].sum() == 2
    assert next_slate_date(sched, pd.Timestamp("2026-12-07")) == pd.Timestamp("2026-12-09")


def test_ensure_upcoming_schedule_only_refreshes_when_exhausted(tmp_path):
    _seed(tmp_path)
    calls = []
    assert ws.ensure_upcoming_schedule("2026-12-06", raw_dir=tmp_path,
                                       refresh_fn=lambda **kw: calls.append(kw)) is True
    assert calls and calls[0]["today"] == date(2026, 12, 6)

    el.parse_scoreboard({"events": [_event("1", "BOS", "NYK"), ]}, date(2026, 12, 6)).pipe(
        lambda d: pd.concat([d, el.parse_scoreboard({"events": [_event("9", "DEN", "UTAH")]}, date(2026, 12, 7))])
    ).to_parquet(tmp_path / "espn_schedule_2026-27.parquet", index=False)
    calls.clear()
    assert ws.ensure_upcoming_schedule("2026-12-06", raw_dir=tmp_path,
                                       refresh_fn=lambda **kw: calls.append(kw)) is False
    assert not calls


def test_ensure_upcoming_schedule_swallows_refresh_errors(tmp_path):
    def boom(**kw):
        raise RuntimeError("network down")
    assert ws.ensure_upcoming_schedule("2026-12-06", raw_dir=tmp_path, refresh_fn=boom) is False


def test_season_for_date():
    assert el.season_for_date(date(2026, 12, 6)) == "2026-27"
    assert el.season_for_date(date(2027, 3, 1)) == "2026-27"


def test_ensure_upcoming_schedule_refreshes_for_a_missing_cup_knockout_game(tmp_path):
    # the date already has a cached game, but tonight's scoreboard carries a newly published NBA Cup
    # knockout game (e.g. SAS @ MEM semifinal) the cache doesn't know: refresh so it gets projected
    el.parse_scoreboard({"events": [_event("1", "BOS", "NYK")]}, date(2026, 12, 6)).pipe(
        lambda d: pd.concat([d, el.parse_scoreboard({"events": [_event("9", "DEN", "UTAH")]}, date(2026, 12, 7))])
    ).to_parquet(tmp_path / "espn_schedule_2026-27.parquet", index=False)
    calls = []
    assert ws.ensure_upcoming_schedule("2026-12-06", raw_dir=tmp_path, expected_ids=["1"],
                                       refresh_fn=lambda **kw: calls.append(kw)) is False
    assert ws.ensure_upcoming_schedule("2026-12-06", raw_dir=tmp_path, expected_ids=["1", "401937080"],
                                       refresh_fn=lambda **kw: calls.append(kw)) is True
    assert len(calls) == 1
