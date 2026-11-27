"""Resilient historical loader for NBA team and player game logs.

Pulls Regular Season ``LeagueGameLog`` data from stats.nba.com through
``nba_api`` (no API key required), with browser-like headers, polite
jittered delays between calls, exponential-backoff retries, and a local
parquet cache under ``data/raw/``.

Run as a script for the Phase 1 smoke test::

    python -m nba_quant.ingest.nba_loader --seasons 2025-26 2026-27
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import time
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd
import requests

from nba_quant import PROCESSED_DIR, RAW_DIR

logger = logging.getLogger(__name__)

TARGET_SEASONS: list[str] = ["2023-24", "2024-25", "2025-26", "2026-27"]
SEASON_TYPE = "Regular Season"

# Browser-like headers; stats.nba.com rejects or stalls bare scripted requests.
NBA_STATS_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate",  # no "br": requests can't decode brotli by default
    "Connection": "keep-alive",
    "Referer": "https://www.nba.com/",
    "Origin": "https://www.nba.com",
}

REQUEST_TIMEOUT_S = 30
MIN_DELAY_S = 0.8
MAX_DELAY_S = 1.2
MAX_ATTEMPTS = 3
BACKOFF_BASE_S = 2.0
RETRYABLE_STATUS = {429, 500, 502, 503, 504}

TEAM_COLUMNS: list[str] = [
    "SEASON_ID", "TEAM_ID", "TEAM_ABBREVIATION", "GAME_ID", "GAME_DATE",
    "MATCHUP", "WL", "MIN", "PTS", "FGM", "FGA", "FG_PCT", "FG3M", "FG3A",
    "FG3_PCT", "FTM", "FTA", "FT_PCT", "OREB", "DREB", "REB", "AST", "STL",
    "BLK", "TOV", "PF", "PLUS_MINUS",
]
TEAM_DERIVED: list[str] = ["POSS", "ORTG", "EFG_PCT", "TOV_PCT", "FT_RATE"]

PLAYER_COLUMNS: list[str] = [
    "PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "TEAM_ABBREVIATION", "GAME_ID",
    "GAME_DATE", "MATCHUP", "MIN", "PTS", "REB", "AST", "FG3M", "FG3A", "FGA",
    "FTA", "TOV", "PLUS_MINUS",
]
PLAYER_DERIVED: list[str] = ["PTS_36", "REB_36", "AST_36", "FG3A_36"]

_STRING_COLS = {"SEASON_ID", "TEAM_ABBREVIATION", "GAME_ID", "MATCHUP", "WL", "PLAYER_NAME"}
_ID_COLS = {"TEAM_ID", "PLAYER_ID"}


class RetryableNBAError(RuntimeError):
    """Raised for transient failures (throttling, 5xx, bad payload) worth retrying."""


# ---------------------------------------------------------------------------
# HTTP layer
# ---------------------------------------------------------------------------

def polite_sleep(min_s: float = MIN_DELAY_S, max_s: float = MAX_DELAY_S,
                 sleep_fn: Callable[[float], None] = time.sleep) -> float:
    """Sleep a random duration in ``[min_s, max_s]`` and return it."""
    delay = random.uniform(min_s, max_s)
    sleep_fn(delay)
    return delay


def call_with_retry(fn: Callable[[], pd.DataFrame], *, max_attempts: int = MAX_ATTEMPTS,
                    backoff_base: float = BACKOFF_BASE_S,
                    sleep_fn: Callable[[float], None] = time.sleep) -> pd.DataFrame:
    """Run ``fn`` with exponential backoff on transient errors.

    Retries on timeouts / connection errors, HTTP 429/5xx (surfaced as
    ``RetryableNBAError``), and malformed JSON. Waits ``backoff_base * 2**k``
    plus jitter between attempts. Non-transient errors propagate immediately.
    """
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except (requests.Timeout, requests.ConnectionError, RetryableNBAError,
                json.JSONDecodeError) as exc:
            last_exc = exc
            if attempt == max_attempts:
                break
            wait = backoff_base * (2 ** (attempt - 1)) + random.uniform(0, 0.5)
            logger.warning("Attempt %d/%d failed (%s: %s); retrying in %.1fs",
                           attempt, max_attempts, type(exc).__name__, exc, wait)
            sleep_fn(wait)
    raise RuntimeError(f"stats.nba.com request failed after {max_attempts} attempts") from last_exc


def _fetch_league_gamelog(season: str, player_or_team: str) -> pd.DataFrame:
    """Single LeagueGameLog request (no retry). ``player_or_team`` is 'T' or 'P'."""
    from nba_api.stats.endpoints import leaguegamelog  # local import: keep tests offline

    endpoint = leaguegamelog.LeagueGameLog(
        season=season,
        season_type_all_star=SEASON_TYPE,
        player_or_team_abbreviation=player_or_team,
        headers=NBA_STATS_HEADERS,
        timeout=REQUEST_TIMEOUT_S,
    )
    status = getattr(endpoint.nba_response, "_status_code", None)
    if status in RETRYABLE_STATUS:
        raise RetryableNBAError(f"HTTP {status} for season={season} type={player_or_team}")
    if status is not None and status >= 400:
        raise RuntimeError(f"HTTP {status} for season={season} type={player_or_team}")
    frames = endpoint.get_data_frames()
    if not frames:
        raise RetryableNBAError("Empty result-set list in response")
    return frames[0]


def fetch_gamelog(season: str, player_or_team: str, *,
                  fetcher: Callable[[str, str], pd.DataFrame] = _fetch_league_gamelog,
                  sleep_fn: Callable[[float], None] = time.sleep) -> pd.DataFrame:
    """Polite delay, then fetch one season of game logs with retries."""
    polite_sleep(sleep_fn=sleep_fn)
    return call_with_retry(lambda: fetcher(season, player_or_team), sleep_fn=sleep_fn)


# ---------------------------------------------------------------------------
# Standardization + derived metrics
# ---------------------------------------------------------------------------

def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    num = num.astype("float64")
    den = den.astype("float64")
    out = num / den.where(den != 0)
    return out.replace([np.inf, -np.inf], np.nan)


def _coerce(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for col in columns:
        series = df[col] if col in df.columns else pd.Series(np.nan, index=df.index)
        if col == "GAME_DATE":
            out[col] = pd.to_datetime(series, errors="coerce").astype("datetime64[ns]")
        elif col in _STRING_COLS:
            out[col] = series.astype("string")
        elif col in _ID_COLS:
            out[col] = pd.to_numeric(series, errors="coerce").astype("Int64")
        else:
            out[col] = pd.to_numeric(series, errors="coerce").astype("float64")
    return out


def add_team_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Add possession-based baselines to standardized team rows."""
    out = df.copy()
    out["POSS"] = 0.96 * (out["FGA"] + out["TOV"] + 0.44 * out["FTA"] - out["OREB"])
    out["ORTG"] = 100 * _safe_div(out["PTS"], out["POSS"])
    out["EFG_PCT"] = _safe_div(out["FGM"] + 0.5 * out["FG3M"], out["FGA"])
    out["TOV_PCT"] = _safe_div(out["TOV"], out["POSS"])
    out["FT_RATE"] = _safe_div(out["FTA"], out["FGA"])
    return out


def standardize_team_gamelog(raw: pd.DataFrame) -> pd.DataFrame:
    """Select/typing of team LeagueGameLog columns plus POSS/ORTG/Four Factors.

    ``ORB_PCT`` needs the opponent's DREB and is added in
    :func:`nba_quant.features.schedule_fatigue.add_schedule_fatigue_features`.
    """
    if raw is None:
        raw = pd.DataFrame(columns=TEAM_COLUMNS)
    out = _coerce(raw, TEAM_COLUMNS)
    out = add_team_metrics(out)
    return out.sort_values(["GAME_DATE", "GAME_ID", "TEAM_ID"], kind="mergesort").reset_index(drop=True)


def standardize_player_gamelog(raw: pd.DataFrame) -> pd.DataFrame:
    """Select/typing of player LeagueGameLog columns plus per-36 rates (MIN > 0 only)."""
    if raw is None:
        raw = pd.DataFrame(columns=PLAYER_COLUMNS)
    out = _coerce(raw, PLAYER_COLUMNS)
    minutes = out["MIN"].where(out["MIN"] > 0)  # NaN for DNP / zero-minute rows
    for stat in ("PTS", "REB", "AST", "FG3A"):
        out[f"{stat}_36"] = (36.0 * out[stat] / minutes).astype("float64")
    return out.sort_values(["GAME_DATE", "GAME_ID", "PLAYER_ID"], kind="mergesort").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------

def _cache_path(kind: str, season: str, raw_dir: Path) -> Path:
    return Path(raw_dir) / f"{kind}_gamelogs_{season}.parquet"


def _load_raw(kind: str, code: str, season: str, *, force_refresh: bool, raw_dir: Path,
              fetcher: Callable[[str, str], pd.DataFrame],
              sleep_fn: Callable[[float], None]) -> pd.DataFrame:
    path = _cache_path(kind, season, raw_dir)
    if path.exists() and not force_refresh:
        logger.info("Cache hit: %s", path)
        return pd.read_parquet(path)

    logger.info("Fetching %s game logs for %s from stats.nba.com", kind, season)
    raw = fetch_gamelog(season, code, fetcher=fetcher, sleep_fn=sleep_fn)
    if raw.empty:
        # Do not cache empty pulls: the season may not have started yet, or the
        # API returned a transient empty payload. Next run will try again.
        logger.warning("No %s rows returned for %s; not caching", kind, season)
        return raw
    path.parent.mkdir(parents=True, exist_ok=True)
    raw.to_parquet(path, index=False)
    logger.info("Cached %d rows -> %s", len(raw), path)
    return raw


def load_team_gamelogs(season: str, *, force_refresh: bool = False, raw_dir: Path = RAW_DIR,
                       fetcher: Callable[[str, str], pd.DataFrame] = _fetch_league_gamelog,
                       sleep_fn: Callable[[float], None] = time.sleep) -> pd.DataFrame:
    """Standardized team game logs for one Regular Season (cached in ``data/raw``)."""
    raw = _load_raw("team", "T", season, force_refresh=force_refresh, raw_dir=raw_dir,
                    fetcher=fetcher, sleep_fn=sleep_fn)
    return standardize_team_gamelog(raw)


def load_player_gamelogs(season: str, *, force_refresh: bool = False, raw_dir: Path = RAW_DIR,
                         fetcher: Callable[[str, str], pd.DataFrame] = _fetch_league_gamelog,
                         sleep_fn: Callable[[float], None] = time.sleep) -> pd.DataFrame:
    """Standardized player game logs for one Regular Season (cached in ``data/raw``)."""
    raw = _load_raw("player", "P", season, force_refresh=force_refresh, raw_dir=raw_dir,
                    fetcher=fetcher, sleep_fn=sleep_fn)
    return standardize_player_gamelog(raw)


def load_seasons(seasons: Iterable[str] = TARGET_SEASONS, *, kind: str = "team",
                 force_refresh: bool = False, raw_dir: Path = RAW_DIR,
                 fetcher: Callable[[str, str], pd.DataFrame] = _fetch_league_gamelog,
                 sleep_fn: Callable[[float], None] = time.sleep) -> pd.DataFrame:
    """Concatenate standardized logs across seasons. Failed seasons are logged and skipped."""
    loader = {"team": load_team_gamelogs, "player": load_player_gamelogs}[kind]
    frames = []
    for season in seasons:
        try:
            df = loader(season, force_refresh=force_refresh, raw_dir=raw_dir,
                        fetcher=fetcher, sleep_fn=sleep_fn)
        except Exception as exc:  # keep going; report the gap honestly
            logger.error("Failed to load %s logs for %s: %s", kind, season, exc)
            continue
        if not df.empty:
            frames.append(df)
    if not frames:
        standardize = standardize_team_gamelog if kind == "team" else standardize_player_gamelog
        return standardize(None)
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Smoke test / CLI
# ---------------------------------------------------------------------------

def _summarize(name: str, df: pd.DataFrame) -> None:
    print(f"\n=== {name} ===")
    print(f"rows: {len(df):,}")
    if df.empty:
        print("(empty)")
        return
    if "SEASON_ID" in df.columns:
        by_season = df.groupby("SEASON_ID")["GAME_DATE"].agg(["count", "min", "max"])
        print("by SEASON_ID (rows, first date, last date):")
        print(by_season.to_string())
    print(f"date range: {df['GAME_DATE'].min().date()} -> {df['GAME_DATE'].max().date()}")
    if "GAME_ID" in df.columns:
        print(f"unique games: {df['GAME_ID'].nunique():,}")
    nulls = df.isna().sum()
    nulls = nulls[nulls > 0]
    print("null counts:" if not nulls.empty else "null counts: none")
    if not nulls.empty:
        print(nulls.to_string())


def main(argv: list[str] | None = None) -> int:
    from nba_quant.features.schedule_fatigue import build_featured_dataset

    parser = argparse.ArgumentParser(description="Phase 1 ingest + feature smoke test")
    parser.add_argument("--seasons", nargs="+", default=["2025-26", "2026-27"])
    parser.add_argument("--force-refresh", action="store_true")
    parser.add_argument("--skip-players", action="store_true")
    parser.add_argument("--out", type=Path, default=PROCESSED_DIR / "team_games_featured.parquet")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    pd.set_option("display.width", 160)

    teams = load_seasons(args.seasons, kind="team", force_refresh=args.force_refresh)
    _summarize("team game logs (standardized)", teams)

    if not args.skip_players:
        players = load_seasons(args.seasons, kind="player", force_refresh=args.force_refresh)
        _summarize("player game logs (standardized)", players)

    if teams.empty:
        print("\nNo team data available; featured dataset not written.")
        return 1
    featured = build_featured_dataset(teams, args.out)
    _summarize(f"team_games_featured -> {args.out}", featured)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
