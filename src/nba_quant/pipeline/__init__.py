"""Unified Phase 1 pipeline: ingest from a chosen source, then build features.

    python -m nba_quant.pipeline --source espn --seasons 2025-26 2026-27
    python -m nba_quant.pipeline --source local --seasons 2023-24
    python -m nba_quant.pipeline --source nba   --seasons 2025-26

Writes ``data/processed/team_games_featured.parquet`` and
``data/processed/player_games.parquet``.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from nba_quant import PROCESSED_DIR, RAW_DIR
from nba_quant.features.schedule_fatigue import build_featured_dataset
from nba_quant.ingest import espn_loader, local_loader, nba_loader

SOURCES = ("espn", "local", "nba")


def load_source(source: str, seasons: list[str], *, force_refresh: bool = False,
                skip_players: bool = False, raw_dir: Path = RAW_DIR,
                local_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Return (team_df, player_df) in the standardized schema for ``source``."""
    if source == "espn":
        # ESPN box scores carry team + player data together, so players come for free.
        team, player = espn_loader.load_espn_seasons(seasons, raw_dir=raw_dir, force_refresh=force_refresh)
        return team, (None if skip_players else player)
    if source == "local":
        ldir = local_dir or local_loader.LOCAL_DIR
        team = local_loader.load_local("team", local_dir=ldir, seasons=seasons)
        player = None if skip_players else local_loader.load_local("player", local_dir=ldir, seasons=seasons)
        return team, player
    if source == "nba":
        team = nba_loader.load_seasons(seasons, kind="team", force_refresh=force_refresh, raw_dir=raw_dir)
        player = None if skip_players else nba_loader.load_seasons(
            seasons, kind="player", force_refresh=force_refresh, raw_dir=raw_dir)
        return team, player
    raise ValueError(f"Unknown source {source!r}; choose from {SOURCES}")


def run(source: str, seasons: list[str], *, force_refresh: bool = False, skip_players: bool = False,
        out: Path = PROCESSED_DIR / "team_games_featured.parquet",
        player_out: Path = PROCESSED_DIR / "player_games.parquet",
        raw_dir: Path = RAW_DIR, local_dir: Path | None = None, verbose: bool = True) -> int:
    team, player = load_source(source, seasons, force_refresh=force_refresh, skip_players=skip_players,
                               raw_dir=raw_dir, local_dir=local_dir)
    if verbose:
        nba_loader._summarize(f"[{source}] team game logs (standardized)", team)
    if player is not None:
        if verbose:
            nba_loader._summarize(f"[{source}] player game logs (standardized)", player)
        if not player.empty:
            Path(player_out).parent.mkdir(parents=True, exist_ok=True)
            player.to_parquet(player_out, index=False)
            print(f"wrote {len(player):,} player rows -> {player_out}")
    if team.empty:
        print("\nNo team data available; featured dataset not written.")
        return 1
    featured = build_featured_dataset(team, out)
    if verbose:
        nba_loader._summarize(f"team_games_featured -> {out}", featured)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="nba-quant Phase 1 ingest + feature pipeline")
    p.add_argument("--source", choices=SOURCES, default="espn")
    p.add_argument("--seasons", nargs="+", default=["2025-26", "2026-27"])
    p.add_argument("--force-refresh", action="store_true")
    p.add_argument("--skip-players", action="store_true")
    p.add_argument("--local-dir", type=Path, default=None)
    p.add_argument("--out", type=Path, default=PROCESSED_DIR / "team_games_featured.parquet")
    p.add_argument("--player-out", type=Path, default=PROCESSED_DIR / "player_games.parquet")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    pd.set_option("display.width", 160)
    return run(args.source, args.seasons, force_refresh=args.force_refresh, skip_players=args.skip_players,
               out=args.out, player_out=args.player_out, local_dir=args.local_dir)


if __name__ == "__main__":
    raise SystemExit(main())
