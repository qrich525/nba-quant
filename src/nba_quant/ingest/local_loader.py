"""Local CSV/Parquet box-score loader for bulk historical backfills.

Drop files in ``data/raw/local/`` (gitignored). Any file whose name contains
"team" is read as team game logs, and any whose name contains "player" as
player game logs. Column names are matched case-insensitively against common
aliases (nba.com, Basketball-Reference and Kaggle-style headers). Missing
fields are derived where possible:

  * MATCHUP from team + opponent + a home/away indicator
  * SEASON_ID from GAME_DATE (a season starts in August or later)
  * TEAM_ID from the abbreviation
  * GAME_ID from date + home + away
  * team MIN defaults to 240
  * shooting percentages, WL and PLUS_MINUS are derived where possible

The output goes through the same ``nba_loader`` standardizers, so the schema
is identical to the other sources.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from nba_quant import RAW_DIR
from nba_quant.ingest import nba_loader as nl
from nba_quant.ingest.espn_loader import NBA_TEAM_IDS, normalize_abbr

logger = logging.getLogger(__name__)

LOCAL_DIR = RAW_DIR / "local"

# normalized alias -> canonical column
COLUMN_ALIASES: dict[str, str] = {
    "season_id": "SEASON_ID", "team_id": "TEAM_ID", "game_id": "GAME_ID", "gameid": "GAME_ID",
    "team": "TEAM_ABBREVIATION", "team_abbr": "TEAM_ABBREVIATION", "tm": "TEAM_ABBREVIATION",
    "team_abbreviation": "TEAM_ABBREVIATION",
    "opp": "OPP_ABBR", "opponent": "OPP_ABBR", "opp_abbr": "OPP_ABBR", "opponent_abbr": "OPP_ABBR",
    "home": "HOME_FLAG", "is_home": "HOME_FLAG", "home_away": "HOME_FLAG", "location": "HOME_FLAG",
    "date": "GAME_DATE", "game_date": "GAME_DATE",
    "matchup": "MATCHUP", "wl": "WL", "w_l": "WL", "result": "WL",
    "min": "MIN", "mp": "MIN", "minutes": "MIN",
    "pts": "PTS", "points": "PTS",
    "fgm": "FGM", "fg": "FGM", "fga": "FGA", "fg_pct": "FG_PCT",
    "fg3m": "FG3M", "3pm": "FG3M", "3p": "FG3M", "fg3a": "FG3A", "3pa": "FG3A", "fg3_pct": "FG3_PCT",
    "ftm": "FTM", "ft": "FTM", "fta": "FTA", "ft_pct": "FT_PCT",
    "oreb": "OREB", "orb": "OREB", "dreb": "DREB", "drb": "DREB", "reb": "REB", "trb": "REB",
    "ast": "AST", "stl": "STL", "blk": "BLK", "tov": "TOV", "to": "TOV", "pf": "PF",
    "plus_minus": "PLUS_MINUS", "pm": "PLUS_MINUS",
    "player_id": "PLAYER_ID", "player": "PLAYER_NAME", "player_name": "PLAYER_NAME", "name": "PLAYER_NAME",
}

_HOME_TRUE = {"1", "true", "t", "home", "h", "vs", "vs."}


def _norm_key(col: str) -> str:
    key = str(col).strip().lower().replace("%", "_pct").replace("+/-", "plus_minus")
    return re.sub(r"[^a-z0-9_]+", "_", key).strip("_")


def rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    mapping, seen = {}, set()
    for col in df.columns:
        canon = COLUMN_ALIASES.get(_norm_key(col), str(col).upper())
        if canon in seen:
            continue  # keep the first alias that maps to a canonical name
        mapping[col] = canon
        seen.add(canon)
    return df[list(mapping)].rename(columns=mapping)


def _season_id_from_date(d: pd.Series) -> pd.Series:
    start_year = np.where(d.dt.month >= 8, d.dt.year, d.dt.year - 1)
    return pd.Series([f"2{y}" if not pd.isna(y) else pd.NA for y in start_year], index=d.index, dtype="string")


def _home_flag(series: pd.Series) -> pd.Series:
    s = series.astype("string").str.strip().str.lower()
    away = s.isin({"0", "false", "f", "away", "a", "@", "road"})
    return pd.Series(np.where(s.isin(_HOME_TRUE), 1, np.where(away, 0, np.nan)), index=series.index)


def _common(df: pd.DataFrame) -> pd.DataFrame:
    df = rename_columns(df).copy()
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"], errors="coerce")
    if "TEAM_ABBREVIATION" not in df.columns:
        if "MATCHUP" not in df.columns:
            raise ValueError("Need a team column or MATCHUP")
        df["TEAM_ABBREVIATION"] = df["MATCHUP"].astype("string").str.split().str[0]
    df["TEAM_ABBREVIATION"] = df["TEAM_ABBREVIATION"].map(normalize_abbr)
    if "OPP_ABBR" in df.columns:
        df["OPP_ABBR"] = df["OPP_ABBR"].map(normalize_abbr)
    if "MATCHUP" not in df.columns:
        if not {"OPP_ABBR", "HOME_FLAG"} <= set(df.columns):
            raise ValueError("Need MATCHUP, or opponent + home/away columns, to build MATCHUP")
        home = _home_flag(df["HOME_FLAG"])
        sep = np.where(home == 1, "vs.", "@")
        df["MATCHUP"] = df["TEAM_ABBREVIATION"] + " " + sep + " " + df["OPP_ABBR"]
    else:
        parts = df["MATCHUP"].astype("string").str.split()
        df["MATCHUP"] = (parts.str[0].map(normalize_abbr) + " " + parts.str[1] + " "
                         + parts.str[-1].map(normalize_abbr))
    if "SEASON_ID" not in df.columns:
        df["SEASON_ID"] = _season_id_from_date(df["GAME_DATE"])
    if "TEAM_ID" not in df.columns:
        df["TEAM_ID"] = df["TEAM_ABBREVIATION"].map(NBA_TEAM_IDS)
    if "GAME_ID" not in df.columns:
        parts = df["MATCHUP"].str.split()
        is_home = parts.str[1] == "vs."
        home = np.where(is_home, parts.str[0], parts.str[-1])
        away = np.where(is_home, parts.str[-1], parts.str[0])
        df["GAME_ID"] = df["GAME_DATE"].dt.strftime("%Y%m%d") + "_" + home + "_" + away
    df["GAME_ID"] = df["GAME_ID"].astype("string")
    return df


def normalize_local_team(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize an arbitrary team box-score table to the standardized team schema."""
    df = _common(df)
    if "MIN" not in df.columns:
        df["MIN"] = 240.0
    for made, att, pct in (("FGM", "FGA", "FG_PCT"), ("FG3M", "FG3A", "FG3_PCT"), ("FTM", "FTA", "FT_PCT")):
        if pct not in df.columns and {made, att} <= set(df.columns):
            df[pct] = df[made] / df[att].where(df[att] != 0)
    if "REB" not in df.columns and {"OREB", "DREB"} <= set(df.columns):
        df["REB"] = df["OREB"] + df["DREB"]
    if "PLUS_MINUS" not in df.columns or "WL" not in df.columns:
        opp = df[["GAME_ID", "TEAM_ABBREVIATION", "PTS"]].rename(
            columns={"TEAM_ABBREVIATION": "_OPP", "PTS": "_OPP_PTS"})
        m = df[["GAME_ID", "TEAM_ABBREVIATION"]].merge(opp, on="GAME_ID", how="left")
        m = m[m["_OPP"] != m["TEAM_ABBREVIATION"]].drop_duplicates(["GAME_ID", "TEAM_ABBREVIATION"])
        df = df.merge(m[["GAME_ID", "TEAM_ABBREVIATION", "_OPP_PTS"]], on=["GAME_ID", "TEAM_ABBREVIATION"], how="left")
        if "PLUS_MINUS" not in df.columns:
            df["PLUS_MINUS"] = df["PTS"] - df["_OPP_PTS"]
        if "WL" not in df.columns:
            df["WL"] = np.where(df["PLUS_MINUS"] > 0, "W", np.where(df["PLUS_MINUS"] < 0, "L", None))
        df = df.drop(columns="_OPP_PTS")
    std = nl.standardize_team_gamelog(df)
    unknown = sorted(set(std["TEAM_ABBREVIATION"].dropna()) - set(NBA_TEAM_IDS))
    if unknown:
        logger.warning("Unrecognized team abbreviations in local file: %s", unknown)
    return std


def normalize_local_player(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize an arbitrary player box-score table to the standardized player schema."""
    df = _common(df)
    if "MIN" in df.columns and not pd.api.types.is_numeric_dtype(df["MIN"]):  # "34:12" -> 34.2
        mins = df["MIN"].astype("string").str.split(":", expand=True)
        df["MIN"] = pd.to_numeric(mins[0], errors="coerce") + (
            pd.to_numeric(mins[1], errors="coerce").fillna(0) / 60 if mins.shape[1] > 1 else 0)
    return nl.standardize_player_gamelog(df)


def _read_any(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def find_local_files(kind: str, local_dir: Path = LOCAL_DIR) -> list[Path]:
    local_dir = Path(local_dir)
    if not local_dir.exists():
        return []
    return sorted(p for p in local_dir.iterdir()
                  if p.suffix.lower() in {".csv", ".parquet"} and kind in p.name.lower())


def load_local(kind: str, *, local_dir: Path = LOCAL_DIR, paths: Iterable[Path] | None = None,
               seasons: Iterable[str] | None = None) -> pd.DataFrame:
    """Load + normalize every local ``kind`` ('team' | 'player') file, optionally filtered by season."""
    normalize = {"team": normalize_local_team, "player": normalize_local_player}[kind]
    empty = nl.standardize_team_gamelog(None) if kind == "team" else nl.standardize_player_gamelog(None)
    files = list(paths) if paths is not None else find_local_files(kind, local_dir)
    if not files:
        logger.warning("No local %s files found in %s", kind, local_dir)
        return empty
    frames = []
    for f in files:
        try:
            frames.append(normalize(_read_any(Path(f))))
            logger.info("Loaded %d %s rows from %s", len(frames[-1]), kind, f)
        except Exception as exc:
            logger.error("Could not load %s: %s", f, exc)
    if not frames:
        return empty
    out = pd.concat(frames, ignore_index=True)
    if seasons is not None:
        # Player schema has no SEASON_ID, so filter on the date-derived season for both kinds.
        wanted = {f"2{s[:4]}" for s in seasons}
        out = out[_season_id_from_date(out["GAME_DATE"]).isin(wanted)].reset_index(drop=True)
    return out
