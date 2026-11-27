"""Schedule / fatigue / travel features for standardized team game logs.

Every schedule feature for a team-game row is computed only from that team's
current and *earlier* games in the same season, so there is no look-ahead
leakage. Opponent box-score metrics (DRTG, PACE, ORB_PCT) come from the same
game and are post-game outcome stats: use them as targets, or lag them before
using them as pre-game predictors.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

FIRST_GAME_REST_DAYS = 7
ALTITUDE_TEAMS = frozenset({"DEN", "UTA"})
EARTH_RADIUS_MILES = 3958.8

# Home arena (lat, lon) per team, current as of the 2025-26 season.
# Note: LAC moved to Intuit Dome (Inglewood) in 2024-25; for 2023-24 games at
# Crypto.com Arena the error is ~8 miles. Neutral-site games (NBA Cup knockout
# rounds in Las Vegas, international games) are mapped to the listed home team.
ARENA_COORDS: dict[str, tuple[float, float]] = {
    "ATL": (33.7573, -84.3963),   # State Farm Arena
    "BOS": (42.3662, -71.0621),   # TD Garden
    "BKN": (40.6826, -73.9754),   # Barclays Center
    "CHA": (35.2251, -80.8392),   # Spectrum Center
    "CHI": (41.8807, -87.6742),   # United Center
    "CLE": (41.4965, -81.6882),   # Rocket Arena
    "DAL": (32.7905, -96.8103),   # American Airlines Center
    "DEN": (39.7487, -105.0077),  # Ball Arena
    "DET": (42.3410, -83.0550),   # Little Caesars Arena
    "GSW": (37.7680, -122.3877),  # Chase Center
    "HOU": (29.7508, -95.3621),   # Toyota Center
    "IND": (39.7640, -86.1555),   # Gainbridge Fieldhouse
    "LAC": (33.9450, -118.3410),  # Intuit Dome
    "LAL": (34.0430, -118.2673),  # Crypto.com Arena
    "MEM": (35.1382, -90.0506),   # FedExForum
    "MIA": (25.7814, -80.1870),   # Kaseya Center
    "MIL": (43.0451, -87.9172),   # Fiserv Forum
    "MIN": (44.9795, -93.2761),   # Target Center
    "NOP": (29.9490, -90.0821),   # Smoothie King Center
    "NYK": (40.7505, -73.9934),   # Madison Square Garden
    "OKC": (35.4634, -97.5151),   # Paycom Center
    "ORL": (28.5392, -81.3839),   # Kia Center
    "PHI": (39.9012, -75.1720),   # Xfinity Mobile Arena
    "PHX": (33.4457, -112.0712),  # PHX Arena
    "POR": (45.5316, -122.6668),  # Moda Center
    "SAC": (38.5802, -121.4997),  # Golden 1 Center
    "SAS": (29.4270, -98.4375),   # Frost Bank Center
    "TOR": (43.6435, -79.3791),   # Scotiabank Arena
    "UTA": (40.7683, -111.9011),  # Delta Center
    "WAS": (38.8981, -77.0209),   # Capital One Arena
}

_OPP_COLS = {"TEAM_ID": "OPP_TEAM_ID", "PTS": "OPP_PTS", "POSS": "OPP_POSS", "DREB": "OPP_DREB"}


def haversine_miles(lat1, lon1, lat2, lon2):
    """Great-circle distance in miles (vectorized over numpy arrays / scalars)."""
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(x, dtype="float64")) for x in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_MILES * np.arcsin(np.sqrt(a))


def _parse_matchup(matchup: pd.Series) -> tuple[pd.Series, pd.Series]:
    m = matchup.astype("string")
    is_home = m.str.contains(" vs. ", regex=False).astype("int64")
    opp = m.str.strip().str.split().str[-1].astype("string")
    return is_home, opp


def _games_in_window(dates: np.ndarray, window_days: int) -> np.ndarray:
    """For sorted dates, count games in [date - (window_days-1), date] inclusive.

    Uses only the current and earlier entries (searchsorted on the left edge),
    so later games can never affect an earlier row.
    """
    left = dates - np.timedelta64(window_days - 1, "D")
    start_idx = np.searchsorted(dates, left, side="left")
    return np.arange(len(dates)) - start_idx + 1


def add_schedule_fatigue_features(team_df: pd.DataFrame) -> pd.DataFrame:
    """Add home/away, rest, density, altitude, travel, and opponent-joined metrics.

    Expects standardized team game logs (see ``nba_loader.standardize_team_gamelog``),
    i.e. at least SEASON_ID, TEAM_ID, TEAM_ABBREVIATION, GAME_ID, GAME_DATE,
    MATCHUP, MIN, PTS, OREB, DREB, POSS. Returns a new frame sorted by
    (SEASON_ID, TEAM_ID, GAME_DATE, GAME_ID); the input is not modified.
    """
    df = team_df.copy()
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"]).astype("datetime64[ns]").dt.normalize()
    df = df.sort_values(["SEASON_ID", "TEAM_ID", "GAME_DATE", "GAME_ID"], kind="mergesort").reset_index(drop=True)

    # Home/away + opponent
    df["IS_HOME"], df["OPPONENT_ABBR"] = _parse_matchup(df["MATCHUP"])

    grp = df.groupby(["SEASON_ID", "TEAM_ID"], sort=False)

    # Rest days: days since previous game this season; opener -> 7
    prev_date = grp["GAME_DATE"].shift(1)
    rest = (df["GAME_DATE"] - prev_date).dt.days
    df["REST_DAYS"] = rest.fillna(FIRST_GAME_REST_DAYS).astype("int64")
    df["IS_B2B"] = (df["REST_DAYS"] == 1).astype("int64")

    # Schedule density (trailing windows, current game included)
    n3 = np.empty(len(df), dtype="int64")
    n4 = np.empty(len(df), dtype="int64")
    for idx in grp.indices.values():
        dates = df["GAME_DATE"].to_numpy()[idx]
        n3[idx] = _games_in_window(dates, 4)
        n4[idx] = _games_in_window(dates, 6)
    df["IS_3_IN_4"] = (n3 >= 3).astype("int64")
    df["IS_4_IN_6"] = (n4 >= 4).astype("int64")

    df["IS_ALTITUDE_AWAY"] = ((df["IS_HOME"] == 0) & df["OPPONENT_ABBR"].isin(ALTITUDE_TEAMS)).astype("int64")

    # Travel: arena of previous game -> arena of this game (opener -> 0)
    venue = df["TEAM_ABBREVIATION"].where(df["IS_HOME"] == 1, df["OPPONENT_ABBR"]).astype("string")
    unknown = sorted(set(venue.dropna()) - set(ARENA_COORDS))
    if unknown:
        logger.warning("No arena coordinates for %s; TRAVEL_MILES will be NaN there", unknown)
    lat = venue.map(lambda v: ARENA_COORDS.get(v, (np.nan, np.nan))[0]).astype("float64")
    lon = venue.map(lambda v: ARENA_COORDS.get(v, (np.nan, np.nan))[1]).astype("float64")
    prev_lat = lat.groupby([df["SEASON_ID"], df["TEAM_ID"]], sort=False).shift(1)
    prev_lon = lon.groupby([df["SEASON_ID"], df["TEAM_ID"]], sort=False).shift(1)
    miles = pd.Series(haversine_miles(prev_lat, prev_lon, lat, lon), index=df.index)
    is_opener = prev_date.isna()
    df["TRAVEL_MILES"] = miles.where(~is_opener, 0.0)

    # Opponent join on GAME_ID
    opp = df[["GAME_ID", *_OPP_COLS]].rename(columns=_OPP_COLS)
    pairs = df[["GAME_ID", "TEAM_ID"]].merge(opp, on="GAME_ID")
    pairs = pairs[pairs["TEAM_ID"] != pairs["OPP_TEAM_ID"]].drop_duplicates(["GAME_ID", "TEAM_ID"])
    # Left join: a game with only one side present keeps NaN opponent stats.
    merged = df.merge(pairs, on=["GAME_ID", "TEAM_ID"], how="left", validate="one_to_one")
    n_solo = int(merged["OPP_TEAM_ID"].isna().sum())
    if n_solo:
        logger.warning("%d team-game rows have no opponent row", n_solo)

    poss = merged["POSS"].astype("float64")
    opp_poss = merged["OPP_POSS"].astype("float64")
    team_min = merged["MIN"].astype("float64")
    merged["DRTG"] = 100 * merged["OPP_PTS"].astype("float64") / opp_poss.where(opp_poss != 0)
    merged["PACE"] = 48 * ((poss + opp_poss) / 2) / (team_min.where(team_min > 0) / 5)
    orb_den = merged["OREB"].astype("float64") + merged["OPP_DREB"].astype("float64")
    merged["ORB_PCT"] = merged["OREB"].astype("float64") / orb_den.where(orb_den != 0)

    merged["OPP_TEAM_ID"] = merged["OPP_TEAM_ID"].astype("Int64")
    return merged.sort_values(["SEASON_ID", "TEAM_ID", "GAME_DATE", "GAME_ID"], kind="mergesort") \
                 .reset_index(drop=True)


def build_featured_dataset(team_df: pd.DataFrame, out_path: Path | str) -> pd.DataFrame:
    """Apply :func:`add_schedule_fatigue_features` and write parquet to ``out_path``."""
    featured = add_schedule_fatigue_features(team_df)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    featured.to_parquet(out_path, index=False)
    logger.info("Wrote %d rows -> %s", len(featured), out_path)
    return featured
