"""ESPN public-endpoint adapter producing the standardized nba_loader schema.

Sources (no API key):
  * scoreboard: ``site.api.espn.com/.../nba/scoreboard?dates=YYYYMMDD``
  * box score:  ``site.api.espn.com/.../nba/summary?event={game_id}``

Output columns and dtypes match ``nba_loader.standardize_team_gamelog`` /
``standardize_player_gamelog`` exactly, followed by a few ESPN-only extras
(IS_NEUTRAL, IS_NBA_CUP, STARTER, DNP, ...). Differences from nba.com data:

  * ``GAME_ID`` is ESPN's event id, and ``PLAYER_ID`` is ESPN's athlete id.
  * ``TEAM_ID`` is mapped to the official NBA team id, so team rows line up
    with nba.com data.
  * ``GAME_DATE`` is the US/Eastern calendar date (the scoreboard query date).
  * The NBA Cup championship game is excluded, as on nba.com, because it does
    not count toward regular-season stats. Cup group, quarterfinal and
    semifinal games are kept and flagged.
  * DNP players are kept as rows with ``MIN == 0``, ``DNP == 1`` and zero
    counting stats, so per-36 rates are NaN. nba.com omits them; filter
    ``DNP == 0`` to match.

Caching (``data/raw/``, gitignored): per season, a schedule parquet plus team
and player game-log parquets. The cache is incremental: a re-run only fetches
dates that are not settled yet and completed games that are not cached yet.
Empty results are never written.
"""

from __future__ import annotations

import logging
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import requests

from nba_quant import RAW_DIR
from nba_quant.ingest import nba_loader as nl

logger = logging.getLogger(__name__)

BASE_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
SCOREBOARD_URL = f"{BASE_URL}/scoreboard"
SUMMARY_URL = f"{BASE_URL}/summary"
HEADERS = {"User-Agent": "nba-quant/0.1 (research)", "Accept": "application/json"}
TIMEOUT_S = 20
CHECKPOINT_EVERY = 50
REGULAR_SEASON_TYPE = 2
CUP_CHAMPIONSHIP_TYPE = "CC"

# ESPN abbreviations -> our canonical (nba.com) abbreviations
ESPN_ABBR_MAP: dict[str, str] = {
    "GS": "GSW", "NO": "NOP", "NY": "NYK", "SA": "SAS", "UTAH": "UTA",
    "WSH": "WAS", "PHO": "PHX", "BRK": "BKN", "BK": "BKN", "CHO": "CHA",
}

NBA_TEAM_IDS: dict[str, int] = {
    "ATL": 1610612737, "BOS": 1610612738, "BKN": 1610612751, "CHA": 1610612766,
    "CHI": 1610612741, "CLE": 1610612739, "DAL": 1610612742, "DEN": 1610612743,
    "DET": 1610612765, "GSW": 1610612744, "HOU": 1610612745, "IND": 1610612754,
    "LAC": 1610612746, "LAL": 1610612747, "MEM": 1610612763, "MIA": 1610612748,
    "MIL": 1610612749, "MIN": 1610612750, "NOP": 1610612740, "NYK": 1610612752,
    "OKC": 1610612760, "ORL": 1610612753, "PHI": 1610612755, "PHX": 1610612756,
    "POR": 1610612757, "SAC": 1610612758, "SAS": 1610612759, "TOR": 1610612761,
    "UTA": 1610612762, "WAS": 1610612764,
}

TEAM_EXTRAS = ["IS_NEUTRAL", "IS_NBA_CUP", "ESPN_TEAM_ID", "SOURCE"]
PLAYER_EXTRAS = ["SEASON_ID", "STARTER", "DNP", "DNP_REASON", "SOURCE"]
_SCHEDULE_COLS = ["GAME_ID", "GAME_DATE", "SEASON_YEAR", "SEASON_TYPE", "COMP_TYPE",
                  "COMPLETED", "IS_NEUTRAL", "IS_NBA_CUP", "HOME", "AWAY"]


def normalize_abbr(abbr: str) -> str:
    a = str(abbr).strip().upper()
    return ESPN_ABBR_MAP.get(a, a)


def season_to_espn_year(season: str) -> int:
    """'2025-26' -> 2026 (ESPN labels a season by its ending year)."""
    return int(season[:4]) + 1


def season_id(season: str) -> str:
    """'2025-26' -> '22025' (nba.com Regular Season SEASON_ID)."""
    return f"2{season[:4]}"


def season_dates(season: str, today: date | None = None) -> list[date]:
    """Calendar window Oct 1 .. Apr 30 for the season, truncated at ``today``."""
    start = date(int(season[:4]), 10, 1)
    end = date(int(season[:4]) + 1, 4, 30)
    today = today or datetime.now(timezone.utc).date()
    end = min(end, today)
    return [start + timedelta(days=i) for i in range((end - start).days + 1)]


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

class EspnClient:
    """Polite JSON client: jittered delay + exponential-backoff retries."""

    def __init__(self, session: requests.Session | None = None,
                 sleep_fn: Callable[[float], None] = time.sleep):
        self.session = session or requests.Session()
        self.session.headers.update(HEADERS)
        self.sleep_fn = sleep_fn

    def get_json(self, url: str, params: dict[str, Any]) -> dict:
        def once() -> dict:
            resp = self.session.get(url, params=params, timeout=TIMEOUT_S)
            if resp.status_code in nl.RETRYABLE_STATUS:
                raise nl.RetryableNBAError(f"HTTP {resp.status_code} for {url} {params}")
            resp.raise_for_status()
            return resp.json()

        nl.polite_sleep(sleep_fn=self.sleep_fn)
        return nl.call_with_retry(once, sleep_fn=self.sleep_fn)

    def scoreboard(self, day: date) -> dict:
        return self.get_json(SCOREBOARD_URL, {"dates": day.strftime("%Y%m%d")})

    def summary(self, game_id: str) -> dict:
        return self.get_json(SUMMARY_URL, {"event": game_id})


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def parse_scoreboard(payload: dict, day: date) -> pd.DataFrame:
    """One row per event on the scoreboard (all season types)."""
    rows = []
    for ev in payload.get("events", []) or []:
        comp = (ev.get("competitions") or [{}])[0]
        # All-Star / TBD placeholder entries can lack a team abbreviation
        sides = {c.get("homeAway"): normalize_abbr((c.get("team") or {}).get("abbreviation") or "")
                 for c in comp.get("competitors", [])}
        notes = " ".join(n.get("headline", "") for n in comp.get("notes", []) or [])
        rows.append({
            "GAME_ID": str(ev["id"]),
            "GAME_DATE": pd.Timestamp(day),
            "SEASON_YEAR": int(ev.get("season", {}).get("year", 0)),
            "SEASON_TYPE": int(ev.get("season", {}).get("type", 0)),
            "COMP_TYPE": str((comp.get("type") or {}).get("abbreviation", "")),
            "COMPLETED": bool(comp.get("status", ev.get("status", {})).get("type", {}).get("completed", False)),
            "IS_NEUTRAL": int(bool(comp.get("neutralSite", False))),
            "IS_NBA_CUP": int("NBA CUP" in notes.upper()),
            "HOME": sides.get("home"),
            "AWAY": sides.get("away"),
        })
    df = pd.DataFrame(rows, columns=_SCHEDULE_COLS)
    return df.astype({"GAME_ID": "string", "GAME_DATE": "datetime64[ns]", "SEASON_YEAR": "int64",
                      "SEASON_TYPE": "int64", "COMP_TYPE": "string", "COMPLETED": "bool",
                      "IS_NEUTRAL": "int64", "IS_NBA_CUP": "int64", "HOME": "string", "AWAY": "string"})


def regular_season_games(schedule: pd.DataFrame, espn_year: int) -> pd.DataFrame:
    """Regular-season games of the given ESPN season between two NBA franchises,
    minus the Cup championship (drops All-Star / exhibition / placeholder entries)."""
    mask = ((schedule["SEASON_YEAR"] == espn_year)
            & (schedule["SEASON_TYPE"] == REGULAR_SEASON_TYPE)
            & (schedule["COMP_TYPE"] != CUP_CHAMPIONSHIP_TYPE)
            & schedule["HOME"].isin(NBA_TEAM_IDS)
            & schedule["AWAY"].isin(NBA_TEAM_IDS))
    return schedule[mask.fillna(False).astype(bool)]


def _num(value: Any) -> float:
    if value is None:
        return np.nan
    s = str(value).strip().replace("+", "")
    if s in ("", "--", "-"):
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def _made_att(value: Any) -> tuple[float, float]:
    s = str(value or "").strip()
    if "-" not in s:
        return np.nan, np.nan
    made, att = s.split("-", 1)
    return _num(made), _num(att)


def _minutes(value: Any) -> float:
    """ESPN minutes: '36', '36:12' (mm:ss) or '--' for DNP."""
    s = str(value or "").strip()
    if ":" in s:
        mm, ss = s.split(":", 1)
        return _num(mm) + _num(ss) / 60.0
    m = _num(s)
    return 0.0 if np.isnan(m) else m


def _team_stat_map(team_block: dict) -> dict[str, str]:
    return {s.get("name"): s.get("displayValue") for s in team_block.get("statistics", [])}


def parse_summary(payload: dict, game: dict) -> tuple[list[dict], list[dict]]:
    """Return (team_rows, player_rows) in raw LeagueGameLog-like shape.

    ``game`` is a schedule row (GAME_ID, GAME_DATE, IS_NEUTRAL, IS_NBA_CUP).
    Team MIN is 240 plus 25 per overtime period, as on nba.com. Team TOV is
    ESPN's ``totalTurnovers`` (player plus team turnovers), matching nba.com.
    """
    header = payload["header"]["competitions"][0]
    espn_year = int(payload["header"]["season"]["year"])
    sid = f"2{espn_year - 1}"
    gid = str(game["GAME_ID"])
    gdate = pd.Timestamp(game["GAME_DATE"])

    competitors = {}
    for c in header["competitors"]:
        abbr = normalize_abbr(c["team"]["abbreviation"])
        competitors[str(c["team"]["id"])] = {
            "abbr": abbr, "home": c.get("homeAway") == "home", "pts": _num(c.get("score")),
            "periods": len(c.get("linescores") or []), "espn_id": int(c["team"]["id"]),
        }
    if len(competitors) != 2:
        raise ValueError(f"Game {gid}: expected 2 competitors, got {len(competitors)}")
    periods = max([v["periods"] for v in competitors.values()] + [4])
    team_min = 240.0 + 25.0 * (periods - 4)

    by_team = {str(t["team"]["id"]): t for t in payload["boxscore"]["teams"]}
    team_rows = []
    for tid, me in competitors.items():
        opp = next(v for k, v in competitors.items() if k != tid)
        stats = _team_stat_map(by_team[tid])
        fgm, fga = _made_att(stats.get("fieldGoalsMade-fieldGoalsAttempted"))
        fg3m, fg3a = _made_att(stats.get("threePointFieldGoalsMade-threePointFieldGoalsAttempted"))
        ftm, fta = _made_att(stats.get("freeThrowsMade-freeThrowsAttempted"))
        tov = _num(stats.get("totalTurnovers"))
        if np.isnan(tov):
            tov = _num(stats.get("turnovers"))
        pts, opp_pts = me["pts"], opp["pts"]
        sep = "vs." if me["home"] else "@"
        team_rows.append({
            "SEASON_ID": sid, "TEAM_ID": NBA_TEAM_IDS.get(me["abbr"]), "TEAM_ABBREVIATION": me["abbr"],
            "GAME_ID": gid, "GAME_DATE": gdate, "MATCHUP": f"{me['abbr']} {sep} {opp['abbr']}",
            "WL": "W" if pts > opp_pts else "L", "MIN": team_min, "PTS": pts,
            "FGM": fgm, "FGA": fga, "FG_PCT": fgm / fga if fga else np.nan,
            "FG3M": fg3m, "FG3A": fg3a, "FG3_PCT": fg3m / fg3a if fg3a else np.nan,
            "FTM": ftm, "FTA": fta, "FT_PCT": ftm / fta if fta else np.nan,
            "OREB": _num(stats.get("offensiveRebounds")), "DREB": _num(stats.get("defensiveRebounds")),
            "REB": _num(stats.get("totalRebounds")), "AST": _num(stats.get("assists")),
            "STL": _num(stats.get("steals")), "BLK": _num(stats.get("blocks")), "TOV": tov,
            "PF": _num(stats.get("fouls")), "PLUS_MINUS": pts - opp_pts,
            "IS_NEUTRAL": int(game.get("IS_NEUTRAL", 0)), "IS_NBA_CUP": int(game.get("IS_NBA_CUP", 0)),
            "ESPN_TEAM_ID": me["espn_id"], "SOURCE": "espn",
        })

    player_rows = []
    for block in payload["boxscore"].get("players", []):
        tid = str(block["team"]["id"])
        me = competitors[tid]
        opp = next(v for k, v in competitors.items() if k != tid)
        sep = "vs." if me["home"] else "@"
        for table in block.get("statistics", []):
            keys = table.get("keys") or []
            for ath in table.get("athletes", []):
                if "id" not in (ath.get("athlete") or {}):
                    # ESPN occasionally lists an id-less DNP stub (no stats); nothing to keep
                    logger.debug("Game %s: skipping athlete without id: %s", gid, ath.get("athlete"))
                    continue
                vals = dict(zip(keys, ath.get("stats") or []))
                dnp = bool(ath.get("didNotPlay")) or not vals
                fgm, fga = _made_att(vals.get("fieldGoalsMade-fieldGoalsAttempted"))
                fg3m, fg3a = _made_att(vals.get("threePointFieldGoalsMade-threePointFieldGoalsAttempted"))
                _, fta = _made_att(vals.get("freeThrowsMade-freeThrowsAttempted"))
                row = {
                    "SEASON_ID": sid,
                    "PLAYER_ID": int(ath["athlete"]["id"]), "PLAYER_NAME": ath["athlete"].get("displayName"),
                    "TEAM_ID": NBA_TEAM_IDS.get(me["abbr"]), "TEAM_ABBREVIATION": me["abbr"],
                    "GAME_ID": gid, "GAME_DATE": gdate, "MATCHUP": f"{me['abbr']} {sep} {opp['abbr']}",
                    "MIN": 0.0 if dnp else _minutes(vals.get("minutes")),
                    "PTS": _num(vals.get("points")), "REB": _num(vals.get("rebounds")),
                    "AST": _num(vals.get("assists")), "FG3M": fg3m, "FG3A": fg3a, "FGA": fga, "FTA": fta,
                    "TOV": _num(vals.get("turnovers")), "PLUS_MINUS": _num(vals.get("plusMinus")),
                    "STARTER": int(bool(ath.get("starter"))), "DNP": int(dnp),
                    "DNP_REASON": (ath.get("reason") or None) if dnp else None, "SOURCE": "espn",
                }
                if dnp:
                    for col in ("PTS", "REB", "AST", "FG3M", "FG3A", "FGA", "FTA", "TOV", "PLUS_MINUS"):
                        row[col] = 0.0
                player_rows.append(row)
    return team_rows, player_rows


# ---------------------------------------------------------------------------
# Standardization (delegates to nba_loader for exact schema parity)
# ---------------------------------------------------------------------------

def _with_extras(std: pd.DataFrame, raw: pd.DataFrame, key: list[str], extras: list[str],
                 sort: list[str]) -> pd.DataFrame:
    if raw.empty:
        out = std.copy()
        for c in extras:
            if c not in out.columns:
                out[c] = pd.Series(dtype="object")
        return out
    ext = raw[key + [c for c in extras if c not in std.columns]].copy()
    ext["GAME_ID"] = ext["GAME_ID"].astype("string")
    for k in key:
        if k != "GAME_ID":
            ext[k] = pd.to_numeric(ext[k]).astype("Int64")
    out = std.merge(ext, on=key, how="left", validate="one_to_one")
    for c in ("IS_NEUTRAL", "IS_NBA_CUP", "STARTER", "DNP"):
        if c in out.columns:
            out[c] = out[c].astype("int64")
    for c in ("SOURCE", "DNP_REASON"):
        if c in out.columns:
            out[c] = out[c].astype("string")
    if "ESPN_TEAM_ID" in out.columns:
        out["ESPN_TEAM_ID"] = out["ESPN_TEAM_ID"].astype("Int64")
    return out.sort_values(sort, kind="mergesort").reset_index(drop=True)


def standardize_espn_team(raw: pd.DataFrame) -> pd.DataFrame:
    raw = raw if raw is not None else pd.DataFrame()
    std = nl.standardize_team_gamelog(raw if not raw.empty else None)
    return _with_extras(std, raw, ["GAME_ID", "TEAM_ID"], TEAM_EXTRAS, ["GAME_DATE", "GAME_ID", "TEAM_ID"])


def standardize_espn_player(raw: pd.DataFrame) -> pd.DataFrame:
    raw = raw if raw is not None else pd.DataFrame()
    std = nl.standardize_player_gamelog(raw if not raw.empty else None)
    out = _with_extras(std, raw, ["GAME_ID", "PLAYER_ID"], PLAYER_EXTRAS,
                       ["GAME_DATE", "GAME_ID", "PLAYER_ID"])
    if "SEASON_ID" in out.columns:
        out["SEASON_ID"] = out["SEASON_ID"].astype("string")
    return out


# ---------------------------------------------------------------------------
# Cached, incremental season loader
# ---------------------------------------------------------------------------

def _paths(season: str, raw_dir: Path) -> dict[str, Path]:
    raw_dir = Path(raw_dir)
    return {k: raw_dir / f"espn_{k}_{season}.parquet" for k in ("schedule", "team_gamelogs", "player_gamelogs")}


def _read(path: Path, force: bool) -> pd.DataFrame:
    if path.exists() and not force:
        return pd.read_parquet(path)
    return pd.DataFrame()


def _write(df: pd.DataFrame, path: Path) -> None:
    if df.empty:
        return  # never cache empty results
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def load_espn_schedule(season: str, *, client: EspnClient, raw_dir: Path = RAW_DIR,
                       force_refresh: bool = False, today: date | None = None) -> pd.DataFrame:
    """Scan scoreboards for the season window; settled dates come from cache.

    A date counts as settled once it is at least 2 days old and every event on it
    is completed. Dates with no events are re-scanned (they are never cached).
    """
    path = _paths(season, raw_dir)["schedule"]
    cached = _read(path, force_refresh)
    today = today or datetime.now(timezone.utc).date()
    settled: set[date] = set()
    if not cached.empty:
        cached["GAME_DATE"] = pd.to_datetime(cached["GAME_DATE"])
        by_day = cached.groupby(cached["GAME_DATE"].dt.date)["COMPLETED"].all()
        settled = {d for d, done in by_day.items() if done and d <= today - timedelta(days=2)}
        cached = cached[cached["GAME_DATE"].dt.date.isin(settled)]

    fresh = []
    todo = [d for d in season_dates(season, today) if d not in settled]
    logger.info("ESPN %s schedule: %d dates cached, %d to scan", season, len(settled), len(todo))
    for day in todo:
        try:
            fresh.append(parse_scoreboard(client.scoreboard(day), day))
        except Exception as exc:  # one bad day must not sink the season; it is re-scanned next run
            logger.error("ESPN scoreboard %s failed: %s", day, exc)
    frames = [f for f in [cached, *fresh] if not f.empty]
    sched = pd.concat(frames, ignore_index=True) if frames else parse_scoreboard({}, today)
    sched = sched.drop_duplicates("GAME_ID", keep="last").sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)
    _write(sched, path)
    return sched


UPCOMING_DAYS = 14


def season_for_date(day: date) -> str:
    """NBA season label for a calendar date: Aug..Dec -> 'YYYY-YY+1', Jan..Jul -> 'YYYY-1-YY'."""
    y = day.year if day.month >= 8 else day.year - 1
    return f"{y}-{(y + 1) % 100:02d}"


def refresh_upcoming_schedule(*, client: EspnClient | None = None, raw_dir: Path = RAW_DIR,
                              today: date | None = None, days: int = UPCOMING_DAYS) -> pd.DataFrame:
    """Scan ESPN scoreboards for ``today`` .. ``today + days - 1`` and merge the events into the
    cached season schedule parquet(s), so newly published games (NBA Cup knockout rounds,
    rescheduled games) are picked up. Fresh rows replace cached ones with the same GAME_ID.
    A failed day is logged and skipped. Returns the fetched upcoming rows."""
    client = client or EspnClient()
    today = today or datetime.now(timezone.utc).date()
    fresh = []
    for i in range(days):
        day = today + timedelta(days=i)
        try:
            fresh.append(parse_scoreboard(client.scoreboard(day), day))
        except Exception as exc:  # noqa: BLE001 - one bad day must not sink the refresh
            logger.error("ESPN scoreboard %s failed: %s", day, exc)
    fresh = [f for f in fresh if not f.empty]
    if not fresh:
        logger.warning("ESPN upcoming-schedule refresh found no games for %s + %d days", today, days)
        return parse_scoreboard({}, today)
    up = pd.concat(fresh, ignore_index=True)
    seasons = up["GAME_DATE"].dt.date.map(season_for_date)
    for season, rows in up.groupby(seasons):
        path = _paths(season, raw_dir)["schedule"]
        cached = _read(path, force=False)
        if not cached.empty:
            cached = cached.astype(rows.dtypes.to_dict())
        merged = pd.concat([f for f in (cached, rows) if not f.empty], ignore_index=True)
        merged = merged.drop_duplicates("GAME_ID", keep="last").sort_values(["GAME_DATE", "GAME_ID"])             .reset_index(drop=True)
        _write(merged, path)
        logger.info("ESPN %s schedule: merged %d upcoming game(s) through %s", season, len(rows),
                    rows["GAME_DATE"].max().date())
    return up.reset_index(drop=True)


def load_espn_season(season: str, *, raw_dir: Path = RAW_DIR, force_refresh: bool = False,
                     client: EspnClient | None = None, today: date | None = None,
                     max_games: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(team_df, player_df) for one Regular Season, standardized, using the incremental cache."""
    client = client or EspnClient()
    paths = _paths(season, raw_dir)
    sched = load_espn_schedule(season, client=client, raw_dir=raw_dir,
                               force_refresh=force_refresh, today=today)
    games = regular_season_games(sched, season_to_espn_year(season))
    games = games[games["COMPLETED"].astype(bool)]

    team_raw = _read(paths["team_gamelogs"], force_refresh)
    player_raw = _read(paths["player_gamelogs"], force_refresh)
    have = set(team_raw["GAME_ID"].astype(str)) if not team_raw.empty else set()
    todo = games[~games["GAME_ID"].astype(str).isin(have)]
    if max_games is not None:
        todo = todo.head(max_games)
    logger.info("ESPN %s: %d completed regular-season games, %d cached, %d to fetch",
                season, len(games), len(have), len(todo))

    new_t: list[dict] = []
    new_p: list[dict] = []

    def flush() -> None:
        nonlocal team_raw, player_raw, new_t, new_p
        if new_t:
            team_raw = pd.concat([team_raw, pd.DataFrame(new_t)], ignore_index=True)
            player_raw = pd.concat([player_raw, pd.DataFrame(new_p)], ignore_index=True)
            _write(team_raw, paths["team_gamelogs"])
            _write(player_raw, paths["player_gamelogs"])
            new_t, new_p = [], []

    for i, game in enumerate(todo.to_dict("records"), 1):
        try:
            t_rows, p_rows = parse_summary(client.summary(game["GAME_ID"]), game)
        except Exception as exc:  # skip a bad game, keep going, report it
            logger.error("ESPN game %s (%s) failed: %s", game["GAME_ID"], game["GAME_DATE"], exc)
            continue
        new_t += t_rows
        new_p += p_rows
        if i % CHECKPOINT_EVERY == 0:
            flush()
            logger.info("ESPN %s: %d/%d games fetched", season, i, len(todo))
    flush()

    if not team_raw.empty:
        team_raw = team_raw[team_raw["GAME_ID"].astype(str).isin(set(games["GAME_ID"].astype(str)))]
        player_raw = player_raw[player_raw["GAME_ID"].astype(str).isin(set(team_raw["GAME_ID"].astype(str)))]
    return standardize_espn_team(team_raw), standardize_espn_player(player_raw)


def load_espn_seasons(seasons: list[str], **kwargs) -> tuple[pd.DataFrame, pd.DataFrame]:
    teams, players = [], []
    for season in seasons:
        try:
            t, p = load_espn_season(season, **kwargs)
        except Exception as exc:
            logger.error("ESPN season %s failed: %s", season, exc)
            continue
        if not t.empty:
            teams.append(t)
            players.append(p)
    team = pd.concat(teams, ignore_index=True) if teams else standardize_espn_team(pd.DataFrame())
    player = pd.concat(players, ignore_index=True) if players else standardize_espn_player(pd.DataFrame())
    return team, player
