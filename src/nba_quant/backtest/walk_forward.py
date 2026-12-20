"""Expanding-window walk-forward backtest for the team and player prop models.

At each refit date R the models are trained only on games dated before R and
then score every eligible game in [R, R + refit_every_days). A game is
eligible once both teams have played ``warmup_games`` games in the current
season; player props additionally need ``min_player_games`` prior games.

No sportsbook lines are in the dataset, so cover / total / prop probabilities
are scored against model-agnostic *candidate lines*:

* spread: fixed home lines -12.5 ... +12.5 (step 2.5)
* total: league-average total from earlier dates (rounded to .5) +/- 0, 5, 10, 15
* props: the player's own last-10 average (floor + 0.5) plus a fixed grid per stat

    python -m nba_quant.backtest.walk_forward
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from nba_quant import PROCESSED_DIR
from nba_quant.models import MODELS_DIR, OUTPUTS_DIR
from nba_quant.models.prop_model import PROP_STATS, PropModel, build_player_features
from nba_quant.models.team_model import TeamModel, build_game_frame, build_team_pregame_features

logger = logging.getLogger(__name__)

SPREAD_LINES = np.arange(-12.5, 12.6, 2.5)
TOTAL_OFFSETS = np.array([-15, -10, -5, 0, 5, 10, 15], dtype="float64")
PROP_GRID = {
    "PTS": [9.5, 14.5, 19.5, 24.5, 29.5],
    "REB": [3.5, 5.5, 7.5, 9.5],
    "AST": [1.5, 3.5, 5.5, 7.5],
    "FG3M": [0.5, 1.5, 2.5, 3.5],
    "PRA": [14.5, 19.5, 24.5, 29.5, 34.5, 39.5],
    "PR": [11.5, 16.5, 21.5, 26.5, 31.5],
    "PA": [11.5, 16.5, 21.5, 26.5, 31.5],
    "RA": [4.5, 7.5, 10.5, 13.5],
}
CANDIDATE_LINE_NOTE = (
    "No sportsbook lines exist in the dataset. Cover, total and prop probabilities are scored "
    "against model-agnostic candidate lines (fixed spread grid; prior-date league-average total "
    "+/- offsets; player last-10 average and fixed prop grids), so these calibration numbers say "
    "nothing about edge versus a market."
)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def _season_label(season_id: str) -> str:
    y = int(str(season_id)[-4:])
    return f"{y}-{str(y + 1)[-2:]}"


def brier(p, y) -> float:
    p, y = np.asarray(p, float), np.asarray(y, float)
    return float(np.mean((p - y) ** 2))


def log_loss(p, y, eps: float = 1e-6) -> float:
    p, y = np.clip(np.asarray(p, float), eps, 1 - eps), np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def calibration_table(p, y, n_bins: int = 10) -> list[dict]:
    p, y = np.asarray(p, float), np.asarray(y, float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        if m.any():
            rows.append({"bucket": f"{edges[b]:.1f}-{edges[b + 1]:.1f}", "n": int(m.sum()),
                         "mean_pred": round(float(p[m].mean()), 4), "obs_rate": round(float(y[m].mean()), 4)})
    return rows


def expected_calibration_error(p, y, n_bins: int = 10) -> float:
    tbl = calibration_table(p, y, n_bins)
    n = sum(r["n"] for r in tbl)
    return float(sum(r["n"] * abs(r["mean_pred"] - r["obs_rate"]) for r in tbl) / max(n, 1))


def _prob_block(p, y) -> dict:
    return {"n": int(len(p)), "brier": round(brier(p, y), 5), "log_loss": round(log_loss(p, y), 5),
            "ece": round(expected_calibration_error(p, y), 5), "calibration": calibration_table(p, y)}


def _mae(a, b) -> float:
    return round(float(np.mean(np.abs(np.asarray(a, float) - np.asarray(b, float)))), 4)


# --------------------------------------------------------------------------- #
# Walk-forward
# --------------------------------------------------------------------------- #
def _refit_dates(dates: pd.Series, every_days: int) -> list[pd.Timestamp]:
    uniq = sorted(pd.to_datetime(dates.unique()))
    out, nxt = [], None
    for d in uniq:
        if nxt is None or d >= nxt:
            out.append(d)
            nxt = d + pd.Timedelta(days=every_days)
    return out


def _prior_date_game_mean(games: pd.DataFrame, col: str) -> pd.Series:
    daily = games.groupby("GAME_DATE")[col].agg(["sum", "count"]).sort_index()
    cum = daily.cumsum().shift(1)
    return games["GAME_DATE"].map(cum["sum"] / cum["count"])


def _prop_rows(feats: pd.DataFrame, proj: pd.DataFrame, sims: dict, model: PropModel) -> pd.DataFrame:
    out = []
    base = feats[["GAME_ID", "GAME_DATE", "SEASON_ID", "PLAYER_ID", "PLAYER_NAME", "TEAM_ABBREVIATION",
                  "STARTER", "MIN"]].reset_index(drop=True)
    base["PROJ_MIN"] = proj["PROJ_MIN"].to_numpy()
    for stat in PROP_STATS:
        actual = feats[stat].to_numpy("float64")
        line_sets = [("recent_avg", np.floor(feats[f"AVG10_{stat}"].to_numpy("float64")) + 0.5)]
        line_sets += [("grid", np.full(len(feats), ln)) for ln in PROP_GRID[stat]]
        for line_type, lines in line_sets:
            po, pu = model.over_under(sims, stat, lines)
            df = base.copy()
            df["STAT"], df["LINE_TYPE"], df["LINE"] = stat, line_type, lines
            df["PROJ"], df["SIM_MEAN"] = proj[f"PROJ_{stat}"].to_numpy(), sims[stat].mean(axis=1)
            df["AVG10"] = feats[f"AVG10_{stat}"].to_numpy("float64")
            df["P_OVER"], df["P_UNDER"], df["ACTUAL"] = po, pu, actual
            df["HIT_OVER"] = (actual > lines).astype(int)
            out.append(df[np.isfinite(lines)])
    return pd.concat(out, ignore_index=True)


def run_walk_forward(team_df: pd.DataFrame, player_df: pd.DataFrame | None = None, *,
                     warmup_games: int = 15, min_player_games: int = 5, refit_every_days: int = 14,
                     n_sims: int = 10_000, seed: int = 0, include_props: bool = True,
                     max_refits: int | None = None, verbose: bool = True) -> dict:
    """Return {'summary': dict, 'team_predictions': DataFrame, 'prop_predictions': DataFrame | None}."""
    t0 = time.time()
    team_feats = build_team_pregame_features(team_df)
    games = build_game_frame(team_df, team_feats=team_feats).copy()
    games["LG_TOTAL_PRE"] = _prior_date_game_mean(games, "TOTAL_PTS")
    eligible = games[games["MIN_SEASON_GP"] >= warmup_games]
    if eligible.empty:
        raise ValueError("No games pass the warm-up filter")
    all_refits = _refit_dates(eligible["GAME_DATE"], refit_every_days)
    refits = all_refits if max_refits is None else all_refits[:max_refits]

    pfeats = None
    if include_props and player_df is not None:
        pfeats = build_player_features(player_df, team_feats=team_feats)
        pfeats = pfeats.merge(games[["GAME_ID", "MIN_SEASON_GP"]], on="GAME_ID", how="left")

    team_out, prop_out = [], []
    for i, r in enumerate(refits):
        end = all_refits[i + 1] if i + 1 < len(all_refits) else pd.Timestamp.max
        block = eligible[(eligible["GAME_DATE"] >= r) & (eligible["GAME_DATE"] < end)]
        if block.empty:
            continue
        tm = TeamModel(seed=seed).fit(games[games["GAME_DATE"] < r])
        pred = tm.predict(block)
        res = block[["GAME_ID", "GAME_DATE", "SEASON_ID", "H_TEAM_ABBREVIATION", "A_TEAM_ABBREVIATION",
                     "IS_NEUTRAL", "PACE", "HOME_PTS", "AWAY_PTS", "SPREAD_MARGIN", "TOTAL_PTS", "HOME_WIN",
                     "POSS_SPREAD", "POSS_TOTAL", "LG_TOTAL_PRE"]].join(pred)
        res["REFIT_DATE"], res["TRAIN_GAMES"] = r, tm.n_train
        res["SIGMA_SPREAD"], res["SIGMA_TOTAL"] = tm.sigma["SPREAD_MARGIN"], tm.sigma["TOTAL_PTS"]
        for ln in SPREAD_LINES:
            res[f"P_COVER_HOME_{ln:+.1f}"] = tm.cover_prob(res["PRED_SPREAD_MARGIN"], ln)
        base_total = np.round(res["LG_TOTAL_PRE"].to_numpy() * 2) / 2
        base_total = np.where(np.isclose(base_total % 1, 0), base_total + 0.5, base_total)
        for off in TOTAL_OFFSETS:
            res[f"TOTAL_LINE_{off:+.0f}"] = base_total + off
            res[f"P_OVER_{off:+.0f}"] = tm.over_prob(res["PRED_TOTAL_PTS"], base_total + off)
        team_out.append(res)

        msg = f"refit {i + 1}/{len(refits)} {r.date()} train={tm.n_train} scored={len(block)}"
        if pfeats is not None:
            ptrain = pfeats[pfeats["GAME_DATE"] < r]
            pm = PropModel(seed=seed).fit(ptrain)
            pblock = pfeats[(pfeats["GAME_DATE"] >= r) & (pfeats["GAME_DATE"] < end)
                            & (pfeats["MIN_SEASON_GP"] >= warmup_games)
                            & (pfeats["GP_PLAYER"] >= min_player_games)]
            for d, day in pblock.groupby("GAME_DATE", sort=True):
                day = day.reset_index(drop=True)
                proj = pm.project(day)
                sims = pm.simulate(day, n_sims=n_sims, seed=seed + int(pd.Timestamp(d).toordinal()), proj=proj)
                prop_out.append(_prop_rows(day, proj, sims, pm))
            msg += f" props={len(pblock)}"
        if verbose:
            print(f"{msg} ({time.time() - t0:.0f}s)", flush=True)

    team_preds = pd.concat(team_out, ignore_index=True)
    prop_preds = pd.concat(prop_out, ignore_index=True) if prop_out else None
    summary = summarize(team_preds, prop_preds, warmup_games=warmup_games, min_player_games=min_player_games,
                        refit_every_days=refit_every_days, n_sims=n_sims, seed=seed, n_refits=len(refits))
    summary["runtime_seconds"] = round(time.time() - t0, 1)
    return {"summary": summary, "team_predictions": team_preds, "prop_predictions": prop_preds}


def summarize(tp: pd.DataFrame, pp: pd.DataFrame | None, **config) -> dict:
    by_season = {_season_label(s): int(n) for s, n in tp.groupby("SEASON_ID").size().items()}
    # Naive baselines use only information available before each game.
    prior_margin = tp["SPREAD_MARGIN"].expanding().mean().shift(1).fillna(0)
    prior_hw = tp["HOME_WIN"].expanding().mean().shift(1).fillna(0.5)
    team = {
        "n_games": int(len(tp)), "games_by_season": by_season,
        "date_range": [str(tp["GAME_DATE"].min().date()), str(tp["GAME_DATE"].max().date())],
        "spread_mae": _mae(tp["PRED_SPREAD_MARGIN"], tp["SPREAD_MARGIN"]),
        "spread_rmse": round(float(np.sqrt(np.mean((tp["PRED_SPREAD_MARGIN"] - tp["SPREAD_MARGIN"]) ** 2))), 4),
        "total_mae": _mae(tp["PRED_TOTAL_PTS"], tp["TOTAL_PTS"]),
        "pace_mae": _mae(tp["PRED_PACE"], tp["PACE"]),
        "home_pts_mae": _mae(tp["PRED_HOME_PTS"], tp["HOME_PTS"]),
        "away_pts_mae": _mae(tp["PRED_AWAY_PTS"], tp["AWAY_PTS"]),
        "winner_accuracy": round(float(np.mean((tp["P_HOME_WIN"] > 0.5) == (tp["HOME_WIN"] == 1))), 4),
        "win_prob": _prob_block(tp["P_HOME_WIN"], tp["HOME_WIN"]),
        "baselines": {
            "spread_mae_prior_mean_margin": _mae(prior_margin, tp["SPREAD_MARGIN"]),
            "spread_mae_possession_formula": _mae(tp["POSS_SPREAD"], tp["SPREAD_MARGIN"]),
            "total_mae_prior_league_total": _mae(tp["LG_TOTAL_PRE"], tp["TOTAL_PTS"]),
            "total_mae_possession_formula": _mae(tp["POSS_TOTAL"], tp["TOTAL_PTS"]),
            "winner_accuracy_always_home": round(float(tp["HOME_WIN"].mean()), 4),
            "brier_prior_home_rate": round(brier(prior_hw, tp["HOME_WIN"]), 5),
        },
        "by_season": {
            _season_label(s): {"n": int(len(g)), "spread_mae": _mae(g["PRED_SPREAD_MARGIN"], g["SPREAD_MARGIN"]),
                               "total_mae": _mae(g["PRED_TOTAL_PTS"], g["TOTAL_PTS"]),
                               "winner_accuracy": round(float(np.mean((g["P_HOME_WIN"] > .5) == (g["HOME_WIN"] == 1))), 4),
                               "brier": round(brier(g["P_HOME_WIN"], g["HOME_WIN"]), 5)}
            for s, g in tp.groupby("SEASON_ID")},
    }
    cover_p, cover_y, over_p, over_y = [], [], [], []
    for ln in SPREAD_LINES:
        y = tp["SPREAD_MARGIN"] + ln
        keep = y != 0
        cover_p.append(tp.loc[keep, f"P_COVER_HOME_{ln:+.1f}"]); cover_y.append((y[keep] > 0).astype(int))
    for off in TOTAL_OFFSETS:
        lines = tp[f"TOTAL_LINE_{off:+.0f}"]
        keep = tp["TOTAL_PTS"] != lines
        over_p.append(tp.loc[keep, f"P_OVER_{off:+.0f}"]); over_y.append((tp.loc[keep, "TOTAL_PTS"] > lines[keep]).astype(int))
    team["spread_cover_candidate_lines"] = {"lines": SPREAD_LINES.tolist(),
                                            **_prob_block(pd.concat(cover_p), pd.concat(cover_y))}
    team["total_over_candidate_lines"] = {"offsets_from_league_avg": TOTAL_OFFSETS.tolist(),
                                          **_prob_block(pd.concat(over_p), pd.concat(over_y))}

    summary = {"config": config, "note": CANDIDATE_LINE_NOTE, "team": team}
    if pp is not None and len(pp):
        props = {"n_player_games": int(pp.drop_duplicates(["GAME_ID", "PLAYER_ID"]).shape[0])}
        one = pp[pp["STAT"] == "PTS"].drop_duplicates(["GAME_ID", "PLAYER_ID"])
        props["proj_min_mae"] = _mae(one["PROJ_MIN"], one["MIN"])
        props["by_stat"] = {}
        for stat, g in pp.groupby("STAT", sort=False):
            ra = g[g["LINE_TYPE"] == "recent_avg"]
            blk = {"proj_mae": _mae(ra["PROJ"], ra["ACTUAL"]),
                   "last10_avg_mae_baseline": _mae(ra["AVG10"], ra["ACTUAL"])}
            for lt, gl in (("recent_avg_line", ra), ("grid_lines", g[g["LINE_TYPE"] == "grid"])):
                blk[lt] = _prob_block(gl["P_OVER"], gl["HIT_OVER"])
            blk["recent_avg_line"]["observed_over_rate"] = round(float(ra["HIT_OVER"].mean()), 4)
            blk["recent_avg_line"]["mean_p_over"] = round(float(ra["P_OVER"].mean()), 4)
            props["by_stat"][stat] = blk
        props["all_stats_all_lines"] = _prob_block(pp["P_OVER"], pp["HIT_OVER"])
        summary["props"] = props
    return summary


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (pd.Timestamp,)):
        return str(o.date())
    raise TypeError(type(o))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Walk-forward backtest of the Phase 2 models")
    p.add_argument("--team-data", type=Path, default=PROCESSED_DIR / "team_games_featured.parquet")
    p.add_argument("--player-data", type=Path, default=PROCESSED_DIR / "player_games.parquet")
    p.add_argument("--out-dir", type=Path, default=OUTPUTS_DIR)
    p.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    p.add_argument("--warmup-games", type=int, default=15)
    p.add_argument("--refit-every-days", type=int, default=14)
    p.add_argument("--n-sims", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-props", action="store_true")
    p.add_argument("--no-save-models", action="store_true", help="skip fitting final models on all data")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    team_df = pd.read_parquet(args.team_data)
    player_df = None if args.no_props else pd.read_parquet(args.player_data)
    result = run_walk_forward(team_df, player_df, warmup_games=args.warmup_games,
                              refit_every_days=args.refit_every_days, n_sims=args.n_sims, seed=args.seed,
                              include_props=not args.no_props)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    result["team_predictions"].to_parquet(args.out_dir / "walk_forward_predictions.parquet", index=False)
    if result["prop_predictions"] is not None:
        result["prop_predictions"].to_parquet(args.out_dir / "walk_forward_prop_predictions.parquet", index=False)
    with open(args.out_dir / "backtest_summary.json", "w", encoding="utf-8") as f:
        json.dump(result["summary"], f, indent=2, default=_json_default)
    t = result["summary"]["team"]
    print(f"\nteam: n={t['n_games']} spread MAE={t['spread_mae']} total MAE={t['total_mae']} "
          f"acc={t['winner_accuracy']} brier={t['win_prob']['brier']} logloss={t['win_prob']['log_loss']}")
    if "props" in result["summary"]:
        for s, b in result["summary"]["props"]["by_stat"].items():
            print(f"prop {s}: proj MAE={b['proj_mae']} recent-line brier={b['recent_avg_line']['brier']} "
                  f"ece={b['recent_avg_line']['ece']}")
    print(f"wrote {args.out_dir / 'backtest_summary.json'}")

    if not args.no_save_models:
        team_feats = build_team_pregame_features(team_df)
        tm = TeamModel(seed=args.seed).fit(build_game_frame(team_df, team_feats=team_feats))
        print(f"saved team model -> {tm.save(args.models_dir / 'team_model.joblib')}")
        if player_df is not None:
            pm = PropModel(seed=args.seed).fit(build_player_features(player_df, team_feats=team_feats))
            print(f"saved prop model -> {pm.save(args.models_dir / 'prop_model.joblib')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
