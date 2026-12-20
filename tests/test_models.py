"""Phase 2 tests: leakage, probability bounds, Monte Carlo reproducibility, null IDs, walk-forward.

All tests run offline on a small synthetic league built through the real
Phase 1 feature code, so they exercise the same schema as production data.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from nba_quant.backtest.walk_forward import _json_default, calibration_table, run_walk_forward
from nba_quant.features.schedule_fatigue import add_schedule_fatigue_features
from nba_quant.models.prop_model import PROP_STATS, PropModel, build_player_features, clean_player_games
from nba_quant.models.team_model import (
    TeamModel,
    add_altitude,
    build_game_frame,
    build_team_pregame_features,
)
from nba_quant.secrets_check import scan

TEAMS = ["BOS", "DEN", "LAL", "MIA", "UTA", "NYK", "GSW", "PHX", "CHI", "ATL"]
N_DAYS = 130
PLAYERS_PER_TEAM = 9


def _synthetic_league(seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (featured team games, player games) for a 10-team synthetic season."""
    rng = np.random.default_rng(seed)
    off = dict(zip(TEAMS, rng.normal(0, 4, len(TEAMS))))
    dfn = dict(zip(TEAMS, rng.normal(0, 4, len(TEAMS))))
    pace = dict(zip(TEAMS, rng.normal(0, 2, len(TEAMS))))
    ids = {t: 1610612700 + i for i, t in enumerate(TEAMS)}
    usage = {t: rng.dirichlet(np.full(PLAYERS_PER_TEAM, 2.0)) for t in TEAMS}
    base_min = {t: np.sort(rng.uniform(8, 36, PLAYERS_PER_TEAM))[::-1] for t in TEAMS}
    last = {t: -10 for t in TEAMS}
    team_rows, player_rows, gid = [], [], 0
    start = pd.Timestamp("2025-10-21")
    for day in range(N_DAYS):
        date = start + pd.Timedelta(days=day)
        avail = [t for t in TEAMS if day - last[t] >= 1 and rng.random() < 0.55]
        rng.shuffle(avail)
        for h, a in zip(avail[0::2], avail[1::2]):
            gid += 1
            g_pace = 98 + pace[h] + pace[a] + rng.normal(0, 3)
            box = {}
            for team, opp, home in ((h, a, 1), (a, h, 0)):
                ortg = 114 + off[team] - dfn[opp] + 1.5 * (1 if home else -1) + rng.normal(0, 9)
                pts = float(round(g_pace * ortg / 100))
                fga, fta, tov = rng.integers(80, 95), rng.integers(15, 30), rng.integers(10, 18)
                oreb, dreb = rng.integers(6, 15), rng.integers(28, 40)
                box[team] = dict(PTS=pts, FGA=float(fga), FTA=float(fta), TOV=float(tov), OREB=float(oreb),
                                 DREB=float(dreb), FGM=float(round(pts * 0.38)), FG3M=float(rng.integers(8, 18)))
            for team, opp, home in ((h, a, 1), (a, h, 0)):
                b = box[team]
                poss = b["FGA"] + 0.44 * b["FTA"] - b["OREB"] + b["TOV"]
                team_rows.append(dict(
                    SEASON_ID="22025", TEAM_ID=ids[team], TEAM_ABBREVIATION=team, GAME_ID=f"9{gid:05d}",
                    GAME_DATE=date, MATCHUP=f"{team} vs. {opp}" if home else f"{team} @ {opp}",
                    WL="W" if b["PTS"] > box[opp]["PTS"] else "L", MIN=240.0, POSS=poss,
                    ORTG=100 * b["PTS"] / poss, EFG_PCT=(b["FGM"] + 0.5 * b["FG3M"]) / b["FGA"],
                    TOV_PCT=b["TOV"] / poss, FT_RATE=b["FTA"] / b["FGA"], IS_NEUTRAL=0, IS_NBA_CUP=0, **b))
                for k in range(PLAYERS_PER_TEAM):
                    pid = ids[team] * 100 + k
                    dnp = rng.random() < 0.06
                    mins = 0.0 if dnp else float(np.clip(rng.normal(base_min[team][k], 4), 0, 48))
                    share = usage[team][k]
                    player_rows.append(dict(
                        PLAYER_ID=pid, PLAYER_NAME=f"{team} P{k}", TEAM_ID=ids[team], TEAM_ABBREVIATION=team,
                        GAME_ID=f"9{gid:05d}", GAME_DATE=date, MATCHUP=team_rows[-1]["MATCHUP"], MIN=mins,
                        PTS=float(rng.poisson(b["PTS"] * share * mins / 30)) if not dnp else 0.0,
                        REB=float(rng.poisson(0.2 * mins)), AST=float(rng.poisson(0.11 * mins)),
                        FG3M=float(rng.poisson(0.05 * mins)), SEASON_ID="22025",
                        STARTER=int(k < 5), DNP=int(dnp)))
            last[h] = last[a] = day
    team = add_schedule_fatigue_features(pd.DataFrame(team_rows))
    players = pd.DataFrame(player_rows)
    players["PLAYER_ID"] = players["PLAYER_ID"].astype("Int64")
    return team, players


@pytest.fixture(scope="module")
def league():
    return _synthetic_league()


@pytest.fixture(scope="module")
def games(league):
    return build_game_frame(league[0])


@pytest.fixture(scope="module")
def team_model(games):
    return TeamModel(inner_splits=3).fit(games)


@pytest.fixture(scope="module")
def player_feats(league):
    return build_player_features(league[1], league[0])


@pytest.fixture(scope="module")
def prop_model(player_feats):
    return PropModel(seed=3).fit(player_feats)


def _cutoff(team: pd.DataFrame) -> pd.Timestamp:
    dates = sorted(team["GAME_DATE"].unique())
    return pd.Timestamp(dates[len(dates) // 2])


# --------------------------------------------------------------------------- #
# Zero temporal leakage
# --------------------------------------------------------------------------- #
def test_team_features_unchanged_by_future_and_same_game_outcomes(league):
    team = league[0]
    d = _cutoff(team)
    full = build_team_pregame_features(team)
    # Remove every later game and scramble the outcomes of games on the cutoff date itself.
    trunc = team[team["GAME_DATE"] <= d].copy()
    today = trunc["GAME_DATE"] == d
    for c in ("PTS", "ORTG", "DRTG", "PACE", "EFG_PCT", "TOV_PCT", "ORB_PCT", "FT_RATE"):
        trunc.loc[today, c] = trunc.loc[today, c] * 1.37 + 5
    cut = build_team_pregame_features(trunc)
    cols = [c for c in full.columns if c.startswith(("PRE_", "LG_", "GP_"))]
    a = full[full["GAME_DATE"] == d].set_index(["GAME_ID", "TEAM_ID"])[cols].sort_index()
    b = cut[cut["GAME_DATE"] == d].set_index(["GAME_ID", "TEAM_ID"])[cols].sort_index()
    assert len(a) > 0
    pd.testing.assert_frame_equal(a, b, check_dtype=False)


def test_player_features_unchanged_by_future_and_same_game_outcomes(league):
    team, players = league
    d = _cutoff(team)
    full = build_player_features(players, team)
    pt = players[players["GAME_DATE"] <= d].copy()
    tt = team[team["GAME_DATE"] <= d].copy()
    today = pt["GAME_DATE"] == d
    for c in ("MIN", "PTS", "REB", "AST", "FG3M"):
        pt.loc[today, c] = pt.loc[today, c] + 7
    cut = build_player_features(pt, tt)
    cols = [c for c in full.columns if c.startswith(("MIN_", "RATE_", "ADJ_RATE_", "AVG10_", "LG_RATE_",
                                                     "PACE_FACTOR", "DEF_FACTOR", "GP_PLAYER", "STARTER_RATE"))]
    a = full[full["GAME_DATE"] == d].set_index(["GAME_ID", "PLAYER_ID"])[cols].sort_index()
    b = cut[cut["GAME_DATE"] == d].set_index(["GAME_ID", "PLAYER_ID"])[cols].sort_index()
    assert len(a) > 0
    pd.testing.assert_frame_equal(a, b, check_dtype=False)


def test_first_game_has_no_history(league):
    feats = build_team_pregame_features(league[0])
    first = feats.groupby("TEAM_ID").head(1)
    assert (first["GP_TOTAL"] == 0).all()
    assert first["PRE_ORTG_EWM"].isna().all()


def test_walk_forward_predictions_ignore_future_data(league):
    team, _ = league
    kw = dict(warmup_games=20, refit_every_days=30, include_props=False, max_refits=1, verbose=False)
    full = run_walk_forward(team, **kw)["team_predictions"]
    block_end = full["GAME_DATE"].max()
    trunc = run_walk_forward(team[team["GAME_DATE"] <= block_end], **kw)["team_predictions"]
    cols = ["PRED_SPREAD_MARGIN", "PRED_TOTAL_PTS", "PRED_PACE", "P_HOME_WIN"]
    pd.testing.assert_frame_equal(full.set_index("GAME_ID")[cols].sort_index(),
                                  trunc.set_index("GAME_ID")[cols].sort_index())


# --------------------------------------------------------------------------- #
# Team model
# --------------------------------------------------------------------------- #
def test_altitude_from_arena_table(league):
    alt = add_altitude(league[0])
    den_home = alt[(alt["TEAM_ABBREVIATION"] == "DEN") & (alt["IS_HOME"] == 1)]
    at_den = alt[(alt["OPPONENT_ABBR"] == "DEN") & (alt["IS_HOME"] == 0)]
    assert (den_home["ALTITUDE_FT"] == 5280).all() and (at_den["ALTITUDE_FT"] == 5280).all()
    assert alt["ALTITUDE_FT"].notna().all()


def test_team_targets_are_consistent(games):
    assert np.allclose(games["SPREAD_MARGIN"], games["HOME_PTS"] - games["AWAY_PTS"])
    assert np.allclose(games["TOTAL_PTS"], games["HOME_PTS"] + games["AWAY_PTS"])


def test_team_predictions_coherent_and_probabilities_bounded(team_model, games):
    pred = team_model.predict(games)
    assert np.allclose(pred["PRED_SPREAD_MARGIN"], pred["PRED_HOME_PTS"] - pred["PRED_AWAY_PTS"])
    assert np.allclose(pred["PRED_TOTAL_PTS"], pred["PRED_HOME_PTS"] + pred["PRED_AWAY_PTS"])
    assert pred.notna().all().all()
    p = pred["P_HOME_WIN"].to_numpy()
    assert ((p > 0) & (p < 1)).all()
    for method in ("normal", "empirical"):
        for line in (-30.5, -5.5, 0.5, 5.5, 30.5):
            c = team_model.cover_prob(pred["PRED_SPREAD_MARGIN"], line, method=method)
            o = team_model.over_prob(pred["PRED_TOTAL_PTS"], 200 + line, method=method)
            assert ((c > 0) & (c < 1)).all() and ((o > 0) & (o < 1)).all()


def test_cover_and_over_probabilities_monotonic(team_model):
    lines = np.arange(-15.5, 16, 1.0)
    cover = team_model.cover_prob(np.full(len(lines), 3.0), lines)
    over = team_model.over_prob(np.full(len(lines), 225.0), 225 + lines)
    assert np.all(np.diff(cover) > 0)    # more points given to home -> easier to cover
    assert np.all(np.diff(over) < 0)     # higher total line -> less likely over
    assert team_model.win_prob([10.0])[0] > team_model.win_prob([-10.0])[0]


def test_team_model_save_load_roundtrip(team_model, games, tmp_path):
    path = team_model.save(tmp_path / "team_model.joblib")
    loaded = TeamModel.load(path)
    pd.testing.assert_frame_equal(team_model.predict(games), loaded.predict(games))


# --------------------------------------------------------------------------- #
# Prop model
# --------------------------------------------------------------------------- #
def test_null_player_id_and_dnp_rows_are_skipped(league, caplog):
    team, players = league
    bad = players.head(7).copy()
    bad["PLAYER_ID"] = pd.NA
    bad["PLAYER_NAME"] = "Lachlan Olbrich"
    bad["DNP"] = 0
    bad[["MIN", "PTS", "REB", "AST", "FG3M"]] = np.nan
    mixed = pd.concat([players, bad], ignore_index=True)
    mixed["PLAYER_ID"] = mixed["PLAYER_ID"].astype("Int64")
    with caplog.at_level("WARNING"):
        cleaned = clean_player_games(mixed)
    assert "null PLAYER_ID" in caplog.text
    assert cleaned["PLAYER_ID"].notna().all()
    assert (cleaned["DNP"] == 0).all()
    assert len(cleaned) == int((players["DNP"] == 0).sum())
    feats = build_player_features(mixed, team)           # must not raise
    assert "Lachlan Olbrich" not in set(feats["PLAYER_NAME"])
    model = PropModel().fit(feats)
    sims = model.simulate(feats.head(20), n_sims=200, seed=1)
    assert sims["PTS"].shape == (20, 200)


def test_projections_are_finite_and_nonnegative(prop_model, player_feats):
    proj = prop_model.project(player_feats)
    assert np.isfinite(proj.to_numpy()).all()
    assert (proj >= 0).all().all()
    assert (proj["PROJ_MIN"] <= 48).all()


def test_monte_carlo_reproducible_with_seed(prop_model, player_feats):
    rows = player_feats[player_feats["GP_PLAYER"] >= 5].head(40)
    a = prop_model.simulate(rows, n_sims=2_000, seed=123)
    b = prop_model.simulate(rows, n_sims=2_000, seed=123)
    c = prop_model.simulate(rows, n_sims=2_000, seed=124)
    for s in [*PROP_STATS, "MIN"]:
        np.testing.assert_array_equal(a[s], b[s])
    assert not np.array_equal(a["PTS"], c["PTS"])
    np.testing.assert_array_equal(a["PRA"], a["PTS"] + a["REB"] + a["AST"])
    # P+R / P+A / R+A sum the same paired draws (no independent re-sampling)
    np.testing.assert_array_equal(a["PR"], a["PTS"] + a["REB"])
    np.testing.assert_array_equal(a["PA"], a["PTS"] + a["AST"])
    np.testing.assert_array_equal(a["RA"], a["REB"] + a["AST"])
    proj = prop_model.project(rows)
    np.testing.assert_allclose(proj["PROJ_RA"], proj["PROJ_REB"] + proj["PROJ_AST"])


def test_simulation_is_overdispersed_and_centered(prop_model, player_feats):
    rows = player_feats[(player_feats["GP_PLAYER"] >= 5)].head(30)
    proj = prop_model.project(rows)
    sims = prop_model.simulate(rows, n_sims=10_000, seed=9, proj=proj)
    mean = sims["PTS"].mean(axis=1)
    var = sims["PTS"].var(axis=1)
    busy = mean > 2
    assert (var[busy] > mean[busy]).all()                      # Negative Binomial, not Poisson
    # Truncating minutes at 0 lifts low-minute means slightly; otherwise sims match the projection.
    assert np.allclose(mean[busy], proj["PROJ_PTS"].to_numpy()[busy], rtol=0.12)
    assert all(v > 0 for v in prop_model.dispersion.values())


def test_prop_probabilities_strictly_inside_unit_interval(prop_model, player_feats):
    rows = player_feats.head(25)
    sims = prop_model.simulate(rows, n_sims=1_000, seed=5)
    for stat, line in (("PTS", 0.5), ("PTS", 200.5), ("REB", 4.5), ("PRA", 20.5), ("FG3M", 1.5)):
        po, pu = PropModel.over_under(sims, stat, line)
        assert ((po > 0) & (po < 1)).all() and ((pu > 0) & (pu < 1)).all()
        np.testing.assert_allclose(po + pu, 1.0)                # half lines: no pushes


# --------------------------------------------------------------------------- #
# Walk-forward
# --------------------------------------------------------------------------- #
def test_walk_forward_end_to_end(league):
    team, players = league
    out = run_walk_forward(team, players, warmup_games=20, refit_every_days=25, n_sims=300, seed=1,
                           verbose=False)
    tp, pp, summary = out["team_predictions"], out["prop_predictions"], out["summary"]
    assert len(tp) > 0 and pp is not None and len(pp) > 0
    # Every scored game comes after its model's refit date and passes the warm-up rule.
    assert (tp["GAME_DATE"] >= tp["REFIT_DATE"]).all()
    games = build_game_frame(team).set_index("GAME_ID")
    assert (games.loc[tp["GAME_ID"], "MIN_SEASON_GP"] >= 20).all()
    for _, blk in tp.groupby("REFIT_DATE"):
        r = blk["REFIT_DATE"].iloc[0]
        n_before = int(((games["GAME_DATE"] < r) & (games["MIN_HISTORY"] >= 5)).sum())
        assert blk["TRAIN_GAMES"].iloc[0] == n_before
    prob_cols = [c for c in tp.columns if c.startswith(("P_HOME_WIN", "P_COVER", "P_OVER"))]
    assert ((tp[prob_cols] > 0) & (tp[prob_cols] < 1)).all().all()
    assert ((pp["P_OVER"] > 0) & (pp["P_OVER"] < 1)).all()
    assert set(pp["STAT"]) == set(PROP_STATS)
    for key in ("spread_mae", "total_mae", "winner_accuracy"):
        assert np.isfinite(summary["team"][key])
    assert 0 < summary["team"]["win_prob"]["brier"] < 1
    assert summary["team"]["win_prob"]["log_loss"] > 0
    assert "candidate lines" in summary["note"]
    assert set(summary["props"]["by_stat"]) == set(PROP_STATS)
    json.dumps(summary, default=_json_default)              # report must serialize


def test_calibration_table_counts():
    p = np.array([0.05, 0.15, 0.15, 0.95])
    y = np.array([0, 1, 0, 1])
    tbl = calibration_table(p, y)
    assert sum(r["n"] for r in tbl) == 4
    assert {r["bucket"] for r in tbl} == {"0.0-0.1", "0.1-0.2", "0.9-1.0"}


# --------------------------------------------------------------------------- #
# Secrets check
# --------------------------------------------------------------------------- #
def test_secrets_scanner_flags_planted_key(tmp_path):
    (tmp_path / "ok.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "bad.py").write_text('API_KEY = "' + "AKIA" + "ABCDEFGHIJKLMNOP" + '"\n', encoding="utf-8")
    (tmp_path / ".env").write_text("X=1\n", encoding="utf-8")
    found = scan(tmp_path, files=["ok.py", "bad.py", ".env"])
    kinds = {(f, k) for f, _, k in found}
    assert ("bad.py", "aws_access_key") in kinds
    assert (".env", "forbidden_filename") in kinds
    assert not any(f == "ok.py" for f, _, _ in found)


def test_repository_has_no_secrets():
    assert scan() == []
