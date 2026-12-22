"""Role-split prop projections + badges, parlay team tags and multi-part Telegram alerts.

Offline and synthetic: a small league of player-games goes through the real
feature builder (``build_player_features``) with a flat team context, so the
starter / bench baselines, the role badges, the Monte Carlo and the Ontario
pricer all run on production code paths.
"""

from __future__ import annotations

import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from nba_quant import slate as slate_mod
from nba_quant.alerts import telegram_notifier as tg
from nba_quant.feeds.injuries_lineups import today_starter
from nba_quant.models import prop_model as pm
from nba_quant.pipeline import ledger as lg
from nba_quant.pricing import ontario_pricer as op
from nba_quant.pricing import parlays as par
from nba_quant.pricing import risk_gate as rg
from nba_quant.report import build_html_report as rep

TONIGHT = pd.Timestamp("2026-01-20")
N_HIST = 24
TEAM, OPP = "BOS", "NYK"
TEAM_ID, OPP_ID = 1610612738, 1610612752
EID = "G-TONIGHT"
PTS_PER_MIN = 0.45
CFG = op.PricingConfig()
FAKE_TOKEN = "unit-test-tok"          # short on purpose: never looks like a real credential


# --------------------------------------------------------------------------- #
# Synthetic league
# --------------------------------------------------------------------------- #
def _row(pid, name, team, tid, gid, date, mins, started, ppm=PTS_PER_MIN, source="box"):
    return {"PLAYER_ID": pid, "PLAYER_NAME": name, "TEAM_ID": tid, "TEAM_ABBREVIATION": team, "GAME_ID": gid,
            "GAME_DATE": date, "MATCHUP": f"{team} vs. X", "MIN": float(mins), "PTS": float(round(ppm * mins)),
            "REB": float(round(0.18 * mins)), "AST": float(round(0.10 * mins)), "FG3M": float(round(0.05 * mins)),
            "FGA": float(round(0.38 * mins)), "FTA": float(round(0.10 * mins)), "TOV": float(round(0.05 * mins)),
            "STARTER": int(started), "DNP": 0, "SEASON_ID": "2025-26", "SOURCE": source}


def league(subject_roles: list[tuple[int, float]], tonight_starter_flag: int | None = None,
           name: str = "Baylor Scheierman") -> pd.DataFrame:
    """Subject player's history as (started, minutes) per game, plus regular starters / bench fillers
    on both teams (they set the league role priors), and tonight's placeholder rows."""
    rows = []
    for g in range(N_HIST):
        date = TONIGHT - pd.Timedelta(days=2 * (N_HIST - g))
        gid = f"H{g:03d}"
        for team, tid in ((TEAM, TEAM_ID), (OPP, OPP_ID)):
            for k in range(4):
                rows.append(_row(tid * 10 + k, f"{team} Starter {k}", team, tid, gid, date, 33, 1))
            for k in range(3):
                rows.append(_row(tid * 10 + 5 + k, f"{team} Bench {k}", team, tid, gid, date, 15, 0))
        if g >= N_HIST - len(subject_roles):
            started, mins = subject_roles[g - (N_HIST - len(subject_roles))]
            rows.append(_row(99, name, TEAM, TEAM_ID, gid, date, mins, started))
    last_started = subject_roles[-1][0] if tonight_starter_flag is None else tonight_starter_flag
    for team, tid in ((TEAM, TEAM_ID), (OPP, OPP_ID)):
        for k in range(4):
            rows.append(_row(tid * 10 + k, f"{team} Starter {k}", team, tid, EID, TONIGHT, 0, 1, source="placeholder"))
    rows.append(_row(99, name, TEAM, TEAM_ID, EID, TONIGHT, 0, last_started, source="placeholder"))
    return pd.DataFrame(rows)


def flat_team_feats(player_df: pd.DataFrame) -> pd.DataFrame:
    """Neutral pre-game team context: pace and defense factors are exactly 1."""
    rows = []
    for gid in player_df["GAME_ID"].unique():
        for tid, oid in ((TEAM_ID, OPP_ID), (OPP_ID, TEAM_ID)):
            rows.append({"GAME_ID": gid, "TEAM_ID": tid, "OPP_TEAM_ID": oid, "IS_B2B": 0, "IS_3_IN_4": 0,
                         "IS_4_IN_6": 0, "REST_DAYS": 1, "LG_RTG_PRE": 114.0, "LG_PACE_PRE": 99.0,
                         "GP_SEASON": 20, "PRE_ADJ_PACE_EWM": 99.0, "PRE_ADJ_DRTG_EWM": 114.0})
    return pd.DataFrame(rows)


class MinutesFromLastGame:
    """Stand-in minutes model that leans on the last game (what an all-games model does after a spot start)."""

    def predict(self, X):
        cols = pm.MINUTES_FEATURES
        return np.asarray(X)[:, cols.index("MIN_LAST")]


def model() -> pm.PropModel:
    m = pm.PropModel(seed=3)
    m.minutes_model = MinutesFromLastGame()
    m.min_sigma = {0: 3.0, 1: 3.0}
    m.rate_bias = {s: 1.0 for s in pm.BASE_STATS}
    m.dispersion = {s: 40.0 for s in pm.BASE_STATS}
    m.form_weight = {s: 1.0 for s in pm.BASE_STATS}
    return m


def make_slate(player_df: pd.DataFrame, n_sims: int = 20_000) -> slate_mod.Slate:
    feats = pm.build_player_features(player_df, team_feats=flat_team_feats(player_df))
    feats = feats[feats["GAME_ID"] == EID].reset_index(drop=True)
    mdl = model()
    proj = mdl.project(feats)
    sims = mdl.simulate(feats, n_sims=n_sims, seed=11, proj=proj)
    players = pd.DataFrame({"row": np.arange(len(feats)), "event_id": EID,
                            "player_id": feats["PLAYER_ID"].astype("int64"), "player": feats["PLAYER_NAME"],
                            "team": feats["TEAM_ABBREVIATION"], "starter": feats["STARTER"].astype(int),
                            "proj_min": proj["PROJ_MIN"].round(2), "gp": feats["GP_PLAYER"].astype(int)})
    players["opp"] = np.where(players["team"] == TEAM, OPP, TEAM)
    slate_mod._fill_projection_cols(players, proj, sims, feats)
    for col, src in slate_mod.ROLE_COLS.items():
        players[col] = feats[src].to_numpy()
    players["role_status"] = pm.ROLE_REGULAR
    games = pd.DataFrame({"event_id": [EID], "home": [TEAM], "away": [OPP], "game_label": [f"{OPP} @ {TEAM}"]})
    return slate_mod.Slate(date=TONIGHT, games=games, players=players, team_model=None, sims=sims,
                           n_sims=n_sims, feats=feats, prop_model=mdl, seed=11)


def lineup_with(subject_starts: bool, name: str = "Baylor Scheierman") -> dict:
    five = [f"{TEAM} Starter {k}" for k in range(4)] + ([name] if subject_starts else [f"{TEAM} Bench 0"])
    return {TEAM: five, OPP: [f"{OPP} Starter {k}" for k in range(4)] + [f"{OPP} Bench 0"]}


def prop_offers(name: str, line: float, over: int, under: int) -> pd.DataFrame:
    books = {"pinnacle": (over, under), "fanduel": (over, under), "draftkings": (over, under),
             "betmgm": (over, under)}
    return pd.DataFrame([{"event_id": EID, "market": "player_points", "player": name, "line": line,
                          "selection": sel, "book": b, "american": a}
                         for b, (o, u) in books.items() for sel, a in (("over", o), ("under", u))])


def priced_for(slate, offers) -> pd.DataFrame:
    return rg.apply_role_hold(op.price_offers(offers, slate_mod.model_probs_for_offers(slate, offers), CFG))


def subject(slate, name="Baylor Scheierman") -> pd.Series:
    return slate.players.set_index("player").loc[name]


# --------------------------------------------------------------------------- #
# 1. Spot starter demoted back to the bench
# --------------------------------------------------------------------------- #
def test_spot_starter_demoted_uses_bench_baseline_blocks_phantom_over_and_finds_under():
    hist = [(0, 16.0)] * 15 + [(1, 34.0)]                    # 15 bench games, then one spot start
    slate = make_slate(league(hist))
    before = subject(slate)
    # the all-games projection carries the spot start's minutes into tonight
    assert before["proj_min"] > 30 and before["proj_pts"] > 13
    assert before["n_starter"] == 1 and before["n_bench"] == 15
    assert before["min_bench"] == pytest.approx(16.0, abs=0.01)

    slate_mod.apply_role_context(slate, lineup_with(subject_starts=False))
    p = subject(slate)
    assert p["today_starter"] is False
    assert p["role_status"] == pm.ROLE_DEMOTED == "⬇️ DEMOTED" and p["role_basis"] == "BENCH"
    assert p["proj_min"] == pytest.approx(p["min_bench"], abs=0.01) == pytest.approx(16.0, abs=0.01)
    assert p["proj_pts"] == pytest.approx(16.0 * PTS_PER_MIN, rel=0.06)
    assert p["starter"] == 0

    # sharp bench-level line: no phantom OVER
    sharp = priced_for(slate, prop_offers("Baylor Scheierman", 7.5, -110, -110))
    over = sharp[sharp["selection"] == "over"].iloc[0]
    assert over["role_status"] == "⬇️ DEMOTED"
    assert over["edge_flag"] != op.FLAG_OK and over["stake"] == 0
    # book still prices the spot start: +EV UNDER
    stale = priced_for(slate, prop_offers("Baylor Scheierman", 8.5, -110, -110))
    under = stale[stale["selection"] == "under"].iloc[0]
    assert under["model_p_raw"] > 0.6
    assert under["edge"] >= CFG.min_edge_prop and under["edge_flag"] == op.FLAG_OK and under["stake"] > 0


# --------------------------------------------------------------------------- #
# 2. Bench player promoted to the starting five
# --------------------------------------------------------------------------- #
def test_bench_player_promoted_uses_starter_baseline_and_finds_over_on_lagging_line():
    hist = [(0, 16.0)] * 16                                   # never started
    slate = make_slate(league(hist))
    before = subject(slate)
    assert before["proj_min"] == pytest.approx(16.0, abs=0.01)
    assert before["n_starter"] == 0

    slate_mod.apply_role_context(slate, lineup_with(subject_starts=True))
    p = subject(slate)
    assert p["today_starter"] is True
    assert p["role_status"] == pm.ROLE_PROMOTED == "⬆️ PROMOTED" and p["role_basis"] == "STARTER"
    # no starts yet: the starter baseline is the (prior-date) league starter minutes
    assert p["min_starter"] == pytest.approx(33.0, abs=0.5)
    assert p["proj_min"] == pytest.approx(p["min_starter"], abs=0.01) and p["proj_min"] > p["min_bench"] + 10
    assert p["proj_pts"] > 13 and p["starter"] == 1

    lag = priced_for(slate, prop_offers("Baylor Scheierman", 11.5, -110, -110))
    over = lag[lag["selection"] == "over"].iloc[0]
    assert over["role_status"] == "⬆️ PROMOTED"
    assert over["model_p_raw"] > 0.6
    assert over["edge"] >= CFG.min_edge_prop and over["edge_flag"] == op.FLAG_OK and over["stake"] > 0


def test_role_baselines_shrink_toward_role_prior_and_use_only_earlier_games():
    hist = [(0, 16.0)] * 10 + [(1, 30.0), (1, 36.0)]           # two starts: < 3 -> shrunk
    df = league(hist)
    feats = pm.build_player_features(df, team_feats=flat_team_feats(df))
    p = feats[(feats["PLAYER_ID"] == 99) & (feats["GAME_ID"] == EID)].iloc[0]
    lg_starter = 33.0
    assert p["N_STARTER"] == 2
    assert p["MIN_STARTER"] == pytest.approx((2 * 33.0 + 1 * lg_starter) / 3, abs=0.2)
    # changing tonight's placeholder box line never moves tonight's (pre-game) baselines
    df2 = df.copy()
    df2.loc[(df2["GAME_ID"] == EID) & (df2["PLAYER_ID"] == 99), ["MIN", "PTS"]] = [48.0, 60.0]
    f2 = pm.build_player_features(df2, team_feats=flat_team_feats(df2))
    p2 = f2[(f2["PLAYER_ID"] == 99) & (f2["GAME_ID"] == EID)].iloc[0]
    for c in ("MIN_STARTER", "MIN_BENCH", "N_STARTER", "N_BENCH", "R36_PTS_STARTER", "R36_PTS_BENCH",
              "USG_STARTER", "USG_BENCH"):
        assert p[c] == pytest.approx(p2[c])


# --------------------------------------------------------------------------- #
# 3. Unconfirmed role: stake held at $0
# --------------------------------------------------------------------------- #
def test_role_unconfirmed_holds_stake_at_zero_and_out_of_parlays():
    hist = [(0, 16.0)] * 12 + [(1, 33.0), (0, 16.0), (1, 33.0), (0, 16.0)]   # starter / bench churn
    slate = make_slate(league(hist))
    slate_mod.apply_role_context(slate, {TEAM: [f"{TEAM} Starter {k}" for k in range(4)]
                                         + [f"{TEAM} Bench {k}" for k in range(3)] + ["Baylor Scheierman"]})
    p = subject(slate)
    assert p["today_starter"] is None                         # an expected rotation is not a starting five
    assert p["role_status"] == pm.ROLE_UNCONFIRMED == "⚠️ ROLE UNCONFIRMED"
    assert p["role_basis"] == ""                               # no role re-projection until confirmed
    offers = prop_offers("Baylor Scheierman", 9.5, +115, -135)
    raw = op.price_offers(offers, slate_mod.model_probs_for_offers(slate, offers), CFG)
    assert raw["stake"].max() > 0                              # would be staked without the hold
    held = rg.apply_role_hold(raw)
    assert (held["stake"] == 0).all() and held["role_hold"].all()
    assert set(held["risk_flag"]) == {"⚠️ ROLE UNCONFIRMED"}
    assert len(par.eligible_legs(raw.assign(hybrid_tier="DIAMOND_HYBRID"))) == 1
    assert par.eligible_legs(held.assign(hybrid_tier="DIAMOND_HYBRID")).empty
    # payload + server-rendered props table show the badge; the browser re-sizer keeps $0
    singles = rep.singles_payload(held, slate.players)
    assert {s["role"] for s in singles} == {"⚠️ ROLE UNCONFIRMED"}
    assert 'r.role==="⚠️ ROLE UNCONFIRMED"' in rep.TEMPLATE.read_text(encoding="utf-8")
    # once the lineup is confirmed the hold lifts
    slate_mod.apply_role_context(slate, lineup_with(subject_starts=False))
    assert subject(slate)["role_status"] != pm.ROLE_UNCONFIRMED


def test_star_absence_and_return_badges():
    players = pd.DataFrame({
        "team": [TEAM] * 4, "player": ["Star Guy", "Backup Big", "Deep Bench", "Spot Wing"],
        "TODAY_STARTER": [None] * 4, "LAST_GAME_STARTED": [1, 0, 0, 1], "STARTER_RATE_L5": [1.0, 0.0, 0.0, 0.4],
        "STARTER_RATE_L10": [1.0, 0.0, 0.0, 0.2], "MIN_LAST": [35, 20, 8, 30], "MIN_BENCH": [0, 19, 9, 18]})
    kp = pd.DataFrame({"team": [TEAM, TEAM], "player": ["Star Guy", "Other Star"], "avg_min": [34.0, 31.0],
                       "starter_rate": [1.0, 1.0], "missed_last": [0, 2]})
    inj = pd.DataFrame({"team": [TEAM], "player": ["Star Guy"], "status": ["OUT"]})
    out = pm.assign_role_status(players, kp, inj).set_index("player")
    assert out.at["Backup Big", "ROLE_STATUS"] == "⬆️ PROMOTED"       # primary backup, star newly OUT
    assert out.at["Spot Wing", "ROLE_STATUS"] == "⬇️ DEMOTED"         # Other Star returns from OUT
    assert out.at["Spot Wing", "ROLE_BASIS"] == "BENCH"
    assert out.at["Deep Bench", "ROLE_STATUS"] == "REGULAR"
    assert today_starter({TEAM: ["A", "B", "C", "D", "E"]}, TEAM, "Z") is False
    assert today_starter({TEAM: ["A", "B", "C", "D", "E"]}, TEAM, "e") is True          # name-normalized
    assert today_starter({}, TEAM, "E") is None


def test_role_tags_on_telegram_prop_picks():
    data = tg.sample_full_slate()
    data["plays"] = [{"label": "Baylor Scheierman Over 12.5 Points", "game": "NYK @ BOS", "book": "FanDuel",
                      "american": 105, "edge": 0.07, "stake": 12.0, "role": "⬆️ PROMOTED"},
                     {"label": "Sam Hauser Under 9.5 Points", "game": "NYK @ BOS", "book": "BetMGM",
                      "american": -110, "edge": 0.06, "stake": 10.0, "role": "⬇️ DEMOTED"},
                     {"label": "Jayson Tatum Over 27.5 Points", "game": "NYK @ BOS", "book": "BetMGM",
                      "american": -110, "edge": 0.05, "stake": 10.0, "role": "REGULAR"}]
    [msg] = tg.format_full_slate(data)
    assert "Baylor Scheierman Over 12.5 Points</b> · <b>⬆️ PROMOTED</b>" in msg
    assert "Sam Hauser Under 9.5 Points</b> · <b>⬇️ DEMOTED</b>" in msg
    assert "REGULAR" not in msg and tg.html_ok(msg)


# --------------------------------------------------------------------------- #
# 4. Parlay tab: [TEAM] next to every player leg
# --------------------------------------------------------------------------- #
def _prop_leg(eid, player, team, line, p, sel="over"):
    ladder = [{"book": b, "american": 120, "decimal": 2.2, "novig": 0.47} for b in op.ON_BOOKS]
    return {"event_id": eid, "market": "player_points", "market_type": "prop", "player": player, "team": team,
            "selection": sel, "line": line, "model_p": p, "edge": p * 2.2 - 1, "novig_source": op.SRC_PINNACLE,
            "edge_flag": op.FLAG_OK, "best_decimal": 2.2, "stake": 10.0, "guarded": False, "ladder": ladder,
            "game_label": f"{eid}", "hybrid_tier": "DIAMOND_HYBRID"}


def test_parlay_tab_renders_team_tags_next_to_player_legs():
    priced = pd.DataFrame([_prop_leg("G1", "Baylor Scheierman", "BOS", 8.5, 0.55),
                           _prop_leg("G2", "Jalen Brunson", "NYK", 26.5, 0.54),
                           _prop_leg("G3", "Nikola Jokic", "DEN", 11.5, 0.53)])
    tickets = par.build_parlays(priced, CFG, room=50.0)
    legs = par.eligible_legs(priced)
    assert len(tickets)
    payload = rep.parlay_payload(tickets, legs)
    labels = [l["label"] for t in payload["tickets"] for l in t["legs"]]
    assert "Baylor Scheierman [BOS] Over 8.5 Points" in labels
    assert all(re.search(r"\[[A-Z]{3}\]", lb) for lb in labels)
    assert {c["label"] for c in payload["rr_candidates"]} == {"Baylor Scheierman [BOS] Over 8.5 Points",
                                                             "Jalen Brunson [NYK] Over 26.5 Points",
                                                             "Nikola Jokic [DEN] Over 11.5 Points"}
    html = rep.static_parlays_html(payload)
    assert "Baylor Scheierman [BOS] Over 8.5 Points" in html and "Jalen Brunson [NYK]" in html
    # older tickets without a tag in the label still get one; mainline legs are untouched
    assert rep.team_tagged("Baylor Scheierman Over 8.5 Points", "Baylor Scheierman", "bos") == \
        "Baylor Scheierman [BOS] Over 8.5 Points"
    assert rep.team_tagged("BOS -4.5", "", "BOS") == "BOS -4.5"
    assert rep.team_tagged("Baylor Scheierman [BOS] Over 8.5 Points", "Baylor Scheierman", "BOS").count("[BOS]") == 1
    # the full rendered page carries the tagged label (server-side table + embedded JSON)
    page_payload = {"parlays": payload}
    assert "Baylor Scheierman [BOS] Over 8.5 Points" in rep.embed_json(page_payload)


# --------------------------------------------------------------------------- #
# 5. Multi-part Telegram recap: every graded straight bet and parlay, every part < 4096
# --------------------------------------------------------------------------- #
DAY = "2026-11-27"


def big_recap_ledgers(n_bets=140, n_parlays=45):
    bets = pd.DataFrame([dict(entry_id=f"e{i}", slate_date=DAY, wave_id="wave_1900", event_id=f"E{i % 9}",
                              game_label="NYK @ BOS", market="player_points", market_type="prop",
                              player=f"Player Number {i:03d} <Jr> & Co", team="BOS", selection="over",
                              line=10.5 + i % 7, book="betmgm", entry_american=-110, entry_decimal=1.90909,
                              entry_novig_p=0.5, stake=5.0, odds_source="live", status="graded",
                              grade=("WIN", "LOSS", "PUSH", "VOID")[i % 4], clv_pct=0.01)
                         for i in range(n_bets)])
    parlays = pd.DataFrame([dict(parlay_id=f"p{i}", slate_date=DAY, wave_id="wave_1900", n_legs=3,
                                 legs=[{"label": f"Parlay {i:02d} Leg {k} [BOS] Over {k + 7}.5 Points",
                                        "grade": "WIN" if (i + k) % 3 else "LOSS"} for k in range(3)],
                                 event_ids=["E1", "E2", "E3"], book="fanduel", decimal=6.0, joint_prob=0.2,
                                 ev=0.2, stake=2.0, odds_source="live", status="graded",
                                 grade="WIN" if i % 3 == 0 else "LOSS", pnl=10.0 if i % 3 == 0 else -2.0)
                            for i in range(n_parlays)])
    return bets, parlays


class FakeSession:
    def __init__(self, fail_on=()):
        self.fail_on, self.calls = set(fail_on), []

    def post(self, url, json=None, timeout=None):
        n = len(self.calls)
        self.calls.append(json)
        return SimpleNamespace(status_code=400 if n in self.fail_on else 200, headers={}, text="bad request",
                               json=lambda: {})


class MemState:
    def __init__(self):
        self.alerts = {}

    def save(self):
        pass


def test_multi_part_recap_sends_every_graded_bet_and_parlay(capsys):
    bets, parlays = big_recap_ledgers()
    data = tg.grade_recap_data(bets, DAY, parlays=parlays)
    assert len(data["bets"]) == 140 and len(data["parlays"]) == 45
    msgs = tg.format_grade_recap(data)
    n = len(msgs)
    assert n >= 3
    for i, m in enumerate(msgs, 1):
        assert tg.tg_len(m) < tg.TELEGRAM_MAX_CHARS
        assert tg.html_ok(m) and tg.validate_payload(tg.telegram_payload("1", m)) == []
        assert m.startswith(f"<i>Part {i}/{n}</i>")
        assert tg.telegram_payload("1", m)["parse_mode"] == "HTML"          # never downgraded / cut
    text = "\n".join(msgs)
    plain = tg.to_plain(text)
    assert "more on the dashboard" not in text
    for i in range(140):
        assert plain.count(f"Player Number {i:03d} <Jr> & Co") == 1             # escaped, not dropped
    for i in range(45):
        for k in range(3):
            assert plain.count(f"Parlay {i:02d} Leg {k} [BOS]") == 1
    assert plain.count("3-leg") == 45
    assert "Parlays: 15-30-0" in plain
    assert "nba-quant.pages.dev" in msgs[-1]

    # delivery: a failure mid-way keeps the run un-sent and stores only the unsent parts
    settings = tg.TelegramSettings(token=FAKE_TOKEN, chat_id="-1", dashboard_url=tg.DEFAULT_DASHBOARD_URL)
    state = MemState()
    sess = FakeSession(fail_on={1})
    r = tg.deliver("2026-11-27|slate|grade_clv", "grade_clv", msgs, state=state, settings=settings,
                   session=sess, sleep=lambda s: None)
    assert r["alert"] == "failed" and r["sent"] == 1
    a = state.alerts["2026-11-27|slate|grade_clv"]
    assert a["status"] == "failed" and a["messages"] == msgs[1:]
    retry = tg.retry_failed(state, session=FakeSession(), settings=settings, sleep=lambda s: None)
    assert retry[0]["alert"] == "sent" and retry[0]["messages"] == n - 1
    assert state.alerts["2026-11-27|slate|grade_clv"]["status"] == "sent"
    again = tg.deliver("2026-11-27|slate|grade_clv", "grade_clv", msgs, state=state, settings=settings,
                       session=FakeSession(), sleep=lambda s: None)
    assert again["alert"] == "skipped"

    # dry run prints every part with its own validation line
    block, problems = tg.dry_run_block("k", "grade_clv", msgs, settings)
    assert not problems and f"{n} message(s) · validation: OK" in block
    assert all(f"--- message {i}/{n}" in block for i in range(1, n + 1))


def test_parlay_ledger_logs_and_grades_tickets(tmp_path):
    tickets = pd.DataFrame([{"n_legs": 2, "book": "fanduel", "decimal": 3.6, "joint_prob": 0.3, "ev": 0.08,
                             "stake": 4.0, "event_ids": ["E1", "E2"],
                             "legs": [{"label": "A [BOS] Over 8.5 Points", "event_id": "E1", "market": "player_points",
                                       "selection": "over", "line": 8.5, "player": "A", "team": "BOS",
                                       "decimal": 1.9},
                                      {"label": "NYK ML", "event_id": "E2", "market": "h2h", "selection": "home",
                                       "line": None, "player": "", "team": "NYK", "decimal": 1.9}]}])
    pled, n = lg.log_parlays(lg.empty_parlays(), tickets, slate_date=DAY, wave_id="w", placed_at=pd.Timestamp.now(),
                             odds_source="live")
    pled, n2 = lg.log_parlays(pled, tickets, slate_date=DAY, wave_id="w", placed_at=pd.Timestamp.now(),
                              odds_source="live")
    assert n == 1 and n2 == 0
    path = lg.save_parlays(pled, tmp_path / "parlays_ledger.jsonl")
    pled = lg.load_parlays(path)
    final_e1 = {"completed": True, "home_pts": 100, "away_pts": 90, "home": "BOS", "away": "X",
                "players": {"a": {"team": "BOS", "MIN": 30, "DNP": 0, "PTS": 12, "REB": 1, "AST": 1, "FG3M": 0}}}
    g, k = lg.grade_parlays(pled, {"E1": final_e1}, now=pd.Timestamp.now())
    assert k == 0                                              # E2 not final yet
    final_e2 = {"completed": True, "home_pts": 110, "away_pts": 99, "home": "NYK", "away": "Y", "players": {}}
    g, k = lg.grade_parlays(pled, {"E1": final_e1, "E2": final_e2}, now=pd.Timestamp.now())
    assert k == 1 and g.at[0, "grade"] == "WIN" and g.at[0, "pnl"] == pytest.approx(4.0 * 2.6)
    assert [l["grade"] for l in g.at[0, "legs"]] == ["WIN", "WIN"]
    recap = tg.grade_recap_data(lg.empty_ledger(), DAY, parlays=g)
    assert recap["parlays"][0]["grade"] == "WIN" and recap["parlay_pnl"] == pytest.approx(10.4)
