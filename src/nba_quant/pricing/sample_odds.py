"""SAMPLE fixtures: Ontario odds, injury report, expected lineups and a CLV ledger.

There is no live odds, injury or lineup feed yet. These generators build
realistic, clearly labelled *sample* inputs on top of the real model outputs
so the pricing engine, risk gate and dashboard can be exercised end to end:

* **Odds.** For each game the "market" fair price is the model's price moved
  by random noise (log-odds sd 0.30 for sides, line noise of ~2 points for
  spreads and ~4 for totals), so the model agrees with the market on some
  games and not others. Pinnacle quotes every main line (except one game, to
  exercise the 2+ book Ontario consensus path) at a ~2.5% margin; the nine
  Ontario books quote at 4-6% margins with small shading, prices rounded to
  the nearest 5 cents, and some hang a half point off the market line. Props
  (PTS, REB, AST, PRA, 3PM for the top four minutes of each team) are quoted
  by one to seven Ontario books at ~8% margins; Pinnacle quotes about 40%.
* **Injuries / lineups.** One key starter OUT, one key starter missing from
  his team's expected lineup, one key starter QUESTIONABLE and one bench
  player OUT; one team has no lineup feed.
* **CLV ledger.** Past games from the walk-forward predictions (real model
  probabilities and real results), with sample entry and closing prices.
  Closing prices drift randomly with no built-in bias, so CLV here is noise.

Nothing produced here is a real price.
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from nba_quant.pricing.ontario_pricer import (ON_BOOKS, PricingConfig, SHARP_BOOK, STAT_PROP_MARKET,
                                              american_to_decimal, expit, kelly_fraction, logit,
                                              shrink_to_market)

SAMPLE_LABEL = "SAMPLE fixture odds (not a live feed)"
ON_MARGIN = {"fanduel": 0.042, "draftkings": 0.045, "betmgm": 0.050, "bet365": 0.048, "betrivers": 0.052,
             "sportsinteraction_ca_on": 0.055, "proline_ca_on": 0.060, "betano_ca_on": 0.055, "espnbet": 0.050}
PIN_MARGIN = 0.025
PROP_MARGIN = 0.08
PIN_PROP_MARGIN = 0.05
PROP_STATS_SAMPLE = ("PTS", "REB", "AST", "PRA", "FG3M")


def _half(x: float) -> float:
    """Nearest x.5 line."""
    return float(np.floor(x) + 0.5)


def _american(p_with_vig: float, round_to: int = 5) -> int:
    p = float(np.clip(p_with_vig, 0.02, 0.98))
    d = 1 / p
    a = (d - 1) * 100 if d >= 2 else -100 / (d - 1)
    a = int(round(a / round_to) * round_to) if round_to > 1 else int(round(a))
    if -100 < a < 100:
        a = 100 if a >= 0 else -100
    return a


def _quote(fair: dict, margin: float, rng, shade: float = 0.008, round_to: int = 5) -> dict:
    """Prices for every selection of one market at one book (proportional margin)."""
    sels = list(fair)
    p = np.array([fair[s] for s in sels]) + rng.normal(0, shade, len(sels))
    p = np.clip(p, 0.03, 0.97)
    p = p / p.sum() * (1 + margin)
    return {s: _american(v, round_to) for s, v in zip(sels, p)}


def _rows(eid, market, player, line, quotes: dict) -> list[dict]:
    return [{"event_id": eid, "market": market, "player": player, "line": line, "selection": s,
             "book": b, "american": a} for b, q in quotes.items() for s, a in q.items()]


def generate_sample_odds(slate, *, seed: int = 7, injuries: pd.DataFrame | None = None,
                         fetched_at: datetime | None = None) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(seed)
    fetched_at = fetched_at or datetime.now(timezone.utc)
    out = []
    games = slate.games.sort_values("event_id").reset_index(drop=True)
    no_pin_game = games["event_id"].iloc[min(3, len(games) - 1)]
    for g in games.itertuples(index=False):
        eid = g.event_id
        pin = eid != no_pin_game
        # moneyline
        ph = float(expit(logit(g.p_home_win) + rng.normal(0, 0.30)))
        fair = {"home": ph, "away": 1 - ph}
        q = {b: _quote(fair, ON_MARGIN[b], rng) for b in ON_BOOKS if rng.random() > 0.05}
        if pin:
            q[SHARP_BOOK] = _quote(fair, PIN_MARGIN, rng, shade=0.002, round_to=1)
        out += _rows(eid, "h2h", "", np.nan, q)
        # spread (home line) and total
        mkt_spread = g.pred_spread + rng.normal(0, 2.0)
        home_line = _half(-mkt_spread)
        mkt_total = g.pred_total + rng.normal(0, 4.0)
        total_line = _half(mkt_total)
        for mk, line, sels in (("spreads", home_line, ("home", "away")), ("totals", total_line, ("over", "under"))):
            q_by_line: dict[float, dict] = {}
            for b in (*ON_BOOKS, SHARP_BOOK):
                if b == SHARP_BOOK and not pin:
                    continue
                if b != SHARP_BOOK and rng.random() < 0.05:
                    continue
                off = 0.0 if b == SHARP_BOOK or rng.random() > 0.2 else float(rng.choice([-0.5, 0.5]))
                p0 = 0.5 + rng.normal(0, 0.01)
                # moving the line by half a point is worth ~1.5 prob pts to the side that gains it
                p_first = p0 + (0.015 * off * 2 if mk == "spreads" else -0.015 * off * 2)
                fair = dict(zip(sels, (p_first, 1 - p_first)))
                margin = PIN_MARGIN if b == SHARP_BOOK else ON_MARGIN[b]
                rt = 1 if b == SHARP_BOOK else 5
                q_by_line.setdefault(line + off, {})[b] = _quote(fair, margin, rng, shade=0.004, round_to=rt)
            for ln, qq in q_by_line.items():
                out += _rows(eid, mk, "", ln, qq)

    # props
    inj_out = set()
    if injuries is not None and len(injuries):
        inj_out = set(injuries.loc[injuries["status"].str.upper().isin(["OUT"]), "player"])
    pl = slate.players[~slate.players["player"].isin(inj_out)]
    top = pl.sort_values("proj_min", ascending=False).groupby(["event_id", "team"]).head(4)
    for r in top.itertuples(index=False):
        for stat in PROP_STATS_SAMPLE:
            mean = getattr(r, f"proj_{stat.lower()}")
            if stat == "FG3M" and mean < 1.2:
                continue
            if stat in ("REB", "AST") and mean < 2.5:
                continue
            mkt_mean = mean * float(np.exp(rng.normal(0, 0.08)))
            line = _half(mkt_mean)
            o, _u = slate.prop_probs(int(r.row), stat, line)
            po = float(np.clip(expit(logit(o) + rng.normal(0, 0.30)), 0.15, 0.85))
            fair = {"over": po, "under": 1 - po}
            n_books = int(rng.choice([1, 2, 3, 4, 5, 6, 7], p=[0.12, 0.13, 0.15, 0.2, 0.2, 0.12, 0.08]))
            books = list(rng.choice(ON_BOOKS, size=n_books, replace=False))
            q = {b: _quote(fair, PROP_MARGIN + rng.normal(0, 0.01), rng, shade=0.01) for b in books}
            if rng.random() < 0.40:
                q[SHARP_BOOK] = _quote(fair, PIN_PROP_MARGIN, rng, shade=0.003, round_to=1)
            out += _rows(r.event_id, STAT_PROP_MARKET[stat], r.player, line, q)
    offers = pd.DataFrame(out)
    meta = {"sample": True, "label": SAMPLE_LABEL, "seed": seed,
            "fetched_at": pd.Timestamp(fetched_at).tz_convert("UTC").isoformat()
            if pd.Timestamp(fetched_at).tzinfo else pd.Timestamp(fetched_at).tz_localize("UTC").isoformat(),
            "no_pinnacle_event": no_pin_game, "n_offers": int(len(offers))}
    return offers, meta


def generate_sample_injuries(slate, key_players: pd.DataFrame, *, seed: int = 11) -> tuple[pd.DataFrame, dict]:
    """Sample injury report and expected-lineup feed for the slate.

    Returns (injuries, lineups) where lineups maps team -> expected players."""
    rng = np.random.default_rng(seed)
    games = slate.games.sort_values("event_id").reset_index(drop=True)
    keys = key_players[key_players["is_key"]]
    on_slate = slate.players
    rows = []
    lineups = {t: sorted(on_slate.loc[on_slate["team"] == t, "player"]) for t in
               sorted(set(games["home"]) | set(games["away"]))}

    def key_of(team, k=0):
        kp = keys[(keys["team"] == team) & keys["player"].isin(on_slate["player"])] \
            .sort_values("usage_share", ascending=False)
        return kp["player"].iloc[k] if len(kp) > k else None

    picks = rng.permutation(len(games))
    # Small slates (1-4 games) get only the first len(games) scenarios; the rest are skipped.
    chosen = [games.iloc[i] for i in picks[:5]]
    g_out, g_lineup, g_q, g_bench, g_nofeed = chosen + [None] * (5 - len(chosen))
    if g_out is not None:
        p = key_of(g_out["home"])
        if p:
            rows.append({"team": g_out["home"], "player": p, "status": "OUT", "note": "SAMPLE: ankle"})
            lineups[g_out["home"]] = [x for x in lineups[g_out["home"]] if x != p]
    if g_lineup is not None:
        p = key_of(g_lineup["away"])
        if p:     # not on the injury report, but missing from the expected lineup
            lineups[g_lineup["away"]] = [x for x in lineups[g_lineup["away"]] if x != p]
    if g_q is not None:
        p = key_of(g_q["home"])
        if p:
            rows.append({"team": g_q["home"], "player": p, "status": "QUESTIONABLE", "note": "SAMPLE: illness"})
    if g_bench is not None:
        bench = on_slate[(on_slate["team"] == g_bench["away"]) & ~on_slate["player"].isin(keys["player"])] \
            .sort_values("proj_min")
        if len(bench):
            b = bench["player"].iloc[0]
            rows.append({"team": g_bench["away"], "player": b, "status": "OUT", "note": "SAMPLE: rest"})
            lineups[g_bench["away"]] = [x for x in lineups[g_bench["away"]] if x != b]
    if g_nofeed is not None:
        lineups.pop(g_nofeed["home"], None)
    return pd.DataFrame(rows, columns=["team", "player", "status", "note"]), lineups


def generate_sample_clv_ledger(wf_predictions: pd.DataFrame, *, days: int = 45, seed: int = 3,
                               cfg: PricingConfig = PricingConfig()) -> pd.DataFrame:
    """Sample bet ledger on real past games (real model p, real results, sample prices)."""
    rng = np.random.default_rng(seed)
    wf = wf_predictions.copy()
    wf["GAME_DATE"] = pd.to_datetime(wf["GAME_DATE"])
    wf = wf[wf["GAME_DATE"] > wf["GAME_DATE"].max() - pd.Timedelta(days=days)].sort_values(["GAME_DATE", "GAME_ID"])
    rows = []
    for r in wf.itertuples(index=False):
        nv_home = float(expit(logit(r.P_HOME_WIN) + rng.normal(0, 0.30)))
        for side, nv, raw, won in (("home", nv_home, r.P_HOME_WIN, r.HOME_WIN),
                                   ("away", 1 - nv_home, 1 - r.P_HOME_WIN, 1 - r.HOME_WIN)):
            p = float(shrink_to_market(raw, nv, cfg.alpha_mainline))
            dec = float(american_to_decimal(_american(nv * (1 + 0.045) / (1 + rng.uniform(0.02, 0.07)))))
            if p * dec - 1 < cfg.min_edge_mainline:
                continue
            stake = float(np.floor(kelly_fraction(p, dec, cfg.kelly_mult, cfg.max_stake) * cfg.bankroll * 100) / 100)
            if stake <= 0:
                continue
            close = float(np.clip(nv + rng.normal(0, 0.02), 0.02, 0.98))
            team = r.H_TEAM_ABBREVIATION if side == "home" else r.A_TEAM_ABBREVIATION
            rows.append({"placed_at": r.GAME_DATE, "event_id": str(r.GAME_ID),
                         "label": f"{team} ML ({r.A_TEAM_ABBREVIATION} @ {r.H_TEAM_ABBREVIATION})",
                         "market": "h2h", "book": str(rng.choice(ON_BOOKS)), "entry_decimal": dec,
                         "entry_novig_p": nv, "close_novig_p": close, "stake": stake, "result": int(won)})
    return pd.DataFrame(rows)
