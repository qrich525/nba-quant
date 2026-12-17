"""2- and 3-leg +EV parlays, round robins and the hedge / profit-lock calculator.

Legs must pass every straight-bet gate except the minimum single-bet edge:
Pinnacle or 2+ book Ontario consensus, not stale, not ``⚠️ GUARDED``, and a
leg edge (EV at the best Ontario price) of at least ``min_leg_edge``. Legs are
taken one per game, so the joint probability is the product of the legs'
shrunk model probabilities (same-game correlation is not modelled and
same-game combinations are never built). Each ticket is priced at the single
Ontario book that quotes every leg with the best combined price.

Tickets are sized at 0.10x Kelly capped at 0.5% of bankroll and only into the
room left under the daily slate cap after straight bets.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd

from nba_quant.pricing.ontario_pricer import (BOOK_DISPLAY, FLAG_STALE, LIQUID_SOURCES, MARKET_LABEL,
                                              PricingConfig, best_common_book, kelly_fraction)

PARLAY_SIZES = (2, 3)
PARLAY_MIN_LEG_EDGE = 0.02
PARLAY_MIN_EV = 0.06
PARLAY_KELLY_MULT = 0.10
PARLAY_MAX_STAKE = 0.005
MAX_POOL = 14
TOP_PER_SIZE = 8


def leg_label(r) -> str:
    """``Baylor Scheierman [BOS] Over 8.5 Points`` for props (team tag when known), else the side."""
    mk = r["market"]
    if r.get("player"):
        team = str(r.get("team") or "").strip().upper()
        tag = f" [{team}]" if team else ""
        return f"{r['player']}{tag} {r['selection'].title()} {r['line']:g} {MARKET_LABEL.get(mk, mk)}"
    team = r.get("team") or r["selection"]
    if mk == "h2h":
        return f"{team} ML"
    if mk == "spreads":
        ln = r["line"] if r["selection"] == "home" else -r["line"]
        return f"{team} {ln:+g}"
    return f"{r.get('game_label', '')} {r['selection'].title()} {r['line']:g}".strip()


def eligible_legs(priced: pd.DataFrame, min_leg_edge: float = PARLAY_MIN_LEG_EDGE) -> pd.DataFrame:
    if priced is None or priced.empty:
        return pd.DataFrame()
    p = priced
    guarded = p["guarded"].astype(bool) if "guarded" in p else pd.Series(False, index=p.index)
    held = p["role_hold"].fillna(False).astype(bool) if "role_hold" in p else pd.Series(False, index=p.index)
    if "mainline_shadow" in p:                 # $0 game-line shadow picks are never parlayed either
        held = held | p["mainline_shadow"].fillna(False).astype(bool)
    # confluence gate: LOW CONFLUENCE / BLOCKED legs are watch-only, never parlayed
    if "confluence_tier" in p:
        held = held | p["confluence_tier"].isin(["⚠️ LOW CONFLUENCE", "⛔ BLOCKED"])
    ok = (p["novig_source"].isin(LIQUID_SOURCES) & ~guarded & ~held & p["edge_flag"].ne(FLAG_STALE)
          & p["edge"].ge(min_leg_edge - 1e-9) & p["model_p"].notna() & p["best_decimal"].notna())
    legs = p[ok].sort_values("edge", ascending=False).drop_duplicates("event_id")   # one leg per game
    legs = legs.copy()
    legs["leg_label"] = [leg_label(r) for r in legs.to_dict(orient="records")]
    return legs.reset_index(drop=True)


def build_parlays(priced: pd.DataFrame, cfg: PricingConfig = PricingConfig(), *, room: float | None = None,
                  sizes=PARLAY_SIZES, min_ev: float = PARLAY_MIN_EV, top_per_size: int = TOP_PER_SIZE,
                  min_leg_edge: float = PARLAY_MIN_LEG_EDGE) -> pd.DataFrame:
    """Top +EV cross-game tickets. ``room`` = dollars left under the slate cap."""
    legs = eligible_legs(priced, min_leg_edge).head(MAX_POOL)
    cols = ["n_legs", "legs", "event_ids", "book", "book_display", "decimal", "joint_prob", "ev",
            "kelly_frac", "stake"]
    if len(legs) < min(sizes):
        return pd.DataFrame(columns=cols)
    recs = legs.to_dict(orient="records")
    out = []
    for k in sizes:
        cands = []
        for combo in itertools.combinations(range(len(recs)), k):
            ls = [recs[i] for i in combo]
            book, dec = best_common_book(ls)
            if book is None:
                continue
            joint = math.prod(l["model_p"] for l in ls)
            ev = joint * dec - 1
            if ev < min_ev:
                continue
            cands.append({"n_legs": k, "book": book, "book_display": BOOK_DISPLAY.get(book, book),
                          "decimal": dec, "joint_prob": joint, "ev": ev,
                          "event_ids": [l["event_id"] for l in ls],
                          "legs": [{"label": l["leg_label"], "event_id": l["event_id"], "prob": l["model_p"],
                                    "edge": l["edge"], "market": l["market"], "selection": l["selection"],
                                    "line": None if l.get("line") is None or pd.isna(l.get("line")) else float(l["line"]),
                                    "player": l.get("player") or "", "team": l.get("team") or "",
                                    "game_label": l.get("game_label") or "", "role_status": l.get("role_status") or "",
                                    "decimal": next(d["decimal"] for d in l["ladder"] if d["book"] == book)}
                                   for l in ls]})
        cands.sort(key=lambda t: -t["ev"])
        out.extend(cands[:top_per_size])
    if not out:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(out)
    df["kelly_frac"] = kelly_fraction(df["joint_prob"], df["decimal"], PARLAY_KELLY_MULT, PARLAY_MAX_STAKE)
    df["stake"] = np.floor(df["kelly_frac"] * cfg.bankroll * 100 + 1e-9) / 100
    if room is not None:     # fill the remaining slate room in EV order
        left = max(round(room, 2), 0.0)
        new = []
        for i in df.sort_values("ev", ascending=False).index:
            take = round(min(df.at[i, "stake"], left), 2)
            new.append((i, take))
            left = round(left - take, 2)
        for i, take in new:
            df.at[i, "stake"] = take
    return df[cols].sort_values(["n_legs", "ev"], ascending=[True, False]).reset_index(drop=True)


def round_robin(decimals, by: int, unit: float = 1.0, probs=None) -> dict:
    """Payout tiers of a round robin of ``len(decimals)`` legs by ``by``s."""
    n = len(decimals)
    if not 2 <= by < n:
        raise ValueError("need 2 <= by < number of legs")
    combos = list(itertools.combinations(range(n), by))
    cd = [math.prod(decimals[i] for i in c) for c in combos]
    risk = unit * len(combos)
    tiers, exp_ret = [], 0.0
    for j in range(n + 1):
        rets, pj = [], 0.0
        for hit in itertools.combinations(range(n), j):
            s = set(hit)
            r = sum(unit * d for c, d in zip(combos, cd) if s.issuperset(c))
            rets.append(r)
            if probs is not None:
                ps = math.prod(probs[i] if i in s else 1 - probs[i] for i in range(n))
                pj += ps
                exp_ret += ps * r
        tiers.append({"hits": j, "return_min": round(min(rets), 2), "return_max": round(max(rets), 2),
                      "net_min": round(min(rets) - risk, 2), "net_max": round(max(rets) - risk, 2),
                      "p_exactly": pj if probs is not None else None})
    return {"n_combos": len(combos), "risk": round(risk, 2), "tiers": tiers,
            "ev": (exp_ret / risk - 1) if probs is not None else None}


def hedge_calculator(stake: float, parlay_decimal: float, hedge_decimal: float, buffer: float = 0.0) -> dict:
    """One leg left: equal-profit lock and free-roll hedge stakes."""
    if stake <= 0 or parlay_decimal <= 1 or hedge_decimal <= 1:
        raise ValueError("stake must be > 0 and decimal odds > 1")
    payout = stake * parlay_decimal
    lock = payout / hedge_decimal
    lock_net = payout - stake - lock
    free_roll = (stake + buffer) / (hedge_decimal - 1)
    return {"payout": payout, "lock_stake": lock, "lock_profit": lock_net,
            "free_roll_stake": free_roll, "free_roll_net_if_parlay_wins": payout - stake - free_roll,
            "free_roll_net_if_hedge_wins": free_roll * (hedge_decimal - 1) - stake,
            "feasible": free_roll <= lock + 1e-9}
