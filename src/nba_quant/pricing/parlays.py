"""Parlay Builder v2: 2-leg cross-game tickets from top-tier props, round robins and the hedge calculator.

Leg rules (:func:`eligible_legs`):

* **Tier gate.** Only ``S_TIER`` (hybrid DIAMOND 80+ *and* 5.0/5 confluence) and ``DIAMOND`` (hybrid
  80+) props. No filler: with fewer than two qualifying legs there is no ticket. A frame without
  hybrid scores has no eligible legs.
* **Role filter.** An UNDER on a player with an active role bump or spot start, and an OVER on a
  player with limited minutes, are dropped.
* Every straight-bet gate except the single-bet edge floor still applies: Pinnacle or 2+ book Ontario
  consensus, not stale, not ``⚠️ GUARDED``, no role hold, no low-confluence flag, and a leg edge (EV
  at the best Ontario price) of at least ``min_leg_edge``.
* **Ranking.** S-Tier first, then Diamond; the highest model win probability first within a tier.
  One leg per game, so same-game pairs are never built.

Tickets (:func:`build_parlays`) pair the legs in that order and use each leg at most once, also
across the runs of a slate date (``used_legs``). The joint probability is the product of the legs'
shrunk model probabilities. Each ticket is priced at the single Ontario book that quotes both legs
with the best combined price and needs at least ``min_ev``.

Tickets are sized at 0.10x Kelly capped at 0.5% of bankroll and only into the
room left under the daily slate cap after straight bets.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Collection, Iterable

import numpy as np
import pandas as pd

from nba_quant.models.rotation_role import ROLE_BUMP, ROLE_LIMITED, ROLE_SPOT_START
from nba_quant.pricing.hybrid_score import DIAMOND
from nba_quant.pricing.ontario_pricer import (BOOK_DISPLAY, FLAG_STALE, LIQUID_SOURCES, MARKET_LABEL,
                                              PricingConfig, best_common_book, kelly_fraction)

PARLAY_LEGS = 2
PARLAY_MIN_LEG_EDGE = 0.02
PARLAY_MIN_EV = 0.06
PARLAY_KELLY_MULT = 0.10
PARLAY_MAX_STAKE = 0.005
PERFECT_CONFLUENCE = 4.995                  # 5.0/5, same tolerance as Prop Tracker's S-Tier
TIER_S, TIER_DIAMOND = "S_TIER", "DIAMOND"
TIER_RANK = {TIER_S: 0, TIER_DIAMOND: 1}
BUMP_ROLES = (ROLE_BUMP, ROLE_SPOT_START)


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


def leg_key(leg: dict) -> tuple[str, str, str, str]:
    """Identity of a leg within a slate date. The line is left out: a moved line is still the same leg."""
    return (str(leg.get("event_id")), str(leg.get("player") or "").strip().lower(), str(leg.get("market")),
            str(leg.get("selection") or "").lower())


def used_leg_keys(tickets: Iterable[dict]) -> set[tuple]:
    """:func:`leg_key` of every leg in ``tickets`` (dicts with a ``legs`` list)."""
    return {leg_key(l) for t in tickets for l in t.get("legs") or []}


def with_leg_context(priced: pd.DataFrame, scored: pd.DataFrame | None,
                     players: pd.DataFrame | None = None) -> pd.DataFrame:
    """``priced`` plus what the leg rules need: ``hybrid_score`` / ``hybrid_tier`` from ``scored``
    (:func:`~nba_quant.pricing.hybrid_score.score_props`) and ``role_tier`` from ``players``."""
    out = priced.copy()
    if out.empty:
        return out

    def row_key(r):
        line = r.get("line")
        return (*leg_key(r), None if line is None or pd.isna(line) else float(line))
    recs = out.to_dict(orient="records")
    hybrid = {row_key(r): (r["hybrid_score"], r["hybrid_tier"]) for r in scored.to_dict(orient="records")} \
        if scored is not None and len(scored) else {}
    out["hybrid_score"] = [hybrid.get(row_key(r), (np.nan, ""))[0] for r in recs]
    out["hybrid_tier"] = [hybrid.get(row_key(r), (np.nan, ""))[1] for r in recs]
    if players is not None and "role_tier" in players:
        roles = {(str(p["event_id"]), str(p["player"])): p["role_tier"] for p in players.to_dict(orient="records")}
        out["role_tier"] = [roles.get((str(r["event_id"]), str(r.get("player") or "")), "") for r in recs]
    return out


def leg_tiers(priced: pd.DataFrame) -> pd.Series:
    """``S_TIER`` / ``DIAMOND`` per row, "" for everything below the tier gate."""
    out = pd.Series("", index=priced.index, dtype=object)
    if "hybrid_tier" not in priced:
        return out
    diamond = priced["hybrid_tier"].eq(DIAMOND)
    out[diamond] = TIER_DIAMOND
    if "confluence_score" in priced:
        perfect = pd.to_numeric(priced["confluence_score"], errors="coerce").ge(PERFECT_CONFLUENCE)
        out[diamond & perfect] = TIER_S
    return out


def role_conflicts(priced: pd.DataFrame) -> pd.Series:
    """True where tonight's rotation role works against the pick: UNDER on a role bump or spot start,
    OVER on limited minutes."""
    if "role_tier" not in priced:
        return pd.Series(False, index=priced.index)
    side = priced["selection"].astype(str).str.lower()
    return (side.eq("under") & priced["role_tier"].isin(BUMP_ROLES)) | \
        (side.eq("over") & priced["role_tier"].eq(ROLE_LIMITED))


def eligible_legs(priced: pd.DataFrame, min_leg_edge: float = PARLAY_MIN_LEG_EDGE,
                  used_legs: Collection[tuple] = ()) -> pd.DataFrame:
    """Legs that pass every rule, best first (tier, then win probability), one per game."""
    if priced is None or priced.empty:
        return pd.DataFrame()
    p = priced.assign(leg_tier=leg_tiers(priced))
    guarded = p["guarded"].astype(bool) if "guarded" in p else pd.Series(False, index=p.index)
    held = p["role_hold"].fillna(False).astype(bool) if "role_hold" in p else pd.Series(False, index=p.index)
    if "mainline_shadow" in p:                 # $0 game-line shadow picks are never parlayed either
        held = held | p["mainline_shadow"].fillna(False).astype(bool)
    # confluence gate: LOW CONFLUENCE / BLOCKED legs are watch-only, never parlayed
    if "confluence_tier" in p:
        held = held | p["confluence_tier"].isin(["⚠️ LOW CONFLUENCE", "⛔ BLOCKED"])
    used = pd.Series([leg_key(r) in used_legs for r in p.to_dict(orient="records")], index=p.index, dtype=bool)
    ok = (p["leg_tier"].isin(list(TIER_RANK)) & ~role_conflicts(p) & ~used
          & p["novig_source"].isin(LIQUID_SOURCES) & ~guarded & ~held & p["edge_flag"].ne(FLAG_STALE)
          & p["edge"].ge(min_leg_edge - 1e-9) & p["model_p"].notna() & p["best_decimal"].notna())
    legs = p[ok].assign(_rank=lambda d: d["leg_tier"].map(TIER_RANK)) \
        .sort_values(["_rank", "model_p"], ascending=[True, False], kind="mergesort") \
        .drop_duplicates("event_id").drop(columns="_rank")                             # one leg per game
    legs["leg_label"] = [leg_label(r) for r in legs.to_dict(orient="records")]
    return legs.reset_index(drop=True)


def _ticket(ls: list[dict]) -> dict | None:
    """The legs as one ticket at the best common Ontario book, None when no book quotes them all."""
    book, dec = best_common_book(ls)
    if book is None:
        return None
    joint = math.prod(l["model_p"] for l in ls)
    return {"n_legs": len(ls), "book": book, "book_display": BOOK_DISPLAY.get(book, book),
            "decimal": dec, "joint_prob": joint, "ev": joint * dec - 1,
            "event_ids": [l["event_id"] for l in ls],
            "legs": [{"label": l["leg_label"], "event_id": l["event_id"], "prob": l["model_p"],
                      "edge": l["edge"], "market": l["market"], "selection": l["selection"],
                      "line": None if l.get("line") is None or pd.isna(l.get("line")) else float(l["line"]),
                      "player": l.get("player") or "", "team": l.get("team") or "",
                      "game_label": l.get("game_label") or "", "role_status": l.get("role_status") or "",
                      "role_tier": l.get("role_tier") or "", "tier": l["leg_tier"],
                      "decimal": next(d["decimal"] for d in l["ladder"] if d["book"] == book)}
                     for l in ls]}


def build_parlays(priced: pd.DataFrame, cfg: PricingConfig = PricingConfig(), *, room: float | None = None,
                  min_ev: float = PARLAY_MIN_EV, min_leg_edge: float = PARLAY_MIN_LEG_EDGE,
                  used_legs: Collection[tuple] = ()) -> pd.DataFrame:
    """2-leg cross-game tickets, each leg in at most one. ``room`` = dollars left under the slate cap;
    ``used_legs`` = :func:`leg_key` of legs already on a ticket for this slate date."""
    cols = ["n_legs", "legs", "event_ids", "book", "book_display", "decimal", "joint_prob", "ev",
            "kelly_frac", "stake"]
    pool = eligible_legs(priced, min_leg_edge, used_legs).to_dict(orient="records")
    out = []
    while len(pool) >= PARLAY_LEGS:
        first = pool.pop(0)
        for i, second in enumerate(pool):      # the best remaining partner that shares a book and clears min_ev
            t = _ticket([first, second])
            if t is not None and t["ev"] >= min_ev:
                out.append(t)
                pool.pop(i)
                break
    if not out:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(out)
    df["kelly_frac"] = kelly_fraction(df["joint_prob"], df["decimal"], PARLAY_KELLY_MULT, PARLAY_MAX_STAKE)
    df["stake"] = np.floor(df["kelly_frac"] * cfg.bankroll * 100 + 1e-9) / 100
    if room is not None:     # fill the remaining slate room in EV order
        left = max(round(room, 2), 0.0)
        for i in df.sort_values("ev", ascending=False).index:
            take = round(min(df.at[i, "stake"], left), 2)
            df.at[i, "stake"] = take
            left = round(left - take, 2)
    return df[cols].sort_values("ev", ascending=False).reset_index(drop=True)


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
