"""Ontario pricing engine: no-vig benchmarks, market shrinkage, edge and fractional Kelly.

The model is treated as a *correction* to the sharp market, never as a
standalone truth (same guardrails as ``nfl-quant``):

1. **No-vig p.** Every book's two-way or multi-way quote at the market line is
   normalized to fair probabilities (:func:`no_vig`, proportional by default,
   Shin or power optional). The benchmark is Pinnacle's no-vig price when
   Pinnacle quotes the market line, otherwise the median no-vig price across
   2+ Ontario books at that line (``on_consensus``). A single Ontario book
   (``single_book``) or no quote (``none``) is never staked.
2. **Model p.** Raw model probabilities are shrunk toward the benchmark in
   log-odds space::

       logit(model_p) = (1 - alpha) * logit(novig_p) + alpha * logit(raw_p)

   ``alpha`` (weight on the model) is configurable per market family. The
   defaults are not tuned: the dataset has no historical prices, so they stay
   conservative until a CLV history exists.
3. **Edge.** ``edge = model_p * best_decimal - 1`` (EV per unit staked) at the
   best Ontario price at the market line. ``edge_pts = model_p - novig_p`` is
   kept for diagnostics and for the stale-line cap.
4. **Gates.** A selection is staked only if its benchmark is Pinnacle or a 2+
   Ontario consensus, ``edge >= min_edge_mainline`` (3.5%) or
   ``min_edge_prop`` (4.5%; 5.5% on ``player_rebounds`` OVERs), and ``edge_pts <= max_edge_pts`` (larger gaps
   usually mean a stale line or unpriced injury news).
5. **Sizing.** 0.25x Kelly capped at 1.5% of bankroll per bet. The slate cap
   (:func:`apply_slate_cap`, Pinnacle-anchored plays first, then highest edge)
   defaults to :data:`MAX_SLATE_EXPOSURE` = 1.0 (uncapped) during the CLV
   calibration phase; :data:`CALIBRATED_SLATE_EXPOSURE` (15%) is the value to
   restore after the 150 / 300-pick evaluation.

Offers come in long format, one row per (event, market, player, line,
selection, book) with an American price. See :func:`price_offers`.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Books
# --------------------------------------------------------------------------- #
ON_BOOKS: tuple[str, ...] = (
    "fanduel", "draftkings", "betmgm", "bet365", "betrivers",
    "sportsinteraction_ca_on", "proline_ca_on", "betano_ca_on", "espnbet",
)
SHARP_BOOK = "pinnacle"            # no-vig benchmark only, never an executable bet here
ALL_BOOKS: tuple[str, ...] = ON_BOOKS + (SHARP_BOOK,)
BOOK_DISPLAY: dict[str, str] = {
    "fanduel": "FanDuel ON", "draftkings": "DraftKings ON", "betmgm": "BetMGM ON",
    "bet365": "bet365 ON", "betrivers": "BetRivers ON", "sportsinteraction_ca_on": "Sports Interaction ON",
    "proline_ca_on": "PROLINE+ ON", "betano_ca_on": "Betano ON", "espnbet": "theScore Bet ON",
    "pinnacle": "Pinnacle",
}
TOP5_MAJORS: tuple[str, ...] = ("fanduel", "draftkings", "betmgm", "sportsinteraction_ca_on", "espnbet")

# --------------------------------------------------------------------------- #
# Markets
# --------------------------------------------------------------------------- #
MAINLINE_MARKETS: tuple[str, ...] = ("h2h", "spreads", "totals")
PROP_MARKET_STAT: dict[str, str] = {
    "player_points": "PTS", "player_rebounds": "REB", "player_assists": "AST",
    "player_threes": "FG3M", "player_points_rebounds_assists": "PRA",
    "player_points_rebounds": "PR", "player_points_assists": "PA", "player_rebounds_assists": "RA",
}
STAT_PROP_MARKET = {v: k for k, v in PROP_MARKET_STAT.items()}
MARKET_LABEL: dict[str, str] = {
    "h2h": "Moneyline", "spreads": "Spread", "totals": "Total",
    "player_points": "Points", "player_rebounds": "Rebounds", "player_assists": "Assists",
    "player_threes": "3PM", "player_points_rebounds_assists": "PRA",
    "player_points_rebounds": "P+R", "player_points_assists": "P+A", "player_rebounds_assists": "R+A",
}
MARKET_SELECTIONS: dict[str, tuple[str, ...]] = {
    "h2h": ("home", "away"), "spreads": ("home", "away"), "totals": ("over", "under"),
    **{m: ("over", "under") for m in PROP_MARKET_STAT},
}

# novig_source labels
SRC_PINNACLE, SRC_CONSENSUS, SRC_SINGLE, SRC_NONE = "pinnacle", "on_consensus", "single_book", "none"
LIQUID_SOURCES = (SRC_PINNACLE, SRC_CONSENSUS)

# edge_flag labels
FLAG_OK, FLAG_LOW, FLAG_STALE, FLAG_NONE = "actionable", "below_min_edge", "stale_line_or_injury_check", "no_market"
# risk_flag labels ("" = passes)
RISK_SINGLE_BOOK = "Unverified Single Book"
RISK_NO_MARKET = "No Sharp/Consensus Market"
RISK_SLATE_CAP = "Slate Exposure Cap"

_EPS = 1e-6

# Daily slate exposure cap (share of bankroll across every wave of a date).
# Calibration phase: uncapped (1.0) so later waves are never throttled to $0 while the
# live CLV sample builds. Restore CALIBRATED_SLATE_EXPOSURE (0.15) after the 150 / 300-pick
# evaluation (see pricing.clv_maturity milestones). The 1.5% single-bet cap and every
# quality gate (sharp anchor, edge floors, role / injury guards) stay on regardless.
MAX_SLATE_EXPOSURE = 1.0
CALIBRATED_SLATE_EXPOSURE = 0.15


@dataclass(frozen=True)
class PricingConfig:
    """Every knob of the pricer. Defaults match the ``nfl-quant`` guardrails."""

    min_edge_mainline: float = 0.035     # EV floor for moneyline / spread / total
    min_edge_prop: float = 0.045         # EV floor for player props
    reb_over_extra_edge: float = 0.01    # player_rebounds OVER needs min_edge_prop + this (foul / minutes variance)
    max_edge_pts: float = 0.08           # model_p - novig_p above this -> stale line / injury check
    alpha_mainline: float = 0.25         # weight on model log-odds (rest on the market)
    alpha_prop: float = 0.30
    kelly_mult: float = 0.25             # fractional Kelly
    max_stake: float = 0.015             # 1.5% of bankroll per single bet
    max_slate_exposure: float = MAX_SLATE_EXPOSURE   # 1.0 = uncapped (calibration); restore 0.15 later
    min_consensus_books: int = 2         # Ontario books needed when Pinnacle is absent
    novig_method: str = "proportional"   # proportional | shin | power
    bankroll: float = 1000.0
    # Game lines (h2h / spreads / totals) stay priced, logged and graded, but at $0 (status HELD,
    # gate_reason GAME LINE SHADOW) so they collect Brier / CLV data without touching live bankroll.
    # True stakes them live again (300-pick audit: 5-18, -40% ROI).
    mainline_live: bool = False

    def min_edge(self, market: str, selection: str | None = None) -> float:
        if market in MAINLINE_MARKETS:
            return self.min_edge_mainline
        extra = self.reb_over_extra_edge if market == "player_rebounds" and str(selection or "").lower() == "over"             else 0.0
        return self.min_edge_prop + extra

    def alpha(self, market: str) -> float:
        return self.alpha_mainline if market in MAINLINE_MARKETS else self.alpha_prop

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- #
# Odds conversions
# --------------------------------------------------------------------------- #
def american_to_decimal(american) -> float:
    a = float(american)
    if not math.isfinite(a) or abs(a) < 100:
        raise ValueError(f"invalid American price {american!r}")
    return 1.0 + (a / 100.0 if a > 0 else 100.0 / -a)


def decimal_to_american(decimal) -> int:
    d = float(decimal)
    if not d > 1.0:
        raise ValueError(f"invalid decimal price {decimal!r}")
    return int(round((d - 1) * 100)) if d >= 2.0 else int(round(-100 / (d - 1)))


def implied_prob(decimal) -> float:
    return 1.0 / float(decimal)


# --------------------------------------------------------------------------- #
# No-vig normalization
# --------------------------------------------------------------------------- #
def overround(implied: Sequence[float]) -> float:
    return float(np.sum(np.asarray(implied, dtype="float64"))) - 1.0


def _shin(q: np.ndarray) -> np.ndarray:
    """Shin (1993) fair probabilities for implied probabilities ``q`` (sum > 1)."""
    s = q.sum()
    if s <= 1.0 + 1e-12:
        return q / s

    def probs(z):
        return (np.sqrt(z ** 2 + 4 * (1 - z) * q ** 2 / s) - z) / (2 * (1 - z))

    lo, hi = 0.0, 0.5
    for _ in range(100):           # sum(probs(z)) is decreasing in z
        mid = (lo + hi) / 2
        if probs(mid).sum() > 1.0:
            lo = mid
        else:
            hi = mid
    p = probs((lo + hi) / 2)
    return p / p.sum()


def _power(q: np.ndarray) -> np.ndarray:
    """Power method: p_i = q_i ** k with k chosen so that sum(p) = 1."""
    lo, hi = 1.0, 10.0
    if q.sum() <= 1.0:
        lo, hi = 0.1, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if (q ** mid).sum() > 1.0:
            lo = mid
        else:
            hi = mid
    p = q ** ((lo + hi) / 2)
    return p / p.sum()


def no_vig(implied: Sequence[float], method: str = "proportional") -> np.ndarray:
    """Fair probabilities from a book's implied probabilities for every outcome.

    Works for two-way and multi-way markets; the result always sums to 1."""
    q = np.asarray(implied, dtype="float64")
    if q.ndim != 1 or len(q) < 2 or not np.all(np.isfinite(q)) or np.any(q <= 0) or np.any(q >= 1):
        raise ValueError("need 2+ implied probabilities strictly inside (0, 1)")
    if method == "proportional":
        return q / q.sum()
    if method == "shin":
        return _shin(q)
    if method == "power":
        return _power(q)
    raise ValueError(f"unknown no-vig method {method!r}")


def no_vig_from_american(prices: Sequence[float], method: str = "proportional") -> np.ndarray:
    return no_vig([implied_prob(american_to_decimal(p)) for p in prices], method)


# --------------------------------------------------------------------------- #
# Shrinkage, EV, Kelly
# --------------------------------------------------------------------------- #
def logit(p):
    p = np.clip(np.asarray(p, dtype="float64"), _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


def expit(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype="float64")))


def shrink_to_market(p_raw, p_market, alpha: float):
    """Blend model log-odds toward the market's: alpha=0 -> market, alpha=1 -> raw model.

    Where the market is missing the raw model probability is returned."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    pr, pm = np.asarray(p_raw, dtype="float64"), np.asarray(p_market, dtype="float64")
    out = expit((1 - alpha) * logit(pm) + alpha * logit(pr))
    out = np.where(np.isfinite(pm), out, pr)
    return np.where(np.isfinite(pr), out, np.nan)


def expected_value(prob, decimal):
    """EV per 1 unit staked."""
    return np.asarray(prob, dtype="float64") * np.asarray(decimal, dtype="float64") - 1.0


def kelly_fraction(prob, decimal, mult: float = 0.25, cap: float = 0.015):
    """Fractional Kelly share of bankroll, floored at 0 and capped at ``cap``."""
    p = np.nan_to_num(np.asarray(prob, dtype="float64"), nan=0.0)
    d = np.nan_to_num(np.asarray(decimal, dtype="float64"), nan=1.0)
    b = d - 1.0
    with np.errstate(divide="ignore", invalid="ignore"):
        full = np.where(b > 0, (b * p - (1.0 - p)) / b, 0.0)
    return np.clip(mult * np.nan_to_num(full, nan=0.0), 0.0, cap)


def edge_flag(edge, edge_pts, min_edge: float, max_edge_pts: float):
    e, ep = np.asarray(edge, dtype="float64"), np.asarray(edge_pts, dtype="float64")
    tol = 1e-9
    return np.where(~np.isfinite(e) | ~np.isfinite(ep), FLAG_NONE,
                    np.where(ep > max_edge_pts + tol, FLAG_STALE,
                             np.where(e >= min_edge - tol, FLAG_OK, FLAG_LOW)))


# --------------------------------------------------------------------------- #
# Market consensus
# --------------------------------------------------------------------------- #
def _market_line(group: pd.DataFrame) -> float:
    """Pinnacle's line when it quotes one, else the most-quoted Ontario line (NaN for h2h)."""
    lines = group["line"]
    if lines.isna().all():
        return np.nan
    pin = group.loc[group["book"] == SHARP_BOOK, "line"].dropna()
    if len(pin):
        return float(pin.mode().iloc[0])
    on = group.loc[group["book"].isin(ON_BOOKS), ["book", "line"]].dropna().drop_duplicates()
    if on.empty:
        return float(lines.dropna().iloc[0])
    counts = on["line"].value_counts()
    top = counts[counts == counts.max()].index
    return float(np.median(top))


def _same_line(a, b) -> bool:
    na, nb = a is None or pd.isna(a), b is None or pd.isna(b)
    return (na and nb) or (not na and not nb and abs(float(a) - float(b)) < 1e-9)


def consensus_benchmark(quotes: dict[str, dict[str, float]], selections: Sequence[str], *,
                        method: str = "proportional", min_books: int = 2) -> tuple[dict, str, int]:
    """No-vig benchmark for one market at one line.

    ``quotes`` maps book -> {selection: American price}. Only books quoting every
    selection count. Returns ({selection: novig_p}, source, n_books_used)."""
    def fair(book):
        prices = quotes[book]
        return dict(zip(selections, no_vig_from_american([prices[s] for s in selections], method)))

    complete = [b for b, q in quotes.items() if all(s in q and q[s] is not None for s in selections)]
    if SHARP_BOOK in complete:
        return fair(SHARP_BOOK), SRC_PINNACLE, 1
    on = [b for b in complete if b in ON_BOOKS]
    if len(on) >= min_books:
        per = [fair(b) for b in on]
        med = np.array([np.median([f[s] for f in per]) for s in selections])
        med = med / med.sum()
        return dict(zip(selections, med)), SRC_CONSENSUS, len(on)
    if len(on) == 1:
        return fair(on[0]), SRC_SINGLE, 1
    return {s: np.nan for s in selections}, SRC_NONE, 0


# --------------------------------------------------------------------------- #
# Pricing a slate
# --------------------------------------------------------------------------- #
OFFER_COLS = ["event_id", "market", "player", "line", "selection", "book", "american"]
KEY_COLS = ["event_id", "market", "player", "selection"]


def _validate_offers(offers: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in OFFER_COLS if c not in offers.columns]
    if missing:
        raise ValueError(f"offers missing columns {missing}")
    o = offers.copy()
    o["player"] = o["player"].fillna("").astype(str)
    o["line"] = pd.to_numeric(o["line"], errors="coerce")
    o["american"] = pd.to_numeric(o["american"], errors="coerce")
    o = o[o["book"].isin(ALL_BOOKS) & o["american"].notna() & (o["american"].abs() >= 100)]
    o["decimal"] = o["american"].map(american_to_decimal)
    return o


def price_offers(offers: pd.DataFrame, model_probs: pd.DataFrame,
                 cfg: PricingConfig = PricingConfig()) -> pd.DataFrame:
    """Price every selection on the slate.

    ``offers``: long format with :data:`OFFER_COLS`. For spreads ``line`` is the
    *home* line (home -3.5 / away +3.5 share ``line = -3.5``).
    ``model_probs``: columns ``event_id, market, player, line, selection,
    model_p_raw`` (raw, unshrunk probability at that line). Extra columns
    (``team``, ``game_label``, ...) are carried through.

    Returns one row per (event, market, player, selection) at the market line
    with no-vig benchmark, shrunk model p, best Ontario price, edge, flags and a
    pre-cap fractional Kelly stake in dollars (``stake``)."""
    o = _validate_offers(offers)
    mp = model_probs.copy()
    mp["player"] = mp["player"].fillna("").astype(str)
    mp["line"] = pd.to_numeric(mp["line"], errors="coerce")
    rows = []
    for (eid, mk, pl), grp in o.groupby(["event_id", "market", "player"], sort=False):
        sels = MARKET_SELECTIONS.get(mk) or tuple(dict.fromkeys(grp["selection"]))
        line = _market_line(grp)
        at = grp[[_same_line(x, line) for x in grp["line"]]]
        quotes: dict[str, dict[str, float]] = {}
        for r in at.itertuples(index=False):
            quotes.setdefault(r.book, {})[r.selection] = float(r.american)
        nv, src, n_used = consensus_benchmark(quotes, sels, method=cfg.novig_method,
                                              min_books=cfg.min_consensus_books)
        per_book_fair = {}
        for b, q in quotes.items():
            if all(s in q for s in sels):
                per_book_fair[b] = dict(zip(sels, no_vig_from_american([q[s] for s in sels], cfg.novig_method)))
        n_off_line = int(grp.loc[~grp.index.isin(at.index), "book"].nunique())
        for s in sels:
            on_quotes = [(b, q[s]) for b, q in quotes.items() if b in ON_BOOKS and s in q]
            best = max(on_quotes, key=lambda bq: american_to_decimal(bq[1])) if on_quotes else None
            ladder = [{"book": b, "american": int(q[s]), "decimal": round(american_to_decimal(q[s]), 4),
                       "novig": round(float(per_book_fair[b][s]), 4) if b in per_book_fair else None}
                      for b, q in quotes.items() if s in q]
            ladder.sort(key=lambda d: (d["book"] != SHARP_BOOK, -d["decimal"]))
            rows.append({
                "event_id": eid, "market": mk, "player": pl, "line": line, "selection": s,
                "market_type": "mainline" if mk in MAINLINE_MARKETS else "prop",
                "novig_p": float(nv.get(s, np.nan)), "novig_source": src, "n_consensus_books": n_used,
                "n_books_quoting": len(on_quotes), "n_books_off_line": n_off_line,
                "best_book": best[0] if best else None,
                "best_american": int(best[1]) if best else None,
                "best_decimal": american_to_decimal(best[1]) if best else np.nan,
                "ladder": ladder,
            })
    priced = pd.DataFrame(rows)
    if priced.empty:
        return priced
    # NaN lines (moneylines) join on a sentinel; lines are rounded so 224.5 == 224.50000001
    priced["_lk"] = priced["line"].round(3).fillna(-9999.0)
    mp["_lk"] = mp["line"].round(3).fillna(-9999.0)
    mp = mp.drop(columns=["line"]).drop_duplicates(["event_id", "market", "player", "_lk", "selection"])
    merged = priced.merge(mp, on=["event_id", "market", "player", "_lk", "selection"], how="left",
                          suffixes=("", "_model")).drop(columns="_lk")
    if "model_p_raw" not in merged:
        merged["model_p_raw"] = np.nan
    alpha = merged["market"].map(cfg.alpha).astype(float)
    raw = merged["model_p_raw"].astype(float)
    nvp = merged["novig_p"].astype(float)
    merged["model_p"] = [float(shrink_to_market(r, n, a)) if np.isfinite(r) else np.nan
                         for r, n, a in zip(raw, nvp, alpha)]
    merged["edge"] = expected_value(merged["model_p"], merged["best_decimal"])
    merged["edge_pts"] = merged["model_p"] - nvp
    min_e = pd.Series([cfg.min_edge(m, sel) for m, sel in zip(merged["market"], merged["selection"])],
                      index=merged.index, dtype=float)
    merged["edge_flag"] = [str(edge_flag(e, ep, m, cfg.max_edge_pts))
                           for e, ep, m in zip(merged["edge"], merged["edge_pts"], min_e)]
    merged["risk_flag"] = np.where(merged["novig_source"].isin(LIQUID_SOURCES), "",
                                   np.where(merged["novig_source"].eq(SRC_SINGLE), RISK_SINGLE_BOOK,
                                            RISK_NO_MARKET))
    k = kelly_fraction(merged["model_p"], merged["best_decimal"], cfg.kelly_mult, cfg.max_stake)
    ok = merged["edge_flag"].eq(FLAG_OK) & merged["risk_flag"].eq("") & merged["best_decimal"].notna()
    merged["kelly_frac"] = np.where(ok, k, 0.0)
    merged["stake"] = np.floor(merged["kelly_frac"] * cfg.bankroll * 100 + 1e-9) / 100
    merged["approved"] = merged["stake"] > 0
    return merged


def apply_slate_cap(priced: pd.DataFrame, cfg: PricingConfig = PricingConfig(),
                    stake_col: str = "stake") -> pd.DataFrame:
    """Hold total stake to ``max_slate_exposure * bankroll``.

    Keeps whole stakes in priority order (Pinnacle-anchored first, then highest
    edge) and trims the play that crosses the ceiling; the rest go to $0 with
    ``risk_flag = Slate Exposure Cap``. Adds ``stake_pre_cap``/``slate_capped``."""
    out = priced.copy()
    st = pd.to_numeric(out[stake_col], errors="coerce").fillna(0.0) if len(out) else pd.Series(dtype=float)
    out["stake_pre_cap"] = st
    out["slate_capped"] = False
    ceiling = round(cfg.max_slate_exposure * cfg.bankroll, 2)
    if out.empty or st.sum() <= ceiling + 1e-9:
        return out
    order = pd.DataFrame({"pin": out["novig_source"].eq(SRC_PINNACLE), "edge": out["edge"].fillna(-1e9),
                          "st": st}, index=out.index)
    order = order[order["st"] > 0].sort_values(["pin", "edge"], ascending=[False, False])
    new = pd.Series(0.0, index=out.index)
    room = ceiling
    for i, s in order["st"].items():
        take = round(min(s, room), 2)
        if take <= 0:
            break
        new[i] = take
        room = round(room - take, 2)
    out[stake_col] = new.where(st > 0, 0.0)
    out["slate_capped"] = (out["stake_pre_cap"] - out[stake_col]) > 0.005
    cut = out["slate_capped"] & out[stake_col].le(0)
    out.loc[cut, "risk_flag"] = RISK_SLATE_CAP
    out["approved"] = out[stake_col] > 0
    return out


def best_common_book(legs: Iterable[dict], books: Iterable[str] = ON_BOOKS) -> tuple[str | None, float]:
    """Ontario book quoting every leg with the highest combined decimal price.

    Each leg is a dict with a ``ladder`` list (as produced by :func:`price_offers`)."""
    legs = list(legs)
    allowed = set(books) & set(ON_BOOKS)
    maps = [{d["book"]: d["decimal"] for d in leg["ladder"] if d["book"] in allowed} for leg in legs]
    if not maps:
        return None, np.nan
    common = set(maps[0]).intersection(*maps[1:])
    if not common:
        return None, np.nan
    best = max(sorted(common), key=lambda b: math.prod(m[b] for m in maps))
    return best, float(math.prod(m[best] for m in maps))
