"""0-100 Hybrid Confluence Score for player props (quant model + matchup narrative).

Runs inside :func:`nba_quant.report.build_html_report.price_and_gate`, after the
singles are priced and gated (so every prop row already carries the shrunk edge,
no-vig benchmark, Monte Carlo probability, role badge and the 5-pillar confluence
checks) and adds
``hybrid_score`` (0-100), ``hybrid_tier`` and ``hybrid_pillars``. It never
changes a single's stake: it feeds the parallel shadow ledger, the Prop Tracker
export and the parlay tier gate (:mod:`nba_quant.pricing.parlays`).

Pillars
    1. **Quant Model Signal (0-45)**: shrinkage-adjusted edge (20; 12 points at
       the 4.5% prop floor, 20 at 10%+, a sub-floor edge scales 0-8), sharp
       anchor (12; Pinnacle 12, Ontario consensus 8 +1 per book past 2 up to
       10, single book 2) and the Monte Carlo probability (13; 0-9 as the raw
       sim probability goes 50% -> 65%, +4 when it sits above the no-vig price).
    2. **Role & Lineup Integrity (0-20)**: role alignment (12; OVER on
       ⬆️ PROMOTED / UNDER on ⬇️ DEMOTED 12, REGULAR 10, unconfirmed or against
       the role 0) and L5 guardrail compliance (8; L5 on the right side of the
       line 8, inside the guardrail band 5, no L5 data 3, guardrail hit 0).
    3. **Play-Type & Zone Narrative Matchup (0-20)**: OVER: dominant play type
       facing a bottom-12 defense (``#19-#30``) 8 (10 at ``#25+``), dominant
       zone ``#19-#30`` 6 (7 at ``#25+``), matchup grade A+/A 3, B+/B 2, C+ 1.
       UNDER mirrors it against top-10 defenses (``#1-#10``; 10 / 7 at
       ``#1-#5``) and grades F/D 3, C 2, C+ 1.
    4. **Conditional Game-Log & Teammate Split Support (0-15)**: hit rate over
       the last 20 games inside the expected minutes band (``proj_min ± 5``)
       (8; >= 70% 8, >= 60% 6, >= 50% 3, half credit when fewer than 3 games
       sit in the band), teammate On/Off boost for OUT / DOUBTFUL teammates
       (4; delta in the pick's direction >= 1.5 4, > 0 2, no injured key
       teammate 1) and the blowout check (3; ``|spread| < 9.5`` 3, a
       ``>= 9.5`` spread 0 for an OVER and 3 for an UNDER).

A prop the 5-pillar gate hard-blocks (guarded game, role unconfirmed, OVER
on DEMOTED, UNDER on PROMOTED, L5 guardrail) keeps its score but is capped to
``WATCH_LOW`` (``hybrid_block`` True).

Tiers: ``DIAMOND_HYBRID`` 80-100, ``STRONG_CONFLUENCE`` 65-79,
``MODEL_ONLY`` 50-64, ``WATCH_LOW`` < 50.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from nba_quant.data.matchup_profiles import profile_for
from nba_quant.pricing.confluence import (ROLE_DEMOTED, ROLE_PROMOTED, ROLE_REGULAR, ROLE_UNCONFIRMED, prop_role)

DIAMOND, STRONG, MODEL_ONLY, WATCH_LOW = "DIAMOND_HYBRID", "STRONG_CONFLUENCE", "MODEL_ONLY", "WATCH_LOW"
SHADOW_TIERS = (DIAMOND, STRONG)
HYBRID_COLS = ["hybrid_score", "hybrid_tier", "hybrid_pillars", "hybrid_block", "matchup_grade", "dpt", "dsz"]
STAT_KEY = {"PTS": "pts", "REB": "reb", "AST": "ast", "FG3M": "fg3m", "PRA": "pra", "PR": "pr", "PA": "pa", "RA": "ra"}


@dataclass(frozen=True)
class HybridConfig:
    min_edge: float = 0.045          # prop edge floor (pillar 1)
    full_edge: float = 0.10          # edge that earns the full 20 edge points
    weak_def_rank: int = 19          # OVER narrative: #19-#30
    very_weak_def_rank: int = 25
    strong_def_rank: int = 10        # UNDER narrative: #1-#10
    very_strong_def_rank: int = 5
    minutes_band: float = 5.0        # proj_min ± this
    min_band_games: int = 3
    blowout_spread: float = 9.5
    split_boost: float = 1.5
    diamond_min: float = 80.0
    strong_min: float = 65.0
    model_only_min: float = 50.0

    def to_dict(self) -> dict:
        return asdict(self)


def _num(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def tier_for(score: float, blocked: bool = False, cfg: HybridConfig = HybridConfig()) -> str:
    if blocked:
        return WATCH_LOW
    if score >= cfg.diamond_min - 1e-9:
        return DIAMOND
    if score >= cfg.strong_min - 1e-9:
        return STRONG
    if score >= cfg.model_only_min - 1e-9:
        return MODEL_ONLY
    return WATCH_LOW


# --------------------------------------------------------------------------- #
# Pillar 1: quant model signal (0-45)
# --------------------------------------------------------------------------- #
def pillar_quant(row: dict, cfg: HybridConfig = HybridConfig()) -> dict:
    edge = _num(row.get("edge")) or 0.0
    if edge >= cfg.min_edge:
        e_pts = 12.0 + 8.0 * min(1.0, (edge - cfg.min_edge) / max(cfg.full_edge - cfg.min_edge, 1e-9))
    else:
        e_pts = 8.0 * max(0.0, edge) / cfg.min_edge
    src = str(row.get("novig_source") or "none")
    if src == "pinnacle":
        a_pts = 12.0
    elif src == "on_consensus":
        n = int(_num(row.get("n_consensus_books")) or 2)
        a_pts = min(10.0, 8.0 + max(0, n - 2))
    elif src == "single_book":
        a_pts = 2.0
    else:
        a_pts = 0.0
    mc, nv = _num(row.get("model_p_raw")), _num(row.get("novig_p"))
    m_pts = 0.0
    if mc is not None:
        m_pts = 9.0 * float(np.clip((mc - 0.50) / 0.15, 0.0, 1.0))
        if nv is not None and mc > nv:
            m_pts += 4.0
    pts = e_pts + a_pts + m_pts
    return {"key": "quant", "points": round(pts, 2), "max": 45,
            "detail": f"edge {edge:+.1%} ({e_pts:.1f}), anchor {src} ({a_pts:.0f}), MC "
                      + (f"{mc:.1%}" if mc is not None else "n/a") + f" ({m_pts:.1f})"}


# --------------------------------------------------------------------------- #
# Pillar 2: role & lineup integrity (0-20)
# --------------------------------------------------------------------------- #
def _l5(row: dict, stat: str) -> float | None:
    for k in (f"l5_{stat.lower()}", f"L5_{stat}"):
        v = _num(row.get(k))
        if v is not None:
            return v
    return None


def pillar_role(row: dict, stat: str, player: dict | None) -> dict:
    sel = str(row.get("selection") or "").lower()
    role = prop_role(row)
    if bool(row.get("guarded")):
        return {"key": "role", "points": 0.0, "max": 20, "detail": "guarded game"}
    if role == ROLE_UNCONFIRMED:
        r_pts, why = 0.0, "role unconfirmed"
    elif (sel == "over" and role == ROLE_PROMOTED) or (sel == "under" and role == ROLE_DEMOTED):
        r_pts, why = 12.0, f"{sel.upper()} on {role}"
    elif role == ROLE_REGULAR:
        r_pts, why = 10.0, "REGULAR role"
    else:
        r_pts, why = 0.0, f"{sel.upper()} against {role}"
    guard_hit = any(c.get("key") == "guard" and c.get("block") for c in (row.get("confluence_checks") or [])
                    if isinstance(c, dict))
    line = _num(row.get("line"))
    l5 = _l5(player or {}, stat) if player else None
    if l5 is None:
        l5 = _l5(row, stat)
    if guard_hit:
        g_pts, gwhy = 0.0, "L5 guardrail hit"
    elif l5 is None or line is None or line <= 0:
        g_pts, gwhy = 3.0, "no L5 data"
    elif sel == "over":
        g_pts = 8.0 if l5 >= line else (5.0 if l5 >= 0.90 * line else 0.0)
        gwhy = f"L5 {l5:.1f} vs line {line:g}"
    else:
        g_pts = 8.0 if l5 <= line else (5.0 if l5 < 1.15 * line else 0.0)
        gwhy = f"L5 {l5:.1f} vs line {line:g}"
    return {"key": "role", "points": r_pts + g_pts, "max": 20, "detail": f"{why}; {gwhy}"}


# --------------------------------------------------------------------------- #
# Pillar 3: play-type & zone narrative (0-20)
# --------------------------------------------------------------------------- #
OVER_GRADE = {"A+": 3, "A": 3, "B+": 2, "B": 2, "C+": 1}
UNDER_GRADE = {"F": 3, "D": 3, "C": 2, "C+": 1}


def pillar_narrative(row: dict, profile: dict | None, cfg: HybridConfig = HybridConfig()) -> dict:
    if not profile:
        return {"key": "narrative", "points": 0.0, "max": 20, "detail": "no matchup profile"}
    sel = str(row.get("selection") or "").lower()
    dpt = (profile.get("dpt") or [None])[0]
    zone = next((z for z in profile.get("dsz") or [] if z.get("kind") == "zone"), None)
    pts, why = 0.0, []

    def score(item, hi, top):
        rk = (item or {}).get("opp_def_rank")
        if rk is None:
            return 0.0
        if sel == "over":
            return float(top) if rk >= cfg.very_weak_def_rank else (float(hi) if rk >= cfg.weak_def_rank else 0.0)
        return float(top) if rk <= cfg.very_strong_def_rank else (float(hi) if rk <= cfg.strong_def_rank else 0.0)

    p1, p2 = score(dpt, 8, 10), score(zone, 6, 7)
    g = str(profile.get("grade") or "")
    p3 = float((OVER_GRADE if sel == "over" else UNDER_GRADE).get(g, 0))
    pts = p1 + p2 + p3
    if dpt:
        why.append(dpt.get("label", ""))
    if zone:
        why.append(zone.get("label", ""))
    why.append(f"grade {g or 'n/a'}")
    return {"key": "narrative", "points": pts, "max": 20, "detail": "; ".join(why)}


# --------------------------------------------------------------------------- #
# Pillar 4: conditional game log & teammate splits (0-15)
# --------------------------------------------------------------------------- #
def band_hit_rate(log: list[dict], stat: str, line: float, sel: str, proj_min: float | None,
                  band: float = 5.0) -> tuple[float | None, int, int]:
    """(hit rate, games used, games in band). Falls back to every game when ``proj_min`` is unknown."""
    key = STAT_KEY.get(stat.upper(), stat.lower())
    rows = [g for g in log or [] if _num(g.get(key)) is not None]
    in_band = [g for g in rows if proj_min is not None and _num(g.get("min")) is not None
               and abs(float(g["min"]) - proj_min) <= band] if proj_min is not None else []
    use = in_band if in_band else rows
    if not use:
        return None, 0, 0
    hits = sum((float(g[key]) > line) if sel == "over" else (float(g[key]) < line) for g in use)
    return hits / len(use), len(use), len(in_band)


def pillar_gamelog(row: dict, stat: str, profile: dict | None, proj_min: float | None, spread: float | None,
                   cfg: HybridConfig = HybridConfig()) -> dict:
    sel = str(row.get("selection") or "").lower()
    line = _num(row.get("line"))
    why = []
    h_pts = 0.0
    if profile and line is not None:
        rate, n, n_band = band_hit_rate(profile.get("game_log") or [], stat, line, sel, proj_min, cfg.minutes_band)
        if rate is not None:
            h_pts = 8.0 if rate >= 0.70 else (6.0 if rate >= 0.60 else (3.0 if rate >= 0.50 else 0.0))
            if n_band < cfg.min_band_games:
                h_pts /= 2.0
            why.append(f"hit {rate:.0%} in {n} game(s)" + (" (min band)" if n_band >= cfg.min_band_games
                                                            else " (all games, half credit)"))
    key = STAT_KEY.get(stat.upper(), stat.lower())
    splits = (profile or {}).get("splits") or []
    if not splits:
        s_pts = 1.0
        why.append("no injured key teammate")
    else:
        deltas = [_num((s.get("delta") or {}).get(key)) for s in splits if (s.get("games_without") or 0) > 0]
        deltas = [d for d in deltas if d is not None]
        tot = sum(deltas) if deltas else 0.0
        signed = tot if sel == "over" else -tot
        s_pts = 4.0 if signed >= cfg.split_boost else (2.0 if signed > 0 else 0.0)
        why.append(f"teammate split {tot:+.1f} {key}" if deltas else "teammate split: no games without")
    sp = _num(spread)
    if sp is None or abs(sp) < cfg.blowout_spread:
        b_pts = 3.0
        why.append("no blowout risk" if sp is not None else "spread n/a")
    else:
        b_pts = 0.0 if sel == "over" else 3.0
        why.append(f"blowout spread {sp:+.1f}")
    return {"key": "gamelog", "points": h_pts + s_pts + b_pts, "max": 15, "detail": "; ".join(why)}


# --------------------------------------------------------------------------- #
# Slate
# --------------------------------------------------------------------------- #
def game_spreads(final: pd.DataFrame, games: pd.DataFrame | None = None) -> dict[str, float]:
    """event_id -> home spread line: the market home spread when quoted, else the model's (-pred_spread)."""
    out: dict[str, float] = {}
    if games is not None and len(games) and "pred_spread" in games:
        for e, s in zip(games["event_id"].astype(str), games["pred_spread"]):
            if _num(s) is not None:
                out[e] = -float(s)
    if final is not None and len(final) and "market" in final:
        sp = final[(final["market"] == "spreads") & (final["selection"] == "home")]
        for e, ln in zip(sp["event_id"].astype(str), sp["line"]):
            if _num(ln) is not None:
                out[e] = float(ln)
    return out


def score_props(final: pd.DataFrame, profiles: dict | None, *, players: pd.DataFrame | None = None,
                games: pd.DataFrame | None = None, cfg: HybridConfig = HybridConfig()) -> pd.DataFrame:
    """Every prop row with :data:`HYBRID_COLS` added (mainlines dropped). Stakes untouched."""
    from nba_quant.pricing.ontario_pricer import PROP_MARKET_STAT
    if final is None or not len(final):
        return pd.DataFrame(columns=list(getattr(final, "columns", [])) + HYBRID_COLS)
    props = final[final["market_type"].eq("prop")].copy() if "market_type" in final else \
        final[final["market"].isin(PROP_MARKET_STAT)].copy()
    if props.empty:
        for c in HYBRID_COLS:
            props[c] = pd.Series(dtype=object)
        return props
    pmap = {}
    if players is not None and len(players):
        for p in players.to_dict(orient="records"):
            pmap.setdefault((str(p["event_id"]), str(p["player"])), p)
    spreads = game_spreads(final, games)
    cols = {c: [] for c in HYBRID_COLS}
    ex_scores, ex_tiers = [], []
    for row in props.to_dict(orient="records"):
        stat = PROP_MARKET_STAT.get(row.get("market"), "PTS")
        p = pmap.get((str(row.get("event_id")), str(row.get("player") or "")))
        team = row.get("team") or (p or {}).get("team")
        prof = profile_for(profiles, row.get("player"), team)
        pillars = [pillar_quant(row, cfg), pillar_role(row, stat, p), pillar_narrative(row, prof, cfg),
                   pillar_gamelog(row, stat, prof, _num((p or {}).get("proj_min")),
                                  spreads.get(str(row.get("event_id"))), cfg)]
        score = round(float(np.clip(sum(x["points"] for x in pillars), 0, 100)), 1)
        blocked = bool(row.get("confluence_block")) or bool(row.get("guarded"))
        # display only: the score / tier as if the injury guard were clear (Prop Tracker ranking for a
        # guarded game; stakes and the shadow ledger keep the guarded values)
        if bool(row.get("guarded")):
            clear = {**row, "guarded": False}
            role_ex = pillar_role(clear, stat, p)
            ex_score = round(float(np.clip(score - pillars[1]["points"] + role_ex["points"], 0, 100)), 1)
            ex_block = row.get("confluence_block_ex_guard")
            if ex_block is None or (isinstance(ex_block, float) and np.isnan(ex_block)):
                ex_block = row.get("confluence_block")
            ex_block = bool(ex_block) if isinstance(ex_block, (bool, np.bool_)) else False
            ex_scores.append(ex_score)
            ex_tiers.append(tier_for(ex_score, ex_block, cfg))
        else:
            ex_scores.append(score)
            ex_tiers.append(tier_for(score, blocked, cfg))
        cols["hybrid_score"].append(score)
        cols["hybrid_tier"].append(tier_for(score, blocked, cfg))
        cols["hybrid_pillars"].append(pillars)
        cols["hybrid_block"].append(blocked)
        cols["matchup_grade"].append((prof or {}).get("grade"))
        cols["dpt"].append([d.get("label") for d in (prof or {}).get("dpt") or []])
        cols["dsz"].append([d.get("label") for d in (prof or {}).get("dsz") or []])
    for c, v in cols.items():
        props[c] = v
    props["hybrid_score_ex_guard"] = ex_scores
    props["hybrid_tier_ex_guard"] = ex_tiers
    return props.sort_values("hybrid_score", ascending=False, kind="mergesort").reset_index(drop=True)
