"""Pre-alert confluence checklist and second-confirmation gate.

Runs on every priced straight bet and player prop after pricing / shrinkage and
before the dashboard (``build_html_report``) and Telegram alerts publish
anything. Each candidate gets a deterministic 0.0-5.0 score from five
transparent checks:

1. **Sharp anchor**: ``+1.0`` Pinnacle no-vig benchmark, ``+0.5`` 2+ book
   Ontario consensus, ``0`` otherwise.
2. **Injury & lineup cleanliness**: ``+1.0`` when the game is not guarded and
   (props) the player's role is confirmed. Guarded game or ``ROLE UNCONFIRMED``
   is a **hard block** ($0.00). A prop with no ``role_status`` at all counts as
   ROLE UNCONFIRMED, never REGULAR.
3. **Role direction**: props ``+1.0`` when OVER sits on a PROMOTED / REGULAR
   role or UNDER on a DEMOTED / REGULAR role; OVER on DEMOTED or UNDER on
   PROMOTED is a **hard block**. Mainlines ``+1.0`` when no rotation player
   (>= 24 MPG) on the backed side (either side for totals) is QUESTIONABLE.
4. **Matchup, pace & fatigue**: ``-0.5`` when backing a team / player (side bet
   or prop OVER) in a road back-to-back, 3-in-4, 4-in-6 or Denver / Utah
   altitude-away spot; otherwise ``+1.0`` when the rest edge, opponent defense
   (pre-game opponent-adjusted DRTG vs league) or game pace (vs league)
   reinforces the pick, else ``0``.
5. **Role sample depth & form**: props ``+1.0`` with >= 3 games in tonight's
   role (``N_STARTER`` / ``N_BENCH``) and no form signal against the pick. Form
   compares the player's *unshrunk* L5 / L10 averages of the target stat with his
   unshrunk baseline: current season only once he has 5+ games this season
   (``form_scope`` = season), else across seasons. ``form fading`` (blocks the
   point on an OVER) needs both L5 and L10 below 0.92x the baseline with minutes
   not rising; ``form surging`` (blocks the point on an UNDER) needs
   L5 > L10 > baseline. Mainlines ``+1.0`` when both teams have >= 10 season
   games (``MIN_SEASON_GP``).

Prop guardrails (hard blocks, $0.00): an OVER whose L5 average is below 0.90x
the book line, unless tonight's role is ⬆️ PROMOTED; an UNDER whose L5 average
is at or above 1.15x the line while minutes rise (L5 MPG > L10 MPG + 3.0). The
``player_rebounds`` OVER edge floor (+1.0% over the prop floor) lives in the
pricer (``PricingConfig.min_edge``).

Tiers: ``>= 4.0`` 🔥 HIGH CONFLUENCE and ``3.0-3.5`` ✅ CONFIRMED keep the full
fractional-Kelly stake (1.0x); ``< 3.0`` ⚠️ LOW CONFLUENCE is zeroed and kept
off Telegram (watch-only on the dashboard); a hard block is ⛔ BLOCKED ($0.00).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from nba_quant.pricing.risk_gate import norm_name

TIER_HIGH = "🔥 HIGH CONFLUENCE"
TIER_CONFIRMED = "✅ CONFIRMED"
TIER_LOW = "⚠️ LOW CONFLUENCE"
TIER_BLOCKED = "⛔ BLOCKED"
TIER_EMOJI = {TIER_HIGH: "🔥", TIER_CONFIRMED: "✅", TIER_LOW: "⚠️", TIER_BLOCKED: "⛔"}
RISK_LOW = "⚠️ LOW CONFLUENCE"
RISK_BLOCK = "⛔ CONFLUENCE BLOCK"
OK, WARN, FAIL = "✅", "⚠️", "❌"

ROLE_PROMOTED, ROLE_DEMOTED = "⬆️ PROMOTED", "⬇️ DEMOTED"
ROLE_UNCONFIRMED, ROLE_REGULAR = "⚠️ ROLE UNCONFIRMED", "REGULAR"

CONFLUENCE_COLS = ["confluence_score", "confluence_tier", "confluence_checks", "confluence_summary",
                   "confluence_badge", "confluence_block", "confluence_mult"]


@dataclass(frozen=True)
class ConfluenceConfig:
    enabled: bool = True             # False: score only, never change stakes (diagnostics / plumbing tests)
    high_min: float = 4.0            # >= -> 🔥 HIGH CONFLUENCE
    confirmed_min: float = 3.0       # >= -> ✅ CONFIRMED, below -> ⚠️ LOW CONFLUENCE ($0.00)
    high_mult: float = 1.0           # Kelly multiplier per tier
    confirmed_mult: float = 1.0
    rotation_mpg: float = 24.0       # pillar 3 (mainlines): rotation player threshold
    min_role_games: int = 3          # pillar 5 (props): games in tonight's role
    min_season_gp: int = 10          # pillar 5 (mainlines): both teams
    drtg_margin: float = 1.0         # opponent adj. DRTG this far from league -> matchup signal
    pace_margin: float = 1.0         # expected game pace this far from league -> pace signal
    rest_edge_days: int = 1          # rest advantage that counts as an edge
    fade_ratio: float = 0.92         # L5 and L10 below this x baseline (minutes not rising) = form fading
    minutes_rise: float = 1.0        # L5 MPG this far above L10 MPG = minutes rising
    over_l5_line_ratio: float = 0.90     # OVER blocked when L5 avg < this x line (unless PROMOTED)
    under_l5_line_ratio: float = 1.15    # UNDER blocked when L5 avg >= this x line ...
    under_minutes_rise: float = 3.0      # ... and L5 MPG > L10 MPG + this

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _num(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def prop_role(row: dict) -> str:
    """A prop's role badge; empty / missing / NaN is ROLE UNCONFIRMED (never REGULAR)."""
    v = row.get("role_status")
    txt = "" if v is None or (isinstance(v, float) and math.isnan(v)) else str(v).strip()
    if txt.lower() in ("", "nan", "none") or "UNCONFIRMED" in txt.upper():
        return ROLE_UNCONFIRMED
    return txt


def _flag(v) -> bool:
    f = _num(v)
    return bool(f) if f is not None else False


def _check(key: str, icon: str, label: str, points: float, detail: str, block: bool = False) -> dict:
    return {"key": key, "icon": icon, "label": label, "points": float(points), "detail": detail, "block": block}


def tier_for(score: float, blocked: bool = False, cfg: ConfluenceConfig = ConfluenceConfig()) -> str:
    if blocked:
        return TIER_BLOCKED
    if score >= cfg.high_min - 1e-9:
        return TIER_HIGH
    if score >= cfg.confirmed_min - 1e-9:
        return TIER_CONFIRMED
    return TIER_LOW


def badge(score, tier: str) -> str:
    """Compact badge, e.g. ``4.5/5 🔥``."""
    s = _num(score)
    return "" if s is None else f"{s:.1f}/5 {TIER_EMOJI.get(tier, '')}".strip()


def summary_line(checks) -> str:
    """``✅ Pinnacle · ✅ Lineup · ✅ Role · ✅ Rest/Matchup · ⚠️ <3 role games``."""
    return " · ".join(f"{c['icon']} {c['label']}" for c in (checks or []))


def is_suppressed(row) -> bool:
    """True when a pick must stay off Telegram best-bet alerts (low confluence or hard block)."""
    tier = (row.get("confluence_tier") if hasattr(row, "get") else None) or ""
    return tier in (TIER_LOW, TIER_BLOCKED)


# --------------------------------------------------------------------------- #
# per-team context
# --------------------------------------------------------------------------- #
def _side_ctx(g: pd.Series | None, side: str) -> dict:
    """Fatigue / matchup context for ``side`` ('home' or 'away') of one game row."""
    if g is None:
        return {}
    o = "away" if side == "home" else "home"
    get = lambda k: g.get(k) if k in g else None  # noqa: E731
    return {
        "team": get(side), "opp": get(o), "is_away": side == "away",
        "b2b": _flag(get(f"{side}_b2b")), "3in4": _flag(get(f"{side}_3in4")),
        "4in6": _flag(get(f"{side}_4in6")), "alt_away": _flag(get(f"{side}_alt_away")),
        "rest": _num(get(f"{side}_rest")), "opp_rest": _num(get(f"{o}_rest")),
        "opp_b2b": _flag(get(f"{o}_b2b")), "opp_3in4": _flag(get(f"{o}_3in4")),
        "opp_4in6": _flag(get(f"{o}_4in6")), "opp_alt_away": _flag(get(f"{o}_alt_away")),
        "opp_is_away": o == "away",
        "drtg": _num(get(f"{side}_drtg")), "opp_drtg": _num(get(f"{o}_drtg")),
        "pace": _num(get(f"{side}_pace")), "opp_pace": _num(get(f"{o}_pace")),
        "lg_rtg": _num(get("lg_rtg")), "lg_pace": _num(get("lg_pace")),
        "gp": _num(get(f"{side}_gp")), "min_season_gp": _num(get("min_season_gp")),
    }


def fatigue_spots(ctx: dict, prefix: str = "") -> list[str]:
    """Spots that penalize backing a team: road B2B, 3-in-4, 4-in-6, altitude away."""
    out = []
    away = ctx.get("opp_is_away" if prefix else "is_away")
    if ctx.get(f"{prefix}b2b") and away:
        out.append("road B2B")
    if ctx.get(f"{prefix}3in4"):
        out.append("3-in-4")
    if ctx.get(f"{prefix}4in6"):
        out.append("4-in-6")
    if ctx.get(f"{prefix}alt_away"):
        out.append("altitude away")
    return out


def _game_pace(ctx: dict) -> float | None:
    p, op, lg = ctx.get("pace"), ctx.get("opp_pace"), ctx.get("lg_pace")
    if p is None or op is None or lg is None:
        return None
    return p + op - lg            # same additive form as the team model's EXP_PACE


# --------------------------------------------------------------------------- #
# pillars
# --------------------------------------------------------------------------- #
def pillar_sharp(row: dict) -> dict:
    src = str(row.get("novig_source") or "none")
    if src == "pinnacle":
        return _check("sharp", OK, "Pinnacle", 1.0, "anchored by Pinnacle no-vig consensus")
    if src == "on_consensus":
        n = int(_num(row.get("n_consensus_books")) or 0)
        return _check("sharp", WARN, f"ON consensus ({n})", 0.5, f"anchored by a {n}-book Ontario consensus")
    return _check("sharp", FAIL, "No sharp anchor", 0.0, f"benchmark source {src}: no Pinnacle or 2+ book consensus")


def pillar_lineup(row: dict, guarded: bool, guard_reason: str = "") -> dict:
    if guarded:
        return _check("lineup", FAIL, "Guarded", 0.0, guard_reason or "game guarded by the lineup / injury guard",
                      block=True)
    if row.get("market_type") == "prop" and prop_role(row) == ROLE_UNCONFIRMED:
        return _check("lineup", FAIL, "Role unconfirmed", 0.0, "starting role not confirmed yet", block=True)
    return _check("lineup", OK, "Lineup", 1.0, "game unguarded" +
                  (" and role confirmed" if row.get("market_type") == "prop" else ""))


def pillar_role_prop(row: dict) -> dict:
    role = prop_role(row)
    sel = str(row.get("selection") or "").lower()
    if role == ROLE_UNCONFIRMED:
        return _check("role", FAIL, "Role unknown", 0.0, "role unconfirmed: direction can't be checked")
    if sel == "over" and role == ROLE_DEMOTED:
        return _check("role", FAIL, "OVER on DEMOTED", 0.0, "betting OVER on a demoted player", block=True)
    if sel == "under" and role == ROLE_PROMOTED:
        return _check("role", FAIL, "UNDER on PROMOTED", 0.0, "betting UNDER on a promoted player", block=True)
    if (sel == "over" and role in (ROLE_PROMOTED, ROLE_REGULAR)) or \
            (sel == "under" and role in (ROLE_DEMOTED, ROLE_REGULAR)):
        return _check("role", OK, "Role", 1.0, f"{sel.upper()} aligns with {role} role")
    return _check("role", WARN, "Role", 0.0, f"{sel.upper()} vs {role}: no alignment")


def rotation_questionable(teams, key_players: pd.DataFrame | None, injuries: pd.DataFrame | None,
                          cfg: ConfluenceConfig = ConfluenceConfig()) -> list[str]:
    """Rotation players (>= ``rotation_mpg`` recent MPG) on ``teams`` listed QUESTIONABLE."""
    if injuries is None or not len(injuries) or key_players is None or not len(key_players):
        return []
    inj = injuries.copy()
    inj["status"] = inj["status"].astype(str).str.upper().str.strip()
    q = inj[inj["status"].eq("QUESTIONABLE") & inj["team"].isin(list(teams))]
    if q.empty:
        return []
    kp = key_players[key_players["team"].isin(list(teams))]
    kp = kp[pd.to_numeric(kp["avg_min"], errors="coerce") >= cfg.rotation_mpg - 1e-9]
    rot = {(t, norm_name(p)) for t, p in zip(kp["team"], kp["player"])}
    return [f"{r.player} ({r.team})" for r in q.itertuples(index=False) if (r.team, norm_name(r.player)) in rot]


def pillar_role_mainline(row: dict, teams, key_players, injuries, cfg: ConfluenceConfig) -> dict:
    qs = rotation_questionable(teams, key_players, injuries, cfg)
    if qs:
        return _check("role", WARN, "Rotation Q", 0.0, f"{cfg.rotation_mpg:.0f}+ MPG rotation player QUESTIONABLE: "
                      + ", ".join(qs))
    return _check("role", OK, "Rotation", 1.0, f"no {cfg.rotation_mpg:.0f}+ MPG rotation player questionable")


def pillar_matchup(row: dict, ctx: dict, cfg: ConfluenceConfig) -> dict:
    """Pillar 4. ``ctx`` is the pick's team side (props: the player's team; totals: home side)."""
    if not ctx:
        return _check("matchup", WARN, "No matchup data", 0.0, "no schedule / matchup context for this game")
    mk, sel = row.get("market"), str(row.get("selection") or "").lower()
    lg_rtg = ctx.get("lg_rtg")
    gp = _game_pace(ctx)
    fav, why = [], []
    if mk == "totals":
        d1, d2 = ctx.get("drtg"), ctx.get("opp_drtg")
        avg_d = (d1 + d2) / 2 if d1 is not None and d2 is not None else None
        sign = 1 if sel == "over" else -1
        if gp is not None and ctx.get("lg_pace") is not None and sign * (gp - ctx["lg_pace"]) >= cfg.pace_margin:
            fav.append(f"pace {gp:.1f} vs lg {ctx['lg_pace']:.1f}")
        if avg_d is not None and lg_rtg is not None and sign * (avg_d - lg_rtg) >= cfg.drtg_margin:
            fav.append(f"defenses {avg_d:.1f} DRTG vs lg {lg_rtg:.1f}")
        if fav:
            return _check("matchup", OK, "Pace/Matchup", 1.0, "; ".join(fav))
        return _check("matchup", WARN, "Neutral matchup", 0.0, "pace and defenses near league average")

    backing = mk in ("h2h", "spreads") or sel == "over"     # side bet or prop OVER backs the team / player
    spots = fatigue_spots(ctx)
    if backing and spots:
        return _check("matchup", FAIL, "Fatigue: " + "/".join(spots), -0.5,
                      f"backing {ctx.get('team')} in a {', '.join(spots)} spot")
    opp_spots = fatigue_spots(ctx, prefix="opp_")
    rest, orest = ctx.get("rest"), ctx.get("opp_rest")
    opp_d = ctx.get("opp_drtg")
    if backing:
        if opp_spots:
            fav.append(f"{ctx.get('opp')} in {', '.join(opp_spots)} spot")
        if rest is not None and orest is not None and min(rest, 7) - min(orest, 7) >= cfg.rest_edge_days:
            fav.append(f"rest edge {rest:.0f}d vs {orest:.0f}d")
        if opp_d is not None and lg_rtg is not None and opp_d - lg_rtg >= cfg.drtg_margin:
            fav.append(f"{ctx.get('opp')} defense {opp_d:.1f} DRTG vs lg {lg_rtg:.1f}")
        if mk not in ("h2h", "spreads") and gp is not None and ctx.get("lg_pace") is not None \
                and gp - ctx["lg_pace"] >= cfg.pace_margin:
            fav.append(f"pace {gp:.1f} vs lg {ctx['lg_pace']:.1f}")
    else:                                                    # prop UNDER: fatigue / tough D / slow pace help
        if spots:
            fav.append(f"{ctx.get('team')} in {', '.join(spots)} spot")
        if opp_d is not None and lg_rtg is not None and lg_rtg - opp_d >= cfg.drtg_margin:
            fav.append(f"{ctx.get('opp')} defense {opp_d:.1f} DRTG vs lg {lg_rtg:.1f}")
        if gp is not None and ctx.get("lg_pace") is not None and ctx["lg_pace"] - gp >= cfg.pace_margin:
            fav.append(f"pace {gp:.1f} vs lg {ctx['lg_pace']:.1f}")
    if fav:
        return _check("matchup", OK, "Rest/Matchup", 1.0, "; ".join(fav))
    return _check("matchup", WARN, "Neutral matchup", 0.0, "no rest, defense or pace edge")


def _active_role(p: dict) -> str | None:
    ts = p.get("today_starter")
    if ts is not None and not (isinstance(ts, float) and math.isnan(ts)):
        return "STARTER" if bool(ts) else "BENCH"
    basis = str(p.get("role_basis") or "").upper()
    if basis in ("STARTER", "BENCH"):
        return basis
    st = _num(p.get("starter"))
    return None if st is None else ("STARTER" if st >= 0.5 else "BENCH")


def form_stats(p: dict | None, stat: str) -> dict:
    """Unshrunk form for ``stat`` from a slate.players row: L5 / L10 / baseline averages and minutes."""
    p = p or {}
    s = (stat or "").lower()
    return {"l5": _num(p.get(f"l5_{s}")), "l10": _num(p.get(f"l10_{s}")), "base": _num(p.get(f"base_{s}")),
            "min_l5": _num(p.get("l5_min")), "min_l10": _num(p.get("l10_min")),
            "scope": str(p.get("form_scope") or "") or "all"}


def minutes_rising(f: dict, margin: float) -> bool:
    return f["min_l5"] is not None and f["min_l10"] is not None and f["min_l5"] > f["min_l10"] + margin


def form_state(f: dict, cfg: ConfluenceConfig = ConfluenceConfig()) -> str | None:
    """``fading``, ``surging``, ``steady`` or None (no data). Apples to apples: unshrunk vs unshrunk."""
    l5, l10, base = f["l5"], f["l10"], f["base"]
    if l5 is None or l10 is None or base is None or base <= 0:
        return None
    if l5 < cfg.fade_ratio * base and l10 < cfg.fade_ratio * base and not minutes_rising(f, cfg.minutes_rise):
        return "fading"
    if l5 > l10 > base:
        return "surging"
    return "steady"


def pillar_depth_prop(row: dict, player: dict | None, stat: str | None, cfg: ConfluenceConfig) -> dict:
    if not player:
        return _check("depth", WARN, "No role sample", 0.0, "player not found on the projection slate")
    role = _active_role(player)
    n = _num(player.get("n_starter" if role == "STARTER" else "n_bench")) if role else None
    if n is None or n < cfg.min_role_games:
        return _check("depth", WARN, f"<{cfg.min_role_games} role games", 0.0,
                      f"{int(n or 0)} prior game(s) as {(role or 'unknown').lower()}: relying on the role prior")
    f = form_stats(player, stat or "")
    state = form_state(f, cfg)
    if state is None:
        return _check("depth", WARN, "No form data", 0.0, f"{int(n)} {role.lower()} games but no L5 / L10 form data")
    scope = "season" if f["scope"] == "season" else "recent"
    form = f"{(stat or '').upper()} L5 {f['l5']:.1f} / L10 {f['l10']:.1f} vs {scope} avg {f['base']:.1f}"
    sel = str(row.get("selection") or "").lower()
    if sel == "over" and state == "fading":
        return _check("depth", WARN, "Form fading", 0.0, f"{int(n)} {role.lower()} games but {form} "
                      "(both below 0.92x, minutes not rising) runs against the OVER")
    if sel == "under" and state == "surging":
        return _check("depth", WARN, "Form surging", 0.0, f"{int(n)} {role.lower()} games but {form} "
                      "(L5 > L10 > avg) runs against the UNDER")
    return _check("depth", OK, f"{int(n)} role games", 1.0, f"{int(n)} {role.lower()} games; {form} ({state})")


def guardrail_prop(row: dict, player: dict | None, stat: str | None, role: str,
                   cfg: ConfluenceConfig) -> dict | None:
    """Hard block for an OVER far above recent production or an UNDER against a rising role; None if clear."""
    line = _num(row.get("line"))
    f = form_stats(player, stat or "")
    l5 = f["l5"]
    if line is None or line <= 0 or l5 is None:
        return None
    sel = str(row.get("selection") or "").lower()
    if sel == "over" and l5 < cfg.over_l5_line_ratio * line and role != ROLE_PROMOTED:
        return _check("guard", FAIL, "L5 below line", 0.0, f"L5 avg {l5:.1f} < {cfg.over_l5_line_ratio:.2f}x line "
                      f"{line:g} with no PROMOTED role", block=True)
    if sel == "under" and l5 >= cfg.under_l5_line_ratio * line and minutes_rising(f, cfg.under_minutes_rise):
        return _check("guard", FAIL, "L5 over line, min rising", 0.0,
                      f"L5 avg {l5:.1f} >= {cfg.under_l5_line_ratio:.2f}x line {line:g} and L5 MPG "
                      f"{f['min_l5']:.1f} > L10 MPG {f['min_l10']:.1f} + {cfg.under_minutes_rise:g}", block=True)
    return None


def pillar_depth_mainline(ctx: dict, cfg: ConfluenceConfig) -> dict:
    gp = ctx.get("min_season_gp") if ctx else None
    if gp is None:
        return _check("depth", WARN, "No GP data", 0.0, "season games played unavailable")
    if gp >= cfg.min_season_gp:
        return _check("depth", OK, "Sample", 1.0, f"both teams {int(gp)}+ season games")
    return _check("depth", WARN, f"<{cfg.min_season_gp} GP", 0.0, f"a team has only {int(gp)} season games")


# --------------------------------------------------------------------------- #
# slate
# --------------------------------------------------------------------------- #
def evaluate_confluence(priced: pd.DataFrame, *, games: pd.DataFrame | None = None,
                        players: pd.DataFrame | None = None, guards: pd.DataFrame | None = None,
                        key_players: pd.DataFrame | None = None, injuries: pd.DataFrame | None = None,
                        cfg: ConfluenceConfig = ConfluenceConfig()) -> pd.DataFrame:
    """Score every priced row; adds :data:`CONFLUENCE_COLS` (stakes untouched)."""
    from nba_quant.pricing.ontario_pricer import PROP_MARKET_STAT
    out = priced.copy()
    if out.empty:
        for c in CONFLUENCE_COLS:
            out[c] = pd.Series(dtype=object)
        return out
    gmap = {str(r["event_id"]): r for _, r in games.iterrows()} if games is not None and len(games) else {}
    pmap: dict = {}
    if players is not None and len(players):
        for p in players.to_dict(orient="records"):
            pmap.setdefault((str(p["event_id"]), str(p["player"])), p)
    gd = {}
    if guards is not None and len(guards):
        for r in guards.to_dict(orient="records"):
            gd[str(r["event_id"])] = (bool(r.get("guarded")), str(r.get("reason") or ""))
    scores, tiers, checks_col, sums, badges, blocks, mults, roles_col = [], [], [], [], [], [], [], []
    ex_scores, ex_tiers, ex_blocks = [], [], []
    for row in out.to_dict(orient="records"):
        eid = str(row.get("event_id"))
        g = gmap.get(eid)
        guarded, reason = gd.get(eid, (bool(row.get("guarded")), str(row.get("guard_reason") or "")))
        is_prop = row.get("market_type") == "prop"
        p = pmap.get((eid, str(row.get("player") or ""))) if is_prop else None
        rs = row.get("role_status")
        if is_prop and p and (rs is None or (isinstance(rs, float) and math.isnan(rs)) or not str(rs).strip()):
            row["role_status"] = p.get("role_status")       # missing on the priced row: take the slate's badge
        if is_prop:
            row["role_status"] = prop_role(row)
            roles_col.append(row["role_status"])
        else:
            roles_col.append(row.get("role_status") if isinstance(row.get("role_status"), str) else "")
        if is_prop:
            side = None
            if g is not None:
                team = str(row.get("team") or (p or {}).get("team") or "")
                side = "home" if team == str(g.get("home")) else ("away" if team == str(g.get("away")) else None)
            ctx = _side_ctx(g, side) if side else {}
            teams = []
        else:
            sel = str(row.get("selection") or "").lower()
            side = sel if sel in ("home", "away") else "home"
            ctx = _side_ctx(g, side)
            teams = ([ctx.get("team")] if sel in ("home", "away") else [ctx.get("team"), ctx.get("opp")]) if ctx else []
        checks = [pillar_sharp(row), pillar_lineup(row, guarded, reason)]
        if is_prop:
            checks.append(pillar_role_prop(row))
        else:
            checks.append(pillar_role_mainline(row, [t for t in teams if t], key_players, injuries, cfg))
        checks.append(pillar_matchup(row, ctx, cfg))
        if is_prop:
            stat = PROP_MARKET_STAT.get(row.get("market"))
            checks.append(pillar_depth_prop(row, p, stat, cfg))
            guard = guardrail_prop(row, p, stat, row["role_status"], cfg)
            if guard:
                checks.append(guard)
        else:
            checks.append(pillar_depth_mainline(ctx, cfg))
        score = float(min(5.0, max(0.0, sum(c["points"] for c in checks))))
        blocked = any(c["block"] for c in checks)
        tier = tier_for(score, blocked, cfg)
        # display only: the same row scored as if the injury guard were clear (Prop Tracker ranking)
        ex = [pillar_lineup(row, False) if (guarded and c["key"] == "lineup") else c for c in checks]
        ex_score = float(min(5.0, max(0.0, sum(c["points"] for c in ex))))
        ex_block = any(c["block"] for c in ex)
        ex_scores.append(ex_score)
        ex_tiers.append(tier_for(ex_score, ex_block, cfg))
        ex_blocks.append(ex_block)
        scores.append(score)
        tiers.append(tier)
        checks_col.append(checks)
        sums.append(summary_line(checks))
        badges.append(badge(score, tier))
        blocks.append(blocked)
        mults.append(cfg.high_mult if tier == TIER_HIGH else (cfg.confirmed_mult if tier == TIER_CONFIRMED else 0.0))
    out["role_status"] = roles_col
    out["confluence_score"] = scores
    out["confluence_tier"] = tiers
    out["confluence_checks"] = checks_col
    out["confluence_summary"] = sums
    out["confluence_badge"] = badges
    out["confluence_block"] = blocks
    out["confluence_mult"] = mults
    out["confluence_score_ex_guard"] = ex_scores
    out["confluence_tier_ex_guard"] = ex_tiers
    out["confluence_block_ex_guard"] = ex_blocks
    return out


def apply_confluence_staking(scored: pd.DataFrame) -> pd.DataFrame:
    """Scale stakes by tier: HIGH / CONFIRMED x1.0, LOW and BLOCKED to $0.00 (watch-only)."""
    out = scored.copy()
    if out.empty or "confluence_tier" not in out:
        return out
    mult = pd.to_numeric(out["confluence_mult"], errors="coerce").fillna(0.0)
    tier = out["confluence_tier"].astype(str)
    st = pd.to_numeric(out["stake"], errors="coerce").fillna(0.0)
    out["stake_pre_confluence"] = st
    if "kelly_frac" in out:
        out["kelly_frac"] = pd.to_numeric(out["kelly_frac"], errors="coerce").fillna(0.0) * mult
    out["stake"] = np.floor(st * mult * 100 + 1e-9) / 100
    risk = out["risk_flag"].fillna("").astype(str) if "risk_flag" in out else pd.Series("", index=out.index)
    actionable = out["edge_flag"].eq("actionable") if "edge_flag" in out else pd.Series(True, index=out.index)
    flag = actionable & risk.eq("")
    out["risk_flag"] = risk
    out.loc[flag & tier.eq(TIER_BLOCKED), "risk_flag"] = RISK_BLOCK
    out.loc[flag & tier.eq(TIER_LOW), "risk_flag"] = RISK_LOW
    out["confluence_watch"] = actionable & tier.isin([TIER_LOW, TIER_BLOCKED])
    out["approved"] = out["stake"] > 0
    return out


def apply_confluence(priced: pd.DataFrame, **kw) -> pd.DataFrame:
    """:func:`evaluate_confluence` then :func:`apply_confluence_staking`."""
    cfg = kw.pop("cfg", ConfluenceConfig())
    scored = evaluate_confluence(priced, cfg=cfg, **kw)
    return apply_confluence_staking(scored) if cfg.enabled else scored


def sort_by_confluence(df: pd.DataFrame) -> pd.DataFrame:
    """Highest confluence first, then highest edge."""
    if df is None or df.empty or "confluence_score" not in df:
        return df
    return df.assign(_e=pd.to_numeric(df.get("edge"), errors="coerce").fillna(-1e9)) \
        .sort_values(["confluence_score", "_e"], ascending=[False, False], kind="mergesort").drop(columns="_e")
