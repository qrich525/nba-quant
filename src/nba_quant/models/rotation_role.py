"""Five-tier rotation role taxonomy for tonight's projected players.

Every projected player gets one ``ROLE`` (exported as ``role_tier`` /
``roleTier``), first match wins:

1. ``LIMITED``: fringe or minutes-capped. Projected under ``limited_min``
   (16.0) minutes, or returning from an injury absence on a minutes
   restriction (the injury-report note says so).
2. ``SPOT_START``: started under 50% of his last 10 games but is in tonight's
   confirmed (``today_starter``) or projected (``projected_starter``, used
   only while the team has no confirmed five) starting five
   (:mod:`nba_quant.data.starting_lineups`), or is projected on starter-level
   minutes (>= ``spot_start_min``, 24.0) because a primary starter on his team
   (at his position when both positions are known) is ``OUT``.
3. ``ROLE_BUMP``: stays in his usual tier (``STARTER`` / ``ROTATION``) but gets
   a teammate-absence boost from an ``OUT`` teammate: >= ``bump_min`` (+1.5)
   projected minutes over his usual minutes, or >= ``bump_usg`` (+2.0) USG%.
4. ``STARTER``: started >= 50% of his last 10 games, no active bump.
5. ``ROTATION``: started < 50% of his last 10 games, >= 16.0 projected minutes,
   no spot start or bump.

This is a *display / export* taxonomy. It does not replace ``ROLE_STATUS``
(PROMOTED / DEMOTED / ROLE UNCONFIRMED / REGULAR from
:func:`nba_quant.models.prop_model.assign_role_status`), which still drives the
risk-gate stability checks, the $0 unconfirmed hold and the confluence role
pillar. Nor does it change any projection: the bump numbers are estimates for
the badge and ``roleBumpText`` only.

Bump estimates. ``OUT`` teammates are the team's key-player rows
(:func:`nba_quant.pricing.risk_gate.identify_key_players`: ``avg_min``,
``usage_share``, ``starter_rate``) whose injury status is ``OUT`` and who average
at least ``out_min_floor`` minutes. With ``U`` their summed team usage share,
each teammate's projected share rises by ``U / (1 - U)`` of his own share, and
only ``usg_redistribution`` (35%) of that is assumed to reach any one player.
His on-court USG% is ``usage_share x 48 / avg_min``; the USG% bump is that
times ``usg_redistribution x U / (1 - U)``. The PTS split applies the same
factor to his projected points. The minutes bump is the model's projected
minutes over his usual (last-10) minutes, which picks up the role re-projection
of a promoted primary backup.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

ROLE_STARTER, ROLE_ROTATION, ROLE_SPOT_START = "STARTER", "ROTATION", "SPOT_START"
ROLE_BUMP, ROLE_LIMITED = "ROLE_BUMP", "LIMITED"
ROLE_TIERS = (ROLE_STARTER, ROLE_ROTATION, ROLE_SPOT_START, ROLE_BUMP, ROLE_LIMITED)

_RESTRICTION = re.compile(r"minutes?\s*(restriction|limit|cap)|restricted\s+minutes|limited\s+minutes|"
                          r"minutes?[- ]restricted", re.I)


@dataclass(frozen=True)
class RoleTierConfig:
    limited_min: float = 16.0          # projected minutes below this -> LIMITED
    starter_rate: float = 0.5          # last-10 starter rate splitting STARTER / ROTATION
    spot_start_min: float = 24.0       # starter-level minutes for a spot start without a confirmed lineup
    bump_min: float = 1.5              # projected minutes over usual -> ROLE_BUMP
    bump_usg: float = 2.0              # USG% points from an OUT teammate -> ROLE_BUMP
    out_min_floor: float = 15.0        # an OUT teammate below this MPG frees nothing worth tagging
    usg_redistribution: float = 0.35   # share of the proportional usage gain one player is assumed to absorb


def _num(df: pd.DataFrame, col: str, n: int, fill=np.nan) -> np.ndarray:
    if col not in df:
        return np.full(n, fill, dtype="float64")
    return pd.to_numeric(df[col], errors="coerce").to_numpy("float64")


def _norm(name) -> str:
    from nba_quant.pricing.risk_gate import norm_name
    return norm_name(name)


def _short(name: str) -> str:
    """Last name for the bump text ("Jerome OUT"), suffixes skipped."""
    parts = [p for p in str(name or "").replace(".", "").split() if p.lower() not in ("jr", "sr", "ii", "iii", "iv")]
    return parts[-1] if parts else str(name or "")


def _flag(v) -> bool | None:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    return bool(v)


def classify_rotation_roles(players: pd.DataFrame, key_players: pd.DataFrame | None = None,
                            injuries: pd.DataFrame | None = None,
                            cfg: RoleTierConfig = RoleTierConfig()) -> pd.DataFrame:
    """``ROLE`` tier plus bump metadata for each row of ``players``.

    ``players`` (slate rows) needs ``team``, ``player``, ``proj_min``; it uses
    ``starter_rate_l10``, ``today_starter`` (True / False / None: confirmed
    five), ``projected_starter`` (True / False / None: projected five, read only
    when ``today_starter`` is None), ``l10_min``, ``proj_pts`` and ``position``
    when present. A lineup spot start always gets a ``ROLE_BUMP_TEXT`` such as
    "Confirmed starter · started 2/10 L10". Returns a frame row-aligned with
    ``players``: ``ROLE``, ``ROLE_BUMP_TEXT`` ("" when no bump),
    ``ROLE_TIER_REASON``, ``MIN_BUMP``, ``USG_BUMP`` and ``PTS_SPLIT``."""
    n = len(players)
    teams = players["team"].astype(str).to_numpy() if "team" in players else np.array([""] * n)
    names = players["player"].astype(str).to_numpy() if "player" in players else np.array([""] * n)
    keys = [_norm(p) for p in names]
    pmin = _num(players, "proj_min", n)
    rate10 = _num(players, "starter_rate_l10", n)
    l10_min = _num(players, "l10_min", n)
    ppts = _num(players, "proj_pts", n, 0.0)
    today = [_flag(v) for v in players["today_starter"]] if "today_starter" in players else [None] * n
    projd = [_flag(v) for v in players["projected_starter"]] if "projected_starter" in players else [None] * n
    pos = players["position"].fillna("").astype(str).str.upper().to_numpy() if "position" in players \
        else np.array([""] * n)

    inj: dict[tuple[str, str], tuple[str, str]] = {}
    if injuries is not None and len(injuries) and {"team", "player", "status"} <= set(injuries.columns):
        for r in injuries.to_dict(orient="records"):
            note = " ".join(str(r.get(c) or "") for c in ("note", "raw_status"))
            inj[(str(r["team"]), _norm(r["player"]))] = (str(r["status"] or "").upper().strip(), note)

    kp = key_players if key_players is not None and len(key_players) else pd.DataFrame(
        columns=["team", "player", "avg_min", "usage_share", "starter_rate", "missed_last"])
    kp_by = {(str(r["team"]), _norm(r["player"])): r for r in kp.to_dict(orient="records")}
    out_by_team: dict[str, list[dict]] = {}
    for (team, key), r in kp_by.items():
        if inj.get((team, key), ("", ""))[0] == "OUT" and float(r.get("avg_min") or 0) >= cfg.out_min_floor:
            out_by_team.setdefault(team, []).append(r)

    role, text, why = [""] * n, [""] * n, [""] * n
    min_bump, usg_bump, pts_split = np.zeros(n), np.zeros(n), np.zeros(n)
    for i in range(n):
        team, key = teams[i], keys[i]
        own_status, own_note = inj.get((team, key), ("", ""))
        mates = [] if own_status == "OUT" else \
            [r for r in out_by_team.get(team, []) if _norm(r["player"]) != key]
        me = kp_by.get((team, key))
        # teammate-absence bump estimates
        if mates:
            u = min(sum(float(r.get("usage_share") or 0) for r in mates), 0.9)
            gain = cfg.usg_redistribution * u / (1.0 - u)
            share = float(me.get("usage_share") or 0) if me is not None else 0.0
            mpg = float(me.get("avg_min") or 0) if me is not None else 0.0
            usg_pct = 100.0 * share * 48.0 / mpg if mpg > 0 else 0.0
            usg_bump[i] = usg_pct * gain
            pts_split[i] = max(ppts[i], 0.0) * gain if np.isfinite(ppts[i]) else 0.0
            usual = l10_min[i] if np.isfinite(l10_min[i]) else mpg
            if np.isfinite(pmin[i]) and usual > 0:
                min_bump[i] = max(pmin[i] - usual, 0.0)
        bump_on = bool(mates) and (min_bump[i] >= cfg.bump_min or usg_bump[i] >= cfg.bump_usg)
        starter_mates = [r for r in mates if float(r.get("starter_rate") or 0) >= cfg.starter_rate
                         and (not pos[i] or not str(r.get("position") or "") or
                              str(r.get("position")).upper() == pos[i])]
        usual_starter = (rate10[i] >= cfg.starter_rate) if np.isfinite(rate10[i]) else bool(today[i])
        usual_tier = ROLE_STARTER if usual_starter else ROLE_ROTATION

        lineup_start = "confirmed" if today[i] is True else             "projected" if today[i] is None and projd[i] is True else ""
        restricted = bool(own_status) and own_status != "OUT" and bool(_RESTRICTION.search(own_note))
        if (np.isfinite(pmin[i]) and pmin[i] < cfg.limited_min) or restricted:
            role[i] = ROLE_LIMITED
            why[i] = "returning on a minutes restriction" if restricted else \
                f"{pmin[i]:.1f} projected min (< {cfg.limited_min:g})"
        elif not usual_starter and np.isfinite(rate10[i]) and lineup_start:
            role[i] = ROLE_SPOT_START
            why[i] = f"started {rate10[i]:.0%} of last 10, in tonight's {lineup_start} starting five"
        elif not usual_starter and np.isfinite(rate10[i]) and starter_mates and np.isfinite(pmin[i]) \
                and pmin[i] >= cfg.spot_start_min:
            role[i] = ROLE_SPOT_START
            why[i] = (f"started {rate10[i]:.0%} of last 10, {pmin[i]:.1f} projected min with "
                      f"{', '.join(str(r['player']) for r in starter_mates)} OUT")
        elif bump_on:
            role[i] = ROLE_BUMP
            why[i] = (f"usual {usual_tier.lower()}; +{min_bump[i]:.1f} min / +{usg_bump[i]:.1f} USG% with "
                      f"{', '.join(str(r['player']) for r in mates)} OUT")
        else:
            role[i] = usual_tier
            why[i] = "started >= 50% of last 10" if usual_starter else "started < 50% of last 10"
        if mates and (role[i] == ROLE_BUMP or (role[i] == ROLE_SPOT_START and starter_mates)):
            bits = [f"{', '.join(_short(r['player']) for r in mates)} OUT", f"+{pts_split[i]:.1f} PTS split"]
            if min_bump[i] >= cfg.bump_min:
                bits.append(f"+{min_bump[i]:.1f} MIN")
            text[i] = " · ".join(bits)
        if role[i] == ROLE_SPOT_START and lineup_start and why[i].endswith("starting five"):
            lead = [f"{lineup_start.capitalize()} starter", f"started {int(round(rate10[i] * 10))}/10 L10"]
            text[i] = " · ".join(lead + ([text[i]] if text[i] else []))
    return pd.DataFrame({"ROLE": role, "ROLE_BUMP_TEXT": text, "ROLE_TIER_REASON": why,
                         "MIN_BUMP": np.round(min_bump, 2), "USG_BUMP": np.round(usg_bump, 2),
                         "PTS_SPLIT": np.round(pts_split, 2)}, index=players.index)
