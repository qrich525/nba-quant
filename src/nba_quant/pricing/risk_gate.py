"""Slate risk gate (PASS / WARN / FAIL) and the NBA lineup / injury guard.

Order of operations (:func:`finalize_slate`)::

    price_offers -> apply_guards -> apply_slate_cap -> evaluate_slate -> (FAIL: zero every stake)

**Lineup / injury guard.** Team and usage projections are built from each
team's recent rotation. When a *key player* (a regular starter who also plays
high minutes or carries high usage) is ruled ``OUT`` / ``DOUBTFUL`` on the
injury report, or is missing from a supplied expected-lineup feed, those
projections are stale. Every market in that game (moneyline, spread, total
and both teams' props) is then marked ``⚠️ GUARDED``, staked at $0.00 and
kept out of parlays. A team with no lineup feed at all is not guarded on that
basis alone; the gate reports the missing feed as a WARN. A key starter listed
``QUESTIONABLE`` adds a WARN note to the game card (``warnings``) without
zeroing it, unless ``GateConfig.guard_questionable`` is set.

**Gate checks.**

* ``exposure``: no single stake above 1.5% and slate total (singles plus
  parlays) at most ``max_slate_exposure`` of bankroll (1.0 = uncapped during calibration) -> FAIL if breached; WARN when the slate cap
  had to trim stakes.
* ``odds_freshness``: snapshot age <= 15 min PASS, <= 60 min WARN, older FAIL.
  Sample fixture odds are always at least WARN.
* ``sharp_coverage``: share of priced markets anchored by Pinnacle or a 2+
  book Ontario consensus: >= 80% PASS, >= 50% WARN, else FAIL.
* ``model_outputs``: projections and probabilities finite and in range ->
  FAIL otherwise; WARN if some quoted markets have no model probability.
* ``lineup_guard``: WARN when any game is guarded or the injury / lineup feed is
  missing.

A FAIL zeroes every stake on the slate.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from nba_quant.pricing.ontario_pricer import (LIQUID_SOURCES, MAINLINE_MARKETS, PricingConfig, apply_slate_cap)

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"
_RANK = {PASS: 0, WARN: 1, FAIL: 2}
GUARD_LABEL = "⚠️ GUARDED"
RISK_GATE_FAIL = "Risk Gate FAIL"
GUARD_STATUSES = ("OUT", "DOUBTFUL")
WARN_STATUSES = ("QUESTIONABLE",)


@dataclass(frozen=True)
class GateConfig:
    odds_warn_minutes: float = 15.0
    odds_fail_minutes: float = 60.0
    coverage_warn: float = 0.80
    coverage_fail: float = 0.50
    # key-player definition (team's last ``lookback_games`` games)
    lookback_games: int = 10
    starter_rate_min: float = 0.60
    minutes_min: float = 28.0
    usage_share_min: float = 0.22
    known_absence_games: int = 3         # missed the team's last N games -> already priced into form
    guard_statuses: tuple[str, ...] = GUARD_STATUSES
    warn_statuses: tuple[str, ...] = WARN_STATUSES   # key starter listed -> WARN note on the game card
    guard_questionable: bool = False                 # True: warn_statuses guard the game like OUT / DOUBTFUL
    # plausibility bounds for model outputs
    team_pts_bounds: tuple[float, float] = (60.0, 170.0)
    minutes_bounds: tuple[float, float] = (0.0, 48.0)

    def to_dict(self) -> dict:
        return asdict(self)


def worst(*statuses: str) -> str:
    return max(statuses, key=_RANK.__getitem__) if statuses else PASS


_SUFFIX = re.compile(r"\b(jr|sr|ii|iii|iv|v)\b")


def norm_name(name) -> str:
    """Normalize a player name for joining injury / lineup feeds to box-score names."""
    if not isinstance(name, str):
        return ""
    s = name.lower().replace(".", "").replace("'", "").replace("-", " ")
    return " ".join(_SUFFIX.sub("", s).split())


# --------------------------------------------------------------------------- #
# Key players
# --------------------------------------------------------------------------- #
def identify_key_players(player_games: pd.DataFrame, gate: GateConfig = GateConfig(),
                         as_of=None) -> pd.DataFrame:
    """Regular starters with high minutes or high usage, per team.

    Uses each team's last ``lookback_games`` games before ``as_of`` (all games
    when None). Usage proxy is FGA + 0.44*FTA + TOV; ``usage_share`` is the
    player's share of the team's usage in the games he played. A player counts
    for his most recent team only. A starter who has already missed the team's
    last ``known_absence_games`` games is a *known absence* (``is_key`` False,
    ``known_absence`` True): his absence is already in the team's recent form,
    so only new absences trigger the guard."""
    pg = player_games.copy()
    pg["GAME_DATE"] = pd.to_datetime(pg["GAME_DATE"])
    if as_of is not None:
        pg = pg[pg["GAME_DATE"] < pd.Timestamp(as_of)]
    if "DNP" in pg:
        pg = pg[pd.to_numeric(pg["DNP"], errors="coerce").fillna(0).astype(int) != 1]
    for c in ("MIN", "FGA", "FTA", "TOV", "STARTER"):
        pg[c] = pd.to_numeric(pg.get(c, 0), errors="coerce").fillna(0.0)
    pg = pg[pg["PLAYER_ID"].notna()]
    pg["USG"] = pg["FGA"] + 0.44 * pg["FTA"] + pg["TOV"]
    latest_team = pg.sort_values("GAME_DATE").groupby("PLAYER_ID")["TEAM_ABBREVIATION"].last()
    out = []
    for team, tg in pg.groupby("TEAM_ABBREVIATION"):
        games = tg[["GAME_ID", "GAME_DATE"]].drop_duplicates().sort_values("GAME_DATE").tail(gate.lookback_games)
        recent = tg[tg["GAME_ID"].isin(games["GAME_ID"])]
        team_usg = recent.groupby("GAME_ID")["USG"].sum()
        n_games = len(games)
        for pid, p in recent.groupby("PLAYER_ID"):
            if latest_team.get(pid) != team:
                continue
            denom = team_usg.reindex(p["GAME_ID"]).sum()
            played = set(p["GAME_ID"])
            missed_last = 0
            for gid in reversed(games["GAME_ID"].tolist()):
                if gid in played:
                    break
                missed_last += 1
            row = {
                "team": team, "player_id": int(pid), "player": p["PLAYER_NAME"].iloc[-1],
                "games": int(len(p)), "team_games": n_games,
                "starter_rate": float(p["STARTER"].sum() / max(n_games, 1)),
                "avg_min": float(p["MIN"].mean()),
                "usage_share": float(p["USG"].sum() / denom) if denom > 0 else 0.0,
            }
            core = bool(row["starter_rate"] >= gate.starter_rate_min and
                        (row["avg_min"] >= gate.minutes_min or row["usage_share"] >= gate.usage_share_min))
            row["missed_last"] = missed_last
            row["known_absence"] = core and missed_last >= gate.known_absence_games
            row["is_key"] = core and not row["known_absence"]
            out.append(row)
    cols = ["team", "player_id", "player", "games", "team_games", "starter_rate", "avg_min", "usage_share",
            "missed_last", "known_absence", "is_key"]
    return pd.DataFrame(out, columns=cols).sort_values(["team", "is_key", "avg_min"], ascending=[True, False, False]) \
        .reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Lineup / injury guard
# --------------------------------------------------------------------------- #
def lineup_guard(games: pd.DataFrame, key_players: pd.DataFrame, injuries: pd.DataFrame | None,
                 lineups: dict[str, list[str]] | None, gate: GateConfig = GateConfig()) -> pd.DataFrame:
    """One row per game: ``guarded`` flag and human-readable ``reasons``.

    ``games``: event_id, home, away. ``injuries``: team, player, status
    (OUT / DOUBTFUL / QUESTIONABLE / PROBABLE / AVAILABLE). ``lineups``: team ->
    list of expected players (any order; starters and rotation). ``None`` means
    that feed is unavailable."""
    keys = key_players[key_players["is_key"]] if len(key_players) else key_players
    inj = pd.DataFrame(columns=["team", "player", "status"]) if injuries is None else injuries.copy()
    inj["key"] = inj["player"].map(norm_name)
    inj["status"] = inj["status"].astype(str).str.upper().str.strip()
    guard_st = tuple(gate.guard_statuses) + (tuple(gate.warn_statuses) if gate.guard_questionable else ())
    warn_st = () if gate.guard_questionable else tuple(gate.warn_statuses)
    rows = []
    for g in games.itertuples(index=False):
        reasons, details, no_feed, warns = [], [], [], []
        for team in (g.away, g.home):
            kp = keys[keys["team"] == team]
            feed = None if lineups is None else lineups.get(team)
            if lineups is not None and feed is None:
                no_feed.append(team)
            expected = {norm_name(n) for n in (feed or [])}
            ti = inj[inj["team"] == team]
            for p in kp.itertuples(index=False):
                k = norm_name(p.player)
                st = ti.loc[ti["key"] == k, "status"]
                status = st.iloc[0] if len(st) else ""
                why = None
                if status in guard_st:
                    why = f"{p.player} ({team}) {status}"
                elif status in warn_st:
                    warns.append(f"{p.player} ({team}) {status}")
                elif feed is not None and k not in expected:
                    why = f"{p.player} ({team}) missing from expected lineup"
                if why:
                    reasons.append(why)
                    details.append({"team": team, "player": p.player, "status": status or "NOT IN LINEUP",
                                    "avg_min": round(p.avg_min, 1), "usage_share": round(p.usage_share, 3),
                                    "starter_rate": round(p.starter_rate, 2)})
        rows.append({"event_id": g.event_id, "guarded": bool(reasons),
                     "reason": f"{GUARD_LABEL}: " + "; ".join(reasons) if reasons else "",
                     "details": details, "teams_without_lineup_feed": no_feed, "warnings": warns})
    return pd.DataFrame(rows, columns=["event_id", "guarded", "reason", "details", "teams_without_lineup_feed",
                                       "warnings"])


def apply_guards(priced: pd.DataFrame, guards: pd.DataFrame | None) -> pd.DataFrame:
    """Zero the stake of every market in a guarded game and block it from parlays."""
    out = priced.copy()
    out["guarded"] = False
    out["guard_reason"] = ""
    if guards is None or guards.empty or out.empty:
        return out
    g = guards[guards["guarded"]].set_index("event_id")["reason"]
    hit = out["event_id"].isin(g.index)
    out.loc[hit, "guarded"] = True
    out.loc[hit, "guard_reason"] = out.loc[hit, "event_id"].map(g)
    out.loc[hit, "risk_flag"] = out.loc[hit, "guard_reason"]
    out.loc[hit, ["stake", "kelly_frac"]] = 0.0
    out["approved"] = out["stake"] > 0
    return out


ROLE_HOLD_FLAG = "⚠️ ROLE UNCONFIRMED"
MAINLINE_SHADOW_FLAG = "🌗 GAME LINE SHADOW ($0)"


def apply_mainline_shadow(priced: pd.DataFrame, cfg: PricingConfig = PricingConfig()) -> pd.DataFrame:
    """Unless ``cfg.mainline_live``, stake every game line (h2h / spreads / totals) at $0.00 and keep it
    out of parlays. ``mainline_shadow`` marks the rows that would have been staked and ``stake_pre_shadow``
    keeps that stake, so the ledger logs them as $0 HELD shadow picks (graded, closed, never live)."""
    out = priced.copy()
    out["mainline_shadow"] = False
    out["stake_pre_shadow"] = 0.0
    if out.empty or cfg.mainline_live:
        return out
    if "market_type" in out:
        mainline = out["market_type"].eq("mainline")
    else:
        mainline = out["market"].isin(MAINLINE_MARKETS)
    st = pd.to_numeric(out["stake"], errors="coerce").fillna(0.0)
    shadow = mainline & (st > 0)
    if shadow.any():
        out.loc[shadow, "stake_pre_shadow"] = st[shadow]
        out.loc[shadow, "mainline_shadow"] = True
        out.loc[shadow, ["stake", "kelly_frac"]] = 0.0
        out.loc[shadow, "risk_flag"] = MAINLINE_SHADOW_FLAG
        if "approved" in out:
            out.loc[shadow, "approved"] = False
    return out


def apply_role_hold(priced: pd.DataFrame) -> pd.DataFrame:
    """Hold props on players whose role is unconfirmed (``role_status`` ROLE UNCONFIRMED) at $0.00
    and keep them out of parlays until the starting lineup is confirmed."""
    out = priced.copy()
    role = out["role_status"].fillna("").astype(str) if "role_status" in out else pd.Series("", index=out.index)
    hold = role.eq(ROLE_HOLD_FLAG)
    if "market_type" in out:
        hold &= out["market_type"].eq("prop")
    out["role_hold"] = hold
    if hold.any():
        out.loc[hold, ["stake", "kelly_frac"]] = 0.0
        out.loc[hold, "risk_flag"] = ROLE_HOLD_FLAG
        if "approved" in out:
            out.loc[hold, "approved"] = False
    return out


# --------------------------------------------------------------------------- #
# Gate
# --------------------------------------------------------------------------- #
def _check(name: str, status: str, detail: str, **extra) -> dict:
    return {"name": name, "status": status, "detail": detail, **extra}


def _age_minutes(fetched_at, now) -> float | None:
    if fetched_at is None:
        return None
    t = pd.Timestamp(fetched_at)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    n = pd.Timestamp(now)
    n = n.tz_localize("UTC") if n.tzinfo is None else n.tz_convert("UTC")
    return (n - t).total_seconds() / 60.0


def evaluate_slate(priced: pd.DataFrame, *, cfg: PricingConfig = PricingConfig(),
                   gate: GateConfig = GateConfig(), odds_fetched_at=None, now=None,
                   guards: pd.DataFrame | None = None, team_proj: pd.DataFrame | None = None,
                   prop_proj: pd.DataFrame | None = None, extra_exposure: float = 0.0,
                   sample_odds: bool = False, injuries_available: bool = True,
                   lineups_available: bool = True) -> dict:
    """Run every gate check and return {status, checks, ...}."""
    now = now or datetime.now(timezone.utc)
    checks = []
    p = priced if priced is not None else pd.DataFrame()
    stakes = pd.to_numeric(p.get("stake", pd.Series(dtype=float)), errors="coerce").fillna(0.0)

    # 1. exposure
    single_cap = cfg.max_stake * cfg.bankroll
    slate_cap = cfg.max_slate_exposure * cfg.bankroll
    total = float(stakes.sum()) + float(extra_exposure)
    over_single = int((stakes > single_cap + 0.005).sum())
    trimmed = int(p["slate_capped"].sum()) if "slate_capped" in p else 0
    if over_single or total > slate_cap + 0.005:
        st = FAIL
    elif trimmed:
        st = WARN
    else:
        st = PASS
    checks.append(_check("exposure", st,
                         f"${total:,.2f} staked of ${slate_cap:,.2f} slate cap "
                         f"({total / cfg.bankroll:.1%} of bankroll); single-bet cap ${single_cap:,.2f}"
                         + (f"; {over_single} stake(s) over the single-bet cap" if over_single else "")
                         + (f"; slate cap trimmed {trimmed} play(s)" if trimmed else ""),
                         total=round(total, 2), cap=round(slate_cap, 2)))

    # 2. odds freshness
    age = _age_minutes(odds_fetched_at, now)
    if age is None:
        st, detail = FAIL, "no odds snapshot timestamp"
    else:
        st = PASS if age <= gate.odds_warn_minutes else (WARN if age <= gate.odds_fail_minutes else FAIL)
        detail = f"odds snapshot {age:.0f} min old (WARN > {gate.odds_warn_minutes:.0f}, FAIL > {gate.odds_fail_minutes:.0f})"
    if sample_odds:
        st = worst(st, WARN)
        detail += "; SAMPLE fixture odds, not a live feed"
    checks.append(_check("odds_freshness", st, detail, age_minutes=None if age is None else round(age, 1)))

    # 3. sharp / consensus coverage (one row per market)
    if len(p):
        mk = p.drop_duplicates(["event_id", "market", "player"])
        cov = float(mk["novig_source"].isin(LIQUID_SOURCES).mean())
        n_pin = int(mk["novig_source"].eq("pinnacle").sum())
        st = PASS if cov >= gate.coverage_warn else (WARN if cov >= gate.coverage_fail else FAIL)
        detail = f"{cov:.0%} of {len(mk)} markets anchored by Pinnacle ({n_pin}) or a 2+ book Ontario consensus"
    else:
        cov, st, detail = 0.0, FAIL, "no priced markets"
    checks.append(_check("sharp_coverage", st, detail, coverage=round(cov, 4)))

    # 4. model outputs
    problems, warns = [], []
    if team_proj is not None and len(team_proj):
        lo, hi = gate.team_pts_bounds
        for c in ("pred_home_pts", "pred_away_pts"):
            v = pd.to_numeric(team_proj.get(c), errors="coerce")
            if v is None or not np.all(np.isfinite(v)) or ((v < lo) | (v > hi)).any():
                problems.append(f"{c} missing or outside {lo:.0f}-{hi:.0f}")
        w = pd.to_numeric(team_proj.get("p_home_win"), errors="coerce")
        if w is None or not np.all(np.isfinite(w)) or ((w <= 0) | (w >= 1)).any():
            problems.append("p_home_win missing or outside (0, 1)")
    else:
        problems.append("no team projections")
    if prop_proj is not None and len(prop_proj):
        m = pd.to_numeric(prop_proj.get("proj_min"), errors="coerce")
        lo, hi = gate.minutes_bounds
        if not np.all(np.isfinite(m)) or ((m < lo) | (m > hi)).any():
            problems.append("projected minutes missing or outside 0-48")
    if len(p):
        raw = pd.to_numeric(p["model_p_raw"], errors="coerce")
        bad = raw.notna() & ~((raw > 0) & (raw < 1))
        if bad.any():
            problems.append(f"{int(bad.sum())} model probabilities outside (0, 1)")
        if raw.isna().any():
            warns.append(f"{int(raw.isna().sum())} quoted selections have no model probability")
    st = FAIL if problems else (WARN if warns else PASS)
    checks.append(_check("model_outputs", st, "; ".join(problems + warns) or "projections and probabilities valid"))

    # 5. lineup / injury guard
    n_guard = int(guards["guarded"].sum()) if guards is not None and len(guards) else 0
    notes = []
    if n_guard:
        notes.append(f"{n_guard} game(s) {GUARD_LABEL} ($0.00, no parlays)")
    if guards is not None and len(guards) and "warnings" in guards:
        wl = [w for ws in guards["warnings"] for w in (ws or [])]
        if wl:
            notes.append(f"key starter(s) QUESTIONABLE: {', '.join(wl)}")
    if not injuries_available:
        notes.append("injury report feed unavailable")
    if not lineups_available:
        notes.append("expected-lineup feed unavailable")
    elif guards is not None and len(guards):
        nf = sorted({t for ts in guards["teams_without_lineup_feed"] for t in ts})
        if nf:
            notes.append(f"no expected lineup for {', '.join(nf)}")
    st = WARN if notes else PASS
    checks.append(_check("lineup_guard", st, "; ".join(notes) or "no key starter ruled out", n_guarded=n_guard))

    status = worst(*(c["status"] for c in checks))
    return {"status": status, "checks": checks, "evaluated_at": pd.Timestamp(now).isoformat(),
            "total_exposure": round(total, 2), "slate_cap": round(slate_cap, 2)}


def finalize_slate(priced: pd.DataFrame, *, cfg: PricingConfig = PricingConfig(),
                   gate: GateConfig = GateConfig(), guards: pd.DataFrame | None = None,
                   **evaluate_kwargs) -> tuple[pd.DataFrame, dict]:
    """Game-line shadow -> guards -> slate cap -> gate. A FAIL zeroes every stake."""
    out = apply_guards(apply_role_hold(apply_mainline_shadow(priced, cfg)), guards)
    out = apply_slate_cap(out, cfg)
    result = evaluate_slate(out, cfg=cfg, gate=gate, guards=guards, **evaluate_kwargs)
    if result["status"] == FAIL and len(out):
        live = out["stake"] > 0
        out.loc[live, "risk_flag"] = RISK_GATE_FAIL
        out[["stake", "kelly_frac"]] = 0.0
        out["approved"] = False
    return out, result
