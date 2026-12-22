"""Self-contained interactive HTML dashboard (``dist/index.html``).

Mirrors the ``nfl-quant`` report: one static file with the slate embedded as
JSON, a dark / light toggle, a Risk Gate status banner, a controls drawer
(bankroll, Kelly multiplier, edge floors, your active Ontario books) and four
tabs:

1. Matchups & Game Edges: raw projection board, actionable moneyline / spread
   / total edges, Ontario book-by-book odds matrix.
2. Player Props & Monte Carlo: rotation tier pill (STARTER / ROTATION muted,
   SPOT_START amber, ROLE_BUMP cyan, LIMITED rose) with the teammate-absence
   ``roleBumpText`` under the pick, role-change badge (⬆️ PROMOTED / ⬇️ DEMOTED /
   ⚠️ ROLE UNCONFIRMED), projected minutes, 10,000-trial Over / Under
   probabilities, Model p vs No-vig p, best price, edge and Kelly stake.
3. Backtest & CLV Diagnostics: Phase 2 walk-forward metrics
   (``outputs/backtest_summary.json``) and the CLV tracker.
4. Parlays, Round Robins & Profit Lock: 2-leg cross-game tickets from S-Tier
   and Diamond legs (no guarded games; player legs tagged with the team, e.g.
   ``[BOS]``), a round robin builder and a hedge / profit-lock calculator.

The browser re-runs the sizing logic of :mod:`nba_quant.pricing.ontario_pricer`
when you change books or bankroll; with the defaults (all nine Ontario books,
$1,000, 0.25x Kelly) it reproduces the Python stakes exactly. Every table is
also rendered server-side so the file is readable with JavaScript off.

    python -m nba_quant.report.build_html_report --sample     # real model outputs + SAMPLE Ontario odds
    python -m nba_quant.report.build_html_report --odds data/live_odds/ontario_odds.json \\
        --injuries data/live_odds/injuries.json --lineups data/live_odds/lineups.json
"""

from __future__ import annotations

import argparse
import html
import json
import logging
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from nba_quant import PROCESSED_DIR, PROJECT_ROOT
from nba_quant.models import OUTPUTS_DIR
from nba_quant.pricing import clv as clv_mod
from nba_quant.pricing import clv_maturity as cm
from nba_quant.pricing import confluence as cf
from nba_quant.pricing import parlays as par
from nba_quant.pricing import risk_gate as rg
from nba_quant.pricing.ontario_pricer import (BOOK_DISPLAY, LIQUID_SOURCES, MAINLINE_MARKETS, MARKET_LABEL,
                                              ON_BOOKS, PROP_MARKET_STAT, SHARP_BOOK, SRC_PINNACLE, TOP5_MAJORS,
                                              PricingConfig, price_offers)

logger = logging.getLogger(__name__)

DIST_DIR = PROJECT_ROOT / "dist"
REPORT_FILE = "index.html"
SAMPLE_DIR = OUTPUTS_DIR / "sample"
TEMPLATE = Path(__file__).with_name("report_template.html")
DATA_TOKEN = "__REPORT_DATA_JSON__"
TAB_LABELS = {"games": "Matchups & Game Edges", "props": "Player Props & Monte Carlo",
              "backtest": "Backtest & CLV Diagnostics", "parlays": "Parlays, Round Robins & Profit Lock"}
BOARD_COLS = ["Date", "Matchup", "Projected Score", "Projected Total (Market)", "Predicted Winner (Raw Win %)",
              "Model Spread", "Rest", "Lineup Guard"]

try:
    from zoneinfo import ZoneInfo
    ET = ZoneInfo("America/New_York")
except Exception:  # noqa: BLE001 - no tz database: fixed EST offset
    ET = timezone(timedelta(hours=-5), "EST")


# --------------------------------------------------------------------------- #
# JSON helpers
# --------------------------------------------------------------------------- #
def _clean(v):
    if v is None:
        return None
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return f if math.isfinite(f) else None
    if isinstance(v, pd.Timestamp):
        return v.isoformat()
    if isinstance(v, (datetime,)):
        return v.isoformat()
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return v


def _deep(o):
    if isinstance(o, dict):
        return {str(k): _deep(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_deep(v) for v in o]
    if isinstance(o, np.ndarray):
        return [_deep(v) for v in o.tolist()]
    return _clean(o)


def embed_json(payload: dict) -> str:
    """JSON that is safe inside ``<script type="application/json">``."""
    text = json.dumps(_deep(payload), allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    return text.replace("</", "<\\/").replace("<!--", "<\\!--")


def _f(x):
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _to_et(ts, fmt="%a %b %d, %Y %I:%M %p %Z") -> str | None:
    t = pd.to_datetime(ts, utc=True, errors="coerce")
    if t is None or pd.isna(t):
        return None
    return t.tz_convert(ET).strftime(fmt).replace(" 0", " ")


def _am(a) -> str:
    return "" if a is None or (isinstance(a, float) and not math.isfinite(a)) else f"{int(a):+d}"


# --------------------------------------------------------------------------- #
# Payload sections
# --------------------------------------------------------------------------- #
def _market_total(priced: pd.DataFrame, eid) -> float | None:
    t = priced[(priced["event_id"] == eid) & (priced["market"] == "totals")]
    return _f(t["line"].iloc[0]) if len(t) else None


def board_payload(games: pd.DataFrame, priced: pd.DataFrame, guards: pd.DataFrame | None,
                  injuries: pd.DataFrame | None = None) -> list[dict]:
    greason = guards.set_index("event_id")["reason"].to_dict() if guards is not None and len(guards) else {}
    gwarn = guards.set_index("event_id")["warnings"].to_dict() \
        if guards is not None and len(guards) and "warnings" in guards else {}
    inj = injuries if injuries is not None and len(injuries) and {"team", "player", "status"} <= set(injuries) else None
    out = []
    for g in games.sort_values("event_id").itertuples(index=False):
        home_fav = g.p_home_win >= 0.5
        win, wp = (g.home, g.p_home_win) if home_fav else (g.away, 1 - g.p_home_win)
        mt = _market_total(priced, g.event_id) if len(priced) else None
        spread_team = g.home if g.pred_spread >= 0 else g.away
        rest = f"{g.away} {int(g.away_rest)}d{' B2B' if g.away_b2b else ''} · {g.home} {int(g.home_rest)}d{' B2B' if g.home_b2b else ''}"
        out.append({
            "event_id": g.event_id, "home": g.home, "away": g.away,
            "Date": pd.Timestamp(g.game_date).strftime("%a %b %d").replace(" 0", " "),
            "Matchup": f"{g.away} @ {g.home}" + (" (neutral)" if g.is_neutral else "") + (" · NBA Cup" if g.is_cup else ""),
            "Projected Score": f"{g.away} {g.pred_away_pts:.1f} – {g.home} {g.pred_home_pts:.1f}",
            "Projected Total (Market)": f"{g.pred_total:.1f}" + (f" ({mt:g})" if mt is not None else " (no market)"),
            "Predicted Winner (Raw Win %)": f"{win} ({wp:.1%})",
            "Model Spread": f"{spread_team} -{abs(g.pred_spread):.1f}",
            "Rest": rest, "Lineup Guard": greason.get(g.event_id, ""),
            "warnings": list(gwarn.get(g.event_id) or []),
            "injury_badges": [] if inj is None else [
                {"team": r["team"], "player": r["player"], "status": str(r["status"]).upper()}
                for r in inj[inj["team"].isin([g.away, g.home])].to_dict(orient="records")
                if str(r["status"]).upper() != "AVAILABLE"],
            "pred_total": float(g.pred_total), "market_total": mt, "p_home_win": float(g.p_home_win),
            "pred_home_pts": float(g.pred_home_pts), "pred_away_pts": float(g.pred_away_pts),
            "pred_pace": float(g.pred_pace),
        })
    return out


def _label(r: dict) -> str:
    mk = r["market"]
    if r.get("player"):
        return f"{r['player']} {r['selection'].title()} {r['line']:g} {MARKET_LABEL.get(mk, mk)}"
    if mk == "h2h":
        return f"{r.get('team') or r['selection']} ML"
    if mk == "spreads":
        ln = r["line"] if r["selection"] == "home" else -r["line"]
        return f"{r.get('team') or r['selection']} {ln:+g}"
    return f"{r['selection'].title()} {r['line']:g}"


def singles_payload(priced: pd.DataFrame, players: pd.DataFrame) -> list[dict]:
    if priced is None or priced.empty:
        return []
    pl = players.set_index(["event_id", "player"]) if players is not None and len(players) else None
    # Over / Under MC probabilities on the same line, for the props table
    pair = {}
    for r in priced[priced["market_type"] == "prop"].itertuples(index=False):
        pair[(r.event_id, r.market, r.player, r.selection)] = r.model_p_raw
    out = []
    for i, r in enumerate(priced.to_dict(orient="records")):
        rec = {
            "id": i, "eid": r["event_id"], "game": r.get("game_label", ""), "mk": r["market"],
            "type": r["market_type"], "pl": r["player"] or "", "team": r.get("team") or "",
            "sel": r["selection"], "line": _f(r["line"]), "label": _label(r),
            "praw": _f(r.get("model_p_raw")), "p": _f(r.get("model_p")), "nv": _f(r.get("novig_p")),
            "src": r.get("novig_source") or "none", "ncons": int(r.get("n_consensus_books") or 0),
            "lad": [{"b": d["book"], "a": d["american"], "d": d["decimal"], "nv": d.get("novig")}
                    for d in r.get("ladder") or []],
            "edge": _f(r.get("edge")), "edge_pts": _f(r.get("edge_pts")), "flag": r.get("edge_flag"),
            "risk": r.get("risk_flag") or "", "stake": _f(r.get("stake")) or 0.0,
            "book": r.get("best_book"), "am": r.get("best_american"), "dec": _f(r.get("best_decimal")),
            "guard": r.get("guard_reason") or "",
            "role": (r.get("role_status") or "") if r["market_type"] == "prop" else "",
            "tier": (r.get("role_tier") or "") if r["market_type"] == "prop" else "",
            "bump": (r.get("role_bump_text") or "") if r["market_type"] == "prop" else "",
            "cscore": _f(r.get("confluence_score")), "ctier": r.get("confluence_tier") or "",
            "cbadge": r.get("confluence_badge") or "", "csum": r.get("confluence_summary") or "",
            "cblock": bool(r.get("confluence_block")) if r.get("confluence_block") is not None else False,
            "cchecks": [{"icon": c["icon"], "label": c["label"], "points": c["points"], "detail": c["detail"]}
                        for c in (r.get("confluence_checks") or [])],
        }
        if r["market_type"] == "prop":
            stat = PROP_MARKET_STAT[r["market"]].lower()
            rec["stat"] = PROP_MARKET_STAT[r["market"]]
            rec["p_over"] = _f(pair.get((r["event_id"], r["market"], r["player"], "over")))
            rec["p_under"] = _f(pair.get((r["event_id"], r["market"], r["player"], "under")))
            if pl is not None and (r["event_id"], r["player"]) in pl.index:
                p = pl.loc[(r["event_id"], r["player"])]
                p = p.iloc[0] if isinstance(p, pd.DataFrame) else p
                rec.update(pmin=_f(p["proj_min"]), proj=_f(p[f"proj_{stat}"]), avg10=_f(p.get(f"avg10_{stat}")),
                           q=[_f(p[f"sim_{stat}_p10"]), _f(p[f"sim_{stat}_p50"]), _f(p[f"sim_{stat}_p90"])],
                           starter=int(p["starter"]))
                if not rec["role"] and p.get("role_status"):
                    rec["role"] = str(p.get("role_status"))
                rec["role_reason"] = str(p.get("role_reason") or "") if "role_reason" in p else ""
                if not rec["tier"] and p.get("role_tier"):
                    rec["tier"] = str(p.get("role_tier"))
                if not rec["bump"] and p.get("role_bump_text"):
                    rec["bump"] = str(p.get("role_bump_text"))
                rec["tier_reason"] = str(p.get("role_tier_reason") or "") if "role_tier_reason" in p else ""
                ts = p.get("today_starter") if "today_starter" in p else None
                rec["today_starter"] = None if ts is None or (isinstance(ts, float) and math.isnan(ts)) else bool(ts)
                rec["role_basis"] = str(p.get("role_basis") or "") if "role_basis" in p else ""
        out.append(rec)
    return out


def backtest_payload(summary: dict | None) -> dict:
    if not summary:
        return {"available": False}
    t, pr = summary.get("team", {}), summary.get("props", {})
    by_stat = []
    for stat, b in (pr.get("by_stat") or {}).items():
        ra, gl = b.get("recent_avg_line", {}), b.get("grid_lines", {})
        by_stat.append({"stat": stat, "proj_mae": b.get("proj_mae"), "baseline_mae": b.get("last10_avg_mae_baseline"),
                        "brier_recent": ra.get("brier"), "ece_recent": ra.get("ece"), "n_recent": ra.get("n"),
                        "brier_grid": gl.get("brier"), "ece_grid": gl.get("ece"), "n_grid": gl.get("n"),
                        "obs_over": ra.get("observed_over_rate"), "mean_p_over": ra.get("mean_p_over")})
    return {
        "available": True, "note": summary.get("note"), "config": summary.get("config"),
        "team": {k: t.get(k) for k in ("n_games", "date_range", "spread_mae", "spread_rmse", "total_mae", "pace_mae",
                                       "home_pts_mae", "away_pts_mae", "winner_accuracy")},
        "win_prob": {k: (t.get("win_prob") or {}).get(k) for k in ("n", "brier", "log_loss", "ece", "calibration")},
        "cover": {k: (t.get("spread_cover_candidate_lines") or {}).get(k) for k in ("n", "brier", "log_loss", "ece", "calibration")},
        "over": {k: (t.get("total_over_candidate_lines") or {}).get(k) for k in ("n", "brier", "log_loss", "ece", "calibration")},
        "baselines": t.get("baselines"), "by_season": t.get("by_season"),
        "props": {"n_player_games": pr.get("n_player_games"), "proj_min_mae": pr.get("proj_min_mae"),
                  "by_stat": by_stat, "all": {k: (pr.get("all_stats_all_lines") or {}).get(k)
                                               for k in ("n", "brier", "log_loss", "ece", "calibration")}},
        "runtime_seconds": summary.get("runtime_seconds"),
    }


def clv_payload(ledger: pd.DataFrame | None, sample: bool, info: dict | None = None) -> dict:
    t = clv_mod.clv_table(ledger)
    rows = []
    for r in t.to_dict(orient="records"):
        rows.append({"date": pd.Timestamp(r["placed_at"]).strftime("%Y-%m-%d"), "label": r["label"],
                     "book": BOOK_DISPLAY.get(r["book"], r["book"]), "dec": _f(r["entry_decimal"]),
                     "entry_imp": _f(r["entry_implied"]), "entry_nv": _f(r["entry_novig_p"]),
                     "close_nv": _f(r["close_novig_p"]), "clv": _f(r["clv_pct"]), "beat": bool(r["beat_close"]),
                     "clv_pts": _f(float(r["close_novig_p"]) - float(r["entry_novig_p"])),
                     "stake": _f(r["stake"]), "result": _f(r["result"]), "exp": _f(r["expected_clv"]),
                     "pnl": _f(r["realized_pnl"]), "cum_exp": _f(r["cum_expected_clv"]),
                     "cum_pnl": _f(r["cum_realized_pnl"])})
    summ = clv_mod.clv_summary(t)
    if len(t):
        summ["mean_clv_pts"] = float((t["close_novig_p"].astype(float) - t["entry_novig_p"].astype(float)).mean())
    info = info or {}
    return {"rows": rows, "summary": summ, "sample": sample,
            "source": info.get("source", "demo" if sample else "supplied"),
            "note": info.get("note"), "live_counts": info.get("live_counts"),
            "maturity": info.get("maturity") or cm.maturity(None)}


def team_tagged(label: str, player: str | None, team: str | None) -> str:
    """Insert the team tag after the player's name: ``Baylor Scheierman [BOS] Over 8.5 Points``."""
    label, player, team = str(label or ""), str(player or "").strip(), str(team or "").strip().upper()
    if not player or not team or f"[{team}]" in label or not label.startswith(player):
        return label
    return f"{player} [{team}]{label[len(player):]}"


def parlay_payload(tickets: pd.DataFrame, legs: pd.DataFrame) -> dict:
    tk = []
    for r in (tickets.to_dict(orient="records") if tickets is not None and len(tickets) else []):
        tlegs = [{**l, "label": team_tagged(l.get("label"), l.get("player"), l.get("team"))} for l in r["legs"]]
        tk.append({"n": int(r["n_legs"]), "book": r["book"], "book_display": r["book_display"],
                   "dec": _f(r["decimal"]), "joint": _f(r["joint_prob"]), "ev": _f(r["ev"]),
                   "frac": _f(r["kelly_frac"]), "stake": _f(r["stake"]), "legs": tlegs})
    rr = []
    for r in (legs.to_dict(orient="records") if legs is not None and len(legs) else []):
        rr.append({"label": team_tagged(r["leg_label"], r.get("player"), r.get("team")), "eid": r["event_id"],
                   "p": _f(r["model_p"]), "edge": _f(r["edge"]),
                   "prices": {d["book"]: d["decimal"] for d in r["ladder"] if d["book"] in ON_BOOKS}})
    return {"tickets": tk, "rr_candidates": rr, "n_eligible": len(rr)}


def build_payload(*, slate, priced: pd.DataFrame, gate: dict, guards: pd.DataFrame | None,
                  key_players: pd.DataFrame | None, injuries: pd.DataFrame | None, tickets: pd.DataFrame,
                  legs: pd.DataFrame, backtest: dict | None, ledger: pd.DataFrame | None,
                  odds_meta: dict, cfg: PricingConfig = PricingConfig(), now: datetime | None = None,
                  source_label: str = "Live", feed_meta: dict | None = None, clv_info: dict | None = None,
                  run_info: dict | None = None) -> dict:
    now = now or datetime.now(timezone.utc)
    sample = bool(odds_meta.get("sample"))
    if feed_meta is not None:
        inj_label = ("live (" + str(feed_meta.get("sources", {}).get("injuries", "?")) + ")") \
            if feed_meta.get("injuries_live") else ("fixture" if injuries is not None else "unavailable")
    else:
        inj_label = "SAMPLE fixture" if sample else ("supplied" if injuries is not None else "none")
    clv_sample = sample if clv_info is None else clv_info.get("source") == "demo"
    guards_list = []
    if guards is not None and len(guards):
        for r in guards.to_dict(orient="records"):
            if r["guarded"]:
                g = slate.games.set_index("event_id").loc[r["event_id"]]
                guards_list.append({"event_id": r["event_id"], "game": g["game_label"], "reason": r["reason"],
                                    "details": r["details"]})
    return {
        "meta": {
            "slate_date": slate.date.strftime("%A %B %d, %Y").replace(" 0", " "),
            "slate_iso": slate.date.strftime("%Y-%m-%d"), "source": source_label,
            "generated_utc": now.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "generated_et": _to_et(now), "odds_snapshot_et": _to_et(odds_meta.get("fetched_at")),
            "sample": sample, "sample_label": odds_meta.get("label") if sample else None,
            "n_games": int(len(slate.games)), "n_players": int(len(slate.players)), "n_sims": int(slate.n_sims),
            "n_offers": odds_meta.get("n_offers"),
            "injury_feed": inj_label, "live": bool(odds_meta.get("live")) and not sample,
            "odds_label": odds_meta.get("label"), "credits_remaining": odds_meta.get("credits_remaining"),
            "feeds": feed_meta, "run": run_info,
        },
        "constants": {
            "min_edge_mainline": cfg.min_edge_mainline, "min_edge_prop": cfg.min_edge_prop,
            "max_edge_pts": cfg.max_edge_pts, "kelly_mult": cfg.kelly_mult, "max_stake": cfg.max_stake,
            "max_exposure": cfg.max_slate_exposure, "alpha_mainline": cfg.alpha_mainline,
            "alpha_prop": cfg.alpha_prop, "bankroll": cfg.bankroll, "liquid_sources": list(LIQUID_SOURCES),
            "pinnacle_source": SRC_PINNACLE, "novig_method": cfg.novig_method,
            "parlay_kelly": par.PARLAY_KELLY_MULT, "parlay_cap": par.PARLAY_MAX_STAKE,
            "parlay_min_ev": par.PARLAY_MIN_EV, "parlay_min_leg_edge": par.PARLAY_MIN_LEG_EDGE,
        },
        "books": [{"key": b, "name": BOOK_DISPLAY[b]} for b in ON_BOOKS],
        "sharp": {"key": SHARP_BOOK, "name": BOOK_DISPLAY[SHARP_BOOK]},
        "top5": list(TOP5_MAJORS),
        "mainline_markets": list(MAINLINE_MARKETS), "prop_markets": list(PROP_MARKET_STAT),
        "market_labels": MARKET_LABEL,
        "gate": gate, "guards": guards_list,
        "key_players": [] if key_players is None else [
            {k: _clean(v) for k, v in r.items()} for r in key_players[key_players["is_key"] | key_players["known_absence"]]
            [["team", "player", "starter_rate", "avg_min", "usage_share", "missed_last", "known_absence"]]
            .to_dict(orient="records")
            if r["team"] in set(slate.games["home"]) | set(slate.games["away"])],
        "injuries": [] if injuries is None else injuries.to_dict(orient="records"),
        "board": board_payload(slate.games, priced, guards, injuries),
        "singles": singles_payload(priced, slate.players),
        "backtest": backtest_payload(backtest),
        "clv": clv_payload(ledger, clv_sample, clv_info),
        "parlays": parlay_payload(tickets, legs),
    }


# --------------------------------------------------------------------------- #
# Server-rendered HTML (visible with JavaScript off; replaced by the live view)
# --------------------------------------------------------------------------- #
def _e(x) -> str:
    return html.escape("" if x is None else str(x))


def _table(head: list[str], rows: list[list[str]], cls: str = "") -> str:
    h = "".join(f"<th>{_e(c)}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="tbl-wrap"><table class="tbl {cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'


def gate_banner_html(gate: dict, sample: bool, sample_label: str | None = None) -> str:
    st = gate.get("status", "FAIL")
    icon = {"PASS": "✅", "WARN": "⚠️", "FAIL": "⛔"}.get(st, "⛔")
    msg = {"PASS": "Slate cleared for staking.", "WARN": "Stakes allowed: review the warnings below.",
           "FAIL": "Do not bet this slate: every stake is $0.00."}.get(st, "")
    items = "".join(f'<li><span class="pill {c["status"].lower()}">{_e(c["status"])}</span> '
                    f'<b>{_e(c["name"].replace("_", " "))}</b>: {_e(c["detail"])}</li>' for c in gate.get("checks", []))
    if sample and sample_label and "Recorded" in sample_label:
        sample_note = ('<div class="sample-note">SAMPLE DATA (offline / fixture mode): Ontario prices and the injury '
                       'report are replayed from recorded fixtures on top of real model projections. Nothing here '
                       'is a live price.</div>')
    elif sample:
        sample_note = ('<div class="sample-note">SAMPLE DATA: Ontario prices, the injury report and expected lineups '
                       'are generated fixtures on top of real model projections. Nothing here is a live price.</div>')
    else:
        sample_note = ""
    return (f'<section class="gate gate-{st.lower()}" id="gate-banner"><div class="gate-head">'
            f'<span class="gate-status">{icon} Risk Gate: {_e(st)}</span><span class="gate-msg">{_e(msg)}</span></div>'
            f'<ul class="gate-checks">{items}</ul>{sample_note}</section>')


_INJ_PILL = {"OUT": "bad", "DOUBTFUL": "bad", "QUESTIONABLE": "warn", "PROBABLE": "", "AVAILABLE": "good"}


def _guard_cell(r: dict) -> str:
    head = (f'<span class="badge guard">{_e(r["Lineup Guard"])}</span>' if r["Lineup Guard"] else
            ('<span class="pill warn">WARN</span>' if r.get("warnings") else '<span class="pill good">clear</span>'))
    warn = "".join(f' <span class="pill warn" title="key starter questionable">⚠ {_e(w)}</span>'
                   for w in r.get("warnings") or [])
    inj = "".join(f' <span class="pill {_INJ_PILL.get(b["status"], "")}" title="injury report">'
                  f'{_e(b["team"])} {_e(b["player"])}: {_e(b["status"])}</span>' for b in r.get("injury_badges") or [])
    return head + warn + (f'<div class="inj-badges">{inj}</div>' if inj else "")


def board_table_html(board: list[dict], guards: list[dict]) -> str:
    if not board:
        return '<p class="empty">No games on this slate.</p>'
    rows = []
    for r in board:
        rows.append([_e(r[c]) if c != "Lineup Guard" else _guard_cell(r) for c in BOARD_COLS])
    badges = "".join(f'<span class="badge guard">{_e(g["reason"])} · {_e(g["game"])}</span>' for g in guards)
    lead = (f'<div class="badges guards">{badges}</div><div class="cap">Guarded games: a high-minutes / high-usage '
            f'regular starter is OUT, DOUBTFUL or missing from the expected lineup, so the team and usage projections '
            f'are stale. Every market in those games is staked at $0.00 and kept out of parlays.</div>') if badges else ""
    return lead + _table(BOARD_COLS, rows, "board")


ROLE_PILL = {"⬆️ PROMOTED": "good", "⬇️ DEMOTED": "bad", "⚠️ ROLE UNCONFIRMED": "warn", "REGULAR": ""}
# 5-tier rotation role: STARTER / ROTATION muted slate, the three situational tiers coloured
TIER_PILL = {"STARTER": "tier-slate", "ROTATION": "tier-slate", "SPOT_START": "tier-amber",
             "ROLE_BUMP": "tier-cyan", "LIMITED": "tier-rose"}


def role_badge_html(role: str | None, reason: str | None = None, tier: str | None = None,
                    tier_reason: str | None = None) -> str:
    """Role cell for the props table: the rotation tier pill, plus the role-change status pill
    (PROMOTED / DEMOTED / ROLE UNCONFIRMED) when there is one. Generic REGULAR is not shown
    once a tier is known; with no tier it falls back to the status badge alone."""
    parts = []
    if tier:
        parts.append(f'<span class="pill role tier {TIER_PILL.get(tier, "tier-slate")}" '
                     f'title="{_e(tier_reason or tier)}">{_e(tier)}</span>')
    if role and not (tier and role == "REGULAR"):
        parts.append(f'<span class="pill role {ROLE_PILL.get(role, "")}" title="{_e(reason or role)}">'
                     f'{_e(role)}</span>')
    return " ".join(parts)


def pick_label_html(s: dict) -> str:
    """Bold pick label with the teammate-absence bump note (``roleBumpText``) underneath."""
    bump = f'<div class="note role-bump">{_e(s["bump"])}</div>' if s.get("bump") else ""
    return f'<b>{_e(s["label"])}</b>{bump}'


CONF_PILL = {cf.TIER_HIGH: "good", cf.TIER_CONFIRMED: "info", cf.TIER_LOW: "warn", cf.TIER_BLOCKED: "bad"}


def confluence_badge_html(s: dict) -> str:
    """``4.5/5 🔥`` pill (hover: per-pillar detail) plus the inline checklist line."""
    if not s.get("cbadge"):
        return ""
    tip = "\n".join(f'{c["icon"]} {c["label"]} ({c["points"]:+.1f}): {c["detail"]}' for c in s.get("cchecks") or [])
    watch = ' <span class="pill warn">watch only</span>' if s.get("ctier") in (cf.TIER_LOW, cf.TIER_BLOCKED) else ""
    return (f'<span class="pill conf {CONF_PILL.get(s.get("ctier"), "")}" title="{_e(s.get("ctier"))}\n{_e(tip)}">'
            f'{_e(s["cbadge"])}</span>{watch}<div class="note conf-sum">{_e(s.get("csum"))}</div>')


def _conf_key(x: dict):
    return (-(x.get("cscore") if x.get("cscore") is not None else -1), -(x["edge"] or 0))


def _edge_rows(singles: list[dict], kind: str) -> list[list[str]]:
    rows = []
    for s in sorted((x for x in singles if x["type"] == kind and x["flag"] == "actionable"), key=_conf_key):
        rb = role_badge_html(s.get("role"), s.get("role_reason"), s.get("tier"), s.get("tier_reason"))             if kind == "prop" else ""
        badge = f' {rb}' if rb else ""
        label = pick_label_html(s) if kind == "prop" else f'<b>{_e(s["label"])}</b>'
        rows.append([_e(s["game"]), f'{label}{badge}', confluence_badge_html(s),
                     f'{s["p"]:.3f}' if s["p"] is not None else "",
                     f'{s["nv"]:.3f}' if s["nv"] is not None else "",
                     _e(f'{BOOK_DISPLAY.get(s["book"], s["book"])} {_am(s["am"])}'),
                     f'{s["edge"] * 100:+.1f}%' if s["edge"] is not None else "",
                     _e(s["risk"] or "pass"), f'<b>${s["stake"]:,.2f}</b>'])
    return rows


def static_edges_html(singles: list[dict], kind: str) -> str:
    rows = _edge_rows(singles, kind)
    if not rows:
        return '<div class="empty">No actionable edges at the configured floors.</div>'
    return _table(["Game", "Pick", "Confluence", "Model p", "No-vig p", "Best Price", "Edge", "Risk gate", "Stake"],
                  rows)


def static_backtest_html(bt: dict) -> str:
    if not bt.get("available"):
        return '<div class="empty">No backtest yet. Run <code>python -m nba_quant.backtest.walk_forward</code>.</div>'
    t, w = bt["team"], bt["win_prob"]
    rows = [["Games scored", f'{t["n_games"]:,}'], ["Spread MAE", f'{t["spread_mae"]:.2f}'],
            ["Total MAE", f'{t["total_mae"]:.2f}'], ["Winner accuracy", f'{t["winner_accuracy"]:.1%}'],
            ["Win-prob Brier", f'{w["brier"]:.3f}'], ["Win-prob ECE", f'{w["ece"]:.3f}'],
            ["Prop all-lines ECE", f'{bt["props"]["all"]["ece"]:.3f}']]
    return _table(["Metric", "Value"], [[_e(a), _e(b)] for a, b in rows])


def _pct_or_na(v, digits: int = 1, sign: bool = False) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "n/a"
    return f"{v * 100:{'+' if sign else ''}.{digits}f}%"


MATURITY_COLORS = {"demo": ("var(--chip)", "var(--muted)"), "building": ("var(--warn-soft)", "var(--warn)"),
                   "early": ("var(--accent-soft)", "var(--accent)"), "meaningful": ("var(--good-soft)", "var(--good)"),
                   "high": ("var(--good)", "#fff")}


def clv_maturity_html(mat: dict | None) -> str:
    """Sample Maturity & Review Status banner (top of the Backtest & CLV Diagnostics tab)."""
    mat = mat or cm.maturity(None)
    n = int(mat.get("n") or 0)
    rt = int(mat.get("review_target") or cm.REVIEW_TARGET)
    ht = int(mat.get("high_target") or cm.HIGH_TARGET)
    bg, fg = MATURITY_COLORS.get(mat.get("key"), MATURITY_COLORS["demo"])

    def bar(label: str, target: int) -> str:
        pct = min(n / target, 1.0) if target else 0.0
        return (f'<div class="lbl">{_e(label)}</div><div class="track"><div class="fill{" best" if pct >= 1 else ""}" '
                f'style="width:{pct * 100:.1f}%"></div><div class="val">{min(n, target)} / {target}</div></div>')

    rows = []
    bd = mat.get("breakdown") or {}
    for key, name in (("mainlines", "Mainlines"), ("props", "Player Props"), ("all", "All live bets")):
        s = bd.get(key) or {}
        rows.append([f"<b>{_e(name)}</b>" if key != "all" else _e(name), str(int(s.get("n") or 0)),
                     _e(f'{int(s.get("wins") or 0)}-{int(s.get("losses") or 0)}-{int(s.get("pushes") or 0)}'),
                     _e(_pct_or_na(s.get("win_pct"))), _e(_pct_or_na(s.get("roi"), sign=True)),
                     _e(_pct_or_na(s.get("avg_clv_pct"), 2, sign=True))])
    table = _table(["Segment", "Live graded", "W-L-P", "Win %", "ROI", "Avg CLV %"], rows)
    return (f'<div class="card" id="clv-maturity-banner" data-tier="{_e(mat.get("key"))}" '
            f'style="border-left:5px solid {fg}">'
            f'<h3 style="margin-top:2px">Sample Maturity &amp; Review Status</h3>'
            f'<div class="row" style="display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:4px 0 8px">'
            f'<span class="badge" style="background:{bg};color:{fg};font-weight:700;font-size:13px">'
            f'{_e(mat.get("badge"))}</span><span><b>{n}</b> live graded bet(s) · {_e(mat.get("label"))}</span></div>'
            f'<div class="bars">{bar("Meaningful review sample", rt)}{bar("High-confidence sample", ht)}</div>'
            f'{table}<div class="note" style="margin-top:6px">Counts only bets priced off live odds and graded '
            f'WIN / LOSS / PUSH (VOID and mock / fixture runs excluded). Win % = W / (W + L). Review shrinkage '
            f'weights and edge floors once a segment reaches {rt} graded bets.</div></div>')


def static_clv_html(clv: dict) -> str:
    if not clv["rows"]:
        return '<div class="empty">No graded bets yet.</div>'
    rows = [[_e(r["date"]), _e(r["label"]), f'{r["entry_imp"]:.3f}', f'{r["close_nv"]:.3f}',
             f'{r["clv"] * 100:+.1f}%', f'${r["cum_exp"]:,.2f}', f'${r["cum_pnl"]:,.2f}'] for r in clv["rows"]]
    return _table(["Date", "Bet", "Entry implied", "Closing no-vig", "CLV", "Cum. expected CLV", "Cum. realized P&L"], rows)


def static_props_html(singles: list[dict]) -> str:
    """Server-rendered Player Props & Monte Carlo table, role badge included."""
    rows = []
    for s in sorted((x for x in singles if x["type"] == "prop" and x["flag"] == "actionable"), key=_conf_key):
        rows.append([_e(s["game"]), pick_label_html(s),
                     role_badge_html(s.get("role"), s.get("role_reason"), s.get("tier"), s.get("tier_reason")),
                     confluence_badge_html(s),
                     f'{s["pmin"]:.1f}' if s.get("pmin") is not None else "",
                     f'{s["p"]:.3f}' if s["p"] is not None else "", f'{s["nv"]:.3f}' if s["nv"] is not None else "",
                     _e(f'{BOOK_DISPLAY.get(s["book"], s["book"])} {_am(s["am"])}'),
                     f'{s["edge"] * 100:+.1f}%' if s["edge"] is not None else "",
                     _e(s["risk"] or "pass"), f'<b>${s["stake"]:,.2f}</b>'])
    if not rows:
        return '<div class="empty">No actionable edges at the configured floors.</div>'
    return _table(["Game", "Pick", "Role", "Confluence", "Proj min", "Model p", "No-vig p", "Best Price", "Edge", "Risk gate",
                   "Stake"], rows)


def static_parlays_html(p: dict) -> str:
    if not p["tickets"]:
        return f'<div class="empty">No 2-leg ticket: it takes two S-Tier / Diamond legs and {par.PARLAY_MIN_EV:.0%} EV ({p["n_eligible"]} eligible legs).</div>'
    rows = [[f'{t["n"]}-leg', _e(" + ".join(l["label"] for l in t["legs"])), _e(t["book_display"]),
             f'{t["dec"]:.2f}', f'{t["joint"]:.3f}', f'{t["ev"] * 100:+.1f}%', f'${t["stake"]:,.2f}'] for t in p["tickets"]]
    return _table(["Size", "Legs", "Book", "Decimal", "Joint p", "EV", "Stake"], rows)


def render_html(payload: dict, template: Path = TEMPLATE) -> str:
    meta = payload["meta"]
    tpl = template.read_text(encoding="utf-8")
    title = f"NBA Quant · {meta['slate_iso']} Ontario Report" + (" (SAMPLE)" if meta["sample"] else "")
    subs = {
        "__TITLE__": _e(title),
        "__SLATE_DATE__": _e(meta["slate_date"]),
        "__UPDATED_ET__": _e(meta["generated_et"] or ""),
        "__SOURCE__": _e(meta["source"]),
        "__SAMPLE_BADGE__": '<span class="badge sample">SAMPLE ODDS</span>' if meta["sample"] else
        ('<span class="badge live" style="background:#15803d;color:#fff;font-weight:700">LIVE FEEDS</span>'
         if meta.get("live") else ""),
        "__TAB_GAMES__": _e(TAB_LABELS["games"]), "__TAB_PROPS__": _e(TAB_LABELS["props"]),
        "__TAB_BACKTEST__": _e(TAB_LABELS["backtest"]), "__TAB_PARLAYS__": _e(TAB_LABELS["parlays"]),
        "__GATE_BANNER__": gate_banner_html(payload["gate"], meta["sample"], meta.get("sample_label")),
        "__BOARD_TABLE__": board_table_html(payload["board"], payload["guards"]),
        "__GAME_EDGES__": static_edges_html(payload["singles"], "mainline"),
        "__PROP_EDGES__": static_props_html(payload["singles"]),
        "__BACKTEST_STATIC__": static_backtest_html(payload["backtest"]),
        "__CLV_STATIC__": static_clv_html(payload["clv"]),
        "__CLV_MATURITY__": clv_maturity_html(payload["clv"].get("maturity")),
        "__PARLAYS_STATIC__": static_parlays_html(payload["parlays"]),
    }
    for k, v in subs.items():
        tpl = tpl.replace(k, v)
    return tpl.replace(DATA_TOKEN, embed_json(payload))


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def _read_json(path: Path | None):
    if path is None or not Path(path).exists():
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def price_and_gate(slate, offers: pd.DataFrame, odds_meta: dict, *, key_players: pd.DataFrame,
                   injuries: pd.DataFrame | None, lineups: dict | None, cfg: PricingConfig = PricingConfig(),
                   gate_cfg: rg.GateConfig = rg.GateConfig(), now: datetime | None = None,
                   confluence_cfg: cf.ConfluenceConfig = cf.ConfluenceConfig(),
                   projected_lineups: dict | None = None, score_fn=None, used_legs=()):
    """Offers -> priced singles, guards, gate result, parlays (all stakes final).

    ``projected_lineups`` (depth-chart fives) only label rotation-role badges. ``score_fn(final)`` returns
    the hybrid-scored props (or None); parlay legs are picked by that tier, so without it there are no
    tickets. ``used_legs``: legs already on a ticket for this slate date (:func:`parlays.leg_key`)."""
    from nba_quant.slate import apply_role_context, model_probs_for_offers
    now = now or datetime.now(timezone.utc)
    # tonight's roles (confirmed starting five + star absences / returns) before pricing props
    apply_role_context(slate, lineups, injuries, key_players, projected_lineups=projected_lineups)
    mp = model_probs_for_offers(slate, offers)
    priced = price_offers(offers, mp, cfg)
    guards = rg.lineup_guard(slate.games, key_players, injuries, lineups, gate_cfg)
    # second-confirmation gate: < 3.0 / 5 confluence or a hard block -> $0.00 watch-only, before the slate cap
    priced = cf.apply_confluence(priced, games=slate.games, players=slate.players, guards=guards,
                                 key_players=key_players, injuries=injuries, cfg=confluence_cfg)
    kw = dict(odds_fetched_at=odds_meta.get("fetched_at"), now=now, team_proj=slate.games,
              prop_proj=slate.players, sample_odds=bool(odds_meta.get("sample")),
              injuries_available=injuries is not None, lineups_available=lineups is not None)
    final, gate = rg.finalize_slate(priced, cfg=cfg, gate=gate_cfg, guards=guards, **kw)
    room = cfg.max_slate_exposure * cfg.bankroll - float(final["stake"].sum()) if gate["status"] != rg.FAIL else 0.0
    leg_pool = par.with_leg_context(final, score_fn(final) if score_fn else None, slate.players)
    legs = par.eligible_legs(leg_pool, used_legs=used_legs)
    tickets = par.build_parlays(leg_pool, cfg, room=room, used_legs=used_legs)
    if len(tickets):
        gate = rg.evaluate_slate(final, cfg=cfg, gate=gate_cfg, guards=guards,
                                 extra_exposure=float(tickets["stake"].sum()), **kw)
    return final, guards, gate, tickets, legs


NO_UNPLAYED_MSG = "no unplayed games in the schedule"


def _project_sample_slate(n_sims: int, team_featured: pd.DataFrame | None = None,
                          player_games: pd.DataFrame | None = None,
                          schedule: pd.DataFrame | None = None):
    """The next unplayed slate, or, once the cached schedule has no future games, the latest
    played date re-projected from history strictly before it. Returns (slate, player_games, fallback)."""
    from nba_quant import slate as slate_mod
    overrides = {k: v for k, v in (("team_featured", team_featured), ("player_games", player_games),
                                   ("schedule", schedule)) if v is not None}
    try:
        slate = slate_mod.project_slate(n_sims=n_sims, **overrides)
        pg = player_games if player_games is not None else pd.read_parquet(PROCESSED_DIR / "player_games.parquet")
        return slate, pg, False
    except ValueError as exc:
        if NO_UNPLAYED_MSG not in str(exc):
            raise
    tf = team_featured if team_featured is not None else         pd.read_parquet(PROCESSED_DIR / "team_games_featured.parquet")
    pg = player_games if player_games is not None else pd.read_parquet(PROCESSED_DIR / "player_games.parquet")
    sched = schedule if schedule is not None else slate_mod.load_schedule()
    latest_date = pd.to_datetime(tf["GAME_DATE"]).max().normalize()
    tf_hist = tf[pd.to_datetime(tf["GAME_DATE"]) < latest_date]
    pg_hist = pg[pd.to_datetime(pg["GAME_DATE"]) < latest_date]
    logger.warning("schedule has no games after %s; sample report re-projects that date from prior history",
                   latest_date.date())
    slate = slate_mod.project_slate(latest_date, team_featured=tf_hist, player_games=pg_hist, schedule=sched,
                                    n_sims=n_sims)
    return slate, pg_hist, True


def build_sample(now: datetime | None = None, n_sims: int = 10_000, write_fixtures: bool = True, *,
                 team_featured: pd.DataFrame | None = None, player_games: pd.DataFrame | None = None,
                 schedule: pd.DataFrame | None = None) -> dict:
    """Real model projections for the next slate + SAMPLE Ontario odds, injuries, lineups, CLV.

    When the cached schedule has no unplayed games left (e.g. before the NBA Cup knockout
    games are published) the latest played date is projected from prior history instead."""
    from nba_quant.pricing import sample_odds as so
    now = now or datetime.now(timezone.utc)
    slate, pg, fallback = _project_sample_slate(n_sims, team_featured, player_games, schedule)
    kp = rg.identify_key_players(pg, as_of=slate.date)
    injuries, lineups = so.generate_sample_injuries(slate, kp)
    offers, meta = so.generate_sample_odds(slate, injuries=injuries, fetched_at=now - timedelta(minutes=4))
    final, guards, gate, tickets, legs = price_and_gate(slate, offers, meta, key_players=kp, injuries=injuries,
                                                       lineups=lineups, now=now)
    wf_path = OUTPUTS_DIR / "walk_forward_predictions.parquet"
    ledger = so.generate_sample_clv_ledger(pd.read_parquet(wf_path)) if wf_path.exists() else None
    if write_fixtures:
        SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
        (SAMPLE_DIR / "ontario_odds_sample.json").write_text(json.dumps(
            {**meta, "offers": _deep(offers.to_dict(orient="records"))}, indent=1), encoding="utf-8")
        (SAMPLE_DIR / "injuries_sample.json").write_text(json.dumps(
            {"sample": True, "injuries": injuries.to_dict(orient="records"), "lineups": lineups}, indent=1),
            encoding="utf-8")
        if ledger is not None:
            (SAMPLE_DIR / "clv_ledger_sample.json").write_text(json.dumps(
                {"sample": True, "rows": _deep(ledger.assign(placed_at=ledger["placed_at"].astype(str))
                                               .to_dict(orient="records"))}, indent=1), encoding="utf-8")
    return dict(slate=slate, priced=final, gate=gate, guards=guards, key_players=kp, injuries=injuries,
                tickets=tickets, legs=legs, backtest=_read_json(OUTPUTS_DIR / "backtest_summary.json"),
                ledger=ledger, odds_meta=meta, now=now, source_label="Real model projections + SAMPLE Ontario odds"
                + (" (latest played slate; schedule has no future games)" if fallback else ""))


def build_live(odds_path: Path, injuries_path: Path | None, lineups_path: Path | None,
               ledger_path: Path | None = None, now: datetime | None = None, n_sims: int = 10_000) -> dict:
    """Same pipeline from supplied odds / injury / lineup JSON files."""
    from nba_quant.slate import project_slate
    now = now or datetime.now(timezone.utc)
    od = _read_json(odds_path)
    if od is None:
        raise FileNotFoundError(f"odds file not found: {odds_path}")
    offers = pd.DataFrame(od["offers"])
    meta = {k: v for k, v in od.items() if k != "offers"}
    meta.setdefault("n_offers", len(offers))
    slate = project_slate(od.get("slate_date"), n_sims=n_sims)
    pg = pd.read_parquet(PROCESSED_DIR / "player_games.parquet")
    kp = rg.identify_key_players(pg, as_of=slate.date)
    ij = _read_json(injuries_path)
    injuries = pd.DataFrame(ij["injuries"] if isinstance(ij, dict) else ij) if ij is not None else None
    lu = _read_json(lineups_path)
    lineups = (lu.get("lineups", lu) if isinstance(lu, dict) else None) if lu is not None else None
    final, guards, gate, tickets, legs = price_and_gate(slate, offers, meta, key_players=kp, injuries=injuries,
                                                       lineups=lineups, now=now)
    lj = _read_json(ledger_path)
    ledger = pd.DataFrame(lj["rows"] if isinstance(lj, dict) else lj) if lj else None
    return dict(slate=slate, priced=final, gate=gate, guards=guards, key_players=kp, injuries=injuries,
                tickets=tickets, legs=legs, backtest=_read_json(OUTPUTS_DIR / "backtest_summary.json"),
                ledger=ledger, odds_meta=meta, now=now, source_label="Live odds file")


def write_report(parts: dict, dist_dir: Path = DIST_DIR) -> Path:
    payload = build_payload(**parts)
    dist_dir = Path(dist_dir)
    dist_dir.mkdir(parents=True, exist_ok=True)
    path = dist_dir / REPORT_FILE
    path.write_text(render_html(payload), encoding="utf-8")
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build the self-contained Ontario HTML dashboard")
    ap.add_argument("--sample", action="store_true", help="real model projections + SAMPLE fixture odds")
    ap.add_argument("--odds", type=Path, help="odds JSON: {fetched_at, offers: [...]}")
    ap.add_argument("--injuries", type=Path)
    ap.add_argument("--lineups", type=Path)
    ap.add_argument("--clv-ledger", type=Path)
    ap.add_argument("--dist", type=Path, default=DIST_DIR)
    ap.add_argument("--n-sims", type=int, default=10_000)
    args = ap.parse_args(argv)
    if args.sample:
        parts = build_sample(n_sims=args.n_sims)
    elif args.odds:
        parts = build_live(args.odds, args.injuries, args.lineups, args.clv_ledger, n_sims=args.n_sims)
    else:
        ap.error("pass --sample or --odds PATH (no live Ontario odds feed is configured yet)")
    path = write_report(parts, args.dist)
    g = parts["gate"]
    staked = parts["priced"][parts["priced"]["stake"] > 0]
    print(f"wrote {path} ({path.stat().st_size / 1024:.0f} KB) · slate {parts['slate'].date.date()} · "
          f"Risk Gate {g['status']} · {len(staked)} staked singles ${staked['stake'].sum():,.2f} · "
          f"{len(parts['tickets'])} parlays")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
