"""Parallel shadow ledger for hybrid-scored props: ``data/ledger/hybrid_props_ledger.jsonl``.

Every ``DIAMOND_HYBRID`` / ``STRONG_CONFLUENCE`` prop is logged at
``full_slate`` (whether or not the main pipeline staked it) and graded at
``grade_clv`` with the same box-score rules as ``predictions_ledger.jsonl``
(``nba_quant.pipeline.ledger.grade_selection``; a player who sat is VOID).
Tracking is flat 1 unit at the entry price, so the shadow record measures the
hybrid score itself, independent of Kelly sizing and the slate cap. Entry ids
match the main ledger's (``ledger.entry_id``), so a forced re-run never logs a
pick twice and the two ledgers join on ``entry_id``.

A prop in an injury-guarded game is logged at its as-if-unguarded tier with
``guarded = True`` and kept out of the main record (``allTime`` / ``byTier`` /
``slate``): :func:`shadow_summary` reports it on its own under ``guarded``.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import pandas as pd

from nba_quant.pipeline import ledger as lg
from nba_quant.pricing.hybrid_score import DIAMOND, SHADOW_TIERS, STRONG

HYBRID_LEDGER_NAME = "hybrid_props_ledger.jsonl"
HYBRID_LEDGER_PATH = lg.LEDGER_DIR / HYBRID_LEDGER_NAME
SHADOW_COLS = ["entry_id", "slate_date", "wave_id", "placed_at", "event_id", "game_label", "market", "player", "team",
               "selection", "line", "book", "entry_american", "entry_decimal", "entry_novig_p", "novig_source",
               "model_p_raw", "model_p", "edge", "main_stake", "role_status", "confluence_score", "confluence_tier",
               "hybrid_score", "hybrid_tier", "hybrid_pillars", "matchup_grade", "dpt", "dsz", "odds_source",
               "status", "grade", "result", "actual", "units", "final_score", "graded_at", "guarded"]


def empty_shadow() -> pd.DataFrame:
    return pd.DataFrame(columns=SHADOW_COLS)


def load_shadow(path: Path = HYBRID_LEDGER_PATH) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        return empty_shadow()
    df = pd.DataFrame([json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()])
    for c in SHADOW_COLS:
        if c not in df:
            df[c] = None
    return df[SHADOW_COLS]


def _clean(v):
    if isinstance(v, (list, dict)):
        return json.loads(json.dumps(v, default=lambda o: lg._jsonable(o)))
    return lg._jsonable(v)


def save_shadow(df: pd.DataFrame, path: Path = HYBRID_LEDGER_PATH) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for rec in df.to_dict(orient="records"):
            fh.write(json.dumps({k: _clean(v) for k, v in rec.items()}, ensure_ascii=False, default=str) + "\n")
    os.replace(tmp, p)
    return p


def log_shadow(shadow: pd.DataFrame, scored: pd.DataFrame, *, slate_date: str, wave_id: str, event_ids,
               placed_at: datetime, odds_source: str) -> tuple[pd.DataFrame, int]:
    """Append every DIAMOND / STRONG prop in ``event_ids`` with a real price. Returns (ledger, n_new)."""
    shadow = empty_shadow() if shadow is None else shadow
    if scored is None or not len(scored):
        return shadow, 0
    have = set(shadow["entry_id"].astype(str)) if len(shadow) else set()
    picks = lg.logged_picks(shadow, slate_date)          # one shadow pick per pick, whatever its line now
    ev = set(map(str, event_ids))
    new = []
    for r in scored.to_dict(orient="records"):
        guarded = _is_guarded(r.get("guarded"))
        tier = r.get("hybrid_tier_ex_guard") if guarded else r.get("hybrid_tier")
        score = r.get("hybrid_score_ex_guard") if guarded else r.get("hybrid_score")
        if tier not in SHADOW_TIERS or str(r.get("event_id")) not in ev:
            continue
        if lg._jsonable(r.get("best_decimal")) is None:
            continue
        eid = lg.entry_id(slate_date, r["event_id"], r["market"], r.get("player"), r["selection"], r.get("line"))
        pk = lg.pick_ident(slate_date, r["event_id"], r["market"], r.get("player"), r["selection"])
        if eid in have or pk in picks:
            continue
        have.add(eid)
        picks.add(pk)
        new.append({
            "entry_id": eid, "slate_date": str(slate_date), "wave_id": wave_id,
            "placed_at": pd.Timestamp(placed_at).isoformat(), "event_id": str(r["event_id"]),
            "game_label": r.get("game_label") or "", "market": r["market"], "player": r.get("player") or "",
            "team": r.get("team") or "", "selection": r["selection"], "line": lg._jsonable(r.get("line")),
            "book": r.get("best_book"), "entry_american": lg._jsonable(r.get("best_american")),
            "entry_decimal": lg._jsonable(r.get("best_decimal")), "entry_novig_p": lg._jsonable(r.get("novig_p")),
            "novig_source": r.get("novig_source"), "model_p_raw": lg._jsonable(r.get("model_p_raw")),
            "model_p": lg._jsonable(r.get("model_p")), "edge": lg._jsonable(r.get("edge")),
            "main_stake": lg._jsonable(r.get("stake")) or 0.0, "role_status": lg._jsonable(r.get("role_status")) or "",
            "confluence_score": lg._jsonable(r.get("confluence_score")),
            "confluence_tier": lg._jsonable(r.get("confluence_tier")),
            "hybrid_score": lg._jsonable(score), "hybrid_tier": tier, "guarded": guarded,
            "hybrid_pillars": _clean(r.get("hybrid_pillars")), "matchup_grade": r.get("matchup_grade"),
            "dpt": _clean(r.get("dpt")), "dsz": _clean(r.get("dsz")), "odds_source": odds_source, "status": "open"})
    if new:
        add = pd.DataFrame(new).reindex(columns=SHADOW_COLS)
        shadow = add if shadow.empty else pd.concat([shadow, add], ignore_index=True)
    return shadow, len(new)


def _is_guarded(v) -> bool:
    try:
        return bool(v) and not pd.isna(v)
    except (TypeError, ValueError):
        return bool(v)


def guarded_mask(df: pd.DataFrame) -> pd.Series:
    if df is None:
        return pd.Series(dtype=bool)
    if "guarded" not in df:
        return pd.Series(False, index=df.index, dtype=bool)
    return df["guarded"].map(_is_guarded).astype(bool)


def units_for(grade: str, decimal) -> float:
    """Flat 1u result: WIN pays decimal - 1, LOSS -1, PUSH / VOID 0."""
    if grade == lg.WIN:
        return round(float(decimal) - 1.0, 4)
    if grade == lg.LOSS:
        return -1.0
    return 0.0


def grade_shadow(shadow: pd.DataFrame, finals: dict[str, dict], *, now: datetime) -> tuple[pd.DataFrame, int]:
    if shadow is None or shadow.empty:
        return shadow, 0
    out = shadow.copy()
    n = 0
    for i, r in out.iterrows():
        if r["status"] == "graded":
            continue
        f = finals.get(str(r["event_id"]))
        g, actual = lg.grade_selection(r["market"], r["selection"], r["line"], f, r["player"])
        if g is None:
            continue
        out.at[i, "grade"] = g
        out.at[i, "result"] = lg.RESULT[g]
        out.at[i, "actual"] = actual
        out.at[i, "units"] = units_for(g, r["entry_decimal"])
        out.at[i, "final_score"] = f"{f['away']} {f['away_pts']:g} @ {f['home']} {f['home_pts']:g}"
        out.at[i, "graded_at"] = pd.Timestamp(now).isoformat()
        out.at[i, "status"] = "graded"
        n += 1
    return out, n


def shadow_summary(shadow: pd.DataFrame, slate_date: str | None = None) -> dict:
    """Record of the shadow ledger (all dates, plus ``slate`` for ``slate_date``), overall and by tier."""
    def block(df: pd.DataFrame) -> dict:
        if df is None or df.empty:
            return {"n": 0, "open": 0, "graded": 0, "wins": 0, "losses": 0, "pushes": 0, "voids": 0,
                    "hitRate": None, "units": 0.0, "roi": None}
        g = df[df["status"] == "graded"]
        gr = g["grade"].value_counts()
        w, l = int(gr.get(lg.WIN, 0)), int(gr.get(lg.LOSS, 0))
        units = float(pd.to_numeric(g["units"], errors="coerce").fillna(0).sum())
        risked = w + l + int(gr.get(lg.PUSH, 0))
        return {"n": int(len(df)), "open": int((df["status"] != "graded").sum()), "graded": int(len(g)),
                "wins": w, "losses": l, "pushes": int(gr.get(lg.PUSH, 0)), "voids": int(gr.get(lg.VOID, 0)),
                "hitRate": round(w / (w + l), 4) if (w + l) else None, "units": round(units, 2),
                "roi": round(units / risked, 4) if risked else None}

    df = shadow if shadow is not None else empty_shadow()
    gm = guarded_mask(df)
    clean, gd = df[~gm], df[gm]
    out = {"allTime": block(clean), "byTier": {t: block(clean[clean["hybrid_tier"] == t]) for t in (DIAMOND, STRONG)},
           "guarded": {"allTime": block(gd), "byTier": {t: block(gd[gd["hybrid_tier"] == t]) for t in (DIAMOND, STRONG)}}}
    if slate_date is not None:
        out["slate"] = block(clean[clean["slate_date"].astype(str) == str(slate_date)])
    return out
