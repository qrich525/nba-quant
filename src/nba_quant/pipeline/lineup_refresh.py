"""Zero-credit rotation-role refresh between ``full_slate`` and tip.

``full_slate`` (T-45m .. T-30m) prices the wave before the league locks
starters at ~T-30m, so its ``role_tier`` badges lean on projected fives. The
``closing_snapshot`` run (T-20m .. T-10m) comes right after the lock:

1. ``full_slate`` saves a per-wave **role snapshot** (:func:`save_snapshot`) to
   ``data/state/lineup_roles.json``: the inputs
   :func:`nba_quant.models.rotation_role.classify_rotation_roles` needs for the
   wave's players (projected minutes, last-10 starter rate, ...), the key-player
   and injury rows, the lineups it saw, the tiers it assigned, the props it
   exported to Prop Tracker and which players are *tracked* (a staked prop, or a
   ``DIAMOND`` hybrid score of 80+).
2. ``closing_snapshot`` re-fetches the starting fives
   (:mod:`nba_quant.data.starting_lineups`: cdn.nba.com / ESPN, free) and the
   ESPN injury report, then :func:`refresh` re-runs the classifier on the saved
   inputs. No model re-projection, no Odds API call: 0 credits.
3. Changed tiers are re-pushed to ``/api/quant/ingest`` (``mode``
   ``closing_snapshot``, same ``entryId`` per prop, updated ``roleTier`` /
   ``roleBumpText``), and a short Telegram update goes out **only** when a
   tracked player's ``roleTier`` changed since ``full_slate``.

Like the role tiers themselves this is display / export only: no stake,
``ROLE_STATUS``, confluence pillar or ledger entry changes here.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

SNAPSHOT_NAME = "lineup_roles.json"
KEEP_DAYS = 3
DIAMOND_MIN = 80.0
PLAYER_COLS = ("event_id", "team", "player", "position", "proj_min", "proj_pts", "starter_rate_l10", "l10_min",
               "today_starter", "projected_starter", "lineup_status", "role_status", "role_tier", "role_bump_text",
               "role_tier_reason")
KP_COLS = ("team", "player", "avg_min", "usage_share", "starter_rate", "missed_last", "position")
INJ_COLS = ("team", "player", "status", "raw_status", "note")


def _j(v):
    from nba_quant.pipeline.ledger import _jsonable
    if isinstance(v, (list, tuple)):
        return [_j(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _j(x) for k, x in v.items()}
    return _jsonable(v)


def _records(df: pd.DataFrame | None, cols, teams: set[str]) -> list[dict]:
    if df is None or not len(df) or "team" not in df:
        return []
    sub = df[df["team"].astype(str).isin(teams)]
    keep = [c for c in cols if c in sub.columns]
    return [{k: _j(v) for k, v in r.items()} for r in sub[keep].to_dict(orient="records")]


def player_key(team, player) -> str:
    from nba_quant.pricing.risk_gate import norm_name
    return f"{team}|{norm_name(player)}"


# --------------------------------------------------------------------------- #
# Snapshot store
# --------------------------------------------------------------------------- #
def snapshot_path(state_path: Path) -> Path:
    return Path(state_path).parent / SNAPSHOT_NAME


def load_store(path: Path) -> dict:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) and isinstance(raw.get("waves"), dict) else {"waves": {}}
    except (OSError, ValueError):
        return {"waves": {}}


def save_store(store: dict, path: Path, *, today=None) -> None:
    """Write atomically, dropping waves older than ``KEEP_DAYS`` before ``today``."""
    if today is not None:
        cut = (pd.Timestamp(today).normalize() - pd.Timedelta(days=KEEP_DAYS)).strftime("%Y-%m-%d")
        store["waves"] = {k: v for k, v in store["waves"].items() if str(v.get("date", "")) >= cut}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(store, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, path)


def tracked_players(final: pd.DataFrame | None, export_props: list[dict] | None) -> dict[str, dict]:
    """Players worth a delta alert: a staked prop or a hybrid score of 80+ (``DIAMOND``)."""
    out: dict[str, dict] = {}

    def add(team, player, stake, score, label):
        if not player:
            return
        k = player_key(team, player)
        t = out.setdefault(k, {"team": team, "player": player, "stake": 0.0, "hybrid_score": None, "props": []})
        t["stake"] = round(t["stake"] + float(stake or 0.0), 2)
        if score is not None and (t["hybrid_score"] is None or score > t["hybrid_score"]):
            t["hybrid_score"] = float(score)
        if label and label not in t["props"]:
            t["props"].append(label)

    have_final = final is not None and len(final) and "market_type" in final
    if have_final:
        st = final[(final["market_type"] == "prop") & (pd.to_numeric(final["stake"], errors="coerce") > 0)]
        for r in st.to_dict(orient="records"):
            add(r.get("team") or "", r.get("player") or "", _j(r.get("stake")), _j(r.get("hybrid_score")),
                prop_label(r.get("market"), r.get("selection"), r.get("line")))
    for p in export_props or []:
        score = p.get("hybridScore")
        if (p.get("stake") or 0) > 0 or (score is not None and score >= DIAMOND_MIN):
            # stakes come from the priced frame when present (an exported staked prop is already in it)
            add(p.get("team") or "", p.get("player") or "", 0.0 if have_final else (p.get("stake") or 0.0), score,
                prop_label(p.get("market"), p.get("selection"), p.get("line")))
    return {k: v for k, v in out.items() if v["stake"] > 0 or (v["hybrid_score"] or 0) >= DIAMOND_MIN}


def with_booked_note(row: dict, text: str | None) -> str | None:
    """New bump text for an exported row; a pick shown as it was booked keeps its ``BOOKED ...`` note."""
    return " · ".join(x for x in (row.get("bookedNote"), text) if x) or None


def prop_label(market, selection, line) -> str:
    from nba_quant.pricing.ontario_pricer import PROP_MARKET_STAT
    stat = PROP_MARKET_STAT.get(market, market or "")
    sel = str(selection or "").capitalize()
    try:
        ln = f"{float(line):g}"
    except (TypeError, ValueError):
        ln = ""
    return " ".join(x for x in (str(stat), sel, ln) if x)


def save_snapshot(state_path: Path, *, day, wave: dict, slate_players: pd.DataFrame, key_players, injuries,
                  confirmed: dict | None, projected: dict | None, final: pd.DataFrame | None,
                  export_props: list[dict] | None, now=None, mode: str = "full_slate") -> dict:
    """Record this unit's role inputs + tiers for the later starting-five refresh
    (``closing_snapshot`` / ``lineup_close``), keyed ``date|unit|mode``. Returns the record."""
    from nba_quant.pipeline.wave_scheduler import run_key
    wave_ids = {str(e) for e in wave["event_ids"]}
    pl = slate_players[slate_players["event_id"].astype(str).isin(wave_ids)] if len(slate_players) else slate_players
    teams = set(pl["team"].astype(str)) if len(pl) else set()
    rec = {"date": pd.Timestamp(day).strftime("%Y-%m-%d"), "wave_id": wave["wave_id"],
           "event_ids": sorted(wave_ids), "saved_at": pd.Timestamp(now or datetime.now(timezone.utc)).isoformat(),
           "players": _records(pl, PLAYER_COLS, teams), "key_players": _records(key_players, KP_COLS, teams),
           "injuries": _records(injuries, INJ_COLS, teams),
           "lineups": {"confirmed": {t: list(v) for t, v in (confirmed or {}).items() if t in teams},
                       "projected": {t: list(v) for t, v in (projected or {}).items() if t in teams}},
           "tracked": tracked_players(final, export_props),
           "export_props": [p for p in (export_props or []) if str(p.get("eventId")) in wave_ids]}
    path = snapshot_path(state_path)
    store = load_store(path)
    if final is not None and len(final) and "event_id" in final:
        rec["tracked"] = tracked_players(final[final["event_id"].astype(str).isin(wave_ids)], export_props)
    store["waves"][run_key(day, wave["wave_id"], mode)] = rec
    save_store(store, path, today=day)
    return rec


def subset(rec: dict, event_ids) -> dict:
    """``rec`` cut down to ``event_ids`` (a tip cluster inside the ``morning_slate`` record)."""
    ids = {str(e) for e in event_ids}
    players = [p for p in rec.get("players") or [] if str(p.get("event_id")) in ids]
    teams = {str(p.get("team")) for p in players}
    lu = rec.get("lineups") or {}
    return {**rec, "event_ids": sorted(ids & set(map(str, rec.get("event_ids") or ids))), "players": players,
            "key_players": [r for r in rec.get("key_players") or [] if str(r.get("team")) in teams],
            "injuries": [r for r in rec.get("injuries") or [] if str(r.get("team")) in teams],
            "lineups": {k: {t: v for t, v in (lu.get(k) or {}).items() if t in teams}
                        for k in ("confirmed", "projected")},
            "tracked": {k: v for k, v in (rec.get("tracked") or {}).items() if str(v.get("team")) in teams},
            "export_props": [p for p in rec.get("export_props") or [] if str(p.get("eventId")) in ids]}


# --------------------------------------------------------------------------- #
# Refresh
# --------------------------------------------------------------------------- #
def refresh(rec: dict, *, confirmed: dict | None, projected: dict | None, injuries: pd.DataFrame | None,
            sources: dict | None = None) -> dict:
    """Re-classify the saved players with tonight's fresh lineups / injuries.

    New confirmed fives win over the saved ones; a team without one keeps a
    fresh projection, else the saved one. Returns ``changes`` (every player
    whose tier or bump text moved), ``alerts`` (tracked players whose tier
    moved), ``export_props`` (saved props with the new tier / text) and
    ``props_changed``."""
    from nba_quant.feeds.injuries_lineups import today_starter_flags
    from nba_quant.models.rotation_role import classify_rotation_roles
    players = pd.DataFrame(rec.get("players") or [])
    if players.empty:
        return {"changes": [], "alerts": [], "moves": [], "export_props": rec.get("export_props") or [], "props_changed": 0,
                "confirmed_teams": [], "new_confirmed": []}
    saved = rec.get("lineups") or {}
    conf = {**(saved.get("confirmed") or {}), **(confirmed or {})}
    proj = {**(saved.get("projected") or {}), **(projected or {})}
    proj = {t: v for t, v in proj.items() if t not in conf}
    inj = injuries if injuries is not None and len(injuries) else pd.DataFrame(rec.get("injuries") or [])
    if inj.empty:
        inj = None
    p2 = players.copy()
    p2["today_starter"] = pd.Series(today_starter_flags(p2, conf), index=p2.index, dtype=object)
    p2["projected_starter"] = pd.Series(today_starter_flags(p2, proj), index=p2.index, dtype=object)
    kp = pd.DataFrame(rec.get("key_players") or [])
    tiers = classify_rotation_roles(p2, kp if len(kp) else None, inj)
    tracked = rec.get("tracked") or {}
    old_out = _out_keys(pd.DataFrame(rec.get("injuries") or []))
    new_out = _out_keys(inj) if injuries is not None and len(injuries) else old_out
    moves, move_by_key = [], {}
    for i, r in enumerate(players.to_dict(orient="records")):
        k = player_key(r.get("team"), r.get("player"))
        was = lineup_state(k in old_out, r.get("today_starter"), r.get("projected_starter"))
        now_ = lineup_state(k in new_out, p2["today_starter"].iloc[i], None)
        if was and now_ and was != now_:
            mv = {"team": r.get("team"), "player": r.get("player"), "event_id": str(r.get("event_id") or ""),
                  "from": was, "to": now_}
            moves.append(mv)
            move_by_key[k] = mv
    changes, alerts, by_key = [], [], {}
    for i, r in enumerate(players.to_dict(orient="records")):
        new_t, new_x = str(tiers["ROLE"].iloc[i]), str(tiers["ROLE_BUMP_TEXT"].iloc[i])
        old_t, old_x = str(r.get("role_tier") or ""), str(r.get("role_bump_text") or "")
        k = player_key(r.get("team"), r.get("player"))
        by_key[k] = (new_t, new_x)
        if (new_t, new_x) == (old_t, old_x):
            continue
        ch = {"team": r.get("team"), "player": r.get("player"), "event_id": str(r.get("event_id") or ""),
              "old_tier": old_t, "new_tier": new_t, "old_text": old_x, "new_text": new_x,
              "reason": str(tiers["ROLE_TIER_REASON"].iloc[i]),
              "lineup": "confirmed" if p2["today_starter"].iloc[i] is not None else
              "projected" if p2["projected_starter"].iloc[i] is not None else ""}
        changes.append(ch)
        if new_t != old_t and k in tracked:
            t = tracked[k]
            alerts.append({**ch, "stake": t.get("stake") or 0.0, "hybrid_score": t.get("hybrid_score"),
                           "props": t.get("props") or [], "move": _move_text(move_by_key.get(k))})
    alerted = {player_key(a.get("team"), a.get("player")) for a in alerts}
    for k, mv in move_by_key.items():            # a tracked player who moved without a tier change
        if k in tracked and k not in alerted:
            t, tier = tracked[k], by_key.get(k, ("", ""))
            alerts.append({**mv, "old_tier": tier[0], "new_tier": tier[0], "new_text": "",
                           "stake": t.get("stake") or 0.0, "hybrid_score": t.get("hybrid_score"),
                           "props": t.get("props") or [], "move": _move_text(mv)})
    props, n_changed = [], 0
    for p in rec.get("export_props") or []:
        hit = by_key.get(player_key(p.get("team"), p.get("player")))
        q = dict(p)
        if hit is not None:
            q["roleTier"], q["roleBumpText"] = hit[0] or None, with_booked_note(p, hit[1])
            if (q["roleTier"], q["roleBumpText"]) != (p.get("roleTier"), p.get("roleBumpText")):
                n_changed += 1
        props.append(q)
    saved_conf = set(saved.get("confirmed") or {})
    return {"changes": changes, "alerts": alerts, "moves": moves, "export_props": props, "props_changed": n_changed,
            "confirmed_teams": sorted(conf), "new_confirmed": sorted(set(confirmed or {}) - saved_conf),
            "sources": {t: s for t, s in (sources or {}).items() if t in set(confirmed or {})}}


OUT_STATE, STARTING, BENCH = "OUT", "STARTING", "BENCH"


def _out_keys(inj: pd.DataFrame | None) -> set[str]:
    if inj is None or not len(inj) or not {"team", "player", "status"} <= set(inj.columns):
        return set()
    m = inj["status"].astype(str).str.upper() == "OUT"
    return {player_key(t, p) for t, p in zip(inj.loc[m, "team"], inj.loc[m, "player"])}


def lineup_state(is_out: bool, starter, projected=None) -> str:
    """``OUT`` / ``STARTING`` / ``BENCH`` (or "" when unknown) from the injury report and a starting five."""
    if is_out:
        return OUT_STATE
    for flag in (starter, projected):
        if flag is True or flag is False:
            return STARTING if flag else BENCH
    return ""


def _move_text(mv: dict | None) -> str:
    return f"{mv['from'].lower()} → {mv['to'].lower()}" if mv else ""


def mark_refreshed(state_path: Path, key: str, result: dict, now=None) -> None:
    """Note the refresh on the saved wave record (audit only; the full_slate tiers stay as saved)."""
    path = snapshot_path(state_path)
    store = load_store(path)
    if key not in store["waves"]:
        return
    store["waves"][key]["refreshed"] = {
        "at": pd.Timestamp(now or datetime.now(timezone.utc)).isoformat(),
        "changes": _j(result.get("changes") or []), "alerts": len(result.get("alerts") or []),
        "props_changed": result.get("props_changed", 0), "confirmed_teams": result.get("confirmed_teams") or [],
        "moves": _j(result.get("moves") or [])}
    save_store(store, path)
