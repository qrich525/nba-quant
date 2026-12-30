"""Prop Tracker webhook exporter: POST each ``full_slate`` / ``grade_clv`` run to the Prop Tracker app.

    POST {PROP_TRACKER_URL}/api/quant/ingest
    Authorization: Bearer {PROP_TRACKER_SECRET}
    Content-Type: application/json

Both env vars are optional (environment first, then the local ``.env``). When
either is unset the export logs one line and is skipped; a failed export is
logged and never fails a pipeline run. The secret is never logged, printed or
written anywhere: every log line and error string goes through :func:`redact`.

Retries: HTTP 429 and 5xx (and connection errors / timeouts) back off
exponentially (``Retry-After`` honored, capped) for up to ``MAX_ATTEMPTS``
tries; any other 4xx is final.

Payload (``schemaVersion`` 1)::

    {
      "schemaVersion": 1, "source": "nba-quant", "runKey": "2026-11-27|wave_1900|full_slate",
      "slateDate": "2026-11-27", "mode": "full_slate" | "grade_clv", "waveId": "wave_1900",
      (morning_slate / pretip_delta / lineup_close / closing_snapshot runs are sent as
      mode "full_slate"; their runKey ends in the scheduler mode)
      "generatedAt": "<ISO-8601 UTC>",
      "props": [PropRow, ...],
      "shadowSummary": {"allTime": Record, "slate": Record, "byTier": {"DIAMOND_HYBRID": Record,
                        "STRONG_CONFLUENCE": Record}},
      "shadowPicks": [ShadowPick, ...]
    }

A staked prop row also carries ``ledgerCommitted``: True only when it is a live entry of
``predictions_ledger.jsonl`` (set by ``wave_scheduler.reconcile_export`` and on ``grade_clv``);
Prop Tracker books Core Quant picks from those rows alone, so its Core book stays 1:1 with the ledger.

See :func:`prop_row`, :func:`shadow_pick` and
``nba_quant.pipeline.hybrid_ledger.shadow_summary`` for the field lists.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import requests

from nba_quant import PROJECT_ROOT

logger = logging.getLogger(__name__)

URL_ENV = "PROP_TRACKER_URL"
SECRET_ENV = "PROP_TRACKER_SECRET"
INGEST_PATH = "/api/quant/ingest"
SCHEMA_VERSION = 1
MAX_ATTEMPTS = 4
BACKOFF_BASE_S = 2.0
MAX_BACKOFF_S = 30.0
TIMEOUT_S = 20
MAX_PROPS = 600
MIN_EXPORT_SCORE = 50.0
REDACTED = "[REDACTED]"


@dataclass(frozen=True)
class PropTrackerSettings:
    url: str
    secret: str

    @property
    def ingest_url(self) -> str:
        return self.url.rstrip("/") + INGEST_PATH

    def __repr__(self) -> str:                      # never show the secret in a traceback / debug print
        return f"PropTrackerSettings(url={self.url!r}, secret={REDACTED})"


def load_settings(env_file: Path | None = PROJECT_ROOT / ".env", environ=None) -> PropTrackerSettings | None:
    """Settings from the environment (GitHub Secrets) or ``.env``; None (logged, no values) when unset."""
    from nba_quant.alerts.telegram_notifier import _clean, _read_env_file
    env = os.environ if environ is None else environ
    file_vals = _read_env_file(Path(env_file)) if env_file is not None else {}
    url = _clean(env.get(URL_ENV) or file_vals.get(URL_ENV) or "")
    secret = _clean(env.get(SECRET_ENV) or file_vals.get(SECRET_ENV) or "")
    missing = [k for k, v in ((URL_ENV, url), (SECRET_ENV, secret)) if not v]
    if missing:
        logger.info("Prop Tracker export skipped: %s not set", " / ".join(missing))
        return None
    if not url.startswith(("https://", "http://")):
        logger.warning("Prop Tracker export skipped: %s has no http(s) scheme", URL_ENV)
        return None
    return PropTrackerSettings(url=url, secret=secret)


def redact(text, secret: str | None) -> str:
    s = "" if text is None else str(text)
    if secret:
        s = s.replace(secret, REDACTED)
    return s


# --------------------------------------------------------------------------- #
# Payload
# --------------------------------------------------------------------------- #
def _v(v):
    """JSON-safe scalar (NaN / inf -> None, numpy -> native)."""
    if v is None:
        return None
    if isinstance(v, (list, tuple)):
        return [_v(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _v(x) for k, x in v.items()}
    try:
        import numpy as np
        if isinstance(v, np.generic):
            v = v.item()
    except ImportError:
        pass
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, (pd.Timestamp,)):
        return v.isoformat()
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return v


def _r(v, nd=4):
    v = _v(v)
    return round(float(v), nd) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _guarded(r: dict) -> bool:
    g = r.get("guarded")
    return isinstance(g, (bool, np.bool_)) and bool(g)


def _ranked(r: dict, col: str):
    """A guarded game's prop is ranked as if the injury guard were clear (``<col>_ex_guard``): stake stays $0."""
    if _guarded(r):
        v = _v(r.get(f"{col}_ex_guard"))
        if v is not None:
            return v
    return r.get(col)


def guard_note(r: dict) -> str | None:
    if not _guarded(r):
        return None
    why = str(_v(r.get("guard_reason")) or "").split(":", 1)[-1].strip()
    return f"GUARDED, $0 stake{': ' + why if why else ''}"


def prop_row(r: dict) -> dict:
    """One priced prop selection (``full_slate``) or graded main-ledger prop (``grade_clv``).

    A guarded game's prop carries its as-if-unguarded confluence / hybrid ranking, ``status = "GUARDED"``
    and the guard reason in ``roleBumpText``; its stake stays $0."""
    from nba_quant.pricing.ontario_pricer import MARKET_LABEL, PROP_MARKET_STAT
    mk = r.get("market")
    note = guard_note(r)
    bump = _v(r.get("role_bump_text")) or None
    row = {
        "entryId": _v(r.get("entry_id")), "eventId": str(r.get("event_id") or ""),
        "game": _v(r.get("game_label")) or "", "player": _v(r.get("player")) or "", "team": _v(r.get("team")) or "",
        "market": mk, "marketLabel": MARKET_LABEL.get(mk, mk), "stat": PROP_MARKET_STAT.get(mk),
        "selection": _v(r.get("selection")), "line": _r(r.get("line"), 2),
        "book": _v(r.get("best_book", r.get("book"))),
        "american": _v(r.get("best_american", r.get("entry_american"))),
        "decimal": _r(r.get("best_decimal", r.get("entry_decimal"))),
        "noVigProb": _r(r.get("novig_p", r.get("entry_novig_p"))),
        "noVigSource": _v(r.get("novig_source", r.get("entry_novig_source"))),
        "modelProbRaw": _r(r.get("model_p_raw")), "modelProb": _r(r.get("model_p")), "edge": _r(r.get("edge")),
        "stake": _r(r.get("stake"), 2) or 0.0, "role": _v(r.get("role_status")) or "",
        # additive, optional: 5-tier rotation role + teammate-absence bump note (null when absent)
        "roleTier": _v(r.get("role_tier")) or None, "roleBumpText": _v(r.get("role_bump_text")) or None,
        "confluenceScore": _r(r.get("confluence_score"), 2), "confluenceTier": _v(r.get("confluence_tier")),
        "hybridScore": _r(r.get("hybrid_score"), 1), "hybridTier": _v(r.get("hybrid_tier")),
        "matchupGrade": _v(r.get("matchup_grade")), "playTypes": _v(r.get("dpt")) or [],
        "zones": _v(r.get("dsz")) or [],
        "status": _v(r.get("status")) or "priced", "grade": _v(r.get("grade")), "actual": _r(r.get("actual"), 2),
        "clvProb": _r(r.get("clv_prob")), "closeNoVigProb": _r(r.get("close_novig_p")),
    }
    if note:
        row.update(confluenceScore=_r(_ranked(r, "confluence_score"), 2),
                   confluenceTier=_v(_ranked(r, "confluence_tier")),
                   hybridScore=_r(_ranked(r, "hybrid_score"), 1), hybridTier=_v(_ranked(r, "hybrid_tier")),
                   roleBumpText=f"{note} · {bump}" if bump else note,
                   status=row["status"] if row["grade"] else "GUARDED")
    return row


def shadow_pick(r: dict) -> dict:
    return {
        "entryId": _v(r.get("entry_id")), "slateDate": _v(r.get("slate_date")), "waveId": _v(r.get("wave_id")),
        "eventId": str(r.get("event_id") or ""), "game": _v(r.get("game_label")) or "",
        "player": _v(r.get("player")) or "", "team": _v(r.get("team")) or "", "market": _v(r.get("market")),
        "selection": _v(r.get("selection")), "line": _r(r.get("line"), 2), "book": _v(r.get("book")),
        "american": _v(r.get("entry_american")), "decimal": _r(r.get("entry_decimal")),
        "noVigProb": _r(r.get("entry_novig_p")), "edge": _r(r.get("edge")),
        "hybridScore": _r(r.get("hybrid_score"), 1), "hybridTier": _v(r.get("hybrid_tier")),
        "matchupGrade": _v(r.get("matchup_grade")), "playTypes": _v(r.get("dpt")) or [],
        "zones": _v(r.get("dsz")) or [], "pillars": [
            {"key": p.get("key"), "points": _r(p.get("points"), 2), "max": p.get("max"), "detail": p.get("detail")}
            for p in (r.get("hybrid_pillars") or []) if isinstance(p, dict)],
        "mainStake": _r(r.get("main_stake"), 2) or 0.0, "status": _v(r.get("status")), "grade": _v(r.get("grade")),
        "actual": _r(r.get("actual"), 2), "units": _r(r.get("units")),
        "clvProb": _r(r.get("clv_prob")), "closeNoVigProb": _r(r.get("close_novig_p")),
    }


def select_props(scored: pd.DataFrame | None, *, min_score: float = MIN_EXPORT_SCORE,
                 max_props: int = MAX_PROPS) -> list[dict]:
    """Props worth sending: hybrid score >= ``min_score`` or staked, best first (staked ones always)."""
    if scored is None or not len(scored):
        return []
    s = scored.copy()
    score = pd.to_numeric(s.get("hybrid_score"), errors="coerce").fillna(0)
    if "hybrid_score_ex_guard" in s:            # a guarded game is ranked as if the guard were clear
        score = score.where(~s["guarded"].fillna(False).astype(bool) if "guarded" in s else True,
                            pd.to_numeric(s["hybrid_score_ex_guard"], errors="coerce").fillna(0))
    stake = pd.to_numeric(s.get("stake"), errors="coerce").fillna(0)
    keep = (score >= min_score) | (stake > 0)
    s, score = s[keep], score[keep]
    # every staked prop goes out whatever the cap (it is a Core Quant pick); the rest fill up to it by score
    s = s.assign(_s=score, _k=(stake[keep] > 0)).sort_values(["_k", "_s"], ascending=False, kind="mergesort")
    s = s[s["_k"] | (pd.Series(range(len(s)), index=s.index) < max_props)] \
        .sort_values("_s", ascending=False, kind="mergesort").drop(columns="_k")
    return [prop_row(r) for r in s.drop(columns="_s").to_dict(orient="records")]


# The receiver (Prop Tracker /api/quant/ingest) only accepts ``full_slate`` and ``grade_clv``.
# Every pricing / lineup run upserts props, so it goes out as ``full_slate`` (the receiver prunes
# only within the games a payload covers); ``runKey`` keeps the scheduler's own mode.
WIRE_MODE = {"grade_clv": "grade_clv"}


def wire_mode(mode: str) -> str:
    return WIRE_MODE.get(mode, "full_slate")


def build_payload(*, slate_date: str, mode: str, wave_id: str | None, props: list[dict],
                  shadow: pd.DataFrame | None, generated_at=None) -> dict:
    from nba_quant.pipeline.hybrid_ledger import shadow_summary
    picks = []
    if shadow is not None and len(shadow):
        from nba_quant.pipeline.hybrid_ledger import guarded_mask
        today = shadow[(shadow["slate_date"].astype(str) == str(slate_date)) & ~guarded_mask(shadow)]
        picks = [shadow_pick(r) for r in today.to_dict(orient="records")]
    gen = pd.Timestamp(generated_at) if generated_at is not None else pd.Timestamp.now(tz="UTC")
    gen = gen.tz_localize("UTC") if gen.tzinfo is None else gen.tz_convert("UTC")
    return {"schemaVersion": SCHEMA_VERSION, "source": "nba-quant",
            "runKey": f"{slate_date}|{wave_id or 'slate'}|{mode}", "slateDate": str(slate_date),
            "mode": wire_mode(mode),
            "waveId": wave_id, "generatedAt": gen.isoformat(), "props": props,
            "shadowSummary": shadow_summary(shadow, slate_date), "shadowPicks": picks}


# --------------------------------------------------------------------------- #
# Transport
# --------------------------------------------------------------------------- #
def _retry_after(resp) -> float | None:
    try:
        v = float((getattr(resp, "headers", None) or {}).get("Retry-After"))
    except (TypeError, ValueError):
        return None
    return v if v >= 0 else None


def post_payload(payload: dict, settings: PropTrackerSettings | None, *, session=None,
                 sleep: Callable[[float], None] = time.sleep, max_attempts: int = MAX_ATTEMPTS,
                 timeout: float = TIMEOUT_S) -> dict:
    """POST with exponential retry on 429 / 5xx / network errors. Never raises; never logs the secret."""
    if settings is None:
        return {"status": "skipped", "reason": "PROP_TRACKER_URL / PROP_TRACKER_SECRET not set"}
    sess = session or requests.Session()
    counts = {"n_props": len(payload.get("props") or []), "n_shadow": len(payload.get("shadowPicks") or [])}
    headers = {"Authorization": f"Bearer {settings.secret}", "Content-Type": "application/json",
               "User-Agent": "nba-quant/prop-tracker-sync"}
    last = None
    for attempt in range(1, max_attempts + 1):
        try:
            resp = sess.post(settings.ingest_url, json=payload, headers=headers, timeout=timeout)
            code = int(resp.status_code)
        except (requests.Timeout, requests.ConnectionError) as e:
            code, resp = None, None
            last = f"{type(e).__name__}: {redact(e, settings.secret)}"[:200]
        except Exception as e:  # noqa: BLE001 - never fail the pipeline
            err = f"{type(e).__name__}: {redact(e, settings.secret)}"[:200]
            logger.error("Prop Tracker export failed: %s", err)
            return {"status": "error", "http_status": None, "error": err, "attempts": attempt, **counts}
        if code is not None and 200 <= code < 300:
            logger.info("Prop Tracker export sent (%s %s, HTTP %d, %d props, attempt %d)", payload.get("mode"),
                        payload.get("waveId"), code, len(payload.get("props") or []), attempt)
            return {"status": "sent", "http_status": code, "attempts": attempt, **counts}
        retryable = code is None or code == 429 or code >= 500
        if code is not None:
            last = f"HTTP {code}"
        if not retryable or attempt == max_attempts:
            logger.error("Prop Tracker export failed after %d attempt(s): %s", attempt, last)
            return {"status": "error", "http_status": code, "error": last, "attempts": attempt, **counts}
        wait = _retry_after(resp) if resp is not None else None
        if wait is None:
            wait = BACKOFF_BASE_S * (2 ** (attempt - 1)) + random.uniform(0, 0.5)
        wait = min(wait, MAX_BACKOFF_S)
        logger.warning("Prop Tracker export attempt %d/%d: %s; retrying in %.1fs", attempt, max_attempts, last, wait)
        sleep(wait)
    return {"status": "error", "http_status": None, "error": last, "attempts": max_attempts, **counts}


FINGERPRINT_SKIP = ("generatedAt", "runKey", "waveId")


def payload_fingerprint(payload: dict) -> str:
    """Hash of what Prop Tracker stores from a payload (not when or under which run key it was built)."""
    body = {k: v for k, v in payload.items() if k not in FINGERPRINT_SKIP}
    raw = json.dumps(body, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def sync(*, slate_date: str, mode: str, wave_id: str | None, props: list[dict], shadow: pd.DataFrame | None,
         settings: PropTrackerSettings | None = None, load: bool = True, session=None,
         sleep: Callable[[float], None] = time.sleep, generated_at=None,
         sent_fingerprints: set[str] | None = None) -> dict:
    """Build and send one payload. ``load``: read settings from env / .env when ``settings`` is None.

    ``sent_fingerprints``: payloads already delivered for this slate; an identical one is skipped
    (``status`` ``skipped``, ``reason`` ``unchanged``) without a request. A sent result carries
    ``fingerprint`` for the caller to remember."""
    if settings is None and load:
        settings = load_settings()
    if settings is None:
        return {"status": "skipped", "reason": "PROP_TRACKER_URL / PROP_TRACKER_SECRET not set"}
    try:
        payload = build_payload(slate_date=slate_date, mode=mode, wave_id=wave_id, props=props, shadow=shadow,
                                generated_at=generated_at)
    except Exception as e:  # noqa: BLE001
        logger.error("Prop Tracker payload build failed: %s", type(e).__name__)
        return {"status": "error", "error": f"payload: {type(e).__name__}"}
    fp = payload_fingerprint(payload)
    if sent_fingerprints and fp in sent_fingerprints:
        logger.info("Prop Tracker export skipped: identical to a payload already sent for %s", slate_date)
        return {"status": "skipped", "reason": "unchanged", "fingerprint": fp,
                "n_props": len(payload.get("props") or []), "n_shadow": len(payload.get("shadowPicks") or [])}
    return {**post_payload(payload, settings, session=session, sleep=sleep), "fingerprint": fp}
