"""Telegram alerts for the wave scheduler (ported from ``nfl-quant``'s ``src/alerts/notify.py``).

Two alerts, both HTML (``parse_mode=HTML``) with a plain-text fallback:

* ``full_slate`` (one per wave): wave id + first tip, risk gate badge
  (🟢 PASS / 🟡 WARN / 🔴 FAIL with the failing checks), ``⚠️ GUARDED`` games,
  the top +EV straight plays (book, American odds, model edge %, recommended
  fractional-Kelly stake) and a link to the dashboard.
* ``grade_clv`` (one per slate date, sent when the date's last wave is graded,
  usually the next morning): ``W-L-VOID`` record, net units / ROI, average
  realized CLV % and live CLV-tracking progress (``X / 10 live bets``).

Credentials come only from the environment (GitHub Secrets in CI) or the local
git-ignored ``.env``: ``TELEGRAM_BOT_TOKEN``, ``TELEGRAM_CHAT_ID`` and optional
``DASHBOARD_URL`` (default ``https://nba-quant.pages.dev``). The token is never
logged, printed or stored; it only appears in the request URL and is redacted
from any error body.

Deduplication lives in ``data/state/dispatched_runs.json`` (``alerts`` section,
keyed ``date|wave_id|mode``): an alert that was sent is never sent again, even
when the pipeline run is forced. A failed send keeps its unsent messages and is
retried on the next scheduler tick (up to ``MAX_SEND_ATTEMPTS``).

``--dry-run-alerts`` builds the exact sendMessage payloads, validates them
(length, HTML balance, required fields), prints them and writes them to
``data/state/last_dry_run_alert.txt`` without touching the Telegram Bot API.

    python -m nba_quant.alerts.telegram_notifier --sample            # preview both alerts with sample data
"""

from __future__ import annotations

import argparse
import html
import json
import logging
import math
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import requests

from nba_quant import PROJECT_ROOT

logger = logging.getLogger(__name__)

TOKEN_ENV, CHAT_ENV, DASHBOARD_ENV = "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "DASHBOARD_URL"
DEFAULT_DASHBOARD_URL = "https://nba-quant.pages.dev"
API_BASE = "https://api.telegram.org"
TELEGRAM_MAX_CHARS = 4096          # hard Telegram limit (UTF-16 code units)
SPLIT_CHARS = 3800                 # split between blocks well before the hard limit
BLOCK_MAX_CHARS = 3000             # one block (card) longer than this is cut to plain text
TOP_PLAYS = 5
MAX_RECAP_LINES = 15
MAX_RETRIES = 4                    # per HTTP request
MAX_SEND_ATTEMPTS = 5              # per alert, across scheduler ticks
LIVE_CLV_TARGET = 10               # mirrors pipeline.ledger.LIVE_CLV_MIN_GRADED
DRY_RUN_FILE = "last_dry_run_alert.txt"
CHAT_PLACEHOLDER = "<TELEGRAM_CHAT_ID>"
URL_PLACEHOLDER = f"{API_BASE}/bot<TELEGRAM_BOT_TOKEN>/sendMessage"

GATE_BADGE = {"PASS": "🟢 PASS", "WARN": "🟡 WARN", "FAIL": "🔴 FAIL"}
GRADE_ICON = {"WIN": "✅", "LOSS": "❌", "PUSH": "➖", "VOID": "⚪"}
DIVIDER = "━━━━━━━━━━━━"
KEYCAPS = ("1️⃣", "2️⃣", "3️⃣", "4️⃣", "5️⃣", "6️⃣", "7️⃣", "8️⃣", "9️⃣", "🔟")
ALLOWED_TAGS = ("b", "i", "code")
_TAG_RE = re.compile(r"</?(?:b|i|code)>")
_LINK_RE = re.compile(r'<a href="[^"<>]*">(.*?)</a>', re.S)
_ENTITY_RE = re.compile(r"&(?:lt|gt|amp|quot);")


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #
def _clean(v) -> str:
    """Strip whitespace and stray quotes left by a hand-edited ``.env`` / secret."""
    s = str(v or "").strip()
    while s[:1] in ("\"", "'", "`") or s[-1:] in ("\"", "'", "`"):
        s = s.strip("\"'`").strip()
    return s


def clean_token(v) -> str:
    """Token as ``/bot<token>/`` expects it: no spaces and no ``bot`` prefix copied from a URL."""
    s = _clean(v).replace(" ", "")
    return s[3:] if s.lower().startswith("bot") and s[3:4].isdigit() and ":" in s else s


def _read_env_file(path: Path) -> dict[str, str]:
    from nba_quant.feeds.odds_api import _read_env_file as read
    return read(Path(path))


@dataclass(frozen=True)
class TelegramSettings:
    token: str = ""
    chat_id: str = ""
    dashboard_url: str = DEFAULT_DASHBOARD_URL

    @property
    def configured(self) -> bool:
        return bool(self.token and self.chat_id)

    def __repr__(self) -> str:      # never show the token or chat id
        return (f"TelegramSettings(token={'set' if self.token else 'missing'}, "
                f"chat_id={'set' if self.chat_id else 'missing'}, dashboard_url={self.dashboard_url!r})")

    __str__ = __repr__


def load_settings(env_file: Path | None = PROJECT_ROOT / ".env", environ=None) -> TelegramSettings:
    """Environment first (GitHub Secrets), then the local ``.env``. Values are never logged."""
    env = os.environ if environ is None else environ
    file_vals = _read_env_file(Path(env_file)) if env_file is not None else {}

    def get(k):
        return _clean(env.get(k) or file_vals.get(k) or "")

    url = get(DASHBOARD_ENV) or DEFAULT_DASHBOARD_URL
    if not url.startswith(("https://", "http://")):
        logger.warning("ignoring %s without http(s) scheme; using %s", DASHBOARD_ENV, DEFAULT_DASHBOARD_URL)
        url = DEFAULT_DASHBOARD_URL
    return TelegramSettings(token=clean_token(get(TOKEN_ENV)), chat_id=get(CHAT_ENV), dashboard_url=url)


# --------------------------------------------------------------------------- #
# HTML helpers
# --------------------------------------------------------------------------- #
def esc(x) -> str:
    """Escape a dynamic value for Telegram HTML (only &lt; &gt; &amp; are needed outside attributes)."""
    return html.escape("" if x is None else str(x), quote=False)


def tg_len(s: str) -> int:
    """Length as Telegram counts it: UTF-16 code units (most emoji count 2)."""
    return len(s.encode("utf-16-le")) // 2


def html_ok(msg: str) -> bool:
    """Only our own <b>/<i>/<code>/<a href> markup, balanced, with valid entities."""
    bare = _TAG_RE.sub("", _LINK_RE.sub(r"\1", msg))
    if "<" in bare or ">" in bare:
        return False
    if "&" in _ENTITY_RE.sub("", bare):
        return False
    return all(msg.count(f"<{t}>") == msg.count(f"</{t}>") for t in ALLOWED_TAGS) and \
        msg.count("<a href=") == msg.count("</a>")


def to_plain(msg: str) -> str:
    msg = re.sub(r'<a href="([^"<>]*)">(.*?)</a>', r"\2: \1", msg, flags=re.S)
    return html.unescape(_TAG_RE.sub("", msg))


def _cut_tg(s: str, limit: int) -> str:
    """Cut plain text to ``limit`` UTF-16 units without splitting a surrogate pair."""
    if tg_len(s) <= limit:
        return s
    out, n = [], 0
    for ch in s:
        w = tg_len(ch)
        if n + w > limit - 1:
            break
        out.append(ch)
        n += w
    return "".join(out) + "…"


def _fit_block(block: str) -> str:
    """Pathologically long block -> escaped plain text cut to size (no entity split)."""
    if tg_len(block) <= BLOCK_MAX_CHARS:
        return block
    return esc(_cut_tg(to_plain(block), BLOCK_MAX_CHARS // 2))


def link(url: str, text: str) -> str:
    return f'<a href="{html.escape(url, quote=True)}">{esc(text)}</a>'


def pack_messages(blocks: Iterable[str], footer: str = "", limit: int = SPLIT_CHARS) -> list[str]:
    """Join blocks with blank lines into as few messages as fit under ``limit``;
    a message never splits inside a block. The footer goes on the last message."""
    msgs, cur = [], ""
    for b in (_fit_block(b) for b in blocks if b):
        cand = f"{cur}\n\n{b}" if cur else b
        if cur and tg_len(cand) > limit:
            msgs.append(cur)
            cur = b
        else:
            cur = cand
    if footer:
        cand = f"{cur}\n\n{footer}" if cur else footer
        if cur and tg_len(cand) > limit:
            msgs.append(cur)
            cur = footer
        else:
            cur = cand
    if cur:
        msgs.append(cur)
    if len(msgs) > 1:
        msgs = [m if i == 0 else f"<i>(cont. {i + 1}/{len(msgs)})</i>\n{m}" for i, m in enumerate(msgs)]
    return msgs


# --------------------------------------------------------------------------- #
# Number formatting
# --------------------------------------------------------------------------- #
def _num(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def fmt_american(v) -> str:
    f = _num(v)
    if f is None:
        return "n/a"
    return f"+{f:.0f}" if f > 0 else f"{f:.0f}"


def fmt_pct(v, digits: int = 1, sign: bool = True) -> str:
    f = _num(v)
    if f is None:
        return "n/a"
    return f"{f * 100:+.{digits}f}%" if sign else f"{f * 100:.{digits}f}%"


def fmt_money(v, sign: bool = False) -> str:
    f = _num(v) or 0.0
    s = f"${abs(f):,.2f}"
    if sign:
        return ("+" if f >= 0 else "−") + s
    return ("−" if f < 0 else "") + s


def _keycap(i: int) -> str:
    return KEYCAPS[i - 1] if 1 <= i <= len(KEYCAPS) else f"{i}."


def _kelly_label(mult) -> str:
    m = _num(mult)
    return {0.25: "¼ Kelly", 0.5: "½ Kelly", 1.0: "full Kelly"}.get(m, f"{m:g}× Kelly" if m else "Kelly")


def _date_label(day: str) -> str:
    try:
        return datetime.strptime(str(day)[:10], "%Y-%m-%d").strftime("%a %b %d, %Y").replace(" 0", " ")
    except ValueError:
        return str(day)


def _source_note(source: str | None) -> str:
    s = (source or "").lower()
    if s == "live":
        return ""
    return "<i>⚙️ Fixture / mock odds: not live prices, not bets to place.</i>"


# --------------------------------------------------------------------------- #
# full_slate wave alert
# --------------------------------------------------------------------------- #
def gate_block(gate: dict) -> str:
    status = str((gate or {}).get("status") or "WARN").upper()
    lines = [f"🛡️ Risk Gate: <b>{esc(GATE_BADGE.get(status, status))}</b>"]
    for c in (gate or {}).get("checks") or []:
        st = str(c.get("status") or "").upper()
        if st in ("WARN", "FAIL"):
            icon = "🔴" if st == "FAIL" else "🟡"
            lines.append(f"  {icon} {esc(c.get('name'))}: {esc(_cut_tg(str(c.get('detail') or ''), 160))}")
    return "\n".join(lines)


def guarded_block(guarded: list[dict], questionable: list[str] | None = None) -> str:
    lines = []
    if guarded:
        lines.append(f"<b>⚠️ GUARDED ({len(guarded)})</b>: stakes set to $0")
        for g in guarded:
            reason = str(g.get("reason") or "").replace("⚠️ GUARDED: ", "")
            lines.append(f"  • {esc(g.get('game'))}: {esc(_cut_tg(reason, 200))}")
    else:
        lines.append("✅ No guarded games")
    if questionable:
        q = list(dict.fromkeys(questionable))
        lines.append(f"❔ Questionable: {esc(_cut_tg('; '.join(q), 300))}")
    return "\n".join(lines)


def play_card(p: dict, i: int, kelly_mult=0.25, bankroll: float | None = None) -> str:
    """Numbered card; the % is the final stake as a share of bankroll (after the
    single-bet and slate caps), so it can sit below the raw Kelly fraction."""
    stake = _num(p.get("stake")) or 0.0
    br = _num(bankroll)
    frac = stake / br if br else _num(p.get("kelly_frac"))
    pct = f" ({frac * 100:.2f}% · {_kelly_label(kelly_mult)})" if frac else f" ({_kelly_label(kelly_mult)})"
    head = f"{_keycap(i)} <b>{esc(p.get('label'))}</b>"
    if p.get("game"):
        head += f" · {esc(p.get('game'))}"
    return (f"{head}\n"
            f"   📖 {esc(p.get('book'))} <b>{esc(fmt_american(p.get('american')))}</b> · "
            f"Edge <b>{esc(fmt_pct(p.get('edge')))}</b> · Stake <b>{esc(fmt_money(stake))}</b>{esc(pct)}")


def format_full_slate(data: dict, dashboard_url: str = DEFAULT_DASHBOARD_URL, top_n: int = TOP_PLAYS) -> list[str]:
    """Telegram messages for one wave's ``full_slate`` run."""
    wave_id = data.get("wave_id") or "wave"
    tip = data.get("first_tip_et") or ""
    header = (f"🏀 <b>NBA Quant · Full slate · {esc(tip or wave_id)}</b>\n"
              f"📅 {esc(_date_label(data.get('date')))} · <code>{esc(wave_id)}</code> · "
              f"{int(data.get('games') or 0)} game(s)")
    src = _source_note(data.get("odds_source"))
    if src:
        header += f"\n{src}"
    blocks = [header, gate_block(data.get("gate") or {}),
              guarded_block(data.get("guarded") or [], data.get("questionable") or [])]
    plays = sorted((p for p in data.get("plays") or [] if (_num(p.get("stake")) or 0) > 0),
                   key=lambda p: -(_num(p.get("edge")) or -1e9))
    n_staked = int(data.get("staked") if data.get("staked") is not None else len(plays))
    blocks.append(f"<b>🎯 TOP +EV PLAYS</b> ({min(top_n, len(plays))} of {n_staked} staked)\n{DIVIDER}")
    if plays:
        blocks.extend(play_card(p, i, data.get("kelly_mult", 0.25), data.get("bankroll"))
                      for i, p in enumerate(plays[:top_n], 1))
    else:
        why = "risk gate FAIL: every stake is $0" if str((data.get("gate") or {}).get("status")).upper() == "FAIL" \
            else "no straight bet cleared the edge floor"
        blocks.append(f"<i>No staked plays ({esc(why)}).</i>")
    bankroll = _num(data.get("bankroll")) or 0.0
    total = _num(data.get("stake_total")) or 0.0
    exp = f" ({total / bankroll:.1%} of {fmt_money(bankroll)} bankroll)" if bankroll else ""
    summary = f"💰 Wave exposure: <b>{esc(fmt_money(total))}</b>{esc(exp)} across {n_staked} single(s)"
    if data.get("parlays"):
        summary += f" · {int(data['parlays'])} parlay ticket(s) on the dashboard"
    blocks.append(summary)
    footer = f"📊 {link(dashboard_url, 'Open the NBA Quant dashboard')}"
    return pack_messages(blocks, footer)


# --------------------------------------------------------------------------- #
# grade_clv daily recap
# --------------------------------------------------------------------------- #
def grade_recap_data(ledger, day: str, *, bankroll: float = 1000.0, unit_pct: float = 0.01,
                     live_target: int = LIVE_CLV_TARGET) -> dict:
    """Pure summary of ``day``'s graded ledger entries (a ``pipeline.ledger`` DataFrame)."""
    import pandas as pd
    led = ledger if ledger is not None else pd.DataFrame()
    day = str(day)[:10]
    if len(led):
        g = led[(led["slate_date"].astype(str) == day) & (led["status"] == "graded")].copy()
    else:
        g = pd.DataFrame(columns=["grade", "stake", "entry_decimal", "clv_pct"])
    rec = {k: int((g["grade"] == k).sum()) for k in ("WIN", "LOSS", "PUSH", "VOID")} if len(g) else \
        {"WIN": 0, "LOSS": 0, "PUSH": 0, "VOID": 0}
    bets, pnl, risked = [], 0.0, 0.0
    for r in g.to_dict(orient="records"):
        stake = _num(r.get("stake")) or 0.0
        dec = _num(r.get("entry_decimal")) or 1.0
        grade = r.get("grade")
        p = stake * (dec - 1) if grade == "WIN" else (-stake if grade == "LOSS" else 0.0)
        if grade in ("WIN", "LOSS", "PUSH"):
            risked += stake
        pnl += p
        from nba_quant.pipeline.ledger import _entry_label
        try:
            label = _entry_label(r)
        except (TypeError, ValueError, KeyError):
            label = str(r.get("selection"))
        bets.append({"label": label, "game": r.get("game_label") or "", "grade": grade, "stake": stake,
                     "american": r.get("entry_american"), "pnl": round(p, 2), "clv_pct": _num(r.get("clv_pct"))})
    clv = pd.to_numeric(g["clv_pct"], errors="coerce").dropna() if len(g) else pd.Series(dtype=float)
    unit = bankroll * unit_pct
    sources = sorted(set(g["odds_source"].dropna().astype(str))) if len(g) and "odds_source" in g else []
    live_graded = 0
    if len(led) and "odds_source" in led:
        live_graded = int(((led["odds_source"] == "live") & (led["status"] == "graded")).sum())
    return {"date": day, "record": rec, "n_graded": int(len(g)), "risked": round(risked, 2), "pnl": round(pnl, 2),
            "roi": (pnl / risked) if risked else None, "units": (pnl / unit) if unit else None, "unit_size": unit,
            "avg_clv_pct": float(clv.mean()) if len(clv) else None, "n_clv": int(len(clv)),
            "live_graded": live_graded, "live_target": int(live_target), "bets": bets,
            "odds_source": "live" if sources == ["live"] else (",".join(sources) or None)}


def format_grade_recap(data: dict, dashboard_url: str = DEFAULT_DASHBOARD_URL,
                       max_lines: int = MAX_RECAP_LINES) -> list[str]:
    rec = data.get("record") or {}
    w, l, p, v = (int(rec.get(k, 0)) for k in ("WIN", "LOSS", "PUSH", "VOID"))
    record = f"{w}-{l}-{v}" + (f" ({p} push)" if p else "")
    header = (f"📈 <b>NBA Quant · Daily recap</b>\n"
              f"📅 {esc(_date_label(data.get('date')))} · {int(data.get('n_graded') or 0)} graded bet(s)")
    src = _source_note(data.get("odds_source")) if data.get("n_graded") else ""
    if src:
        header += f"\n{src}"
    units = _num(data.get("units"))
    roi = data.get("roi")
    unit_size = _num(data.get("unit_size")) or 0.0
    stats = [f"🧾 Record (W-L-VOID): <b>{esc(record)}</b>",
             f"💵 Net: <b>{esc(fmt_money(data.get('pnl'), sign=True))}</b> · "
             f"<b>{esc(f'{units:+.2f}u' if units is not None else 'n/a')}</b> "
             f"(1u = {esc(fmt_money(unit_size))}) · ROI <b>{esc(fmt_pct(roi) if roi is not None else 'n/a')}</b> "
             f"on {esc(fmt_money(data.get('risked')))} risked",
             f"📐 Avg realized CLV: <b>{esc(fmt_pct(data.get('avg_clv_pct'), 2))}</b>"
             f" ({int(data.get('n_clv') or 0)} bet(s) with a closing price)"]
    lg_, tgt = int(data.get("live_graded") or 0), int(data.get("live_target") or LIVE_CLV_TARGET)
    if lg_ >= tgt:
        stats.append(f"🔓 Live CLV tracking: <b>{lg_} / {tgt} live bets</b> · dashboard CLV tab shows real bets")
    else:
        stats.append(f"🔒 Live CLV tracking: <b>{lg_} / {tgt} live bets</b> graded "
                     f"({tgt - lg_} to go before the CLV tab switches to real bets)")
    blocks = [header, "\n".join(stats)]
    bets = data.get("bets") or []
    if bets:
        lines = [f"<b>🗂️ GRADED BETS</b>\n{DIVIDER}"]
        for b in bets[:max_lines]:
            clv = _num(b.get("clv_pct"))
            clv_s = f" · CLV {fmt_pct(clv, 1)}" if clv is not None else ""
            lines.append(f"{GRADE_ICON.get(b.get('grade'), '•')} {esc(b.get('label'))} "
                         f"{esc(fmt_american(b.get('american')))} · {esc(fmt_money(b.get('stake')))} → "
                         f"<b>{esc(fmt_money(b.get('pnl'), sign=True))}</b>{esc(clv_s)}")
        if len(bets) > max_lines:
            lines.append(f"<i>… and {len(bets) - max_lines} more on the dashboard</i>")
        blocks.append("\n".join(lines))
    else:
        blocks.append("<i>No bets were graded for this slate.</i>")
    return pack_messages(blocks, f"📊 {link(dashboard_url, 'Open the NBA Quant dashboard')}")


# --------------------------------------------------------------------------- #
# Payloads + sending
# --------------------------------------------------------------------------- #
def telegram_payload(chat_id: str, message: str) -> dict:
    """sendMessage body. A message failing ``html_ok`` goes out as plain text so a
    stray ``<`` can never cause an HTTP 400."""
    if html_ok(message) and tg_len(message) <= TELEGRAM_MAX_CHARS:
        return {"chat_id": chat_id, "text": message, "parse_mode": "HTML", "disable_web_page_preview": True}
    logger.warning("Telegram message failed the HTML/length check; sending as plain text")
    return {"chat_id": chat_id, "text": _cut_tg(to_plain(message), TELEGRAM_MAX_CHARS),
            "disable_web_page_preview": True}


def validate_payload(p: dict) -> list[str]:
    """Problems that would make Telegram reject the payload (empty list = OK)."""
    errs = []
    if not str(p.get("chat_id") or "").strip():
        errs.append("chat_id missing")
    text = p.get("text")
    if not isinstance(text, str) or not text.strip():
        errs.append("text empty")
    elif tg_len(text) > TELEGRAM_MAX_CHARS:
        errs.append(f"text is {tg_len(text)} UTF-16 units (> {TELEGRAM_MAX_CHARS})")
    if p.get("parse_mode") not in (None, "HTML"):
        errs.append(f"unexpected parse_mode {p.get('parse_mode')!r}")
    if p.get("parse_mode") == "HTML" and isinstance(text, str) and not html_ok(text):
        errs.append("HTML markup is unbalanced or uses unsupported tags")
    extra = set(p) - {"chat_id", "text", "parse_mode", "disable_web_page_preview"}
    if extra:
        errs.append(f"unexpected fields {sorted(extra)}")
    return errs


def _redact(text: str, secrets: Iterable[str]) -> str:
    for s in secrets:
        if s and len(s) >= 4:
            text = text.replace(s, "***")
    return re.sub(r"bot\d+:[A-Za-z0-9_-]+", "bot***", text)


def _retry_after(resp) -> float:
    try:
        body = resp.json()
    except ValueError:
        body = {}
    ra = (body.get("parameters") or {}).get("retry_after") or resp.headers.get("Retry-After") or 1.0
    try:
        return min(float(ra), 60.0)
    except (TypeError, ValueError):
        return 1.0


class TelegramError(RuntimeError):
    """Send failure; the message never contains the bot token."""


def send_message(settings: TelegramSettings, payload: dict, *, session=None, sleep=time.sleep) -> None:
    sess = session or requests
    url = f"{API_BASE}/bot{settings.token}/sendMessage"
    secrets = (settings.token, url)
    last = "no attempt"
    for attempt in range(MAX_RETRIES):
        try:
            resp = sess.post(url, json=payload, timeout=15)
        except requests.RequestException as exc:
            last = f"{type(exc).__name__}"
            logger.warning("Telegram post failed (%s), attempt %d", last, attempt + 1)
            sleep(2 ** attempt)
            continue
        if resp.status_code == 429:
            wait = _retry_after(resp)
            logger.warning("Telegram rate limited (429); waiting %.1fs", wait)
            last = "HTTP 429"
            sleep(wait)
            continue
        if resp.status_code >= 500:
            last = f"HTTP {resp.status_code}"
            logger.warning("Telegram %s, attempt %d", last, attempt + 1)
            sleep(2 ** attempt)
            continue
        if not 200 <= resp.status_code < 300:
            body = _redact(str(getattr(resp, "text", "") or "")[:500], secrets)
            raise TelegramError(f"Telegram returned HTTP {resp.status_code}: {body}")
        return
    raise TelegramError(f"Telegram: gave up after {MAX_RETRIES} attempts ({last})")


def send_messages(settings: TelegramSettings, messages: list[str], *, session=None,
                  sleep=time.sleep) -> tuple[int, str | None]:
    """Send in order; stop at the first failure. Returns (n_sent, error or None)."""
    for i, m in enumerate(messages):
        try:
            send_message(settings, telegram_payload(settings.chat_id, m), session=session, sleep=sleep)
        except TelegramError as e:
            logger.error("%s", e)
            return i, str(e)
        if i + 1 < len(messages):
            sleep(1.0)             # Telegram: ~1 message/second per chat
    return len(messages), None


def utf8_stdout() -> None:
    """Emoji-safe stdout / stderr on Windows consoles and pipes (cp1252 would raise)."""
    import sys
    for stream in (sys.stdout, sys.stderr):
        if (getattr(stream, "encoding", "") or "").lower().replace("-", "") != "utf8":
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (AttributeError, ValueError):
                pass


# --------------------------------------------------------------------------- #
# Dry run
# --------------------------------------------------------------------------- #
def dry_run_block(key: str, kind: str, messages: list[str], settings: TelegramSettings) -> tuple[str, list[str]]:
    """Exact payloads (chat id masked) + rendered text + validation result."""
    payloads = [telegram_payload(CHAT_PLACEHOLDER, m) for m in messages]
    problems = [f"message {i}: {e}" for i, p in enumerate(payloads, 1) for e in validate_payload(p)]
    cred = "credentials set" if settings.configured else "credentials NOT set (would be skipped live)"
    lines = ["=" * 72, f"DRY RUN · Telegram {kind} alert · key {key}", f"POST {URL_PLACEHOLDER}  [{cred}]",
             f"{len(payloads)} message(s) · validation: {'OK' if not problems else '; '.join(problems)}", "=" * 72]
    for i, p in enumerate(payloads, 1):
        lines += [f"--- message {i}/{len(payloads)} · {tg_len(p['text'])} / {TELEGRAM_MAX_CHARS} chars · payload ---",
                  json.dumps(p, ensure_ascii=False, indent=1), f"--- message {i} rendered ---", to_plain(p["text"])]
    return "\n".join(lines) + "\n", problems


def write_dry_run(blocks: list[str], path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    body = "".join(blocks) if blocks else "(no alerts were due in this run)\n"
    path.write_text(f"# nba-quant dry-run Telegram alerts · written {stamp}\n{body}", encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# Dedupe-aware delivery
# --------------------------------------------------------------------------- #
class AlertLog:
    """``alerts`` section of ``data/state/dispatched_runs.json``.

    ``state`` is any object with an ``alerts`` dict and a ``save()`` method
    (``pipeline.wave_scheduler.DispatchState``)."""

    def __init__(self, state):
        self.state = state

    @property
    def alerts(self) -> dict:
        return self.state.alerts

    def sent(self, key: str) -> bool:
        return self.alerts.get(key, {}).get("status") == "sent"

    def mark(self, key: str, **info) -> None:
        prev = self.alerts.get(key, {})
        self.alerts[key] = {**{k: v for k, v in prev.items() if k not in ("messages", "error")}, **info,
                            "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        self.state.save()

    def retryable(self, prefix: str = "") -> list[str]:
        return [k for k, a in self.alerts.items() if k.startswith(prefix) and a.get("status") == "failed"
                and a.get("messages") and int(a.get("attempts", 0)) < MAX_SEND_ATTEMPTS]


def deliver(key: str, kind: str, messages: list[str], *, state, settings: TelegramSettings | None = None,
            dry_run: bool = False, session=None, sleep=time.sleep, dry_blocks: list[str] | None = None) -> dict:
    """Send ``messages`` once per ``key`` (``date|wave_id|mode``). Never raises."""
    settings = settings or load_settings()
    log = AlertLog(state)
    if log.sent(key):
        return {"alert": "skipped", "key": key, "note": "already sent"}
    if dry_run:
        block, problems = dry_run_block(key, kind, messages, settings)
        print(block, end="", flush=True)
        if dry_blocks is not None:
            dry_blocks.append(block)
        log.mark(key, status="dry_run", kind=kind, n_messages=len(messages), valid=not problems)
        return {"alert": "dry_run", "key": key, "messages": len(messages), "valid": not problems,
                "problems": problems}
    if not settings.configured:
        logger.warning("Telegram %s alert %s not sent: %s / %s not set", kind, key, TOKEN_ENV, CHAT_ENV)
        log.mark(key, status="disabled", kind=kind, n_messages=len(messages))
        return {"alert": "disabled", "key": key}
    attempts = int(log.alerts.get(key, {}).get("attempts", 0)) + 1
    try:
        n, err = send_messages(settings, messages, session=session, sleep=sleep)
    except Exception as e:  # noqa: BLE001 - an alert must never break the pipeline
        n, err = 0, _redact(f"{type(e).__name__}: {e}", (settings.token,))
    if err is None:
        log.mark(key, status="sent", kind=kind, n_messages=len(messages), attempts=attempts,
                 sent_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        logger.info("Telegram %s alert %s sent (%d message(s))", kind, key, n)
        return {"alert": "sent", "key": key, "messages": n}
    log.mark(key, status="failed", kind=kind, attempts=attempts, messages=messages[n:], error=err[:300],
             n_messages=len(messages))
    return {"alert": "failed", "key": key, "sent": n, "error": err[:300]}


def retry_failed(state, prefix: str = "", **kw) -> list[dict]:
    """Re-send alerts whose earlier send failed (their unsent messages are stored)."""
    out = []
    log = AlertLog(state)
    for key in log.retryable(prefix):
        a = log.alerts[key]
        out.append(deliver(key, a.get("kind", "alert"), list(a["messages"]), state=state, **kw))
    return out


# --------------------------------------------------------------------------- #
# Sample preview (no network)
# --------------------------------------------------------------------------- #
def sample_full_slate() -> dict:
    return {"date": "2026-11-27", "wave_id": "wave_1900", "first_tip_et": "7:00 PM ET", "games": 3,
            "gate": {"status": "WARN", "checks": [{"name": "odds_freshness", "status": "PASS", "detail": "2 min"},
                                                  {"name": "sample_odds", "status": "WARN",
                                                   "detail": "odds are fixture <sample> prices"}]},
            "guarded": [{"game": "MIL @ DET", "reason": "⚠️ GUARDED: Ausar Thompson (DET) OUT"}],
            "questionable": ["Bam Adebayo (MIA) QUESTIONABLE"],
            "plays": [{"label": "MIN -4.5", "game": "SAC @ MIN", "book": "BetMGM", "american": -110, "edge": 0.052,
                       "stake": 12.4, "kelly_frac": 0.0124},
                      {"label": "Ayo Dosunmu Over 18.5 Points", "game": "SAC @ MIN", "book": "FanDuel",
                       "american": 115, "edge": 0.071, "stake": 15.0, "kelly_frac": 0.015}],
            "staked": 2, "stake_total": 27.4, "bankroll": 1000.0, "kelly_mult": 0.25, "odds_source": "mock"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Preview the NBA Quant Telegram alerts (no network)")
    ap.add_argument("--sample", action="store_true", help="print both alert formats with sample data")
    args = ap.parse_args(argv)
    utf8_stdout()
    if not args.sample:
        ap.print_help()
        return 0
    s = load_settings()
    for kind, msgs in (("full_slate", format_full_slate(sample_full_slate(), s.dashboard_url)),
                       ("grade_clv", format_grade_recap({"date": "2026-11-27", "record": {"WIN": 3, "LOSS": 1,
                                                         "VOID": 1}, "n_graded": 5, "risked": 48.0, "pnl": 14.2,
                                                         "roi": 0.296, "units": 1.42, "unit_size": 10.0,
                                                         "avg_clv_pct": 0.018, "n_clv": 4, "live_graded": 4,
                                                         "live_target": 10, "odds_source": "mock"},
                                                        s.dashboard_url))):
        block, _ = dry_run_block(f"sample|{kind}", kind, msgs, s)
        print(block)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
