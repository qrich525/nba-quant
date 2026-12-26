"""Phase 5: Telegram notifier, alert dedupe / dry run, GitHub Actions workflow, Cloudflare Worker.

Fully offline: Telegram is a fake HTTP session, the wave runs reuse the Phase 4
fixtures and fakes, and the Worker is checked statically (plus ``node --test``
when Node is installed). No test talks to Telegram, GitHub or Cloudflare.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
import yaml

from nba_quant import PROJECT_ROOT
from nba_quant.alerts import telegram_notifier as tg
from nba_quant.pipeline import ledger as lg
from nba_quant.pipeline import wave_scheduler as ws
from nba_quant.pricing.confluence import ConfluenceConfig
from test_phase4_pipeline import DAY, FIX, et, make_ctx  # noqa: E402  (shared Phase 4 fakes)

WORKFLOW = PROJECT_ROOT / ".github" / "workflows" / "nba_quant_pipeline.yml"
CF = PROJECT_ROOT / "cloudflare"
FAKE_TOKEN = "unit-test-tok"          # short on purpose: never looks like a real credential
SETTINGS = tg.TelegramSettings(token=FAKE_TOKEN, chat_id="-100123", dashboard_url=tg.DEFAULT_DASHBOARD_URL)


class FakeResp:
    def __init__(self, status=200, payload=None, headers=None, text=""):
        self.status_code = status
        self._payload = payload if payload is not None else {"ok": 200 <= status < 300}
        self.headers = headers or {}
        self.text = text or json.dumps(self._payload)

    def json(self):
        return self._payload


class FakeTelegram:
    """Records sendMessage calls; ``codes`` are returned in order, then 200."""

    def __init__(self, codes=None):
        self.codes = list(codes or [])
        self.calls: list[tuple[str, dict]] = []

    def post(self, url, json=None, timeout=None):
        self.calls.append((url, json))
        code = self.codes.pop(0) if self.codes else 200
        if code == 429:
            return FakeResp(429, {"ok": False, "parameters": {"retry_after": 0}})
        return FakeResp(code, text=f"error for {url}" if code >= 400 else "")


class MemState:
    def __init__(self):
        self.alerts = {}
        self.saves = 0

    def save(self):
        self.saves += 1


def slate_data(**kw):
    d = tg.sample_full_slate()
    d.update(kw)
    return d


def recap_ledger():
    rows = [dict(entry_id=f"e{i}", slate_date="2026-11-27", wave_id="wave_1900", event_id="401909327",
                 game_label="MIL @ DET", market="h2h", market_type="mainline", player="", team="DET",
                 selection="home", line=None, book="betmgm", entry_american=-110, entry_decimal=1.90909,
                 entry_novig_p=0.5, stake=10.0, odds_source="live", status="graded", grade=g, clv_pct=c)
            for i, (g, c) in enumerate([("WIN", 0.03), ("WIN", 0.01), ("LOSS", -0.02), ("VOID", None),
                                        ("PUSH", 0.0)])]
    rows.append({**rows[0], "entry_id": "old", "slate_date": "2026-11-26"})          # other day: not in recap
    rows.append({**rows[0], "entry_id": "open", "status": "open", "grade": None})     # not graded yet
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Formatting
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("status,badge", [("PASS", "🟢 PASS"), ("WARN", "🟡 WARN"), ("FAIL", "🔴 FAIL")])
def test_gate_badges(status, badge):
    msgs = tg.format_full_slate(slate_data(gate={"status": status, "checks": [
        {"name": "odds_freshness", "status": status, "detail": "snapshot age"}]}))
    text = "\n".join(msgs)
    assert f"Risk Gate: <b>{badge}</b>" in text
    assert ("odds_freshness" in text) == (status != "PASS")       # only WARN / FAIL checks are listed
    assert all(tg.html_ok(m) for m in msgs)


def test_full_slate_alert_content_and_html_escaping():
    d = slate_data(plays=[{"label": "Jaime <Jaquez> & Co Over 15.5 Points", "game": "MIL @ DET", "book": "BetMGM",
                           "american": 115, "edge": 0.0614, "stake": 12.5, "kelly_frac": 0.0125},
                          {"label": "DET ML", "game": "MIL @ DET", "book": "FanDuel", "american": -155,
                           "edge": 0.041, "stake": 9.0, "kelly_frac": 0.009},
                          {"label": "Zero stake", "book": "x", "american": 100, "edge": 0.5, "stake": 0}],
                   guarded=[{"game": "MIA @ NYK", "reason": "⚠️ GUARDED: Bam Adebayo (MIA) OUT"}])
    [msg] = tg.format_full_slate(d, "https://nba-quant.pages.dev")
    assert "Jaime &lt;Jaquez&gt; &amp; Co Over 15.5 Points" in msg and "<Jaquez>" not in msg
    assert "odds are fixture &lt;sample&gt; prices" in msg                     # gate detail escaped too
    assert "<code>wave_1900</code>" in msg and "7:00 PM ET" in msg
    assert "⚠️ GUARDED (1)" in msg and "MIA @ NYK: Bam Adebayo (MIA) OUT" in msg
    assert "BetMGM <b>+115</b> · Edge <b>+6.1%</b> · Stake <b>$12.50</b> (1.25% · ¼ Kelly)" in msg
    assert msg.index("Jaquez") < msg.index("DET ML")                          # sorted by edge
    assert "Zero stake" not in msg                                            # $0 rows are not plays
    assert '<a href="https://nba-quant.pages.dev">' in msg
    assert "Fixture / mock odds" in msg                                       # odds_source=mock
    assert tg.html_ok(msg) and tg.validate_payload(tg.telegram_payload("1", msg)) == []
    live = tg.format_full_slate(slate_data(odds_source="live"))[0]
    assert "Fixture / mock odds" not in live


def test_fail_gate_and_no_plays_empty_state():
    [msg] = tg.format_full_slate(slate_data(gate={"status": "FAIL", "checks": []}, plays=[], staked=0, stake_total=0))
    assert "🔴 FAIL" in msg and "risk gate FAIL: every stake is $0" in msg


def test_truncation_keeps_every_message_under_telegram_limit():
    plays = [{"label": f"Player Number {i} Over {i}.5 Points 🏀", "game": "AAA @ BBB", "book": "BetMGM",
              "american": 100 + i, "edge": 0.05 + i / 1e4, "stake": 5.0, "kelly_frac": 0.005} for i in range(300)]
    msgs = tg.format_full_slate(slate_data(plays=plays, staked=300), top_n=300)
    assert len(msgs) > 1
    for i, m in enumerate(msgs):
        assert tg.tg_len(m) <= tg.SPLIT_CHARS + 40 < tg.TELEGRAM_MAX_CHARS
        assert tg.html_ok(m)
        assert m.startswith(f"<i>Part {i + 1}/{len(msgs)}</i>")
    assert "nba-quant.pages.dev" in msgs[-1] and "nba-quant.pages.dev" not in msgs[0]
    # no card is ever split between two messages
    assert sum(m.count("📖") for m in msgs) == 300


def test_oversized_block_and_bad_html_fall_back_safely():
    huge = "x" * 10_000
    [m] = tg.pack_messages([f"<b>{huge}</b>"])
    assert tg.tg_len(m) <= tg.BLOCK_MAX_CHARS and "<b>" not in m and m.endswith("…")
    # emoji count as two UTF-16 units; the cut never splits one
    assert tg.tg_len(tg._cut_tg("🏀" * 3000, 101)) <= 101
    bad = tg.telegram_payload("1", "<b>unbalanced & <script>alert(1)</script>")
    assert "parse_mode" not in bad and tg.validate_payload(bad) == []
    too_long = tg.telegram_payload("1", "y" * 5000)
    assert tg.tg_len(too_long["text"]) <= tg.TELEGRAM_MAX_CHARS
    assert tg.validate_payload({"chat_id": "", "text": "", "foo": 1}) == ["chat_id missing", "text empty",
                                                                         "unexpected fields ['foo']"]
    assert any("4096" in e for e in tg.validate_payload({"chat_id": "1", "text": "z" * 4097}))


def test_grade_recap_data_and_formatting():
    data = tg.grade_recap_data(recap_ledger(), "2026-11-27", bankroll=1000.0)
    assert data["record"] == {"WIN": 2, "LOSS": 1, "PUSH": 1, "VOID": 1} and data["n_graded"] == 5
    assert data["pnl"] == pytest.approx(2 * 9.0909 - 10, abs=0.01)
    assert data["risked"] == pytest.approx(40.0)                  # VOID stake refunded, not risked
    assert data["roi"] == pytest.approx(data["pnl"] / 40.0, abs=1e-3)
    assert data["units"] == pytest.approx(data["pnl"] / 10.0, abs=1e-3)   # 1u = 1% of bankroll
    assert data["avg_clv_pct"] == pytest.approx(0.005) and data["n_clv"] == 4
    assert data["live_graded"] == 5 and data["odds_source"] == "live"        # the live VOID never counts
    [msg] = tg.format_grade_recap(data)
    assert "Record (W-L-VOID): <b>2-1-1 (1 push)</b>" in msg
    assert "+$8.18" in msg and "+0.82u" in msg and "ROI <b>+20.5%</b>" in msg
    assert "Avg realized CLV: <b>+0.50%</b>" in msg
    assert "<b>Sample: 5 / 150 live graded bets</b>" in msg and "DEMO MODE (5 / 10 to unlock live CLV)" in msg
    assert "REVIEW MILESTONE" not in msg
    assert "✅ DET ML -110" in msg and "Fixture / mock odds" not in msg
    assert tg.html_ok(msg)
    unlocked = tg.format_grade_recap({**data, "live_graded": 12})[0]
    assert "Sample: 12 / 150 live graded bets" in unlocked
    assert "⏳ BUILDING SAMPLE (12 / 150 to meaningful review sample)" in unlocked
    empty = tg.format_grade_recap(tg.grade_recap_data(lg.empty_ledger(), "2026-11-27"))[0]
    assert "<b>0-0-0</b>" in empty and "No bets were graded" in empty and "n/a" in empty


# --------------------------------------------------------------------------- #
# Settings + sending
# --------------------------------------------------------------------------- #
def test_settings_from_env_or_dotenv_never_shown(tmp_path):
    env = tmp_path / ".env"
    env.write_text(f"TELEGRAM_BOT_TOKEN='bot{FAKE_TOKEN}'\nTELEGRAM_CHAT_ID=\"-100123\"\n", encoding="utf-8")
    s = tg.load_settings(env, environ={})
    assert s.configured and s.chat_id == "-100123" and s.dashboard_url == tg.DEFAULT_DASHBOARD_URL
    assert tg.load_settings(env, environ={"TELEGRAM_CHAT_ID": "999"}).chat_id == "999"      # env wins
    assert FAKE_TOKEN not in repr(s) and "-100123" not in str(s)
    assert tg.clean_token(" bot123:AAabc ") == "123:AAabc" and tg.clean_token("123:AA") == "123:AA"
    assert not tg.load_settings(None, environ={}).configured
    assert tg.load_settings(None, environ={"DASHBOARD_URL": "javascript:x"}).dashboard_url == tg.DEFAULT_DASHBOARD_URL


def test_send_retries_429_and_5xx_and_redacts_token():
    sess = FakeTelegram([429, 502])
    assert tg.send_messages(SETTINGS, ["a", "b"], session=sess, sleep=lambda s: None) == (2, None)
    assert len(sess.calls) == 4
    url, body = sess.calls[-1]
    assert url == f"{tg.API_BASE}/bot{FAKE_TOKEN}/sendMessage"
    assert body == {"chat_id": "-100123", "text": "b", "parse_mode": "HTML", "disable_web_page_preview": True}
    n, err = tg.send_messages(SETTINGS, ["a", "b"], session=FakeTelegram([400]), sleep=lambda s: None)
    assert n == 0 and "HTTP 400" in err and FAKE_TOKEN not in err


# --------------------------------------------------------------------------- #
# Dedupe + dry run
# --------------------------------------------------------------------------- #
def test_deliver_sends_once_per_key():
    st, sess = MemState(), FakeTelegram()
    key = "2026-11-27|wave_1900|full_slate"
    r = tg.deliver(key, "full_slate", ["m1", "m2"], state=st, settings=SETTINGS, session=sess, sleep=lambda s: None)
    assert r["alert"] == "sent" and len(sess.calls) == 2 and st.alerts[key]["status"] == "sent"
    again = tg.deliver(key, "full_slate", ["m1", "m2"], state=st, settings=SETTINGS, session=sess)
    assert again["alert"] == "skipped" and len(sess.calls) == 2
    # missing credentials: nothing sent, nothing raised
    r = tg.deliver("k2", "full_slate", ["x"], state=st, settings=tg.TelegramSettings(), session=sess)
    assert r["alert"] == "disabled" and len(sess.calls) == 2


def test_failed_send_keeps_unsent_messages_and_retries():
    st = MemState()
    key = "2026-11-27|wave_2000|full_slate"
    sess = FakeTelegram([200, 403])
    r = tg.deliver(key, "full_slate", ["m1", "m2", "m3"], state=st, settings=SETTINGS, session=sess,
                   sleep=lambda s: None)
    assert r["alert"] == "failed" and r["sent"] == 1
    assert st.alerts[key]["messages"] == ["m2", "m3"] and FAKE_TOKEN not in json.dumps(st.alerts)
    out = tg.retry_failed(st, prefix="2026-11-27|", settings=SETTINGS, session=sess, sleep=lambda s: None)
    assert [o["alert"] for o in out] == ["sent"] and [c[1]["text"] for c in sess.calls[-2:]] == ["m2", "m3"]
    assert st.alerts[key]["status"] == "sent" and "messages" not in st.alerts[key]
    assert tg.retry_failed(st, settings=SETTINGS, session=sess) == []


def test_dry_run_validates_prints_and_never_posts(tmp_path, capsys):
    st, sess, blocks = MemState(), FakeTelegram(), []
    msgs = tg.format_full_slate(slate_data())
    r = tg.deliver("2026-11-27|wave_1900|full_slate", "full_slate", msgs, state=st, settings=SETTINGS,
                   dry_run=True, session=sess, dry_blocks=blocks)
    assert r["alert"] == "dry_run" and r["valid"] and sess.calls == []
    out = capsys.readouterr().out
    assert "DRY RUN · Telegram full_slate alert" in out and "validation: OK" in out
    assert tg.CHAT_PLACEHOLDER in out and "-100123" not in out and FAKE_TOKEN not in out
    payload = json.loads(out.split("· payload ---\n", 1)[1].split("\n--- message 1 rendered", 1)[0])
    assert payload == tg.telegram_payload(tg.CHAT_PLACEHOLDER, msgs[0])
    path = tg.write_dry_run(blocks, tmp_path / tg.DRY_RUN_FILE)
    assert "wave_1900|full_slate" in path.read_text(encoding="utf-8")
    # a dry run never counts as sent: the live send still happens later
    assert not tg.AlertLog(st).sent("2026-11-27|wave_1900|full_slate")


# --------------------------------------------------------------------------- #
# Wave scheduler integration (Phase 4 fixtures)
# --------------------------------------------------------------------------- #
def alert_ctx(tmp_path, now, **kw):
    base = dict(alerts=True, telegram=SETTINGS, alert_sleep=lambda s: None)
    base.update(kw)
    return make_ctx(tmp_path, now, **base)


def test_scheduler_dry_run_alerts_writes_payload_file(tmp_path):
    sess = FakeTelegram()
    ctx = alert_ctx(tmp_path, et(18, 20), dry_run_alerts=True, telegram_session=sess)
    r = ws.dispatch(ctx, "full_slate", "wave_1900")[0]
    assert r["status"] == "ok" and r["alert"]["alert"] == "dry_run" and r["alert"]["valid"]
    assert sess.calls == []
    txt = (tmp_path / "state" / tg.DRY_RUN_FILE).read_text(encoding="utf-8")
    assert "2026-11-27|wave_1900|full_slate" in txt and "validation: OK" in txt
    assert "MIA @ NYK" in txt and "Bam Adebayo (MIA) OUT" in txt                   # guarded game
    assert "Ausar Thompson (DET) QUESTIONABLE" in txt and "🟡 WARN" in txt
    # the fake slate's edges all score < 3.0 / 5 (or hit a hard block), so the confluence gate keeps them off
    assert "TOP +EV PLAYS" in txt and "held watch-only by the confluence gate" in txt and "nba-quant.pages.dev" in txt
    assert "MEM @ MIN" not in txt                                                   # other wave's game
    state = json.loads(ctx.state_path.read_text(encoding="utf-8"))
    assert state["alerts"]["2026-11-27|wave_1900|full_slate"]["status"] == "dry_run"
    assert "alert_data" not in state["runs"]["2026-11-27|wave_1900|full_slate"]["summary"]


def test_scheduler_alert_dedupe_survives_forced_reruns(tmp_path):
    sess = FakeTelegram()
    ctx = alert_ctx(tmp_path, et(18, 20), telegram_session=sess)
    r = ws.dispatch(ctx, "full_slate", "wave_1900")[0]
    assert r["alert"]["alert"] == "sent" and len(sess.calls) == 1
    assert sess.calls[0][1]["parse_mode"] == "HTML" and "wave_1900" in sess.calls[0][1]["text"]
    assert ws.dispatch(ctx, "full_slate", "wave_1900")[0]["status"] == "skipped"        # run dedupe
    forced = ws.dispatch(replace(ctx, force=True), "full_slate", "wave_1900")[0]
    assert forced["status"] == "ok" and forced["alert"]["alert"] == "skipped" and len(sess.calls) == 1
    on_disk = json.loads(ctx.state_path.read_text(encoding="utf-8"))
    assert on_disk["alerts"]["2026-11-27|wave_1900|full_slate"]["status"] == "sent"
    assert FAKE_TOKEN not in ctx.state_path.read_text(encoding="utf-8")


def test_grade_recap_waits_for_the_last_wave(tmp_path):
    sess = FakeTelegram()
    # recap plumbing needs staked bets: the confluence gate only scores here
    ctx = alert_ctx(tmp_path, et(18, 20), telegram_session=sess, confluence=ConfluenceConfig(enabled=False))
    ws.dispatch(ctx, "full_slate", "wave_1900")
    ws.dispatch(replace(ctx, now=et(18, 50).to_pydatetime()), "closing_snapshot", "wave_1900")
    morning = replace(ctx, now=et(9, 0, day=28).to_pydatetime())
    g1 = ws.dispatch(morning, "grade_clv", "wave_1900")[0]
    assert g1["alert"]["alert"] == "waiting" and "wave_2030" in g1["alert"]["note"]
    n = len(sess.calls)
    g2 = ws.dispatch(morning, "grade_clv", "wave_2030")[0]
    assert g2["alert"] == {"alert": "sent", "key": "2026-11-27|slate|grade_clv", "messages": 1}
    text = sess.calls[n][1]["text"]
    assert "Daily recap" in text and "Record (W-L-VOID)" in text and "Sample: 0 / 150 live graded bets" in text
    assert "Fixture / mock odds" in text                          # fixture bets are labelled
    led = lg.load_ledger(ctx.ledger_path)
    w = int((lg.live_entries(led)["grade"] == "WIN").sum())       # $0 game-line shadow rows are not bets
    assert f"<b>{w}-" in text
    # forced re-grade: recap is not sent twice
    ws.dispatch(replace(morning, force=True), "grade_clv", "wave_2030")
    assert len(sess.calls) == n + 1


def test_auto_mode_grades_yesterday_and_check_only(tmp_path):
    ctx = alert_ctx(tmp_path, et(18, 20), dry_run_alerts=True)
    ws.dispatch(ctx, "full_slate", "wave_1900")
    games = ws.fetch_schedule(DAY, fixture_dir=FIX)
    nxt = replace(ctx, day=DAY + pd.Timedelta(days=1), now=et(10, 0, day=28).to_pydatetime())
    assert ws.pending_runs(nxt, None, games) == ["2026-11-27|wave_1900|grade_clv", "2026-11-27|wave_2030|grade_clv"]
    res = ws.dispatch_auto(nxt, games=pd.DataFrame(columns=games.columns), prev_games=games)
    graded = [(r["date"], r["wave_id"], r["mode"]) for r in res if r.get("status") == "ok"]
    assert graded == [("2026-11-27", "wave_1900", "grade_clv"), ("2026-11-27", "wave_2030", "grade_clv")]
    assert ws.pending_runs(nxt, None, games) == []
    # yesterday unavailable (missing fixture) is not an error
    assert ws.dispatch_auto(replace(nxt, day=DAY + pd.Timedelta(days=5)), games=games.iloc[0:0]) == \
        [{"date": "2026-12-02", "status": "skipped", "note": "no games on 2026-12-02"}]


def test_github_output(tmp_path, monkeypatch):
    out = tmp_path / "gh_out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    ws.github_output(due=True, ran=False)
    assert out.read_text(encoding="utf-8") == "due=true\nran=false\n"


# --------------------------------------------------------------------------- #
# GitHub Actions workflow
# --------------------------------------------------------------------------- #
def workflow():
    d = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    d["on"] = d.pop(True, d.get("on"))              # YAML 1.1 reads the bare key `on` as True
    return d


def test_workflow_triggers_and_inputs():
    on = workflow()["on"]
    inp = on["workflow_dispatch"]["inputs"]
    assert inp["mode"]["options"] == ["auto", "morning_slate", "afternoon_refresh", "pretip_delta", "lineup_close", "grade_clv",
                                      "full_slate", "closing_snapshot", "tipoff_close"]
    assert set(inp["mode"]["options"]) == {"auto", *ws.ALL_MODES}                   # in step with the scheduler
    assert inp["mode"]["default"] == "auto"
    assert inp["dry_run_alerts"]["type"] == "boolean" and inp["dry_run_alerts"]["default"] is False
    assert inp["force"]["type"] == "boolean" and inp["force"]["default"] is False
    assert on["repository_dispatch"]["types"] == ["nba-quant-cron"]


def test_workflow_steps_order_and_commands():
    wf = workflow()
    # workflow-level guardrail: overlapping cron ticks queue instead of colliding or cancelling a live run
    assert wf["concurrency"] == {"group": "nba-quant-pipeline", "cancel-in-progress": False}
    assert all("concurrency" not in j for j in wf["jobs"].values())       # no job-level override
    assert wf["permissions"]["contents"] == "write"
    job = wf["jobs"]["pipeline"]
    steps = job["steps"]
    uses = [s.get("uses", "") for s in steps]
    assert uses[0] == "actions/checkout@v6"
    # Node 24-native action majors (no Node 20 deprecation warnings); wrangler-action stays on v3
    pinned = {u.rsplit("@", 1)[0]: u.rsplit("@", 1)[1] for u in uses if u}
    assert pinned == {"actions/checkout": "v6", "actions/setup-python": "v6", "actions/cache/restore": "v5",
                      "actions/cache/save": "v5", "actions/upload-artifact": "v6", "cloudflare/wrangler-action": "v3"}
    py = next(s for s in steps if s.get("uses", "").startswith("actions/setup-python@"))
    assert py["with"]["python-version"] == "3.11" and py["with"]["cache"] == "pip"
    names = [s["name"] for s in steps]

    def idx(prefix):
        return next(i for i, n in enumerate(names) if n.startswith(prefix))

    run = steps[idx("Run wave scheduler")]
    assert idx("Test gate (pytest)") < idx("Run wave scheduler") < idx("Commit ledger") < idx("Deploy dist/")
    assert "python -m pytest -v" in steps[idx("Test gate")]["run"]
    assert "python -m nba_quant.pipeline.wave_scheduler" in run["run"] and '--mode "$MODE"' in run["run"]
    assert "--dry-run-alerts" in run["run"] and "--force" in run["run"]
    assert job["env"]["MODE"] == "${{ inputs.mode || github.event.client_payload.mode || 'auto' }}"
    for k in ("ODDS_API_KEY", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"):
        assert run["env"][k] == f"${{{{ secrets.{k} }}}}"
    commit = steps[idx("Commit ledger")]["run"]
    assert "[skip ci]" in commit and "data/ledger" in commit and "data/state/dispatched_runs.json" in commit
    assert "data/state/morning_slate.json" in commit and "data/state/lineup_roles.json" in commit
    assert "git push origin HEAD:main" in commit
    # rebase onto a main that moved during the run, before every push attempt
    assert commit.index("git pull --rebase --autostash origin main") < commit.index("git push origin HEAD:main")
    assert "git pull --rebase --autostash origin main && git push origin HEAD:main" in commit
    deploy = steps[idx("Deploy dist/")]
    assert deploy["uses"] == "cloudflare/wrangler-action@v3"
    assert deploy["with"]["apiToken"] == "${{ secrets.CLOUDFLARE_API_TOKEN }}"
    assert deploy["with"]["accountId"] == "${{ secrets.CLOUDFLARE_ACCOUNT_ID }}"
    assert "pages deploy dist --project-name=nba-quant" in deploy["with"]["command"]
    # injection safety: no ${{ }} expression is spliced into a shell script
    for s in steps:
        assert "${{" not in s.get("run", ""), s["name"]
    # every secret comes from the secrets context
    text = WORKFLOW.read_text(encoding="utf-8")
    for k in ("ODDS_API_KEY", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID"):
        assert re.search(rf"\b{k}:\s*\$\{{\{{ secrets\.{k} \}}\}}", text) or f"secrets.{k}" in text


def test_scheduler_cli_has_the_workflow_flags():
    src = (PROJECT_ROOT / "src" / "nba_quant" / "pipeline" / "wave_scheduler.py").read_text(encoding="utf-8")
    for flag in ("--mode", "--dry-run-alerts", "--force", "--check-only", "--wave"):
        assert f'"{flag}"' in src


# --------------------------------------------------------------------------- #
# Cloudflare Worker
# --------------------------------------------------------------------------- #
def test_worker_config_and_dispatch_payload():
    toml = (CF / "wrangler.toml").read_text(encoding="utf-8")
    js = (CF / "dispatch.js").read_text(encoding="utf-8")
    worker = (CF / "worker.js").read_text(encoding="utf-8")
    assert re.search(r'^name = "nba-quant-cron"$', toml, re.M) and 'main = "worker.js"' in toml
    crons = re.search(r"^crons = (\[.*\])$", toml, re.M).group(1)
    assert json.loads(crons) == ["*/5 15-23,0-5 * * *"]
    js_crons = re.search(r"export const CRONS = (\[.*\]);", js).group(1)
    assert json.loads(js_crons) == json.loads(crons)                                 # kept in sync
    assert 'export const EVENT_TYPE = "nba-quant-cron"' in js
    assert "https://api.github.com/repos/${owner}/${repo}/dispatches" in js
    assert "event_type: EVENT_TYPE" in js and "mode: AUTO_MODE" in js and 'AUTO_MODE = "auto"' in js
    assert "Bearer ${env.GITHUB_PAT}" in js and 'method: "POST"' in js
    assert "GITHUB_PAT" not in toml.split("[vars]", 1)[1].split("[triggers]")[0]       # secret, not a var
    assert "async scheduled(" in worker and "tick(env, controller.scheduledTime, controller.cron)" in worker
    assert "dispatch(env, cronPayload(scheduledTime, cron, extra), context, fetchImpl, sleep)" in js
    assert 'WINDOW_GATE = "true"' in toml
    for text in (toml, js, worker):
        assert not re.search(r"github_pat_[A-Za-z0-9_]{20,}|ghp_[A-Za-z0-9]{20,}", text)


def worker_test_files() -> list[str]:
    """Explicit test files: newer Node (22+) treats a bare directory as a module path, not a test root."""
    return sorted(str(p) for p in CF.glob("*.test.mjs"))


def test_workflow_runs_explicit_worker_test_files():
    run = next(s["run"] for s in workflow()["jobs"]["pipeline"]["steps"] if s["name"] == "Worker unit tests (node)")
    assert worker_test_files(), "no cloudflare/*.test.mjs files"
    assert run.split() == ["node", "--test"] + [f"cloudflare/{Path(p).name}" for p in worker_test_files()]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed (CI runs the Worker tests)")
def test_worker_node_unit_tests():
    files = worker_test_files()
    assert files, "no cloudflare/*.test.mjs files"
    r = subprocess.run(["node", "--test", *files], capture_output=True, text=True, timeout=120, cwd=str(CF))
    assert r.returncode == 0, r.stdout + r.stderr


# --------------------------------------------------------------------------- #
# Secrets
# --------------------------------------------------------------------------- #
def test_phase5_files_pass_the_secrets_scan_and_scan_catches_tokens(tmp_path):
    from nba_quant.secrets_check import PATTERNS, scan
    files = [".github/workflows/nba_quant_pipeline.yml", "cloudflare/worker.js", "cloudflare/dispatch.js",
             "cloudflare/wrangler.toml", "cloudflare/worker.test.mjs", "DEPLOYMENT.md",
             "src/nba_quant/alerts/telegram_notifier.py", "tests/test_phase5_deploy.py"]
    assert scan(PROJECT_ROOT, files) == []
    fake_tg = "1234567890:" + "AA" + "b" * 33               # built at runtime: never stored in a file
    assert PATTERNS["telegram_bot_token"].search(f"TELEGRAM_BOT_TOKEN={fake_tg}")
    (tmp_path / "leak.yml").write_text(f"token: '{fake_tg}'\n", encoding="utf-8")
    assert [f[2] for f in scan(tmp_path, ["leak.yml"])] == ["telegram_bot_token", "assigned_secret"]


def test_stake_percent_reflects_capped_stake_not_raw_kelly():
    d = slate_data(plays=[{"label": "Under 240.5", "game": "DEN @ UTA", "book": "BetRivers", "american": -100,
                           "edge": 0.072, "stake": 11.28, "kelly_frac": 0.015}], staked=1, stake_total=11.28)
    [msg] = tg.format_full_slate(d)
    assert "Stake <b>$11.28</b> (1.13% · ¼ Kelly)" in msg and "1.50%" not in msg


# --------------------------------------------------------------------------- #
# CLV sample maturity + one-time review milestone
# --------------------------------------------------------------------------- #
def live_ledger(n_main: int, n_props: int = 0, *, day: str = "2026-11-27", extra=()) -> pd.DataFrame:
    """``n_main`` live mainline + ``n_props`` live prop bets, graded W/L/P in a fixed cycle."""
    base = recap_ledger().iloc[0].to_dict()
    cycle = [("WIN", 0.02), ("LOSS", -0.01), ("WIN", 0.03), ("PUSH", 0.0)]
    rows = []
    for i in range(n_main + n_props):
        g, c = cycle[i % len(cycle)]
        prop = i >= n_main
        rows.append({**base, "entry_id": f"lv{i}", "slate_date": day, "grade": g, "clv_pct": c,
                     "result": lg.RESULT[g],
                     **({"market": "player_points", "market_type": "prop", "player": "Prop Guy", "line": 20.5,
                         "selection": "over"} if prop else {})})
    return pd.DataFrame(rows + [{**base, **e} for e in extra])


@pytest.mark.parametrize("n,label", [
    (5, "DEMO MODE (5 / 10 to unlock live CLV)"),
    (40, "⏳ BUILDING SAMPLE (40 / 150 to meaningful review sample)"),
    (80, "🔎 EARLY CHECKPOINT (80 / 150 — directional check available)"),
    (150, "📊 MEANINGFUL SAMPLE REACHED (150 graded — ready for model review)"),
    (320, "🎯 HIGH-CONFIDENCE SAMPLE (320 graded — full calibration depth)"),
])
def test_clv_maturity_tier_labels(n, label):
    from nba_quant.pricing import clv_maturity as cm
    assert cm.tier(n)["label"] == label
    led = live_ledger(n)
    assert cm.count_live_graded(led) == n and cm.maturity(led)["label"] == label


def test_clv_maturity_excludes_void_mock_and_ungraded():
    from nba_quant.pricing import clv_maturity as cm
    extra = [{"entry_id": "void", "grade": "VOID"},                                   # DNP refund
             {"entry_id": "mock", "odds_source": "mock"},                             # fixture run
             {"entry_id": "fix", "odds_source": "fixture", "grade": "LOSS"},
             {"entry_id": "open", "status": "open", "grade": None}]
    led = live_ledger(40, extra=extra)
    assert len(led) == 44 and cm.count_live_graded(led) == 40
    assert cm.tier(9)["key"] == "demo" and cm.tier(10)["key"] == "building" and cm.tier(74)["key"] == "building"
    assert cm.tier(75)["key"] == "early" and cm.tier(149)["key"] == "early" and cm.tier(299)["key"] == "meaningful"
    assert cm.sample_line(42) == "Sample: 42 / 150 live graded bets"
    assert cm.new_milestones(152, [75]) == [150] and cm.new_milestones(160, [75, 150]) == []
    # the CLV tab unlock uses the same count, so a VOID can never flip it to live early
    ctx = make_ctx(Path("."), et(9, 0, day=28), demo_ledger_fn=lambda: pd.DataFrame())
    nine = live_ledger(9, extra=[{"entry_id": "v", "grade": "VOID", "close_novig_p": 0.5}])
    _, info = ws.clv_source(ctx, nine.assign(close_novig_p=0.55))
    assert info["source"] == "demo" and info["maturity"]["n"] == 9 and info["live_counts"]["graded"] == 10


def test_clv_tab_renders_sample_maturity_banner_and_breakdown():
    from test_pricing_and_report import report_payload
    from nba_quant.pricing import clv_maturity as cm
    from nba_quant.report import build_html_report as rep
    mat = cm.maturity(live_ledger(100, 60))
    bd = mat["breakdown"]
    assert mat["key"] == "meaningful" and bd["mainlines"]["n"] == 100 and bd["props"]["n"] == 60
    assert bd["mainlines"]["win_pct"] == pytest.approx(50 / 75)          # pushes are not in win %
    m = bd["mainlines"]
    assert m["roi"] == pytest.approx(m["pnl"] / m["risked"], abs=1e-4) and m["avg_clv_pct"] == pytest.approx(0.01)
    payload = report_payload()
    payload["clv"] = rep.clv_payload(None, False, {"source": "live", "maturity": mat})
    html_text = rep.render_html(payload)
    assert 'id="clv-maturity-banner"' in html_text and 'data-tier="meaningful"' in html_text
    assert "Sample Maturity &amp; Review Status" in html_text and "📊 MEANINGFUL SAMPLE REACHED" in html_text
    assert html_text.index("clv-maturity-banner") < html_text.index("Phase 2 Walk-forward Backtest")
    assert "Mainlines" in html_text and "Player Props" in html_text and "150 / 150" in html_text
    assert "160 / 300" in html_text and "66.7%" in html_text
    # older saved payloads (no maturity yet) and the demo ledger still render a DEMO MODE banner
    demo = report_payload()
    demo["clv"].pop("maturity")
    assert "DEMO MODE (0 / 10 to unlock live CLV)" in rep.render_html(demo)


def _recap(tmp_path, sess, day: str, n: int, *, dry: bool = False):
    ctx = alert_ctx(tmp_path, et(9, 0, day=28), telegram_session=sess, dry_run_alerts=dry,
                    day=pd.Timestamp(day))
    led = live_ledger(n, day=day)
    led.loc[led.index[:-3], "slate_date"] = "2026-10-01"     # earlier slates: cumulative sample, short recap
    lg.save_ledger(led, ctx.ledger_path)
    state = ws.DispatchState(ctx.state_path)
    state.mark(ctx.day, "wave_1900", "grade_clv", at=ctx.now)
    waves = pd.DataFrame({"wave_id": ["wave_1900"]})
    return ws.send_alerts(ctx, state, {"mode": "grade_clv", "wave_id": "wave_1900"}, waves, []), ctx


def test_grade_recap_milestone_banner_fires_once_at_150(tmp_path):
    sess = FakeTelegram()
    st = tmp_path / "state" / "dispatched_runs.json"
    st.parent.mkdir(parents=True)
    st.write_text(json.dumps({"runs": {}, "alerts": {}, "clv_milestones_notified": [75]}), encoding="utf-8")
    # day 1: 149 live graded bets, 75 already announced -> no banner
    r, _ = _recap(tmp_path, sess, "2026-11-25", 149)
    assert r["alert"] == "sent"
    assert "Sample: 149 / 150 live graded bets" in sess.calls[-1][1]["text"]
    assert "REVIEW MILESTONE" not in sess.calls[-1][1]["text"]
    # dry run on the crossing day shows the banner but never uses it up
    r, _ = _recap(tmp_path, FakeTelegram(), "2026-11-26", 152, dry=True)
    assert r["alert"] == "dry_run"
    assert json.loads(st.read_text(encoding="utf-8"))["clv_milestones_notified"] == [75]
    # day 2: crosses 150 -> highlighted callout, persisted
    r, _ = _recap(tmp_path, sess, "2026-11-27", 152)
    text = sess.calls[-1][1]["text"]
    assert r["alert"] == "sent" and "📊 <b>REVIEW MILESTONE REACHED</b> · <b>150 live graded bets</b>" in text
    assert "ready for a full CLV &amp; calibration review" in text and tg.html_ok(text)
    assert text.index("REVIEW MILESTONE") < text.index("Sample: 152 / 300 live graded bets")
    on_disk = json.loads(st.read_text(encoding="utf-8"))
    assert on_disk["clv_milestones_notified"] == [75, 150]
    assert on_disk["alerts"]["2026-11-27|slate|grade_clv"]["clv_milestones"] == [150]
    # day 3: still above 150 -> sample line only, the banner is not repeated
    n = len(sess.calls)
    r, _ = _recap(tmp_path, sess, "2026-11-28", 160)
    assert r["alert"] == "sent" and len(sess.calls) == n + 1
    assert "REVIEW MILESTONE" not in sess.calls[-1][1]["text"]
    assert json.loads(st.read_text(encoding="utf-8"))["clv_milestones_notified"] == [75, 150]


def test_milestone_survives_failed_send_until_retry():
    st = MemState()
    st.clv_milestones_notified = []
    key = "2026-11-27|slate|grade_clv"
    r = tg.deliver(key, "grade_clv", ["m1"], state=st, settings=SETTINGS, session=FakeTelegram([403]),
                   sleep=lambda s: None, meta={"clv_milestones": [150]})
    assert r["alert"] == "failed" and st.clv_milestones_notified == []
    out = tg.retry_failed(st, settings=SETTINGS, session=FakeTelegram(), sleep=lambda s: None)
    assert [o["alert"] for o in out] == ["sent"] and st.clv_milestones_notified == [150]
