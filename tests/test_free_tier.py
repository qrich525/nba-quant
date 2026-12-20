"""Free-tier trims: the Worker's due_windows.json and no-change Prop Tracker exports. Offline."""

from __future__ import annotations

import json
from dataclasses import replace

import pandas as pd

from nba_quant.export import prop_tracker_sync as pts
from nba_quant.pipeline import wave_scheduler as ws
from test_hybrid_and_export import SETTINGS, FakeSession
from test_phase4_pipeline import DAY, FIX, et, make_ctx  # noqa: E402


def schedule_from(games_by_day):
    return lambda d: games_by_day.get(pd.Timestamp(d).strftime("%Y-%m-%d"))


def test_due_windows_cover_open_runs_and_drop_done(tmp_path):
    games = ws.fetch_schedule(DAY, fixture_dir=FIX)
    ctx = make_ctx(tmp_path, et(11, 0))
    sched = schedule_from({"2026-11-27": games})
    doc = ws.windows_doc(ctx, sched)
    assert doc["slate_date"] == "2026-11-27" and doc["valid_until"] == "2026-11-28T15:30:00Z"
    keys = [w["key"] for w in doc["windows"]]
    assert "2026-11-27|slate|morning_slate" in keys
    assert any(k.endswith("|pretip_delta") for k in keys) and any(k.endswith("|lineup_close") for k in keys)
    grade = [w for w in doc["windows"] if w["mode"] == "grade_clv"]
    assert grade and all(w["every_min"] == ws.GRADE_EVERY_MIN for w in grade)
    starts = [w["start"] for w in doc["windows"]]
    assert starts == sorted(starts)
    # every window the scheduler would run right now is inside the file
    for k in ws.pending_runs(replace(ctx, now=pd.Timestamp(doc["windows"][0]["start"]).to_pydatetime()), games):
        assert k in keys
    # a dispatched run drops out; a closed window drops out
    st = ws.DispatchState(ctx.state_path)
    st.mark(DAY, "slate", "morning_slate", at=ctx.now)
    assert "2026-11-27|slate|morning_slate" not in [w["key"] for w in ws.windows_doc(ctx, sched)["windows"]]
    late = replace(ctx, now=et(23, 59).to_pydatetime())
    assert not [w for w in ws.windows_doc(late, sched)["windows"] if w["mode"] == "pretip_delta"
                and pd.Timestamp(w["end"]) < pd.Timestamp(late.now)]


def test_write_windows_is_content_stable_and_skips_without_schedule(tmp_path):
    games = ws.fetch_schedule(DAY, fixture_dir=FIX)
    ctx = make_ctx(tmp_path, et(11, 0))
    sched = schedule_from({"2026-11-27": games})
    p = ws.write_windows(ctx, schedule=sched)
    first = p.stat().st_mtime_ns
    text = p.read_text(encoding="utf-8")
    assert json.loads(text)["version"] == 1
    assert ws.write_windows(replace(ctx, now=et(11, 1).to_pydatetime()), schedule=sched) == p
    assert p.stat().st_mtime_ns == first and p.read_text(encoding="utf-8") == text
    assert ws.write_windows(ctx, schedule=lambda d: None) is None      # today unknown: keep the old file
    assert p.read_text(encoding="utf-8") == text


def test_write_windows_cli(tmp_path, monkeypatch):
    monkeypatch.setattr(ws, "_safe_schedule", lambda d, ctx: ws.fetch_schedule(DAY, fixture_dir=FIX)
                        if pd.Timestamp(d) == DAY else None)
    state = tmp_path / "state" / "dispatched_runs.json"
    assert ws.main(["--write-windows", "--date", "2026-11-27", "--now", "2026-11-27T16:00:00Z",
                    "--state", str(state)]) == 0
    doc = json.loads((state.parent / "due_windows.json").read_text(encoding="utf-8"))
    assert doc["windows"] and doc["windows"][0]["key"].startswith("2026-11-27|")


def test_identical_prop_tracker_payload_is_not_reposted():
    props = [{"entryId": "e1", "player": "A", "market": "player_points", "line": 20.5}]
    kw = dict(slate_date="2026-11-27", mode="pretip_delta", props=props, shadow=None, settings=SETTINGS,
              sleep=lambda s: None)
    sess = FakeSession([200, 200])
    a = pts.sync(wave_id="tip_1900", session=sess, generated_at="2026-11-27T23:25:00Z", **kw)
    assert a["status"] == "sent" and len(a["fingerprint"]) == 32
    # later run, other run key, same content: no request
    b = pts.sync(wave_id="tip_1930", session=sess, generated_at="2026-11-27T23:55:00Z",
                 sent_fingerprints={a["fingerprint"]}, **kw)
    assert b == {"status": "skipped", "reason": "unchanged", "fingerprint": a["fingerprint"], "n_props": 1,
                 "n_shadow": 0}
    assert len(sess.calls) == 1
    # a moved line is new content
    c = pts.sync(wave_id="tip_1930", session=sess, sent_fingerprints={a["fingerprint"]},
                 **{**kw, "props": [{**props[0], "line": 21.5}]})
    assert c["status"] == "sent" and c["fingerprint"] != a["fingerprint"] and len(sess.calls) == 2


def test_dispatch_state_keeps_export_fingerprints(tmp_path):
    st = ws.DispatchState(tmp_path / "d.json")
    for i, d in enumerate(["2026-11-24", "2026-11-25", "2026-11-26", "2026-11-27"]):
        st.record_export(d, f"fp{i}")
    st.record_export("2026-11-27", "fp3")
    again = ws.DispatchState(tmp_path / "d.json")
    assert again.export_sent("2026-11-27") == {"fp3"}
    assert sorted(again.export_hashes) == ["2026-11-25", "2026-11-26", "2026-11-27"]
    assert ws.export_log_entry({"status": "skipped", "reason": "unchanged"}, "2026-11-27T23:00:00Z")["attempts"] == 0
