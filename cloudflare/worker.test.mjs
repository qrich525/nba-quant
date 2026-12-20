// node --test cloudflare/   (runs offline: fetch is faked, nothing reaches GitHub)
import { test } from "node:test";
import assert from "node:assert/strict";
import { CRONS, EVENT_TYPE, cronPayload, dispatch, dispatchUrl, requestInit } from "./dispatch.js";
import worker from "./worker.js";

const ENV = { GITHUB_PAT: "unit-test-pat", GITHUB_OWNER: "someone", GITHUB_REPO: "nba-quant" };
const noSleep = async () => {};

function fakeFetch(statuses) {
  const calls = [];
  const fn = async (url, init) => {
    calls.push({ url, init });
    const status = statuses[Math.min(calls.length - 1, statuses.length - 1)];
    return { status, text: async () => `status ${status} for unit-test-pat` };
  };
  fn.calls = calls;
  return fn;
}

test("payload is a repository_dispatch event in auto mode", () => {
  const b = cronPayload(Date.UTC(2026, 10, 27, 23, 20, 0), CRONS[0]);
  assert.equal(b.event_type, EVENT_TYPE);
  assert.equal(b.event_type, "nba-quant-cron");
  assert.deepEqual(b.client_payload, { mode: "auto", tick_utc: "2026-11-27T23:20:00Z", cron: CRONS[0],
                                       source: "cloudflare-cron" });
  assert.equal(dispatchUrl("someone", "nba-quant"), "https://api.github.com/repos/someone/nba-quant/dispatches");
  assert.throws(() => dispatchUrl("bad/owner", "x"));
  const init = requestInit(ENV, b);
  assert.equal(init.method, "POST");
  assert.equal(init.headers.Authorization, "Bearer unit-test-pat");
  assert.deepEqual(JSON.parse(init.body), b);
});

test("retries 5xx then succeeds on 204", async () => {
  const f = fakeFetch([502, 204]);
  const r = await dispatch(ENV, cronPayload(0), {}, f, noSleep);
  assert.deepEqual([r.ok, r.status, r.attempts], [true, 204, 2]);
});

test("4xx fails fast with the PAT redacted", async () => {
  const f = fakeFetch([401]);
  await assert.rejects(dispatch(ENV, cronPayload(0), {}, f, noSleep), (e) => !e.message.includes("unit-test-pat"));
  assert.equal(f.calls.length, 1);
});

test("missing config and dry run never call fetch", async () => {
  const f = fakeFetch([204]);
  await assert.rejects(dispatch({ ...ENV, GITHUB_PAT: "" }, cronPayload(0), {}, f, noSleep));
  const r = await dispatch({ ...ENV, DISPATCH_DRY_RUN: "true" }, cronPayload(0), {}, f, noSleep);
  assert.equal(r.dryRun, true);
  assert.equal(f.calls.length, 0);
});

test("cron ticks every 5 minutes so each 5-minute pretip_delta window gets one", () => {
  assert.deepEqual(CRONS, ["*/5 15-23,0-5 * * *"]);
  assert.equal(cronPayload(Date.UTC(2026, 11, 12, 23, 25, 45), CRONS[0]).client_payload.tick_utc, "2026-12-12T23:25:45Z");
});

test("worker exposes scheduled + fetch handlers", () => {
  assert.equal(typeof worker.scheduled, "function");
  assert.equal(typeof worker.fetch, "function");
});

// ---- due_windows.json gate --------------------------------------------------------------
import { decide, tick, windowsUrl } from "./dispatch.js";

const at = (h, m, day = 20) => Date.UTC(2026, 11, day, h, m, 0);
const DOC = {
  version: 1,
  valid_until: "2026-12-21T15:30:00Z",
  windows: [
    { key: "2026-12-20|tip_1900|pretip_delta", mode: "pretip_delta", start: "2026-12-20T23:25:00Z", end: "2026-12-20T23:40:00Z" },
    { key: "2026-12-19|wave_2200|grade_clv", mode: "grade_clv", start: "2026-12-20T06:30:00Z", end: "2026-12-21T00:30:00Z", every_min: 15 },
  ],
};

test("decide: open window dispatches, idle tick does not", () => {
  assert.deepEqual(decide(DOC, at(23, 30)), { dispatch: true, reason: "window", key: "2026-12-20|tip_1900|pretip_delta" });
  assert.equal(decide({ ...DOC, windows: [DOC.windows[0]] }, at(22, 10)).dispatch, false);
  assert.equal(decide({ ...DOC, windows: [DOC.windows[0]] }, at(22, 10)).reason, "idle");
});

test("decide: grade_clv windows are paced by every_min", () => {
  const g = { ...DOC, windows: [DOC.windows[1]] };
  assert.equal(decide(g, at(16, 30)).dispatch, true);   // 600 min after start: 600 % 15 = 0
  assert.equal(decide(g, at(16, 35)).dispatch, false);  // 605 % 15 = 5
  assert.equal(decide(g, at(16, 45)).dispatch, true);
});

test("decide: daily refresh, stale file and missing file", () => {
  const empty = { ...DOC, windows: [] };
  assert.equal(decide(empty, at(15, 0)).reason, "daily_refresh");
  assert.equal(decide(empty, at(15, 5)).dispatch, false);
  const stale = { ...empty, valid_until: "2026-12-20T15:30:00Z" };
  assert.deepEqual(decide(stale, at(18, 0)), { dispatch: true, reason: "stale_hourly" });
  assert.equal(decide(stale, at(18, 20)).dispatch, false);
  assert.equal(decide(null, at(18, 20)).reason, "no_windows_file");
  assert.equal(decide({ nope: 1 }, at(18, 20)).dispatch, true);
});

test("tick: idle reads the windows file and never POSTs", async () => {
  const calls = [];
  const f = async (url, init) => {
    calls.push({ url, method: init.method || "GET" });
    if (url.includes("/contents/")) return { status: 200, text: async () => JSON.stringify({ ...DOC, windows: [DOC.windows[0]] }) };
    return { status: 204, text: async () => "" };
  };
  const idle = await tick(ENV, at(22, 10), CRONS[0], f, noSleep);
  assert.deepEqual([idle.dispatched, idle.reason], [false, "idle"]);
  assert.deepEqual(calls.map((c) => c.method), ["GET"]);
  assert.equal(calls[0].url, windowsUrl("someone", "nba-quant"));
  assert.equal(calls[0].url, "https://api.github.com/repos/someone/nba-quant/contents/data/state/due_windows.json?ref=main");
  const busy = await tick(ENV, at(23, 30), CRONS[0], f, noSleep);
  assert.deepEqual([busy.dispatched, busy.reason, busy.status], [true, "window", 204]);
  assert.deepEqual(calls.map((c) => c.method), ["GET", "GET", "POST"]);
});

test("tick: unreadable file fails open; WINDOW_GATE=false skips the read", async () => {
  const f = fakeFetch([404, 204]);
  const r = await tick(ENV, at(22, 10), CRONS[0], f, noSleep);
  assert.deepEqual([r.dispatched, r.reason], [true, "no_windows_file"]);
  const g = fakeFetch([204]);
  const r2 = await tick({ ...ENV, WINDOW_GATE: "false" }, at(22, 10), CRONS[0], g, noSleep);
  assert.deepEqual([r2.dispatched, r2.reason, g.calls.length], [true, "gate_off", 1]);
  assert.equal(JSON.parse(g.calls[0].init.body).client_payload.reason, "gate_off");
});
