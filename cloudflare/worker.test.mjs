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
