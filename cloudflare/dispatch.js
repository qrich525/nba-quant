// Pure helpers for the nba-quant-cron Worker (no Cloudflare globals, so `node --test` can import them).
// The Worker POSTs a GitHub repository_dispatch event; .github/workflows/nba_quant_pipeline.yml
// listens for event_type "nba-quant-cron" and runs the wave scheduler in --mode auto.
// It only POSTs when a run window is open (data/state/due_windows.json on main, written by the
// pipeline), so idle ticks cost one small GitHub contents read instead of an Actions run.

export const WORKER_NAME = "nba-quant-cron";
export const EVENT_TYPE = "nba-quant-cron";
export const AUTO_MODE = "auto";
// Keep in sync with wrangler.toml [triggers].crons (UTC). 15:00-05:59 UTC covers the
// morning grade_clv recap (10 AM ET) and the 12 PM ET morning_slate through the last West
// Coast lineup_close. Every 5 minutes so each 5-minute pretip_delta window (T-35m..T-30m)
// gets a tick inside it.
export const CRONS = ["*/5 15-23,0-5 * * *"];
export const RETRY_DELAYS_MS = [1000, 3000];
export const WINDOWS_PATH = "data/state/due_windows.json";
export const TICK_MIN = 5;              // cron cadence; a tick "owns" the 5 minutes after it
export const REFRESH_UTC_HOUR = 15;     // one dispatch a day regardless (10 AM ET): re-reads the schedule
const REQUIRED = ["GITHUB_PAT", "GITHUB_OWNER", "GITHUB_REPO"];
const NAME_RE = /^[A-Za-z0-9_.-]{1,100}$/;

export function dispatchUrl(owner, repo) {
  if (!NAME_RE.test(String(owner)) || !NAME_RE.test(String(repo))) {
    throw new Error("GITHUB_OWNER / GITHUB_REPO must be plain GitHub names");
  }
  return `https://api.github.com/repos/${owner}/${repo}/dispatches`;
}

export function windowsUrl(owner, repo, ref = "main") {
  return `${dispatchUrl(owner, repo).replace(/\/dispatches$/, "")}/contents/${WINDOWS_PATH}?ref=${encodeURIComponent(ref)}`;
}

export const isoUtc = (when) => new Date(when).toISOString().replace(/\.\d{3}Z$/, "Z");

// repository_dispatch body. client_payload is read by the workflow (mode defaults to auto).
export function cronPayload(scheduledTime, cron = "", extra = {}) {
  return {
    event_type: EVENT_TYPE,
    client_payload: { mode: AUTO_MODE, tick_utc: isoUtc(scheduledTime), cron, source: "cloudflare-cron", ...extra },
  };
}

// Should this tick dispatch? `doc` is due_windows.json (null when it could not be read).
//   * unreadable / missing file          -> dispatch (fail open: the old every-tick behaviour)
//   * file past valid_until              -> dispatch on the top-of-hour tick only (the run rewrites it)
//   * a window open now                  -> dispatch (every_min paces long grade_clv windows)
//   * the daily REFRESH_UTC_HOUR:00 tick -> dispatch (picks up schedule changes)
//   * otherwise                          -> idle, nothing sent
export function decide(doc, nowMs) {
  const now = new Date(nowMs);
  const topOfHour = now.getUTCMinutes() < TICK_MIN;
  if (!doc || typeof doc !== "object" || !Array.isArray(doc.windows)) return { dispatch: true, reason: "no_windows_file" };
  if (!(Date.parse(doc.valid_until) > nowMs)) {
    return topOfHour ? { dispatch: true, reason: "stale_hourly" } : { dispatch: false, reason: "stale_wait" };
  }
  for (const w of doc.windows) {
    const start = Date.parse(w && w.start);
    const end = Date.parse(w && w.end);
    if (!(start <= nowMs && nowMs <= end)) continue;
    const every = Number(w.every_min) || 0;
    if (every > TICK_MIN && Math.floor((nowMs - start) / 60000) % every >= TICK_MIN) continue;
    return { dispatch: true, reason: "window", key: String(w.key || "") };
  }
  if (now.getUTCHours() === REFRESH_UTC_HOUR && topOfHour) return { dispatch: true, reason: "daily_refresh" };
  return { dispatch: false, reason: "idle" };
}

// Read due_windows.json from main through the contents API (fresh, unlike the raw CDN). null on any failure.
export async function fetchWindows(env, fetchImpl = fetch) {
  try {
    const res = await fetchImpl(windowsUrl(env.GITHUB_OWNER, env.GITHUB_REPO), {
      headers: {
        Authorization: `Bearer ${env.GITHUB_PAT}`,
        Accept: "application/vnd.github.raw+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": `${WORKER_NAME}-dispatcher`,
      },
    });
    if (res.status !== 200) {
      log("warn", "windows_unavailable", { status: res.status });
      return null;
    }
    return JSON.parse(await res.text());
  } catch (err) {
    log("warn", "windows_unavailable", { error: redact(String(err && err.message ? err.message : err).slice(0, 200), env.GITHUB_PAT) });
    return null;
  }
}

// The whole tick: decide from the windows file, then dispatch or stay idle. WINDOW_GATE = "false"
// turns the gate off (dispatch every tick, as before).
export async function tick(env, scheduledTime, cron = "", fetchImpl = fetch, sleep = defaultSleep) {
  const gated = String(env.WINDOW_GATE ?? "true").toLowerCase() !== "false";
  const decision = gated ? decide(await fetchWindows(env, fetchImpl), scheduledTime) : { dispatch: true, reason: "gate_off" };
  const context = { cron, scheduled_utc: isoUtc(scheduledTime), reason: decision.reason, ...(decision.key ? { key: decision.key } : {}) };
  if (!decision.dispatch) {
    log("info", "idle_tick", context);
    return { ok: true, dispatched: false, reason: decision.reason };
  }
  const extra = { reason: decision.reason, ...(decision.key ? { key: decision.key } : {}) };
  const r = await dispatch(env, cronPayload(scheduledTime, cron, extra), context, fetchImpl, sleep);
  return { ...r, dispatched: true, reason: decision.reason };
}

export function missingConfig(env) {
  return REQUIRED.filter((k) => !env[k] || String(env[k]).startsWith("CHANGE_ME"));
}

export function requestInit(env, body) {
  return {
    method: "POST",
    headers: {
      Authorization: `Bearer ${env.GITHUB_PAT}`,
      Accept: "application/vnd.github+json",
      "X-GitHub-Api-Version": "2022-11-28",
      "User-Agent": `${WORKER_NAME}-dispatcher`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify(body),
  };
}

// One JSON line per event; never includes the PAT.
export function log(level, event, fields = {}) {
  const line = JSON.stringify({ level, event, worker: WORKER_NAME, ...fields });
  if (level === "error") console.error(line);
  else if (level === "warn") console.warn(line);
  else console.log(line);
}

const defaultSleep = (ms) => new Promise((r) => setTimeout(r, ms));

function redact(text, secret) {
  const s = String(text ?? "");
  return secret && String(secret).length >= 4 ? s.split(String(secret)).join("***") : s;
}

// POST the event; retries network errors, 429 and 5xx. Returns { ok, status, attempts, dryRun? }.
// Throws on a final failure so the cron invocation is marked failed in the Cloudflare dashboard.
export async function dispatch(env, body, context = {}, fetchImpl = fetch, sleep = defaultSleep) {
  const missing = missingConfig(env);
  if (missing.length) {
    log("error", "config_missing", { ...context, missing });
    throw new Error(`missing Worker config: ${missing.join(", ")}`);
  }
  const url = dispatchUrl(env.GITHUB_OWNER, env.GITHUB_REPO);
  if (String(env.DISPATCH_DRY_RUN).toLowerCase() === "true") {
    log("info", "dispatch_dry_run", { ...context, url, body });
    return { ok: true, status: 0, attempts: 0, dryRun: true };
  }
  for (let attempt = 1; ; attempt++) {
    let status = 0;
    let detail = "";
    try {
      const res = await fetchImpl(url, requestInit(env, body));
      status = res.status;
      if (status >= 200 && status < 300) {
        log("info", "dispatched", { ...context, event_type: body.event_type, status, attempt });
        return { ok: true, status, attempts: attempt };
      }
      detail = redact((await res.text()).slice(0, 500), env.GITHUB_PAT);
    } catch (err) {
      detail = redact(String(err && err.message ? err.message : err).slice(0, 500), env.GITHUB_PAT);
    }
    const retryable = status === 0 || status === 429 || status >= 500;
    const fields = { ...context, event_type: body.event_type, status, attempt, detail };
    if (!retryable || attempt > RETRY_DELAYS_MS.length) {
      log("error", "dispatch_failed", fields);
      throw new Error(`repository_dispatch failed: HTTP ${status} ${detail}`);
    }
    log("warn", "dispatch_retry", fields);
    await sleep(RETRY_DELAYS_MS[attempt - 1]);
  }
}
