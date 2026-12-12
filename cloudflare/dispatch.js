// Pure helpers for the nba-quant-cron Worker (no Cloudflare globals, so `node --test` can import them).
// The Worker POSTs a GitHub repository_dispatch event; .github/workflows/nba_quant_pipeline.yml
// listens for event_type "nba-quant-cron" and runs the wave scheduler in --mode auto.

export const WORKER_NAME = "nba-quant-cron";
export const EVENT_TYPE = "nba-quant-cron";
export const AUTO_MODE = "auto";
// Keep in sync with wrangler.toml [triggers].crons (UTC). 15:00-05:59 UTC covers the
// morning grade_clv recap (10 AM ET) and the 12 PM ET morning_slate through the last West
// Coast lineup_close. Every 5 minutes so each 5-minute pretip_delta window (T-35m..T-30m)
// gets a tick inside it.
export const CRONS = ["*/5 15-23,0-5 * * *"];
export const RETRY_DELAYS_MS = [1000, 3000];
const REQUIRED = ["GITHUB_PAT", "GITHUB_OWNER", "GITHUB_REPO"];
const NAME_RE = /^[A-Za-z0-9_.-]{1,100}$/;

export function dispatchUrl(owner, repo) {
  if (!NAME_RE.test(String(owner)) || !NAME_RE.test(String(repo))) {
    throw new Error("GITHUB_OWNER / GITHUB_REPO must be plain GitHub names");
  }
  return `https://api.github.com/repos/${owner}/${repo}/dispatches`;
}

export const isoUtc = (when) => new Date(when).toISOString().replace(/\.\d{3}Z$/, "Z");

// repository_dispatch body. client_payload is read by the workflow (mode defaults to auto).
export function cronPayload(scheduledTime, cron = "") {
  return {
    event_type: EVENT_TYPE,
    client_payload: { mode: AUTO_MODE, tick_utc: isoUtc(scheduledTime), cron, source: "cloudflare-cron" },
  };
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
