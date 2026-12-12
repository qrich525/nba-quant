// nba-quant-cron: Cloudflare Worker heartbeat for the NBA Quant GitHub Actions pipeline.
// Every 5 minutes in NBA game windows (wrangler.toml [triggers]) it sends a GitHub
// repository_dispatch event (event_type "nba-quant-cron"); the workflow runs
// `wave_scheduler --mode auto`, which only does work (and spends Odds API credits) when a
// morning_slate / pretip_delta / lineup_close / grade_clv window is open and not yet dispatched.
// Secret: GITHUB_PAT (wrangler secret put GITHUB_PAT). Setup: ../DEPLOYMENT.md
import { WORKER_NAME, cronPayload, dispatch, log, missingConfig } from "./dispatch.js";

const json = (status, obj) =>
  new Response(JSON.stringify(obj), { status, headers: { "Content-Type": "application/json" } });

export default {
  async scheduled(controller, env, ctx) {
    const body = cronPayload(controller.scheduledTime, controller.cron);
    const context = { cron: controller.cron, scheduled_utc: body.client_payload.tick_utc };
    try {
      await dispatch(env, body, context);
    } catch (err) {
      log("error", "scheduled_failed", { ...context, error: String(err.message || err).slice(0, 300) });
      throw err;
    }
  },

  // Status only: never dispatches over HTTP (workers_dev is off by default anyway).
  async fetch(request, env) {
    const url = new URL(request.url);
    if (request.method === "GET" && (url.pathname === "/" || url.pathname === "/health")) {
      const missing = missingConfig(env);
      return json(missing.length ? 503 : 200, { worker: WORKER_NAME, ok: !missing.length, missing });
    }
    return json(404, { error: "not found" });
  },
};
