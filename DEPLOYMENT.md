# NBA Quant: deployment cutover checklist

Three pieces run the engine in the cloud:

| Piece | File | Role |
|---|---|---|
| GitHub Actions | `.github/workflows/nba_quant_pipeline.yml` | pytest gate, wave scheduler, Telegram alerts, state commit, Pages deploy |
| Cloudflare Worker | `cloudflare/worker.js`, `cloudflare/dispatch.js`, `cloudflare/wrangler.toml` | ticks every 5 min (15:00-05:59 UTC); sends `repository_dispatch` `nba-quant-cron` only inside an open run window from `data/state/due_windows.json` |
| Cloudflare Pages | project `nba-quant` | serves `dist/index.html` at https://nba-quant.pages.dev |

No credential lives in the repo. Everything below is set in GitHub or Cloudflare.

## 1. Push the repo

```bash
git remote add origin https://github.com/<your-user>/nba-quant.git
git push -u origin main
```

If the repo is under a different owner than `qrich525`, change `GITHUB_OWNER` in
`cloudflare/wrangler.toml`. A **public** repo gets unlimited Actions minutes; a private one
uses about 1 min per idle tick (~180 ticks/day), far more than the 2,000 free minutes a month.

## 2. GitHub repository secrets

Settings → Secrets and variables → Actions → New repository secret:

| Secret | Value |
|---|---|
| `ODDS_API_KEY` | The Odds API v4 key |
| `TELEGRAM_BOT_TOKEN` | token from @BotFather (`123456789:AA...`) |
| `TELEGRAM_CHAT_ID` | chat / channel id the bot posts to (send the bot a message, then read `getUpdates`) |
| `CLOUDFLARE_API_TOKEN` | API token with **Account → Cloudflare Pages → Edit** |
| `CLOUDFLARE_ACCOUNT_ID` | Cloudflare dashboard → Workers & Pages → Account ID |
| `PROP_TRACKER_URL` | optional: Prop Tracker base URL (runs POST to `<url>/api/quant/ingest`) |
| `PROP_TRACKER_SECRET` | optional: shared secret sent as `Authorization: Bearer <secret>` |

Settings → Actions → General → Workflow permissions: **Read and write** (the job commits
`data/ledger/` and `data/state/dispatched_runs.json` back to `main` with `[skip ci]`).

Missing Telegram secrets do not fail a run: alerts are logged as `disabled`. Missing
Cloudflare secrets skip the deploy step. Missing Prop Tracker secrets skip the webhook export.

## 3. Cloudflare Pages project

```bash
npx wrangler@4 login
npx wrangler@4 pages project create nba-quant --production-branch=main
```

## 4. Cloudflare Worker cron (`nba-quant-cron`)

Create a fine-grained GitHub PAT: only this repo, **Contents: Read and write** (needed for
`POST /repos/{owner}/{repo}/dispatches`), with an expiry you will remember to rotate.

```bash
cd cloudflare
npx wrangler@4 secret put GITHUB_PAT
npx wrangler@4 deploy
npx wrangler@4 tail nba-quant-cron
```

First deploy smoke test: set `DISPATCH_DRY_RUN = "true"` in `wrangler.toml`, deploy, and the
tail shows `dispatch_dry_run` lines with the exact body; set it back to `"false"` and redeploy.
Log events: `idle_tick` (no window open: nothing sent), `windows_unavailable`, `dispatched`, `dispatch_retry` (429 / 5xx / network, 2 retries), `dispatch_failed`,
`config_missing`. A failed dispatch also marks the cron invocation failed in the dashboard.

## 5. First runs (Actions tab → nba_quant_pipeline → Run workflow)

1. `mode = grade_clv`, `dry_run_alerts = true`: warms the cache (ESPN game-log backfill and
   model fit, up to ~1 h the first time) and shows the recap payload as a run artifact.
2. On a game day, `mode = auto`, `dry_run_alerts = true` inside a wave window
   (T-45 to T-30 min): check the `dry-run-alerts-<run id>` artifact.
3. Turn on the Worker (step 4). From then on every tick is `--mode auto`.

## 6. Verify locally before pushing

```bash
python -m pytest -v
python -m nba_quant.secrets_check
python -m nba_quant.pipeline.wave_scheduler --date 2026-11-27 --mode morning_slate --mock-odds data/raw/fixtures/2026-11-27 --fixtures data/raw/fixtures/2026-11-27 --dry-run-alerts
```

`node --test cloudflare/worker.test.mjs` runs the Worker tests (CI runs them too).

### Window gate (free-tier)

Each tick the Worker reads `data/state/due_windows.json` from `main` (one GitHub contents GET with
the same PAT) and dispatches only when a not-yet-run `morning_slate` / `afternoon_refresh` / `pretip_delta` /
`lineup_close` / `grade_clv` window is open (grade_clv windows are paged every 15 minutes).
It also dispatches once a day at 15:00 UTC to re-read the schedule, hourly while the file is
past its `valid_until`, and on every tick when the file can't be read (fail open). The
pipeline rewrites the file after every run (`wave_scheduler --write-windows`) and commits it
only when the window list changed. `WINDOW_GATE = "false"` in `wrangler.toml` restores the old
dispatch-every-tick behaviour. Changes to `worker.js` / `dispatch.js` / `wrangler.toml` need
`npx wrangler@4 deploy`; deploy after the workflow change is on `main` (until then the file is
missing and the Worker simply fails open).

## How a tick flows

1. The Worker POSTs `{"event_type": "nba-quant-cron", "client_payload": {"mode": "auto", ...}}`.
2. Actions restores the cache, then `wave_scheduler --check-only` reads only the ESPN
   schedule (today and yesterday) and `dispatched_runs.json`. Nothing due: the job ends there.
3. Something due: `pytest -v` must pass, ESPN logs refresh incrementally, and the scheduler
   runs the 3-stage daily flow:
   * `morning_slate` once per date (from 12:00 PM ET, or 2 h before an earlier first tip, until
     the first cluster's T-35m): every game and prop market in one Odds API batch, Monte Carlo +
     hybrid scoring, the full-day dashboard and Prop Tracker ingest. Nothing is logged to the
     ledgers; its 5.0/5 Core and DIAMOND 80+ picks go to `data/state/morning_slate.json`.
   * `afternoon_refresh` once per date (4:00-5:30 PM ET): fresh odds, injuries and scores for the
     games at least an hour from tip, re-pushed to Prop Tracker. Display only: no ledger entries,
     no Telegram, dashboard picks unchanged. A booked pick always stays on Prop Tracker's slate list:
     at the new price while it still has an edge at its line, otherwise as it was booked, with a
     `BOOKED ...` note saying what changed (`pretip_delta` does the same). Skipped (0 credits) when
     `morning_slate` ran < 90 min ago or its Prop Tracker export failed.
   * `pretip_delta` per tip cluster (T-35m..T-30m, still due until T-20m): odds, injuries and
     lineups for that cluster's games only; stakes logged to the ledger; its games re-pushed to
     Prop Tracker and merged into the dashboard.
   * `lineup_close` per tip cluster (T-20m..T-10m, still due until T-1m): official starters
     (cdn.nba.com box score, ESPN summary; 0 Odds API credits) re-run the role tiers saved by
     `pretip_delta` in `data/state/lineup_roles.json`, then the final pre-tipoff odds snapshot
     sets the true close (`clv_pct` / `clv_prob`). It replaces `closing_snapshot` + `tipoff_close`.
   * `grade_clv` per wave (3 h after its last tip, or the next morning).
   The legacy `full_slate` / `closing_snapshot` / `tipoff_close` modes still run when asked for
   by name, never from `--mode auto`.
4. Telegram: one `morning_slate` summary per date; a `pretip_delta` alert only for newly
   surfaced qualifying picks (5.0/5 Core or DIAMOND 80+) or OUT / DEMOTED downgrades of morning
   picks; a short `role_update` only when a staked or DIAMOND (80+) player's role tier changed at
   `lineup_close`; and one `grade_clv` daily recap when the date's last wave is graded. Each `(date, wave_id, mode)` alert is sent at most once (the
   `alerts` section of `dispatched_runs.json`); a failed send is retried on the next tick.
5. Ledger and dispatch state are committed to `main`; `dist/` is deployed to Pages.
