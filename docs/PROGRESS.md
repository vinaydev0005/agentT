# Build progress vs. the plan

| Phase | Plan | Status |
|-------|------|--------|
| 1 Build hardening | pandas fix, dependency pins, `.env` loader, masked logging, the freshness gate | DONE |
| 2 Data layer | the 17-pair universe, the provider chain, the 15m/1h archive, the seed and the merge, the Dukascopy downloader | DONE |
| 3 Signals and risk | the `/live` command, the four dead risk limits, the sizing, the message format, the daily digest | DONE |
| 4 Learning on the clock | the daily L1 cycle, the weekly L2/L3 cycle, the idempotency markers, the approval round-trip, the bounded run | DONE |
| 5 Deployment | worker.yml, watchdog.yml, bootstrap.yml, the healthchecks.io heartbeat | DONE (never exercised on a real repo) |
| 6 Docs | README, RUNBOOK, PROGRESS, PLAN, LEARNING | DONE |

## What has NOT been verified (honest list)

* The GitHub Actions deployment has **not** been exercised on a real repo yet — the worker chain,
  the watchdog repair, and the state handover across handovers all need a live push to confirm.
* The Yahoo and Twelve Data adapters follow the documented/observed formats but were never run
  against the live services (no internet access to them here). Run `tradingagent datacheck` first.
* No live OANDA/Telegram call was made; adapters are tested with fakes and a local HTTP server.
* History parsers follow the documented formats but were tested only on synthetic samples.
* Strategies, tuner and ML filter were exercised on synthetic random-walk data: that proves the
  machinery and the safeguards, not that any edge exists on real markets.
* Windows task scripts are untested on real Windows (the laptop path is optional; the agent runs on
  GitHub Actions).
* Normal-approximation statistics are guard rails, not proof.

## Deferred roadmap (not started)

* **Crypto:** not started. The config refuses any mode except `signal_only`.
* **Order execution:** not started on purpose — the config refuses any mode except `signal_only`,
  and nothing in this project ever places an order.

Real test count: **607 tests pass** (`pytest tests -q`). `mypy --strict` passes, `ruff` line length
is 100, `pytest` lives under `tests/`.
