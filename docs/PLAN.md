# Trading Signal Agent — accurate project index

## What this project is

A forex-first intraday **signal** agent that runs 24×7 on GitHub Actions (your laptop does not have to
stay on), analyses the real market from free data sources, sends BUY/SELL signals to Telegram, and
self-learns through a daily analytics cycle and a weekly tuning/ML cycle — all behind a human approval
gate.

**Governing rule: signal-only.** Nothing in this project ever places an order. There is no broker
connection and no path to one. `build_live` rejects any `settings.mode` other than `signal_only`, and
that refusal is permanent. The learning layer only measures, demotes, and proposes; a proposal never
changes live trading without a human `/approve <id>`.

## Authoritative documents

* **Design spec:** `docs/superpowers/specs/2026-11-28-24x7-signal-agent-design.md` — the design of
  record (§4 the lifecycle, §5 the data layer, §8 the learning layer, §9 the workflows).
* **Implementation plan:** `docs/superpowers/plans/2026-11-29-24x7-signal-agent.md` — the six-phase
  build (build hardening → data layer → signals & risk → learning on the clock → deployment → docs).

The original phase-0-9 build plan from the initial import is preserved in the repository history
(commit `ef2039e` and its ancestors). It describes the laptop-first, Windows-scheduled-tasks
deployment model; this index describes the GitHub Actions deployment that replaced it.

## Phase table

| Phase | Plan | Status |
|-------|------|--------|
| 1 Build hardening | pandas fix, dependency pins, `.env` loader, masked logging, the freshness gate | DONE |
| 2 Data layer | the 17-pair universe, the provider chain, the 15m/1h archive, the seed and the merge, the Dukascopy downloader | DONE |
| 3 Signals and risk | the `/live` command, the four dead risk limits, the sizing, the message format, the daily digest | DONE |
| 4 Learning on the clock | the daily L1 cycle, the weekly L2/L3 cycle, the idempotency markers, the approval round-trip, the bounded run | DONE |
| 5 Deployment | worker.yml, watchdog.yml, bootstrap.yml, the healthchecks.io heartbeat | DONE (never exercised on a real repo) |
| 6 Docs | README, RUNBOOK, PROGRESS, PLAN, LEARNING | DONE |

## Deferred roadmap (not started)

* **Crypto:** not started. `ccxt` exchange provider (Phase 8 in the original plan).
* **Order execution:** not started on purpose — the config refuses any mode except `signal_only`.

## Explicitly out of scope

* Portfolio management or position tracking for the user.
* The agent inventing a trading edge — the learning layer tunes parameters inside declared bounds
  and retires what loses; it cannot invent an edge.
* Any broker connection, order placement, or withdrawal capability (permanently refused by
  `signal_only`).

## Where to find what

* Quick start: [`README.md`](README.md)
* Operations (GitHub Actions setup, chain, troubleshooting): [`docs/RUNBOOK.md`](docs/RUNBOOK.md)
* The learning layer (L1 daily, L2/L3 weekly, idempotency markers, approval gate):
  [`docs/LEARNING.md`](docs/LEARNING.md)
* Build progress and the honest "not verified" list: [`docs/PROGRESS.md`](docs/PROGRESS.md)
* Design spec and implementation plan: `docs/superpowers/specs/` and `docs/superpowers/plans/`
