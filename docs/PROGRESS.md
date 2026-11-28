# Build progress vs. the plan

| Phase | Plan | Status |
|-------|------|--------|
| 0 Foundation | ports, events, orchestrator, selftest, CI | DONE |
| 1 Data layer | FX calendar, history loaders, resampler, archive, validator, OANDA read-only provider, filters | DONE |
| 2 Strategies | indicators, pips/sizing, `trend_pullback`, `ema_adx` | DONE (no demonstrated edge) |
| 3 Backtester | replay engine, bid/ask fills, slippage, metrics, walk-forward windows | DONE |
| 4 Live engine | outcome tracking, SQLite, Telegram alerts + commands, scheduler, heartbeat, hot reload | DONE (never run on a live feed here) |
| Live data sources | Yahoo (no account), Twelve Data (free key), OANDA; pacing/budgets, cache, automatic fallback, assumed spread, `datacheck` and `analyze` | DONE (tested against fakes of each documented format; never called live from here) |
| 5 Forward test | 4-8 weeks of shadow signals | YOUR TURN: needs real time (RUNBOOK steps 3-7) |
| 6 Analytics + tuning | segment analytics with auto demote/block/restore, champion/challenger tuner with 7 gates, proposals + approval | DONE (tested on synthetic data and fakes) |
| 7 ML filter | features, logistic model, purged walk-forward training with gates, registry, shadow -> proposal -> active, drift/health monitor | DONE (tested on synthetic data and fakes) |
| 8 Crypto | ccxt/exchange provider | NOT STARTED |
| 9 Paper/live execution | brokers | NOT STARTED on purpose: config refuses any mode except `signal_only` |

## What has NOT been verified (honest list)
* The Yahoo and Twelve Data adapters follow the documented/observed formats but were never run
  against the live services (no internet access to them here). Run `tradingagent datacheck` first.
* No live OANDA/Telegram call was made; adapters are tested with fakes and a local HTTP server.
* History parsers follow the documented formats but were tested only on synthetic samples.
* Strategies, tuner and ML filter were exercised on synthetic random-walk data: that proves the
  machinery and the safeguards, not that any edge exists on real markets.
* Windows task scripts are untested on real Windows.
* Normal-approximation statistics are guard rails, not proof.
