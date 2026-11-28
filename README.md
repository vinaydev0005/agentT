# Trading Signal Agent

Forex-first intraday **signal** agent (crypto later) with built-in self-testing, designed to grow into
an advanced, self-improving bot. Full plan: [docs/PLAN.md](docs/PLAN.md) · what is done and what is
not: [docs/PROGRESS.md](docs/PROGRESS.md) · how to operate it: [docs/RUNBOOK.md](docs/RUNBOOK.md).

> Not financial advice. Most retail intraday traders lose money. This project only sends alerts; it
> never places orders (the config refuses any mode except `signal_only`).

## Status

Phases 0-4 (signal engine) and 6-7 (self-learning layer) are implemented and tested (443 tests, strict
typing, lint clean). Phase 5 (forward test) needs real time and your accounts.
Crypto (8) and order execution (9) are not built; the config refuses any mode except `signal_only`.

**Start here: [docs/RUNBOOK.md](docs/RUNBOOK.md)** (10 steps; most of it then runs by itself).
How it learns: [docs/LEARNING.md](docs/LEARNING.md).

## Quick start (Windows PowerShell; macOS/Linux: `source .venv/bin/activate`)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

tradingagent selftest --config-dir config     # the bot checks itself (exit code 0 = healthy)
tradingagent demo                             # whole pipeline on synthetic data
tradingagent backtest --strategy trend_pullback --synthetic-days 60
tradingagent datacheck                        # test the live data source (Yahoo: no account needed)
tradingagent analyze                          # read the live market now, explain each strategy
tradingagent run                              # live loop; --once for one pass
tradingagent learn                            # weekly learning cycle (scheduled automatically)
tradingagent status ; tradingagent proposals  # or use /status, /proposals in Telegram
pytest ; ruff check . ; mypy                  # tests, lint, strict types
```

## What is inside

```
CandleClosed -> market open? -> data gate -> track open signals -> kill switch -> market filters
  -> strategies (+ higher-timeframe data) -> predictors -> risk chain
  -> store (SQLite) + Telegram alert (live) / store only (shadow) -> execution (no-op)
```

* `fx/` DST-safe market calendar (weekly open/close, rollover, sessions, holidays), pips, sizing
* `indicators/` EMA, RSI, ATR, ADX with Wilder's definitions (cross-checked against plain-Python
  reference implementations and tested for causality)
* `strategies/` `trend_pullback` (1h trend + 15m RSI recovery + ATR stops), `ema_adx`
* `evaluation/` outcome tracker (bid/ask fills, stop-first rule, slippage), metrics
* `backtest/` replay engine (same pipeline as live), walk-forward windows, reports
* `adapters/` OANDA data (read-only), Telegram, SQLite, history loaders, heartbeat, fake clock
* `engine/` candle scheduler and run loop; `wiring.py` builds everything from config
* `guards/` data validator, kill switch (also a file: `data/KILL_SWITCH`); `selftest/` 12 checks
* `learning/` analytics, tuner, ML filter, model registry, proposals, overrides, weekly job
* `engine/commands.py` + `adapters/notify/telegram_commands.py` Telegram remote control

## How quality is enforced

* Unit, property-based, golden-snapshot, contract (data providers, stores), integration, chaos tests
* End-to-end no-look-ahead proofs (single strategy, indicators, and a full backtest)
* `tradingagent selftest` runs at startup and in CI; it fails loudly if the pipeline is sabotaged
* Manual sabotage checks broke the code in 54 places (engine, learning, control, data sources); every break is
  now caught by the test suite
* ruff + `mypy --strict` + pre-commit + GitHub Actions CI

## Next steps

1. Open an OANDA practice account, record a real fixture, run the contract tests (RUNBOOK section 5)
2. Backtest on real free history; stress-test costs; then a 4-8 week shadow forward test
3. Only after that: analytics and tuning (Phase 6), ML filter (Phase 7), crypto (Phase 8)
