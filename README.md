# Trading Signal Agent

Forex-first intraday **signal** agent (crypto later) with built-in self-testing, designed to grow into
an advanced, self-improving bot. Full plan: [docs/PLAN.md](docs/PLAN.md) · what is done and what is
not: [docs/PROGRESS.md](docs/PROGRESS.md) · how to operate it: [docs/RUNBOOK.md](docs/RUNBOOK.md).

> Not financial advice. Most retail intraday traders lose money. This project only sends alerts; it
> never places orders (the config refuses any mode except `signal_only`).

## Status

Phases 0-4 (signal engine) and 6-7 (self-learning layer) are implemented and tested (607 tests, strict
typing, lint clean). Phase 5 (forward test) needs real time and your accounts.
**Phase 5 deployment** — the 24×7 GitHub Actions worker chain (`worker.yml`, `watchdog.yml`,
`bootstrap.yml`) — has **not** been exercised on a real repo yet.
Crypto (8) and order execution (9) are not built; the config refuses any mode except `signal_only`.

**Start here: [docs/RUNBOOK.md](docs/RUNBOOK.md)** (the zero-cost 24/7 GitHub Actions setup, plus an
optional local/laptop path). How it learns: [docs/LEARNING.md](docs/LEARNING.md).

## How it runs 24/7

The agent runs on **GitHub Actions** in a self-dispatching chain: the `24x7 Signal Worker` runs the
trading loop for ~340 minutes, then a `handoff` job dispatches the next run. The chain never waits on
a cron — it dispatches itself. The `Worker Watchdog` runs every 6 minutes and restarts the chain only
if it broke (a failed handoff), so it is the repair crew, not the engine. A `Bootstrap Archive`
workflow does a one-off deep-history download. Your laptop does **not** have to stay on; the repo must
be public for the free Actions minutes. The worker pings healthchecks.io every 300 s so you get a real
alert if the chain dies.

## Quick start (fastest path: GitHub Actions)

1. Create a **public** GitHub repo and push `main` (public repos get free Actions minutes).
2. Add the three required GitHub Secrets (never put secret values in a command line):
   * `TELEGRAM_BOT_TOKEN` — from @BotFather
   * `TELEGRAM_CHAT_ID` — your chat id (read it from `getUpdates`)
   * `ACCOUNT_EQUITY` — your account balance in the account currency (example: `100`)
   Optional: `TELEGRAM_ADMIN_CHAT_ID`, `TWELVEDATA_API_KEY`, `OANDA_API_KEY`, `HEALTHCHECK_URL`.
3. (Optional) Set up healthchecks.io: turn the "IP address changed" alert **off** (every handover
   comes from a different runner IP) and set the grace period to ~15 minutes; give the worker its URL
   as `HEALTHCHECK_URL`.
4. Run the **Bootstrap Archive** workflow once (`download-history`, default EUR_USD / 365 days) to
   pre-seed the candle archive.
5. Run the **24x7 Signal Worker** workflow — it seeds the archive, starts trading in shadow, and
   self-dispatches every ~6 hours.
6. Send `/status` in Telegram to confirm the agent is alive.

Still want to iterate locally? [Install](#local-install) and run:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

tradingagent selftest --config-dir config     # the bot checks itself (exit code 0 = healthy)
tradingagent demo                             # whole pipeline on synthetic data
tradingagent backtest --strategy trend_pullback --synthetic-days 60
tradingagent datacheck                        # test the live data source (Yahoo: no account needed)
tradingagent analyze                          # read the live market now, explain each strategy
tradingagent run --once                       # one pass over due candles
tradingagent status ; tradingagent proposals  # or use /status, /proposals in Telegram
pytest ; ruff check . ; mypy --strict         # tests, lint, strict types
```

## Local install (optional — for development)

<details>
<summary>Windows PowerShell; macOS/Linux: `source .venv/bin/activate`</summary>

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```
</details>

The local path is still the way to iterate; it is not required to run the agent 24/7.

## Commands

Verify each against `python -m tradingagent <cmd> --help` before documenting it.

| Command | What it does |
|---------|--------------|
| `tradingagent selftest [--config-dir DIR]` | built-in health check (runs at worker startup) |
| `tradingagent demo` | run the pipeline on built-in synthetic data (no network) |
| `tradingagent backtest ...` | replay history through the real pipeline |
| `tradingagent run --max-minutes 340` | bounded worker run (the CLI the GitHub Actions worker calls) |
| `tradingagent run --once` | one pass over due candles and exit |
| `tradingagent seed --min-days 45` | seed and merge the candle archive (idempotent) |
| `tradingagent download-history --symbol EUR_USD --days 365` | one-off deep 15m history download (Dukascopy) |
| `tradingagent learn [--skip-tuning] [--skip-ml]` | run the learning cycle |
| `tradingagent status` / `proposals` | same controls as Telegram (`/status`, `/proposals`) |
| `tradingagent approve ID` / `reject ID` | approve or reject a pending learning proposal |
| `tradingagent datacheck [--provider NAME]` | test the live data source |
| `tradingagent analyze [--symbol EUR_USD]` | read the live market now and explain each strategy |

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

## Key facts

* **17 pairs** across two tiers (EUR_USD, GBP_USD, USD_JPY, AUD_USD, USD_CAD, USD_CHF in Tier A;
  NZD_USD, EUR_GBP, EUR_JPY, GBP_JPY, AUD_JPY, EUR_CHF, GBP_CHF, AUD_CHF, NZD_JPY, USD_SEK,
  USD_NOK in Tier B).
* **15m and 1h** timeframes only; the 1h file is always the resampling of the 15m file, so the
  two timeframes cannot drift.
* **Account currency** configurable (`account_currency` in `config/risk.yaml`); position sizing is
  computed from `ACCOUNT_EQUITY` — keep that secret up to date.
* **Signal-only**: nothing places an order. L1 only demotes/blocks/restores; L2/L3 only propose;
  a proposal never changes live trading without your `/approve <id>`.
* Secrets come from environment variables/GitHub Secrets, are masked in logs (`mask_secrets`,
  `_SENSITIVE_KEYS`), and never leak between tests or the global process environment.

## Next steps

1. Backtest on real free history; stress-test costs; then a 4-8 week shadow forward test.
2. Only after that: flip a strategy to live alerts with `/live on <strategy>`.

See the full operation guide: [docs/RUNBOOK.md](docs/RUNBOOK.md).

## Honest limits

* The strategies were exercised on synthetic random-walk data: that proves the machinery, not that
  any edge exists.
* Nothing guarantees profit. Not financial advice.
