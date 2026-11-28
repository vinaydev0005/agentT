# Design — 24×7 self-learning forex signal agent

**Date:** 2026-11-28
**Status:** approved section-by-section
**Repo:** `F:\Trading Bot\trading-agent FCC` (package `tradingagent`)

---

## 1. What we are building

A forex **signal** agent that:

- runs **24×7** without the user's laptop being on,
- analyses the **real market** and sends actionable call signals to Telegram,
- is **self-learning** (three guarded levels), and
- costs **₹0**.

The project is signal-only **by design**: `build_live` rejects any `settings.mode` other than
`signal_only` (wiring.py:182), and that refusal is permanent. The user takes every trade by hand.

### 1.1 Goals and non-goals

| Goal | Non-goal |
|---|---|
| Continuous operation on free infrastructure | Any kind of order execution or broker connection |
| Signals the user can act on, with size and risk | Portfolio management or position tracking for the user |
| The agent improves within declared bounds | The agent inventing a trading edge |
| Zero rupees, no card on file | Zero-config operation for optional paid-API-quality data (keys optional) |

### 1.2 Decisions taken during design

| Question | Decision |
|---|---|
| Hosting | GitHub Actions, self-dispatching worker (§3) — *user-chosen, public repo* |
| Go-live | Shadow first, flip with one command `/live` (§6) — *user-chosen* |
| History | Download 1+ year of M1 history (Dukascopy ticks) and **keep 15m on disk only** — the 1h is resampled from it — *user-chosen* |
| Universe | EUR/USD, GBP/USD, USD/JPY, AUD/USD **and other popular pairs** → 17 pairs, tiered (§5.2) |
| Account currency | `account_currency` in config (USD or INR) — *user-chosen* |
| Account equity | `ACCOUNT_EQUITY` GitHub Secret, fallback 100 (user's starting balance) — *user-chosen* |
| Live trading | Never. `signal_only` is permanent. |

---

## 2. Current state, verified

Facts established by inspection and by live probes, not assumed:

| Finding | Evidence |
|---|---|
| `pandas>=2.0` is unbounded → resolves to pandas 3.1.1; `Pandas4Warning` subclasses `DeprecationWarning`, so `filterwarnings = ["error::DeprecationWarning:tradingagent.*"]` makes the **suite fail at collection** | `pyproject.toml`; probe confirmed the MRO and that `idx.weekday` warns while `idx.day_of_week` does not |
| The deprecated accessor is `calendar.py:56` (`ny.weekday`, array form). `calendar.py:44` (`ny.weekday()`, scalar `Timestamp` method) is **not** deprecated | source + probe |
| **Both** strategies are `enabled: false, mode: "off"` → the bot currently emits nothing | `config/strategies.yaml` |
| `risk.yaml` declares 8 limits; only 4 are enforced. `risk_per_trade_pct`, `max_net_currency_exposure_pct`, `cooldown_candles`, `max_stop_distance_atr` are read by no code | `risk/rules.py`, `risk/chain.py`, `wiring.build_risk_chain` |
| `fx/sizing.py` is imported by nothing | repo-wide search |
| `XAU_USD` is in the default symbol list but 404s on Yahoo | probe |
| There is **no** `/live` command; `OverrideStore.effective_mode` only *demotes* | `engine/commands.py`, `learning/overrides.py` |
| `build_strategies` skips disabled/off strategies using **config only**; overrides contribute parameters only (wiring.py:84-91) | source |
| The scheduler's `_last_done` map is **in-memory only**; all durable state lives in gitignored `data/` | `engine/scheduler.py`, `.gitignore:15` |
| The archive is at `data/candles/{SYM}_{tf}.csv`, append-only (it writes only bars newer than the last archived one), **never pruned**, and — as the live pipeline uses it — holds only the processed timeframe, 15m | `storage/candle_archive.py` |
| The `history:` config block is a **fallback** the archive normally pre-empts: `load_frames` only reads it when the archive is too short | `learning/jobs.py:87-106` |
| `load_frames` needs 15m (entry) + 1h (HTF); the tuner and the ML meta-labeler both consume exactly that | `learning/evaluator.py`, `learning/features.py` |
| L1 segments are a **three-level hierarchy** — strategy / strategy×symbol / strategy×session — not a four-way cross; Bonferroni corrects over only the segments that reach the trade minimum | `learning/analytics.py:108-118, 263` |
| Yahoo 15m is hard-capped at **60 calendar days** (`range` *and* `period1/period2` both return 422 beyond it); Yahoo 1h reaches **365 days** via `period1/period2` (6,247 bars, 364-day span) | probes |
| Dukascopy's public tick feed works without an account: 3,614 ticks/hour for EUR/USD Jan-2025, 20-byte `>3I2f` records, prices ×10⁵, LZMA-compressed. Pre-built `BID_candles_min_1.bi5` returns **503**, so history must be aggregated from ticks | probes |
| The live archive stores **only the event's timeframe** — `orchestrator.py:137` archives the fetched candles for the timeframe being processed, and `market.timeframes` is `["15m"]`. So the **1h file is never written**, and `trend_pullback` (which needs a 1h frame) can never get archive frames | source |
| `load_frames` prefers the archive whenever it spans ≥ `min_archive_days` and only falls back to a `history:` file otherwise. Once the Yahoo seed fills the archive, a **separate deep-history file would never be read** | `learning/jobs.py:91-105` |
| The archive path returns raw OHLC with **no bid/ask**. `SpreadFilter` then does nothing ("no bid/ask data (e.g. mid-only history): nothing to check") and `scale_spread`'s 2× cost stress is a no-op — so a tuner evaluation over archive frames would be a **zero-cost backtest**, systematically optimistic, with the tuner's cost guard silently vacuous | `filters/fx_filters.py:49-50`, `learning/evaluator.py:21-30` |
| Twelve Data's free tier allows 800 calls/day; each symbol costs 96 + 24 = **120 calls/day** (15m + 1h), so it covers **6 symbols** | arithmetic on the documented limit |
| GitHub Actions: standard runners are **free on public repos**; the Free plan on private repos gives 2,000 CI min/month against the 43,200 needed for 24×7; jobs cap at 6 h; `schedule` is best-effort and **may drop** jobs; public repos auto-disable scheduled workflows after 60 days of inactivity; **`workflow_dispatch` triggered by `GITHUB_TOKEN` *does* create a run** (a documented exception); `workflow_run` chaining is capped at three levels | GitHub docs |
| Actions cache: entries are immutable; `restore-keys` prefix-match returns the **most recently created** cache; 10 GB/repo; LRU eviction after 7 days unused | GitHub docs |
| `selftest` takes 9.4 s — cheap enough to run at the head of every worker run | measured |

---

## 3. Architecture — the always-on worker

### 3.1 Topology

Two workflow files. **Neither depends on cron for liveness.**

```
┌─ worker.yml ─────────────────────────────────────────────┐
│ on: workflow_dispatch (input: previous_run)                │
│                                                           │
│   job: worker          timeout-minutes: 355               │
│     ├─ restore state     (actions/cache, unique key)      │
│     ├─ seed archive      (merge + seed; idempotent)       │
│     ├─ selftest          (9.4 s — every run)               │
│     ├─ python -m tradingagent run --max-minutes 340        │
│     │     └─ the live loop: 15m candles, Telegram, learning│
│     └─ save state        (actions/cache/save, unique key)  │
│                                                           │
│   job: handoff   needs: worker   if: always()             │
│     └─ POST /dispatches → the next run                    │
└───────────────────────────────────────────────────────────┘

┌─ watchdog.yml ───────────────────────────────────────────┐
│ on: schedule  '*/6 * * * *'  (best-effort repair only)    │
│   job: is a worker run live? was one in the last 30 min?  │
│         if not → dispatch worker.yml                      │
└───────────────────────────────────────────────────────────┘
```

**The chain is self-perpetuating.** Run N ends → the `handoff` job dispatches run N+1 via the GitHub
API with `GITHUB_TOKEN`. Because `workflow_dispatch` triggered by `GITHUB_TOKEN` is a documented
exception to the "GITHUB_TOKEN events don't create runs" rule, the chain never waits on a scheduler
— it survives cron delays, dropped cron jobs, and the 60-day auto-disable of scheduled workflows on
inactive public repos.

The watchdog is **repair crew, not engine**. It exists for one failure mode: the handoff job itself
failing, which would stop the chain. It repairs within 6 hours.

### 3.2 Why the handoff is a separate job

If `worker` times out or crashes, a same-job final step never runs and the chain dies. A second job
with `if: always()` runs even when the job it depends on was cancelled. So the chain survives a
crashed worker; only a broken *handoff* kills it — and the watchdog repairs that.

### 3.3 The handover protocol

State transfer uses the Actions cache, with a strict ordering guarantee:

| Step | Run N (predecessor) | Run N+1 (successor) |
|---|---|---|
| 1 | trades for ~340 min | — |
| 2 | exits the loop cleanly | — |
| 3 | `cache/save` key `state-v1-<run_id>-<attempt>` | — |
| 4 | `handoff` dispatches N+1 | — |
| 5 | run N **completes** → concurrency group frees | N+1 **starts** |
| 6 | — | `cache/restore` key `state-v1-<run_id>-<attempt>`, `restore-keys: state-v1-` |

The ordering is guaranteed by `concurrency: {group: agent-worker, cancel-in-progress: false}`: N+1
cannot start until N's entire run has completed, so N's cache is already written. The prefix match
resolves to "most recently created cache", which — given the chain is strictly sequential — is
exactly N's state. `concurrency` also means an accidental double dispatch queues rather than
double-trades.

### 3.4 State manifest

| Asset | Path | Mechanism | Notes |
|---|---|---|---|
| Signal/outcome/event DB | `data/agent.db` | cache | `events` pruned to 30 days — it is a log, not learning data |
| Learned params, demotions, model pointer | `data/overrides.json` | cache | + new `modes` map (§6.2) |
| Pending proposals | `data/proposals/*.json` | cache | survives handover → `/approve` still works |
| Trained ML models | `data/models/<strategy>/vN.json` | cache | |
| Telegram poll offset | `data/telegram_offset.txt` | cache | prevents replaying old commands |
| Provider quota counter | `data/twelvedata_budget.json` | cache | |
| Kill switch | `data/KILL_SWITCH` | cache | `/pause` must survive a handover |
| Candle archive | `data/candles/*_{15m,1h}.csv` | cache **+ re-seed** | holds the 60-day Yahoo seed **and** the merged 1-year Dukascopy history; re-seeded if shorter than 45 days |
| Deep-history staging | `data/history/{SYM}_15m.csv` | cache | written by the bootstrap workflow, merged into the archive by the seeder |
| Basis calibration | `data/history/{SYM}_basis.json` | cache | the frozen mid−bid offset, computed once per symbol |
| Learning log | `data/learning_log.jsonl` | cache | idempotency marker for the cycles |
| Secrets | — | GitHub Secrets | never in the repo, never in the cache |

The archive grows ~230 KB/day across 17 symbols, and ~5 MB once the four majors carry their merged
one-year history — roughly **10 MB per cache entry**. The DB is the only unbounded asset, hence the
`events` prune. Since each run saves a *unique* cache key, entries accumulate at ~40 MB/day and are
evicted by GitHub's 7-day unused rule — about 280 MB live at any time, against a 10 GB limit.

### 3.5 Failure handling

| Failure | Detection | Response |
|---|---|---|
| Worker crashes mid-run | job fails | `if: always()` still saves partial state; handoff still dispatches the successor |
| Worker hangs | job hits 355 min | same as above — the successor takes over cleanly |
| Handoff job fails | chain stops | watchdog notices within 6 h and restarts the chain |
| Cache save fails | `cache/save` errors | successor restores the previous state's cache; **≤1 cycle of signals is lost**, and it is reported, not hidden |
| Provider outage | data gate | that symbol is skipped for that bar; other symbols continue; no false signals |
| State far behind | startup check | the worker logs and reports the gap; it never replays stale bars as if they were fresh |

The last row preserves an existing design decision in the codebase — *"after downtime we never replay
missed candles as if they were fresh: stale signals are worse than none."* The archive still
self-heals from Yahoo, so learning data stays continuous even when a bar was skipped.

### 3.6 Honest uptime

The successor cannot trade until the runner is scheduled, the repo checked out, dependencies
installed and state restored — ~1.5-3 minutes, every ~6 hours. The agent is therefore live for
roughly **99.3% of the day** (about 10-15 minutes lost to four handovers), which costs **4-8 of the
96 daily bars** — a handover gap that straddles one bar boundary loses that bar, and one that
straddles two loses both. Schedule-based cron would lose far more to delayed and dropped jobs; a
cloud VM would be 100% but requires a card on file.

---

## 4. The worker run in detail

### 4.1 Lifecycle

1. **Restore state** from the cache.
2. **Seed the archive** (§5.4): merge any Dukascopy staging file, write the Yahoo 60-day window over
   the top, and rebuild the 1h file. Runs every time; it is idempotent and cheap once the archive is
   long enough.
3. **`selftest`** — 9.4 s, every run. Failing it refuses to start.
4. **Trade** for ~340 minutes: the existing `run_loop`, which polls every 10 s, processes each
   closed 15m candle, and calls `refresh()` each pass to hot-reload overrides and answer Telegram
   commands within seconds.
5. **Daily learning phase** (§8.2) — after the loop exits, so there is never a second writer.
6. **Weekly learning phase** on Saturdays only (§8.2).
7. **Save state** and exit cleanly.
8. **Handoff** dispatches the successor.

### 4.2 New CLI surface

```
tradingagent run --max-minutes 340      # bounded run (new)
tradingagent seed --min-days 45          # (new) archive seeding and merge only
tradingagent download-history --symbol EUR_USD --days 365   # (new) Dukascopy → staging file
```

`run_loop` gains a deadline; the worker relies on a clean exit well inside the 355-minute job cap
so the handoff job always gets its turn.

---

## 5. The data layer

### 5.1 Provider chain

Configured in `symbols.yaml` as `provider` + `fallback_providers`, wrapped by `FallbackProvider`
(skips a source that is failing or stale) then `CachingProvider`:

```
CachingProvider  (1h cached for an hour; 15m cached until last_open + 2 x timeframe)
└── FallbackProvider
    ├── yahoo        ← primary. NO key, NO account. Mid prices + assumed 1.0-pip spread.
    ├── twelvedata   ← real-time, real bid/ask. Free key. 800/day ⇒ covers ~6 symbols with both timeframes.
    └── oanda        ← real bid/ask. Free *practice* account (demo money, still ₹0).
```

**No key is required to run.** With only Yahoo configured everything works; the other two are
optional upgrades that improve spread realism and latency.

### 5.2 The symbol universe — 17 pairs, tiered

`XAU_USD` is **removed** from the defaults (it 404s on Yahoo; Twelve Data carries gold as `XAU/USD`,
so it remains available as an opt-in line).

| Tier | Pairs | Rationale |
|---|---|---|
| **A — full attention** (6) | EUR_USD, GBP_USD, USD_JPY, AUD_USD, USD_CAD, USD_CHF | The six most liquid. **Sized to the free real-bid/ask provider:** 6 symbols × (96 fifteen-minute bars + 24 hourly bars) = **720 calls/day**, inside Twelve Data's 800/day cap. So if Yahoo ever goes down, all of Tier A still trades on real bid/ask. |
| **B — secondary** (11) | NZD_USD, EUR_GBP, EUR_JPY, GBP_JPY, AUD_JPY, EUR_CHF, GBP_CHF, AUD_CHF, NZD_JPY, USD_SEK, USD_NOK | Popular crosses and USD majors. Yahoo mid prices are acceptable here; under a Yahoo outage these are the ones that fall back to an assumed spread or get skipped. |

All 17 verified as live Yahoo tickers.

**The honest limit of the fallback chain.** Yahoo is the primary, and its mid prices plus an assumed
1.0-pip spread are what the agent normally trades. Real bid/ask needs Twelve Data (800 calls/day,
key required) or OANDA practice (free account, generous limits). Twelve Data alone carries **720
calls/day**, so it covers Tier A completely and part of Tier B; OANDA covers the rest when it is
configured. With **no** optional key at all, a Yahoo outage means the uncovered symbols are **skipped
that cycle** — the agent says so on Telegram rather than trading on invented prices.

Yahoo's own load: 17 symbols × 120 calls/day ≈ **2,040 calls/day** against a 30-per-minute pace
limit (no daily cap). The 15m fetches arrive 17 at a time every 15 minutes; the hourly 1h refresh can
briefly coincide with a 15m cycle (34 calls in one minute), and the request budget paces those rather
than bursting them.

### 5.3 Freshness — a lag window

The data gate currently demands `newest_closed_bar >= event.at` exactly (orchestrator.py:181). Yahoo
publishes a bar *after* it closes, so at the exact boundary the newest available bar is typically 15
minutes old → **every bar would be rejected and the bot would emit nothing.** The current 5-second
boundary delay assumes an instantaneous feed.

**Change:** add `max_bar_lag_bars: 2` to `symbols.yaml` and relax the gate to accept a bar whose
close is at most 2 bars old.

- A bar that closed 15-30 minutes ago still describes a valid, tradeable setup.
- The signal is stamped with the **bar's own close time**, and the Telegram message prints both the
  bar time and the delay — the trader always knows how fresh the setup is.
- Duplicate risk is already handled: signal IDs are a hash of symbol+timeframe+strategy+side+timestamp
  and `store.exists(signal.id)` skips repeats, so a stalled provider cannot produce a second copy.
- Data stale by more than 2 bars is still rejected outright; we never trade on a 45-minute-old setup.

This is deliberately a *disclosure* trade-off: a slightly older setup, clearly labelled, beats a
perfectly fresh setup that never arrives.

### 5.4 The archive — 15m **and** 1h, seeded and maintained

Today the archive holds **only the event's timeframe**: `orchestrator.py:137` archives the fetched
15m candles, and `market.timeframes` is `["15m"]`. But `trend_pullback` runs on a 1h frame
(`higher_timeframe = "1h"`), and `load_frames` only returns archive frames if it can also load the
`{symbol, "1h"}` file. **That file is never written**, so today the archive path can never serve
`trend_pullback` at all — the tuner would fall through to the (unset) `history:` block and report
"no history yet".

Two changes close that:

1. **Seed.** At first start (and whenever the archive is short), the worker fetches
   `range=60d&interval=15m` per symbol — **one request each** — and writes:

   ```
   data/candles/EUR_USD_15m.csv   ← Yahoo's 60 days (≈5,664 slots, weekends dropped)
   data/candles/EUR_USD_1h.csv    ← resampled from the 15m via resample_ohlc()
   ```

   `resample_ohlc` labels bars by open time and drops empty bins, so weekends stay as holes rather
   than fake candles — matching the existing archive format exactly.

   Seeding is **not** an append: `CandleArchive.add` only writes bars *newer* than the last archived
   one, so it can never backfill. A new `CandleArchive.seed(symbol, timeframe, frame)` merges —
   concatenate, de-duplicate by timestamp, sort, rewrite — and is idempotent.

2. **Maintain.** After the live 15m tail is archived, the same tail is resampled to 1h and the
   **closed** 1h bars are appended to the 1h file. The forming 1h bar is dropped with the existing
   `drop_forming_candle` helper, so a partial hour is never archived. The 1h file is therefore always
   the resampling of the same 15m bars the 1h strategy actually reads — the two timeframes cannot
   drift.

This is what makes the learning layer work at all: without a maintained 1h file, the tuner and the
ML meta-labeler have no frames to consume.

`min_archive_days` changes from **60 to 45**. Yahoo's 60-calendar-day window spans ~59-60 days and
the comparison is `>=`, so 60 sits exactly on the boundary and would flip day to day. 45 is cleared
comfortably while still refusing to tune on a couple of weeks of noise.

Result: **the tuner and the ML meta-labeler switch on from day one** instead of idling for 60 days,
and the archive self-heals if it is ever lost.

### 5.5 Deep 15m history — the Dukascopy downloader, merged into the archive

Only the 15m depth remains capped at 60 days. Since the tuner walks forward on 15m, a 60-day window
gives a ~17-day test split — often short of `min_trades: 30`.

**The downloader** (CLI: `tradingagent download-history`) pulls Dukascopy's public tick feed,
aggregates to M1 in memory, and resamples to 15m.

| | |
|---|---|
| Scope | The 4 majors, 1 year (configurable list + range) |
| Download | ~440 MB of ticks per symbol-year → ~1.8 GB one-time |
| Stored | **15m only, ≈ 1 MB per symbol-year** |
| Where | `data/history/{SYM}_15m.csv` — a staging file, merged into the archive by the seeder |
| When | A one-shot `bootstrap.yml` workflow (a 6-hour job is plenty), or on the user's laptop, once |

**M1 is downloaded and used as the intermediate aggregation step, but not stored.** Nothing in the
learning layer reads M1: the tuner backtests at the entry timeframe and the ML features are built
from the 15m/1h pair (`features.py` needs ≥60 entry candles and ≥70 HTF candles). The 1h frame is
**never stored separately** — it is always resampled from the merged 15m, so the two timeframes
agree by construction.

**Why the deep history is merged into the archive rather than kept beside it:** `load_frames`
prefers the archive whenever it spans ≥ `min_archive_days`, and only falls back to a `history:` file
otherwise. Once the Yahoo seed fills the archive, a separate deep-history file would simply **never
be read** — the tuner would keep seeing 59 days and the whole download would be wasted. So the deep
history has to *become* the archive.

**The merge, in one place, always in the same order**, with a fixed priority per source:
**Yahoo > Dukascopy > whatever the archive already holds.** So:

- the most recent 60 days are always Yahoo's mid prices — the same prices the live pipeline trades
  on;
- the year behind them is the basis-aligned Dukascopy series;
- and bars the archive holds that neither source covers (live-appended bars that have aged out of
  Yahoo's 60-day window) are **kept, not discarded** — the archive never shrinks.

The result is deterministic and idempotent no matter which order the user runs the bootstrap and the
worker, and re-running it changes nothing.

**Basis alignment:** Yahoo serves **mid** prices, Dukascopy serves **bid** prices. Merging a year of
Dukascopy behind 60 days of Yahoo would put a ~0.5-pip basis jump at the seam. The seeder computes
the **median difference between the two series over their overlap** and shifts the Dukascopy history
by it — the merged series is on one price scale, so the tuner's ATR and feature calculations are not
distorted by one artificial jump.

That offset is a **calibration constant, computed once and persisted** (`data/history/{SYM}_basis.json`)
rather than recomputed on every run. A recomputed offset would rewrite the archive's older bars every
day, so the history would silently change under the tuner; a frozen one keeps the backtest corpus
stable. If the bootstrap is re-run with fresh data, the offset is recomputed then.

**Columns:** the merge normalises both sources to the archive's existing column set (`open, high,
low, close`, plus `volume` if the live provider supplies it), so a Dukascopy file with a volume
column cannot corrupt the archive's schema.

**A cost bug this exposes, and fixes.** The archive stores OHLC only — it deliberately strips
invented bid/ask quotes — so `load_frames` returns frames with no `bid_close`/`ask_close`. The
`SpreadFilter` then does nothing ("no bid/ask data (e.g. mid-only history): nothing to check") and
`scale_spread`'s 2× cost stress has no spread to widen. A tuner evaluation over archive frames would
be a **zero-cost backtest**: systematically optimistic, with the tuner's cost guard silently vacuous.

The fix mirrors the history-file path: **when archive frames lack real bid/ask, `load_frames` applies
`add_synthetic_spread(frame, spec, learning.spread_pips)`** — a constant 1.0-pip spread, the same
assumption the rest of the codebase already makes for mid-only history. When the archive *does* carry
real bid/ask (OANDA), nothing is added and real spreads are used. The 2× cost stress then measures
something real: how many trades survive a doubled spread.

---

## 6. Signals, risk, and the live/shadow flip

### 6.1 What shadow and live mean here

There is no order execution in this system. `signal_only` is enforced in `build_live` and stays
enforced. The only thing the mode controls is **whether you get an actionable alert**.

| | Shadow | Live |
|---|---|---|
| Signals generated | ✅ | ✅ |
| Stored, and resolved against future price | ✅ (this is the learning data) | ✅ |
| Telegram alert with entry/SL/TP/size | ❌ | ✅ |
| Daily summary | ✅ | ✅ |

Both strategies ship **enabled, in shadow** (`enabled: true, mode: "shadow"`).

### 6.2 The `/live` command

```
/live                      → shows each strategy's mode + its shadow record
/live on <strategy>        → promote shadow → live
/live off <strategy>       → demote live → shadow
/live on <strategy> force  → promote even if the learning layer demoted it
```

**Mechanics (three additions, all inside existing structures):**

1. `OverrideStore.promote_strategy(name)` / `demote_to_shadow(name)` — writes into a new `modes` map
   in `overrides.json` (defaulting to `{}` so existing files still load). Persisted, so the mode
   survives handovers and restarts.
2. `build_strategies` consults the override for **enabled and mode**, not just parameters — it
   currently reads `cfg.enabled`/`cfg.mode` alone (wiring.py:84-91).
3. `_effective_mode` starts from the *override-resolved* mode instead of `active.mode`, then applies
   the existing demotions and segment blocks, both of which can only **lower** it (orchestrator.py:81-90).

The third point is the safety property: **a learning-layer demotion still wins over a promotion.**
A demoted strategy cannot be re-promoted by a stale command unless `force` is used, because a
demotion is an active safety action, not a leftover setting.

`refresh()` already rebuilds the strategy list whenever the override version changes, and the loop
calls it every ~10 seconds — so the flip takes effect **within seconds**, with no restart and no
redeploy.

**The reply shows the evidence but never blocks you:**

```
trend_pullback is now LIVE.
Shadow record: 47 signals, win rate 53%, avg +0.21R, total +9.9R over 18 days.
```

Thin evidence is labelled as such (`6 signals, avg +0.10R — thin evidence.`) but the flip still
happens.

### 6.3 The four risk limits that currently do nothing

| Limit | Enforcement | What changes |
|---|---|---|
| `risk_per_trade_pct: 0.5` | Sizing + exposure | Becomes the input to position sizing (§6.4) and to the exposure rule. |
| `max_net_currency_exposure_pct: 1.5` | New rule `MaxCurrencyExposure` | `PortfolioState` gains `net_currency_exposure: dict[str, float]`. **Exposure is measured in account-currency *risk*, not notional** — at a $100 balance the notional is ~1,000× equity, so a notional-percentage cap would block every trade. Each open signal contributes its risk-to-stop to its **base** currency (+) and to its **quote** currency (−), so two different pairs that are both long the same currency net out. The rule caps each currency's net exposure at 1.5% of equity — 3 × `risk_per_trade_pct` — so three long EUR trades block a fourth. |
| `cooldown_candles: 4` | New rule `Cooldown` | `PortfolioState` gains `last_signal_at: dict[(symbol, strategy), datetime]`. The same **strategy on the same pair** cannot produce a new signal within 4 candles (60 min) of its last one. |
| `max_stop_distance_atr: 4` | New `risk/limits.py`, checked **before** the risk chain | This one is *not* a portfolio rule — ATR belongs to the symbol's candles, not the account. It is a signal-level limit: `stop_distance ≤ 4 × ATR(14)`, computed from the same frame the strategy just used. |

`PortfolioState` stays the single object the rules see; two fields are added. `risk/limits.py` is a
separate, tiny module so the ATR check does not pollute the portfolio concept.

### 6.4 Position sizing — `fx/sizing.py` becomes live code

`fx/sizing.py` is currently imported by nothing. It becomes the sizing engine, which is what makes
`risk_per_trade_pct` meaningful for a manual trader.

New config fields:

```yaml
account_currency: USD      # USD | INR | EUR | ...
lot_step_units: 1000       # broker's minimum step (0.01 lot at 100,000 units/lot)
equity_env: ACCOUNT_EQUITY # secret name; falls back to equity_fallback
```

`account_equity` is read from the **`ACCOUNT_EQUITY` GitHub Secret**, with `100` as the config
fallback so the bot runs before the secret is set. The user updates the secret whenever the balance
changes; the next handover picks it up.

The message tells you how much to risk and how big the position is:

```
Risk 0.50% of $100 = $0.50
Stop distance 7.0 pips (0.00070)
Size 1,000 units  (0.010 lots) — target was 714 units, raised to the 1,000-unit minimum
```

At a $100 balance, 0.5% is $0.50 of risk: a 7-pip stop implies ~714 units, which is below the
1,000-unit broker minimum. The size is therefore floored to the lot step and the message reports the
**actual** risk after flooring, not the target.

The conversion helpers already handle the awkward cases:

- `quote_to_account_rate(spec, account_currency, prices)` — 1.0 when the quote currency *is* the
  account currency; a live FX lookup when it isn't (EUR_USD with an INR account pulls USD/INR from
  Yahoo, cached an hour); a cross rate when the base is the account currency.
- `units_for_risk(equity, risk_pct, stop_distance, quote_to_account)` — risk ÷ stop-distance-per-unit,
  floored to the broker's lot step.

**`account_currency: INR` is supported**: set the equity in INR and the sizes come out in INR while
the risk percentages stay honest.

### 6.5 The signal message

```
EUR_USD BUY  [trend_pullback]
Entry 1.09350   SL 1.09280   TP 1.09490   (R:R 1.9)
Bar closed 21:45 UTC · sent 22:03 (18 min old)
Risk 0.50% of $100 = $0.50 · Size 1,000 units (0.010 lots)
Spread 1.1 pips (assumed)
```

Every number needed to act, plus the two that matter for honesty: the bar's close time and its age
(§5.3), and the fact that the spread is *assumed*, not quoted.

### 6.6 Noise control across 17 symbols

`max_open_signals` (3 → **5**) caps concurrent alerts: a sixth signal is rejected while five are
open. The new `cooldown_candles` rule stops the same strategy on the same pair from repeating every
15 minutes.

**Shadow mode needs a heartbeat too**, or a silent bot looks broken. A daily summary lands once a
day:

```
Shadow summary (18 Nov) — 6 signals, win 58%, avg +0.24R, total +1.4R
trend_pullback 4 signals +0.9R   ema_adx 2 signals +0.5R
/live on trend_pullback   to start receiving actionable alerts.
```

---

## 7. Build hardening

### 7.1 The bug that breaks a fresh install

1. **`calendar.py:56`** → `np.asarray(ny.day_of_week)`. Verified: `day_of_week` is clean on pandas 3;
   `Timestamp.weekday()` (line 44) is *not* deprecated and stays.
2. **`pyproject.toml`** → `pandas>=2.2,<3` and `numpy>=1.26,<3`.

Both are applied: the pin alone leaves the code broken for whoever removes it; the code fix alone
leaves pandas 3 permitted with unknown other breakage. CI gains a job that installs the **floor**
(`pandas==2.2.*`) so the minimum supported version is continuously verified instead of assumed.

### 7.2 The `.env` loader

The code reads `os.environ` only, so a local run needs shell exports — awkward on Windows. A
30-line `tradingagent/config/env.py` — `load_env(path)` parsing `KEY=VALUE`, ignoring comments and
blanks, **never overriding** a real environment variable, never printing values — called once at the
top of `main()`. In the worker it is a no-op, because GitHub Secrets are real environment variables.

### 7.3 Logging

Handlers are never configured, so every `logger.exception` in the pipeline currently goes nowhere.
Add `tradingagent/utils/logging.py` → `setup_logging()` with a rotating file handler
(`logs/agent.log`, 5 MB × 3) plus stderr. In the worker, output goes to stdout so it lands in the
Actions log. **Secrets are never logged** — the Telegram token and account equity are masked by a
filter on the log formatter.

### 7.4 The configuration surface

| File | Change |
|---|---|
| `config/symbols.yaml` | 17 symbols (Tier A 6 / Tier B 11); **remove `XAU_USD`**; `fallback_providers: [twelvedata, oanda]`; **+ `max_bar_lag_bars: 2`** |
| `config/strategies.yaml` | `enabled: true`, `mode: shadow` for both strategies |
| `config/risk.yaml` | **+ `account_currency: USD`**, **+ `lot_step_units: 1000`**, **+ `equity_env`/`equity_fallback: 100`**; `max_open_signals: 3 → 5` |
| `config/learning.yaml` | `min_archive_days: 60 → 45`; **+ weekly cycle schedule** (day of week + UTC hour). The `history:` block stays unset — the archive is the source of truth (§5.5) |
| `config/settings.yaml` | unchanged except a comment that `mode: signal_only` is permanent |

---

## 8. The self-learning layer

### 8.1 The three levels

| Level | Module | Learns | Decision power |
|---|---|---|---|
| **L1 — analytics** | `learning/analytics.py` | Which strategy / symbol / session combinations have significantly negative expectancy | **Automatic** (`auto_apply_restrictions: true`): demote a whole strategy to shadow, or block one symbol/session. Nothing is ever deleted, and a restricted segment is automatically restored if it later proves significantly positive. |
| **L2 — tuner** | `learning/tuner.py`, `evaluator.py` | Better parameters for a strategy, searched **only** inside `bounds` in `learning.yaml` | **Proposal only** → the user `/approve`s it. |
| **L3 — ML filter** | `learning/training.py`, `model.py`, `features.py` | A logistic-regression filter over 35 features (RSI, ATR, ADX, EMA, HTF slope, spread, session/hour/DOW, side, R:R) | **Shadow first** for 28 days, then a proposal. Only an *active* model may veto a signal (`_model_veto`, orchestrator.py:102-109). |

Today none of this runs unattended — `tradingagent learn` is a manual command, so the learning layer
idles forever.

### 8.2 Where and when it runs

Both phases run in the worker's **shutdown phase** — after the trading loop exits, before the state is
saved — so there is never a second writer and no chance of a learning run colliding with a trading
run.

| Phase | When | Cost | Contents |
|---|---|---|---|
| **Daily** | End of every worker run | milliseconds (DB queries only) | L1 analytics → demotions/blocks/restores; health check |
| **Weekly** | Saturdays (UTC), after the daily phase | minutes | L2 tuner + L3 ML training |

**Saturday is deliberate**: the forex week runs Sun 21:00 UTC → Fri 21:00 UTC, so Saturday is the one
window where extended computation cannot cost a bar.

Idempotency is tracked in `data/learning_log.jsonl` (already written by `jobs.py`): the worker reads
the last entry to decide whether today's or this week's cycle has already run, so a handover
mid-cycle cannot double-run it.

### 8.3 The gates, and what the seeded archive unblocks

**L1** needs 100 resolved trades per segment. Nothing else gates it. The three-level hierarchy means
the *strategy-level* segment accumulates fastest (all 17 symbols pooled), so the learning layer speaks
at the coarsest level first and refines to symbol/session level as evidence builds.

**L2 tuner** needs price frames:

| Symbol | Archive 15m depth | Walk-forward train/test | Test-window trades |
|---|---|---|---|
| EUR_USD (the `tune_symbol`) | **365 days** (Dukascopy 1 yr, basis-aligned, with Yahoo's 60 d written over the top) | 255d / 110d | comfortably ≥ 30 → tuning **works from week one** |
| The other 16 | ~59 days (Yahoo 60 d, one request each) | 41d / 18d | thinner; often below `min_trades: 30` → the tuner skips until the live archive grows |

Both frames the tuner needs — 15m and 1h — come from the *same* merged 15m archive (the 1h is
resampled from it), so the two timeframes cannot disagree. And both carry a modelled 1.0-pip spread,
so the tuner's cost stress measures something real (§5.5).

The tuner demands, before it will propose anything: the challenger beats the champion by ≥ **0.05 avg
R** on unseen data; parameters are stable within **±20%** across ≥ **60%** of the 40 trials; the
result survives a **2× cost stress**; and the **deflated Sharpe ratio ≥ 0.9**. Those guards against
fitting noise, and they are why the tuner is a proposal rather than an automatic change.

**L3 ML** needs 300 samples with ≥60 entry candles and ≥70 HTF candles each, plus a purged walk-forward
and AUC/ECE/Brier gates. With a 1-year EUR_USD history this is reachable in the first cycle; the model
then spends **28 shadow days** scoring signals without vetoing any, and needs 100 shadow signals before
a promotion proposal is created.

### 8.4 The approval round-trip — and it survives handovers

```
/proposals      →  "p_7f3a [params] trend_pullback: rsi_pullback_level 40 → 37 ..."
/approve p_7f3a →  written to overrides.json → refresh() rebuilds the strategy
                  → the new parameters apply from the NEXT closed bar
```

Proposals live in `data/proposals/` and the overrides in `data/overrides.json` — both are in the cache,
so **an approval survives a handover**. Because the Telegram offset is persisted too, `/approve` sent
during the ~2-minute handover gap is not lost: the next worker picks it up and applies it within
seconds of starting. `/help` gains `/live` too.

The user is also told when the learning layer restricts something: a demotion or segment block pushes
an admin message, because it changes what would have been traded.

### 8.5 Realistic timelines

| Effect | When it starts | Why |
|---|---|---|
| Actionable signals | **Immediately**, the moment `/live on <strategy>` runs | No learning needed |
| L2 proposes better parameters | **Week 1** (EUR_USD) | 1-year history → the test window has enough trades |
| L3 produces a model proposal | **Week 1-2** | 300 samples are reachable from the seeded history |
| L3 model may actually veto a signal | **After 28 shadow days** | `shadow_days: 28`, plus approval |
| L1 demotes a losing strategy | **1-3 months** | 100 resolved trades at realistic signal rates |

**The limit worth stating plainly:** this machinery tunes parameters inside narrow bounds, filters
signals, and retires what loses. It cannot invent an edge. `trend_pullback` and `ema_adx` are ordinary
trend/mean-reversion rules — if they have no edge on these pairs and this timeframe, the learning
layer's honest job is to *stop them trading*, not to rescue them.

---

## 9. The workflow files and secrets

| File | Trigger | Job |
|---|---|---|
| `.github/workflows/worker.yml` | `workflow_dispatch` | `worker` (timeout 355) → `handoff` (`if: always()`) → dispatches the successor |
| `.github/workflows/watchdog.yml` | `schedule: '*/6 * * * *'` | repairs a broken chain within 6 h |
| `.github/workflows/bootstrap.yml` | `workflow_dispatch` | the one-off Dukascopy history download (up to 6 h). It writes `data/history/*.csv` and saves them to the cache, so the next worker restores them and merges them into the archive |
| `.github/workflows/ci.yml` | existing + a floor-deps job | keep ruff / mypy / pytest / selftest |

Required permissions, declared explicitly (the default `GITHUB_TOKEN` is read-only):

```yaml
permissions:
  actions: write   # dispatch the next run
  contents: read   # checkout
```

Secrets — required: `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `ACCOUNT_EQUITY`. Optional:
`TELEGRAM_ADMIN_CHAT_ID`, `TWELVEDATA_API_KEY`, `OANDA_API_KEY`, `HEALTHCHECK_URL`.

**Healthchecks.io** (free: 20 monitors, email alerts) gives true crash alerting: the worker pings
every 300 s, and if a handover or crash breaks the chain, the user gets an email. Every handover comes
from a *different runner IP*, so healthchecks.io would fire an "IP address changed" alert 4×/day —
**turn that alert off** and keep only "grace period exceeded" (make the grace ~15 min, comfortably
longer than a 2-minute handover).

---

## 10. Testing

The existing 443 tests keep passing, and these are added:

| Area | What is verified |
|---|---|
| **Calendar** | The pandas regression: `open_mask` raises no warning under `filterwarnings = error` (this alone fails today) |
| **Risk limits** | Net-currency exposure blocks a 4th EUR trade; cooldown blocks a repeat within 4 candles; a stop wider than 4×ATR is rejected |
| **Sizing** | `quote_to_account_rate` for account = quote / base / cross (USD **and** INR); `units_for_risk` at $100 equity; the 714-units case floored to the 1,000-unit lot step with the **actual** risk reported |
| **Mode precedence** | A promotion beats the config; a learning-layer demotion still beats a promotion; a segment block still lowers a live strategy |
| **Lag window** | A provider 15 minutes behind still yields a signal; a provider 45 minutes behind yields none; a repeated bar never produces a duplicate signal |
| **Archive** | The 1h file is written and kept in step with the 15m file; only **closed** 1h bars are archived and a forming 1h bar is never written; the archive spans ≥ 45 days after the seed |
| **Seeding** | Re-seeding is idempotent; the merge priority holds (Yahoo > Dukascopy > existing); Yahoo's 60 days win the top of the archive; the archive never shrinks; the basis offset is computed once and frozen, and it removes the seam jump |
| **Cost model** | Archive frames without bid/ask get a modelled 1.0-pip spread; the spread filter is therefore active in a backtest; the 2× cost stress changes the trade count — it is not a silent no-op |
| **Downloader** | Tick parsing against a saved fixture; tick → M1 → 15m aggregation; a weekend produces a gap, not flat candles |
| **Handover** | Save → restore → the agent continues without duplicating a signal and without losing the Telegram offset, proposals, or kill switch |
| **Workflows** | The YAML parses and declares the required permissions, the `previous_run` input, `if: always()` on the handoff, and the correct timeout |
| **End-to-end** | A simulated week through the real pipeline → signals, resolved outcomes, a formatted Telegram message, a daily digest |

---

## 11. Rollout

1. **Phase 1 of §14 lands and the suite is green** on a fresh install.
2. **The user creates the Telegram bot** — message [@BotFather](https://t.me/BotFather), copy the
   token, send it any message; the chat id is then read from the bot's updates. *Without this there
   are no alerts; the bot still runs and logs.*
3. **The user pushes the repo** — create a **public** GitHub repo and push `main` (free runner
   minutes require a public repo). The local `git init` is already done.
4. **The user adds the secrets** — the three required ones above.
5. **The user triggers the first run** from the Actions tab. It seeds the archive, starts trading in
   shadow, and writes its first state.
6. **The user reads the first 24-hour digest**, then `/live on trend_pullback` when satisfied.
7. *(Optional)* **Run the bootstrap workflow** for the 1-year history — it makes the tuner meaningful
   from week one.
8. **The user updates `ACCOUNT_EQUITY`** whenever the balance changes.

---

## 12. Scope boundaries

`signal_only` stays enforced — there is no broker connection, no order placement, and no path to it
in this work. The domain layer, the ports/adapters structure, the statistical guards (Bonferroni,
deflated Sharpe, purged walk-forward), and the strategies' logic are untouched: the learning layer
adjusts *parameters within the declared bounds*, never the rules themselves. The existing guards
(data validator, kill switch, circuit breakers, no-look-ahead tests, `selftest`) all stay and are
extended rather than replaced.

---

## 13. New and changed modules

| Path | Change |
|---|---|
| `.github/workflows/worker.yml` | **new** — the 24×7 worker and its handoff |
| `.github/workflows/watchdog.yml` | **new** — chain repair |
| `.github/workflows/bootstrap.yml` | **new** — one-off history download |
| `src/tradingagent/engine/commands.py` | **+ `/live`** and its help entry |
| `src/tradingagent/learning/overrides.py` | **+ `modes` map**, `promote_strategy`, `demote_to_shadow` |
| `src/tradingagent/wiring.py` | overrides now drive **enabled** and **mode**, not only params; the Twelve Data daily budget 700 → **780** (its documented cap is 800) |
| `src/tradingagent/pipeline/orchestrator.py` | the lag window; the 1h archive maintenance; the `risk/limits.py` check |
| `src/tradingagent/risk/state.py`, `rules.py` | **+ `MaxCurrencyExposure`**, **+ `Cooldown`**; `PortfolioState` gains two fields |
| `src/tradingagent/risk/limits.py` | **new** — the ATR-bounded stop check |
| `src/tradingagent/fx/sizing.py` | becomes live: used by the message builder and the exposure rule |
| `src/tradingagent/adapters/notify/formatting.py` | the new signal format, sizing, digest |
| `src/tradingagent/adapters/storage/candle_archive.py` | **+ `seed`** (merge/backfill) and the 1h maintenance |
| `src/tradingagent/adapters/data/seed.py` | **new** — the Yahoo seed, the Dukascopy merge, the basis alignment |
| `src/tradingagent/adapters/data/dukascopy_history.py` | **new** — the tick downloader and the tick → M1 → 15m aggregation |
| `src/tradingagent/learning/jobs.py` | the daily/weekly cycle schedule; `load_frames` applies a modelled spread to archive frames |
| `src/tradingagent/cli.py` | **+ `seed`**, **+ `download-history`**, `run --max-minutes` |
| `src/tradingagent/config/env.py` | **new** — the `.env` loader |
| `src/tradingagent/utils/logging.py` | **new** — handlers and secret masking |
| `src/tradingagent/engine/scheduler.py` | `run_loop` gains a deadline |
| `src/tradingagent/fx/calendar.py` | `day_of_week` fix |
| `pyproject.toml` | pandas/numpy pins |
| `config/*.yaml` | the changes in §7.4 |
| `README.md`, `docs/RUNBOOK.md`, `docs/PROGRESS.md`, `docs/PLAN.md`, `docs/LEARNING.md` | updated to match reality |

---

## 14. Phase order

The work is one deliverable, but it lands as six independent increments, each of which leaves the
agent working. The implementation plan follows this order, and each phase is separately testable and
separately rollback-able.

| Phase | Lands | Gate |
|---|---|---|
| **1 — Build** | The pandas fix (code **and** pin) + the floor-deps CI job; the `.env` loader; logging with secret masking | The suite is green on a fresh install, on pandas 2.2 *and* pandas 2.3 |
| **2 — Data** | The 17-symbol universe; the lag window; the archive seed, merge and 1h maintenance; the Dukascopy downloader; the modelled spread on archive frames | The archive spans ≥ 45 days with both timeframes, and a tuner evaluation costs a real spread |
| **3 — Signals & risk** | `/live`; the four dead risk limits; `fx/sizing.py` wired to the account equity; the new message format and the daily digest | A `/live on` flips a strategy within seconds, and the message carries a size |
| **4 — Learning on the clock** | The daily and weekly cycles inside the worker; the idempotency markers; the approval round-trip across handovers | A simulated week produces a digest, resolved outcomes and a proposal |
| **5 — Deployment** | The three workflow files; the state manifest; the handover protocol; the watchdog | A handover preserves the DB, the proposals, the offset and the kill switch |
| **6 — Docs** | README, RUNBOOK, PROGRESS, PLAN, LEARNING | Every claim in the docs matches the code |
