# How the agent learns (and what it is NOT allowed to do)

The agent improves itself only through bounded, tested, reversible steps. It never rewrites its own
code, risk limits, kill switch, or tests.

## 1. Measure (automatic, continuous)

Every signal is tracked to TP/SL/expiry with realistic fills; results are stored in R multiples.
Every validated candle is archived — with the broker feed's real bid/ask when the source has it
(OANDA), and as mid prices otherwise (Yahoo, Twelve Data).

## 2. Analytics (L1, daily, automatic, bounded)

L1 runs **once per FX trading day** — the trading day rolls at **17:00 New York**, not at midnight,
so a run at 22:00 UTC is still the previous trading day's cycle. It is automatic and can only
demote, block and restore — its fixes are "mildest first".

* Segments: strategy, strategy x pair, strategy x session.
* A segment is acted on only with >= `min_trades_per_segment` trades AND a Bonferroni-corrected
  significance test that its expectancy is negative.
* Mildest fix first: block the bad pair/session; demote the whole strategy only if nothing healthy
  remains. "Demote/block" means shadow: still measured, never deleted.
* Restoration: judged only on signals produced AFTER the restriction; restored when significantly
  positive. A demoted strategy stays in shadow until the learning layer restores it, or until the
  operator explicitly overrides it with `/live on <strategy> force`.

## 3. Parameter tuning (L2, weekly, proposes — your approval required)

L2 and L3 run **once per ISO week, on Saturday at 04:00 UTC by default** (configurable in
`config/learning.yaml` under `weekly:`). A missed Saturday catches up on the next pass. The weekly
cycle does **not** repeat the L1 work.

Random search inside the ranges in `learning.yaml` on the first 70% of history. A candidate becomes a
proposal only if, on the unseen last 30%: it beats the current parameters by a margin and is
profitable; its +/-20% neighbours are still profitable; it survives doubled costs; and its deflated
Sharpe ratio (which accounts for how many variants were tried) is high enough.

## 4. ML signal filter (L3, weekly, proposes — your approval required)

Rules still create every signal. A logistic regression scores the chance a signal ends with positive
R. Trained on backtest replays (features computed by the same code as live), validated with
purged expanding-window walk-forward, gated on AUC, calibration, Brier skill and improvement of
expectancy. A passing model starts in SHADOW (scores only). After the shadow period it can become an
activation proposal (your approval). Live health checks switch it off if scores drift (PSI) or it
loses skill. Models are JSON files (no pickle); missing/broken models fall back to plain rules.

## Where and when it runs: the shutdown phase

Both learning cycles run in the worker's **shutdown phase** — after the trading loop exits, before
the state is saved — so there is never a second writer and no chance of a learning run colliding
with a trading run.

| Phase | When | Cost | Contents |
|-------|------|------|----------|
| Daily (L1) | End of every worker run, once per FX trading day | milliseconds (DB queries only) | L1 analytics → demotions/blocks/restores; health check |
| Weekly (L2 + L3) | Saturdays (UTC), after the daily phase | minutes | L2 tuner + L3 ML training |

## Idempotency markers

The learning cycle writes its marker to `data/learning_log.jsonl` **before** it runs
(markers `L1-<trading day>` and `L2-<ISO week>`). Because the worker is a chain of short-lived
processes:

* a handover mid-cycle cannot double-run a cycle,
* a failed attempt is retried by the next pass.

The worker reads the last entry to decide whether today's or this week's cycle has already run.

## The data source

The archive holds **15m and 1h** — the 1h file is always the resampling of the 15m file, so the two
timeframes cannot drift.

* It is seeded with a **60-day Yahoo window** (one request per symbol) and merged with the Dukascopy
  15m history — merge priority **Yahoo > Dukascopy > whatever the archive already holds**; a seed
  never shrinks the archive; only **closed** hours are written.
* The deep history comes from `tradingagent download-history` (15m — M1 is the in-memory
  intermediate and is **not stored**).
* Its price basis is aligned to Yahoo's mid with a **frozen** offset
  (`data/history/{SYM}_basis.json`) computed once at the bootstrap.
* Mid-price sources have no bid/ask, so a **1.0-pip spread is assumed** when those frames are read
  for a backtest or a tuner run, so the tuner sees a realistic cost. The invented quotes are never
  written into the archive file itself.

## The approval gate

L1 only demotes, blocks and restores — it can never promote and never changes a parameter.
L2 produces **parameter proposals**; L3 produces **model-activation proposals**. Neither applies
anything on its own: the user approves with `/approve <id>`. Proposals expire after 14 days.

## Limits you should know

* Normal-approximation p-values; with ~100 trades this is a guard rail, not proof.
* Backtest spreads from free history are assumptions; broker bid/ask in the archive is better.
* A model validated on past data can still fail live: that is why shadow and health checks exist.
* Nothing here guarantees profit. Not financial advice.
