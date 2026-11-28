# How the agent learns (and what it is NOT allowed to do)

The agent improves itself only through bounded, tested, reversible steps. It never rewrites its own
code, risk limits, kill switch, or tests.

## 1. Measure (automatic, continuous)
Every signal is tracked to TP/SL/expiry with realistic fills; results are stored in R multiples.
Every validated candle is archived (with real bid/ask from the broker feed).

## 2. Analytics (L1, weekly, automatic, bounded)
* Segments: strategy, strategy x pair, strategy x session.
* A segment is acted on only with >= `min_trades_per_segment` trades AND a Bonferroni-corrected
  significance test that its expectancy is negative.
* Mildest fix first: block the bad pair/session; demote the whole strategy only if nothing healthy
  remains. "Demote/block" means shadow: still measured, never deleted.
* Restoration: judged only on signals produced AFTER the restriction; restored when significantly
  positive.

## 3. Parameter tuning (L2, weekly, needs your approval)
Random search inside the ranges in `learning.yaml` on the first 70% of history. A candidate becomes a
proposal only if, on the unseen last 30%: it beats the current parameters by a margin and is
profitable; its +/-20% neighbours are still profitable; it survives doubled costs; and its deflated
Sharpe ratio (which accounts for how many variants were tried) is high enough.

## 4. ML signal filter (L3)
Rules still create every signal. A logistic regression scores the chance a signal ends with positive
R. Trained on backtest replays (features computed by the same code as live), validated with
purged expanding-window walk-forward, gated on AUC, calibration, Brier skill and improvement of
expectancy. A passing model starts in SHADOW (scores only). After the shadow period it can become an
activation proposal (your approval). Live health checks switch it off if scores drift (PSI) or it
loses skill. Models are JSON files (no pickle); missing/broken models fall back to plain rules.

## 5. Limits you should know
* Normal-approximation p-values; with ~100 trades this is a guard rail, not proof.
* Backtest spreads from free history are assumptions; broker bid/ask in the archive is better.
* A model validated on past data can still fail live: that is why shadow and health checks exist.
* Nothing here guarantees profit.
