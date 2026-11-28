# Trading Signal Agent: Final Plan (v4)

**Markets:** Forex first, Crypto later
**Output first:** Intraday BUY/SELL signals to Telegram; auto-execution much later
**Approach:** Rule-based core first; AI/learning added only after the forward test
**Runs on:** Windows laptop first, optionally a cloud VM later
**Budget:** Zero cost first, very-low-cost upgrades optional
**Language:** Python 3.11+
**Requirements:** bug-resistant by design, tests built into the bot, upgradable to an advanced and self-improving bot

> Disclaimer: Technical plan, not financial advice. Most retail intraday traders lose money. No software can be guaranteed bug-free or profitable. This design aims to make bugs hard to introduce, quick to detect, and safe when they happen.

---

## 1. Your Decisions (confirmed)

| Topic | Decision |
|-------|----------|
| First market | Forex (crypto added later) |
| First deliverable | Signals only (Telegram); no orders |
| AI level | Rules first. Learning and ML are added only after the forward test |
| Broker account | OANDA practice account will be opened later, so early phases must not depend on it |
| Where it runs | Windows laptop first, maybe a cloud VM later, so the code must be OS-independent |
| Cost | Free first, low-cost alternatives noted |

### Assumptions I made (please correct any)
- Starter pairs: EUR/USD, GBP/USD, USD/JPY, AUD/USD, XAU/USD (gold)
- Timeframes: 15m for entries, 1h for the trend filter
- Account currency: USD; risk per signal: 0.5% of a notional account size
- You are not trading real money until after the forward test
- Telegram is the alert channel

---

## 2. Is This an "AI Agent"?

- **Phases 0-5:** a rule-based automated agent (senses the market, decides by fixed rules, acts by sending signals). Not machine learning.
- **After the forward test:** learning layers are added step by step (analytics, tuning, ML signal filter, regime detection, LLM helper).
- This keeps the core predictable and testable, while the AI parts sit on top as switchable, rollback-able layers.

---

## 3. Roadmap (account-free until Phase 4)

| Phase | Name | Outcome | Needs broker account? | Est. time |
|-------|------|---------|-----------------------|-----------|
| 0 | Foundation | Repo, Windows dev setup, CI, Telegram bot, empty pipeline with tests, selftest skeleton | No | 3-4 days |
| 1 | Data layer | Historical downloader (Dukascopy/HistData), cache, validator, `ReplayProvider`, FX calendar | No | 1 week |
| 2 | Strategies + indicators | 1-2 rule-based forex strategies with golden tests | No | 1 week |
| 3 | Backtester | Replay through the real pipeline; spread, slippage, walk-forward | No | 1-2 weeks |
| 4 | Live signal engine | Live candles, risk chain, filters, Telegram alerts, scheduler | **Yes** (OANDA demo, or MT5 demo / Twelve Data free) | 1 week |
| 5 | Forward test | 4-8 weeks of logged signals (shadow, then live signals) vs. backtest | Yes | 4-8 weeks |
| 6 | Analytics + tuning (AI L1-L2) | Performance analytics, champion/challenger tuning | No | 2-3 weeks |
| 7 | ML signal filter (AI L3) | Meta-labeling model in shadow, then gated promotion | No | 3-4 weeks |
| 8 | Crypto adapter | `ccxt` provider plugged into the same pipeline | No | 1 week |
| 9 | Paper execution | OANDA practice orders and exchange testnets, kill switch | Yes | 2-3 weeks |
| 10 | Small live execution (optional) | Tiny size, manual approval, hard limits | Yes | ongoing |
| 11+ | Advanced | Regime detection, strategy allocation, LLM helper | n/a | ongoing |

**Action item:** open the OANDA practice account around the end of Phase 2 so it is ready for Phase 4. If it isn't available to you, use the fallbacks in Section 6.1.

Rule: do not move to the next phase until its exit criteria (Section 15) are met.

---

## 4. Architecture

### 4.1 Layers

```
┌──────────────────────────────────────────────────────────────┐
│  INTERFACES   CLI · Telegram commands · (later) dashboard    │
├──────────────────────────────────────────────────────────────┤
│  APPLICATION  Pipeline orchestrator · Scheduler · Self-test  │
│               Offline learning jobs (Phase 6+)               │
├──────────────────────────────────────────────────────────────┤
│  DOMAIN       Strategies · Risk rules · Signal model ·       │
│               Evaluator · Features · Predictors (later)      │
├──────────────────────────────────────────────────────────────┤
│  PORTS        DataProvider · Strategy · RiskRule · Notifier ·│
│  (interfaces) Broker · Store · Clock · Predictor ·           │
│               ModelRegistry                                  │
├──────────────────────────────────────────────────────────────┤
│  ADAPTERS     ReplayProvider · OANDA · MT5 · TwelveData ·    │
│               ccxt · Telegram · SQLite · PaperBroker ·       │
│               FakeClock                                      │
└──────────────────────────────────────────────────────────────┘
```

Domain code never imports an adapter. Swapping the data source (history file, OANDA, MT5, ccxt), storage, or broker is a configuration change.

### 4.2 Event-driven pipeline

```
CandleClosed
    │
    ▼
[Data Validator] ── invalid ──▶ DataRejected (alert, no signal)
    │
    ▼
[Market Filters: open/closed, session, rollover, spread, news] ── blocked ──▶ SignalSuppressed
    │
    ▼
[Strategies] ──▶ SignalProposed
    │
    ▼
[Predictors] (no-op until Phase 7) ──▶ SignalScored
    │
    ▼
[Risk Chain] ── reject ──▶ SignalRejected (reason logged)
    │
    ▼
SignalApproved ──▶ [Notifier → Telegram] and [Store]
    │
    └──▶ [Execution Router] (no-op until Phase 9) ──▶ Broker ──▶ TradeClosed ──▶ [Evaluator]
```

Benefits: one pipeline for backtest, replay, live, and paper (no backtest-vs-live drift); full audit trail; new components subscribe to events without changing existing code; every signal and outcome becomes a labeled example for later learning.

### 4.3 Ports (stable interfaces)

```python
class DataProvider(Protocol):
    def get_candles(self, symbol, timeframe, limit, end=None, price="BA") -> pd.DataFrame: ...  # B/A/M bid-ask-mid

class Strategy(Protocol):
    name: str; version: str; warmup_bars: int
    def generate(self, candles, ctx) -> Sequence[Signal]: ...

class RiskRule(Protocol):
    name: str
    def check(self, signal, state) -> RiskDecision: ...

class Predictor(Protocol):            # used from Phase 7
    name: str; version: str
    def score(self, signal, features: dict) -> float: ...

class Notifier(Protocol):  def send(self, message, level="info") -> None: ...
class Broker(Protocol):    # used from Phase 9
    def place_order(self, req) -> OrderResult: ...
    def positions(self) -> Sequence[Position]: ...
    def close(self, position_id) -> None: ...
class Clock(Protocol):     def now(self) -> datetime: ...
class Store(Protocol):     def save_signal(self, s) -> None: ...; def get_open_signals(self) -> Sequence[Signal]: ...
```

### 4.4 Design rules
- Immutable, typed domain models; invalid states cannot be constructed (e.g. BUY with stop above entry raises an error).
- Plugin registry: new strategy = one file + one config entry.
- Every signal records `strategy`, `strategy_version`, `model_version` (if any), `config_hash`, and git `code_version`, so any past signal can be reproduced.
- Config is schema-validated at startup; invalid or unknown keys stop the bot.
- All time is UTC and timezone-aware; no direct `datetime.now()` (an injected `Clock` is used).
- No OS-specific code in the core; OS-specific adapters (MT5) are isolated and optional.

---

## 5. Forex-Specific Design

### 5.1 Calendar and sessions (`fx/calendar.py`)
- Market closes Friday ~17:00 New York time and reopens Sunday ~17:00 New York time. No signals while closed; stale-data alerts are suppressed over the weekend.
- Daily rollover (~17:00 New York): spreads widen; signals are suppressed in a configurable window around it.
- DST: compute the 17:00 New York anchor from the New York time zone, never a hardcoded UTC hour; test both DST transitions.
- Sessions (Tokyo, London, New York) are computed with DST; each strategy declares which sessions it trades.
- Holiday blackout list (Christmas/New Year, etc.).

### 5.2 Costs and fill realism
- Use bid and ask candles. BUY fills at ask and exits at bid; SELL fills at bid and exits at ask. This is a common source of over-optimistic backtests, so it gets dedicated tests.
- Spread widening around rollover/news; small slippage model; commission if your broker charges it.
- Intraday signals should normally close before rollover (avoids swap/financing complexity).
- Forex volume is tick volume, so avoid volume-based logic.

### 5.3 Pips and sizing (`fx/pips.py`, `fx/sizing.py`)
- Pip size is 0.0001 for most pairs, 0.01 for JPY pairs, and instrument-specific for gold; read it from instrument metadata rather than hardcoding.
- Units = (equity x risk%) / (stop distance converted to account currency). Cross-currency conversion is covered by hand-computed golden tests.
- Signal messages show entry, SL, TP in price and in pips.

### 5.4 News filter
- Start with a manually maintained `news_blackout.csv` (central bank decisions, NFP, CPI). No API dependency at first; upgrade later.

### 5.5 Starter strategies
1. **Trend pullback (primary):** 1h trend from the 200 EMA and its slope; 15m entry when RSI recovers from a pullback; ATR-based SL/TP; London and London/New York overlap only.
2. **Session breakout:** break of the Asian range at the London open, with ATR and spread filters.
3. **EMA cross + ADX filter:** only when ADX shows a trend.

### 5.6 Portfolio risk note
EUR/USD and GBP/USD are highly correlated and many pairs share USD exposure. A **net currency exposure** risk rule prevents stacking the same bet.

---

## 6. Data Sources (no account needed to begin)

### 6.1 Sources

| Purpose | Source | Notes |
|---------|--------|-------|
| Backtest history | Dukascopy or HistData (free M1 downloads) | Verify current terms and each source's timestamp/DST convention |
| Live data (preferred) | OANDA practice API (v20), bid/ask candles | Open account later; availability depends on country |
| Live data (fallback 1) | MetaTrader 5 demo + `MetaTrader5` package | **Windows only**, so fine on your laptop, not on a Linux cloud VM |
| Live data (fallback 2) | Twelve Data / Alpha Vantage free tiers | Small daily request limits; cache aggressively; verify current limits |
| Crypto (Phase 8) | `ccxt` public endpoints | No key needed for data |

### 6.2 Cross-checking
Download history, resample to 15m/1h, and compare a sample against OANDA candles once available to catch feed and time-zone differences.

### 6.3 Because OANDA comes later
Phase 1 builds the OANDA adapter against recorded sample responses (contract tests) so it is ready, then enabled the day the account is opened. The pipeline already runs end to end on historical replay without it.

---

## 7. Built-in Quality System (the "bug-free" part)

### 7.1 Prevention
- `ruff` (lint/format), `mypy --strict` on domain code, pre-commit hooks, CI on GitHub Actions (free), pinned dependencies, small pure functions, side effects only in adapters.

### 7.2 Test pyramid

| Layer | What it proves | Tooling |
|-------|----------------|---------|
| Unit | Indicators, pip math, sizing, risk rules | `pytest` |
| Property-based | Invariants over thousands of random inputs | `hypothesis` |
| Golden | Strategy on fixed data yields an exact, reviewed signal list | fixtures |
| No-look-ahead | A signal at time T never uses data after T | custom |
| Calendar | DST, weekend open/close, rollover windows | fixed dates |
| Bid/ask | Correct fill and exit sides | `pytest` |
| Contract | Every data/broker adapter obeys its port | shared suite |
| Recorded-API | Provider parsing against saved real responses, offline | `vcrpy`/JSON |
| Integration/replay | Whole pipeline over history matches expected output | `ReplayProvider` |
| Parity | Live and backtest logic give identical signals on identical data | custom |
| Chaos | Network errors, rate limits, bad data, DB lock, Telegram failure | fault-injecting fakes |
| Mutation | Tests actually catch bugs | `mutmut` (periodic) |

Targets: 90%+ coverage on domain code, 100% on risk, sizing and pip math.

### 7.3 Key tests to write first
```python
def test_no_lookahead(strategy, candles):
    full = strategy.generate(candles, ctx)
    for i in range(strategy.warmup_bars, len(candles), 25):
        prefix = strategy.generate(candles.iloc[:i], ctx)
        expected = [s for s in full if s.timestamp <= candles.index[i - 1]]
        assert signature(prefix) == signature(expected)[-len(prefix) :]


@given(signals())
def test_signal_invariants(s):
    if s.side == "BUY":
        assert s.stop_loss < s.entry < s.take_profit
    if s.side == "SELL":
        assert s.take_profit < s.entry < s.stop_loss
    assert s.risk_reward > 0


def validate_candles(df, timeframe, calendar):
    assert df.index.is_monotonic_increasing and not df.index.has_duplicates
    assert (df.high >= df[["open", "close"]].max(axis=1)).all()
    assert (df.low <= df[["open", "close"]].min(axis=1)).all()
    assert no_unexpected_gaps(df.index, timeframe, calendar)
    assert (df.ask_close >= df.bid_close).all()
```

### 7.4 Built-in self-test (`tradingagent selftest`)
Runs on startup, before each session, in CI, and from Telegram (`/selftest`). On a critical failure the bot refuses to send signals and alerts you.

Checks: config schema, clock sanity, calendar logic vs. known dates, database integrity and round trip, data provider freshness (market-hours aware), indicator known-answer tests, strategy golden dataset, risk chain known cases, notifier dry run, short replay parity, model check (when a model exists), kill switch.

### 7.5 Runtime guards
Data gate, staleness check (market-hours aware), idempotent signal IDs, circuit breakers (consecutive errors, consecutive losses, daily loss limit), API rate-limit budget, heartbeat to a free uptime monitor (healthchecks.io free tier), kill switch (env flag + Telegram `/pause`), sanity limits (absurd stops, tiny R:R, price far from quote), per-pair error isolation.

### 7.6 Change-safety workflow
Failing test first; pre-commit then CI with selftest; new or changed strategies must pass backtest acceptance before enabling; every new strategy/parameter set/model runs in **shadow mode** before it can send alerts or orders; changelog, tags, one-command rollback.

---

## 8. AI and Self-Learning (added after the forward test)

### 8.1 Principle
The bot may become self-learning and self-improving, but in a controlled way: collect data on every decision, learn **offline** on a schedule, test every proposed improvement against strict gates, shadow-test it, and promote only with your approval. It never rewrites its own live logic unsupervised. Learning does not guarantee profit.

### 8.2 What may change vs. what never changes

| May adapt (within bounds) | Needs your approval | Never changed by learning |
|---------------------------|---------------------|---------------------------|
| Strategy on/off (demote to shadow) | Promoting a model or parameter set to live | Risk limits (daily loss, max size) |
| Allocation weights within preset min/max | Enabling a new strategy | Kill switch and circuit breakers |
| Confidence scores | Moving from signals to execution | Self-test checks and test suite |
| Thresholds inside preset ranges | Widening any bound | Safety-layer code |

### 8.3 Learning ladder (starts after Phase 5)

| Step | Phase | What it does |
|------|-------|--------------|
| L1 Feedback analytics | 6 | Performance by strategy x pair x session x regime with confidence intervals; auto-demote significantly underperforming segments to shadow; alert you |
| L2 Champion/challenger tuning | 6 | Bounded walk-forward parameter search produces a challenger; must beat the champion out-of-sample, be stable under +/-20% changes, survive doubled costs, pass a multiple-testing correction (e.g. deflated Sharpe), then a shadow period, then your approval |
| L3 ML meta-labeling | 7 | Rules still create signals; a model (logistic regression or gradient boosting) estimates the chance each signal reaches TP before SL and filters low-probability ones. Labels come from years of historical replays plus live outcomes; time-ordered splits with purging and embargo; calibration checks; model registry with versions; shadow first; automatic fallback if live calibration degrades |
| L4 Regime detection + allocation | 11+ | Classify trending/ranging/high-volatility; allocate across strategies with a bandit approach and min/max weights |
| L5 Reinforcement learning | optional | Research only; data-hungry and overfit-prone |
| L6 LLM helper | 11+ | Summarizes news, explains signals, drafts post-mortems, proposes ideas. Never deploys anything directly |

### 8.4 Self-improvement loop
```
Signals (live/shadow) → Outcomes + context → Scheduled learning job
→ Challenger → Gauntlet (tests, out-of-sample, robustness, cost stress, multiple-testing check)
→ Shadow forward test → Your approval (Telegram) → Promote to champion (rollback always available)
→ back to collecting data
```

### 8.5 Pitfalls and defenses

| Pitfall | Defense |
|---------|---------|
| Overfitting / data snooping | Held-out final test, walk-forward, multiple-testing correction, stability checks |
| Look-ahead / label leakage | No-look-ahead tests extended to features; purged and embargoed validation |
| Too little data | Generate labels from long historical replays; simple models first; minimum sample sizes before any action |
| Markets change | Rolling windows, drift monitoring, scheduled retraining, fallback to previous champion |
| Feedback loops | Baseline always runs in shadow; log what vetoed signals would have done |
| Silent degradation | Regular reports, calibration tracking, drift alerts |
| Training/serving skew | One shared `features.py` used by both training and live code |

---

## 9. Project Structure

```
trading-agent/
├── README.md  CHANGELOG.md  pyproject.toml  requirements.lock  Dockerfile  .env.example
├── .pre-commit-config.yaml
├── .github/workflows/ (ci.yml, signals.yml, learning.yml)
├── config/ (settings.yaml, symbols.yaml, strategies.yaml, risk.yaml, learning.yaml, news_blackout.csv)
├── data/                          # gitignored: sqlite db, cached candles, models
├── docs/ (architecture.md, decisions/, runbook.md)
├── src/tradingagent/
│   ├── cli.py                     # run, backtest, replay, selftest, learn, report
│   ├── config/                    # pydantic schemas + loader
│   ├── domain/                    # models.py, events.py, errors.py
│   ├── ports/
│   ├── pipeline/                  # orchestrator, event_bus, scheduler
│   ├── fx/                        # calendar.py, pips.py, sizing.py, spreads.py
│   ├── filters/                   # session.py, rollover.py, news.py, spread.py
│   ├── strategies/                # registry, trend_pullback, session_breakout, ema_adx
│   ├── indicators/
│   ├── risk/                      # chain.py, rules/, sizing.py
│   ├── evaluation/                # outcome_tracker.py, metrics.py
│   ├── backtest/                  # runner.py, walk_forward.py, reports.py
│   ├── learning/                  # dataset_builder, features, analytics, tuner, validation,
│   │                              # models/, registry, drift, allocator, promotion, reports  (Phase 6+)
│   ├── selftest/                  # runner.py, checks/, golden/
│   ├── guards/                    # data_validator, circuit_breaker, kill_switch, watchdog
│   └── adapters/
│       ├── data/ (replay_provider.py, oanda_provider.py, mt5_provider.py, twelvedata_provider.py, ccxt_provider.py, cache.py)
│       ├── notify/ (telegram.py, console.py)
│       ├── storage/ (sqlite_store.py, migrations/)
│       ├── brokers/ (paper_broker.py, oanda_broker.py, ccxt_broker.py)
│       └── clock.py
├── tests/ (unit/, property/, golden/, contract/, integration/, chaos/, fixtures/)
└── scripts/ (download_history.py, export_signals_csv.py)
```

---

## 10. Configuration (starter)

```yaml
# config/symbols.yaml
forex:
  enabled: true
  provider: replay            # replay -> oanda (or mt5/twelvedata) once an account exists
  symbols: ["EUR_USD", "GBP_USD", "USD_JPY", "AUD_USD", "XAU_USD"]
  timeframes: ["15m", "1h"]
  price_components: "BA"
  rollover_blackout_minutes: [-15, 30]
crypto: {enabled: false}      # Phase 8

# config/strategies.yaml
trend_pullback:
  enabled: true
  mode: shadow                # shadow | live | off
  version: "1.0.0"
  sessions: ["london", "london_ny_overlap"]
  params: {trend_tf: "1h", ema_trend: 200, rsi_period: 14, rsi_pullback_level: 40,
           atr_period: 14, sl_atr_mult: 1.5, tp_atr_mult: 3.0, max_spread_pips: 1.5}

# config/risk.yaml
risk_per_trade_pct: 0.5
min_risk_reward: 1.5
max_open_signals: 3
max_net_currency_exposure_pct: 1.5
daily_loss_limit_r: 3
consecutive_loss_pause: 4
cooldown_candles: 4
max_stop_distance_atr: 4

# config/learning.yaml
enabled: false                # turn on after the forward test
min_trades_per_segment: 100
tuner:
  bounds: {rsi_pullback_level: [35, 45], sl_atr_mult: [1.2, 2.0], tp_atr_mult: [2.0, 4.0]}
  max_trials_per_run: 200
  require_human_approval: true
model: {type: gradient_boosting, purge_bars: 20, embargo_bars: 20, shadow_days_before_promotion: 28}

# config/settings.yaml
mode: signal_only             # signal_only | paper | live_manual | live_auto
timezone: UTC
selftest_on_start: true
```

`.env.example`: `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `TELEGRAM_ADMIN_CHAT_ID`, `OANDA_API_KEY`, `OANDA_ACCOUNT_ID`, `TWELVEDATA_API_KEY`, `HEALTHCHECK_URL`.

---

## 11. Key Code Skeletons

```python
def on_candle_closed(evt, d):
    candles = d.data.get_candles(evt.symbol, evt.timeframe, limit=500, price="BA")
    candles = drop_forming_candle(candles, d.clock.now(), evt.timeframe)
    problems = validate_candles(candles, evt.timeframe, d.calendar)
    if problems:
        d.store.log_event(DataRejected(evt, problems))
        d.notify.send_admin(problems)
        return
    if not d.calendar.is_market_open(d.clock.now()):
        return
    blocked = d.filters.blocked(evt, candles)
    if blocked:
        d.store.log_event(SignalSuppressed(evt, blocked))
        return
    for strat in d.strategies.active():
        for sig in strat.generate(candles, d.ctx(evt)):
            d.store.log_event(SignalProposed(sig))
            sig = d.predictors.apply(sig)  # no-op until Phase 7
            decision = d.risk.check(sig, d.state())
            if not decision.approved:
                d.store.log_event(SignalRejected(sig, decision.reason))
                continue
            if d.store.exists(sig.id):
                continue  # idempotency
            d.store.save_signal(sig)
            if strat.mode == "live":
                d.notify.send(format_signal(sig))
            d.execution.route(sig)  # no-op in signal_only mode
```

```python
def run_selftest(deps):
    results = []
    for check in CHECKS:
        try:
            results.append(check.run(deps))
        except Exception as e:
            results.append(
                CheckResult(check.name, ok=False, detail=repr(e), critical=check.critical)
            )
    report = SelfTestReport(results)
    if report.has_critical_failure():
        deps.kill_switch.engage(reason="selftest failed")
        deps.notify.send_admin(report.summary())
    return report
```

```python
def evaluate_challenger(champion, challenger, data, cfg):  # Phase 6
    oos = walk_forward_compare(champion, challenger, data.recent_window)
    stab = parameter_stability(challenger, data, pct=0.20)
    stress = rerun_with_costs(challenger, data, cost_multiplier=2.0)
    dsr = deflated_sharpe(challenger, n_trials=cfg.tuner.trials_tried)
    return PromotionReport(
        ok=(oos.better and stab.stable and stress.positive and dsr > 0),
        evidence=[oos, stab, stress, dsr],
    )  # sent for your approval; never auto-live
```

---

## 12. Backtest and Validation Plan

1. **Data:** 3+ years of M1 forex data resampled to 15m/1h, covering trending, ranging, volatile and low-liquidity periods.
2. **Costs:** real bid/ask spread (widened at rollover/news), slippage.
3. **Split:** 60% design, 20% validation, 20% untouched final test (looked at once).
4. **Walk-forward:** rolling optimize-then-test windows.
5. **Robustness:** parameters +/-20%, other pairs, doubled costs, shifted start times.
6. **Acceptance (suggested):** positive expectancy after costs, profit factor above ~1.3, 100+ trades, tolerable drawdown, consistency across years and sessions.
7. **Forward test:** 4-8 weeks of shadow/live signals; compare with backtest. Large divergence means investigate before continuing.

---

## 13. Deployment: Windows First, Cloud Optional

### 13.1 Windows laptop (start here)
- Install Python 3.11+, Git, and use a virtual environment (or WSL2 if you prefer a Linux-like setup).
- Schedule runs with **Windows Task Scheduler** (or APScheduler in a small always-running process) shortly after each candle close (e.g. :00:05, :15:05, :30:05, :45:05).
- Prevent sleep during market hours (power settings), and keep a stable internet connection.
- The laptop is a single point of failure: heartbeat monitoring tells you if it goes offline.
- MT5 (optional fallback data) works here because it is Windows-only.

### 13.2 Cloud VM (later, optional)
| Option | Cost | Notes |
|--------|------|-------|
| Oracle Cloud Always Free VM | Free | 24/7; signup can be difficult; Linux, so **no MT5**, use OANDA/Twelve Data |
| Small VPS | ~$4-6/month | Reliable; Linux (or a pricier Windows VPS if MT5 is needed) |
| GitHub Actions cron | Free (limits) | Inexact timing; no persistent disk; OK for 15m+ signal checks with stored state |

- Use Docker so the same image runs on laptop, CI and server.
- Keep OS-specific code (MT5) behind its adapter so moving to Linux needs only a config change.
- Learning jobs run on a schedule (e.g. weekends when forex is closed), separate from the live signal process.

---

## 14. Observability, Costs and Safety

### Observability
Structured JSON logs; heartbeat monitor; daily Telegram summary (signals sent, rejected with reasons, outcomes, errors); weekly performance and drift report; alerts for selftest failure, stale data, repeated errors, circuit-breaker trips, missing heartbeat.

### Costs
**Free stack:** Python, pandas, pandas-ta, pytest, hypothesis, mypy, ruff, scikit-learn, LightGBM, SQLite, Telegram Bot API, GitHub + Actions, OANDA practice account, Dukascopy/HistData history, healthchecks.io free tier, ccxt later.

**Low-cost upgrades:** small VPS ($4-6/month), better forex data (Twelve Data / Polygon starter, ~$10-30/month), hosted database (free tier, then ~$0-10/month), TradingView Essential for chart alerts. Prices, limits and terms change, so verify before relying on them.

### Safety checklist
- [ ] Secrets only in `.env` / GitHub Secrets; `.env` in `.gitignore`
- [ ] Later broker keys: trade permission only, no withdrawal capability, IP-restricted where possible
- [ ] Kill switch tested and reachable from Telegram
- [ ] Daily loss limit and consecutive-loss pause active; learning cannot modify them
- [ ] Every signal has a stop-loss
- [ ] UTC everywhere; injected clock only; DST and weekend tests passing
- [ ] Idempotent runs; no duplicate alerts
- [ ] Selftest passes before each session
- [ ] Heartbeat monitor configured
- [ ] Shadow mode for every new strategy, parameter set and model
- [ ] Human approval for every promotion
- [ ] Check legal and regulatory rules for your country (broker availability, leverage limits, rules on sharing signals)

---

## 15. Phase Exit Criteria

| Phase | Must be true to proceed |
|-------|-------------------------|
| 0 | CI green; empty pipeline runs end to end in tests; `selftest` exists; runs on your Windows setup |
| 1 | Historical data downloaded, cached and validated; calendar tests (DST, weekend, rollover) pass; OANDA adapter passes contract tests against recorded responses |
| 2 | Golden, property and no-look-ahead tests pass; pip and sizing tests pass |
| 3 | Backtest runs through the real pipeline; parity and bid/ask tests pass; acceptance criteria met out of sample |
| 4 | Live feed working (OANDA demo or fallback); 1 week unattended with no duplicates or unhandled errors; selftest and heartbeat working |
| 5 | Forward-test results consistent with the backtest after costs over 4-8 weeks |
| 6 | Analytics job runs on schedule; demotion/promotion rules tested; challenger gauntlet works end to end on history |
| 7 | Model passes purged walk-forward validation and calibration; shadow period shows clear benefit over baseline; rollback tested |
| 8 | Crypto provider passes the same contract tests; crypto filters tested |
| 9 | Paper orders match signals; kill switch and limits proven by chaos tests |
| 10 | Smallest size, manual approval, hard daily cap; scale only after sustained consistent results |

---

## 16. First Two Weeks (no broker account needed)

**Week 1**
1. Install Python 3.11+, Git, VS Code on your Windows laptop; create the repo, `pyproject.toml`, pre-commit (ruff, mypy) and the CI workflow.
2. Create the Telegram bot via @BotFather; store token and chat ID in `.env`.
3. Define domain models, events and ports with invariant tests.
4. Build `FakeClock`, `ReplayProvider`, an in-memory store and a console notifier.
5. Implement the orchestrator with a dummy strategy; prove the pipeline in tests.
6. Add the `selftest` skeleton (config, clock, database checks).

**Week 2**
1. Implement `fx/calendar.py` (open/close, rollover, sessions, DST) with date-based tests.
2. Write `download_history.py` and fetch a few years of EUR/USD M1 data; resample, cache and validate it.
3. Implement `pips.py` and FX sizing with hand-computed golden tests.
4. Implement indicators with golden tests.
5. Implement `trend_pullback` with golden, property and no-look-ahead tests.
6. Open the OANDA practice account and write the OANDA adapter against recorded responses.

---

## 17. Honest Limits

- No plan guarantees zero bugs or profits. This design catches problems early, fails safe, and makes every decision auditable.
- A strong backtest does not guarantee live results; the forward test exists to expose the gap.
- Self-learning helps you notice what works and what has stopped working. It does not remove market risk, and a model that looks great in testing can fail live.
- Free data and APIs can change terms, limits or reliability.
- Treat the bot as a decision-support tool until it has a long, verified track record.
