"""One pass of the pipeline for a closed candle.

CandleClosed -> kill switch -> data gate -> market filters -> strategies -> predictors
-> risk chain -> store/notify/execute. Every decision is published as an event.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from tradingagent.adapters.notify.formatting import SignalContext, format_signal
from tradingagent.adapters.storage.candle_archive import CandleArchive
from tradingagent.adapters.storage.digest_state import AlertState, DigestState
from tradingagent.adapters.storage.trade_journal import session_of
from tradingagent.config.schemas import AppConfig
from tradingagent.domain.events import (
    CandleClosed,
    ComponentError,
    DataRejected,
    OutcomeResolved,
    SignalApproved,
    SignalProposed,
    SignalRejected,
    SignalSuppressed,
)
from tradingagent.domain.models import PortfolioState, Signal, StrategyContext
from tradingagent.evaluation.outcome_tracker import resolve_signal
from tradingagent.filters.chain import FilterChain
from tradingagent.fx.calendar import FxCalendar, fx_trading_day
from tradingagent.fx.pips import default_spec, price_to_pips
from tradingagent.fx.sizing import (
    floor_to_lot_step,
    quote_to_account_rate,
    risk_for_units,
    units_for_risk,
)
from tradingagent.guards.data_validator import validate_candles
from tradingagent.guards.kill_switch import KillSwitch
from tradingagent.learning.overrides import OverrideStore
from tradingagent.learning.proposals import ProposalStore
from tradingagent.learning.registry import ModelRegistry
from tradingagent.pipeline.event_bus import EventBus
from tradingagent.pipeline.execution import NoOpExecutionRouter
from tradingagent.pipeline.predictors import PredictionContext, PredictorChain
from tradingagent.ports import Clock, DataProvider, ExecutionRouter, Notifier, Store, Strategy
from tradingagent.risk.chain import RiskChain
from tradingagent.risk.limits import check_stop_distance_atr
from tradingagent.risk.rules.volatility_sizing import VolatilityPositionSizer
from tradingagent.risk.state import build_portfolio_state
from tradingagent.utils.timeutils import drop_forming_candle, timeframe_to_timedelta

logger = logging.getLogger(__name__)


# Persistent HTF alert de-duplication, keyed on (symbol, timeframe, gap_start,
# gap_end) with a 24-hour re-alert window. Lives in `AlertState` on disk so the
# alert cache survives worker process restarts (Finding 4).
_HTF_ALERT_STATE: AlertState | None = None

# Keys seen in the current cycle, used to reconcile (drop healed gaps) at the
# end of each cycle so a healed gap re-alerts if it re-occurs.
_HTF_SEEN_KEYS: set[str] = set()

# Cache of data problems already logged during the current process, so a
# persistent historical gap doesn't spam the log once per candle during backfill.
# Key: (symbol, timeframe, problem_string)
_DATA_WARNING_CACHE: set[tuple[str, str, str]] = set()

# Per-reason suppression counters for the daily digest:
# (symbol, timeframe, reason, fx_trading_day) -> count of SignalSuppressed events
# emitted for that key while the cycle was running. Reset by reconcile_suppressions()
# at each cycle end so the digest only counts suppressions from the day just ended.
_SUPPRESSION_COUNTS: dict[tuple[str, str, str, date], int] = {}


def _count_suppression(symbol: str, timeframe: str, reason: str, now: datetime) -> None:
    """Increment the per-reason suppression counter for the given candle (per trading day)."""
    _SUPPRESSION_COUNTS[(symbol, timeframe, reason, fx_trading_day(now))] = (
        _SUPPRESSION_COUNTS.get((symbol, timeframe, reason, fx_trading_day(now)), 0) + 1
    )


def suppression_counts_for_day(day: date) -> dict[tuple[str, str, str], int]:
    """Snapshot of suppression counts keyed by (symbol, timeframe, reason) for `day`."""
    return {
        (symbol, timeframe, reason): count
        for (symbol, timeframe, reason, d), count in _SUPPRESSION_COUNTS.items()
        if d == day
    }


def reset_suppressions_for_day(day: date) -> None:
    """Drop suppression counters for `day` after its digest has been sent."""
    global _SUPPRESSION_COUNTS
    _SUPPRESSION_COUNTS = {
        key: count for key, count in _SUPPRESSION_COUNTS.items() if key[3] != day
    }


# Shadow alerts sent per trading day (to cap the PAPER (shadow) flood).
_SHADOW_ALERT_COUNTS: dict[date, int] = {}


def _shadow_alert_count(day: date) -> int:
    return _SHADOW_ALERT_COUNTS.get(day, 0)


def _increment_shadow_alert(day: date) -> None:
    _SHADOW_ALERT_COUNTS[day] = _shadow_alert_count(day) + 1


def reset_shadow_alerts_for_day(day: date) -> None:
    """Drop shadow-alert counters for `day` after its digest has been sent."""
    global _SHADOW_ALERT_COUNTS
    _SHADOW_ALERT_COUNTS = {d: c for d, c in _SHADOW_ALERT_COUNTS.items() if d != day}


def reconcile_shadow_alerts(today: date | None = None) -> None:
    """Drop shadow-alert counters older than `today` so long-running workers don't leak memory.

    `today` defaults to the real FX trading day; callers running in tests or replay
    should pass the day they keyed counters under so reconciliation is deterministic.
    """
    global _SHADOW_ALERT_COUNTS
    today = today or fx_trading_day(datetime.now(UTC))
    _SHADOW_ALERT_COUNTS = {d: c for d, c in _SHADOW_ALERT_COUNTS.items() if d == today}


def _settings_shadow_alerts(d: Deps) -> bool:
    """True when shadow signals should also be messaged as PAPER (shadow) alerts."""
    return d.config is not None and d.config.settings.shadow_alerts


def _format_shadow_alert(signal: Signal, d: Deps) -> str:
    """A one-line shadow alert labelled PAPER so no one mistakes it for a live alert."""
    return (
        f"PAPER (shadow) {signal.symbol} {signal.side.value} [{signal.strategy}] "
        f"@ {signal.entry:.5f} SL {signal.stop_loss:.5f} TP {signal.take_profit:.5f} "
        f"→ {signal.risk_reward:.1f}R · {signal.reason}"
    )


def reconcile_suppressions(today: date | None = None) -> None:
    """Drop suppression counters older than `today` so long-running workers don't leak memory.

    `today` defaults to the real FX trading day; callers running in tests or replay
    should pass the day they keyed counters under so reconciliation is deterministic.
    """
    global _SUPPRESSION_COUNTS
    today = today or fx_trading_day(datetime.now(UTC))
    _SUPPRESSION_COUNTS = {
        key: count for key, count in _SUPPRESSION_COUNTS.items() if key[3] == today
    }


def _alert_state(d: Deps) -> AlertState:
    """Lazily build the persistent alert store next to the digest state."""
    global _HTF_ALERT_STATE
    if _HTF_ALERT_STATE is None:
        base = (d.data_dir or Path(".")) / "state"
        base.mkdir(parents=True, exist_ok=True)
        _HTF_ALERT_STATE = AlertState(base / "alert_state.json")
    return _HTF_ALERT_STATE


def reconcile_alert_state() -> None:
    """Drop alert keys not seen this cycle — healed gaps re-alert if they return.

    Called once per cycle end (from run_shutdown). Clears the seen-key set so
    the next cycle starts fresh.
    """
    global _HTF_ALERT_STATE, _HTF_SEEN_KEYS
    if _HTF_ALERT_STATE is not None:
        _HTF_ALERT_STATE.reconcile(_HTF_SEEN_KEYS)
        _HTF_SEEN_KEYS = set()


def _maybe_alert_htf_problem(d: Deps, symbol: str, timeframe: str, gaps: list[str]) -> None:
    """Send admin alert for HTF data problem once per unique gap.

    Keyed on (symbol, timeframe, gap_start, gap_end) rather than the whole
    problem string, so different gaps on the same pair each alert once. A healed
    gap (absent next cycle) clears its key and re-alerts if it returns.
    """
    import re
    from datetime import UTC as _UTC
    from datetime import datetime as _datetime

    alert_state = _alert_state(d)
    now = d.clock.now()
    # Extract gap start/end timestamps from problem strings for the alert key.
    # validate_candles emits e.g. "3 gap(s) unexplained by market closure,
    # first 2026-12-25 00:00:00+00:00". Extracted values are validated strictly
    # (Finding 3): they are only ever used as a JSON key in alert_state.json —
    # never as a filesystem path or shell argument — and a malformed timestamp
    # degrades to an empty key so it cannot collide or confuse reconciliation.
    gap_start = gap_end = ""
    for g in gaps:
        m = re.search(r"(\d{4}-\d{2}-\d{2}[\sT]\d{2}:\d{2}:\d{2}[^\s,]*)", g)
        if not m:
            continue
        try:
            parsed = _datetime.fromisoformat(m.group(1).replace(" ", "T"))
        except ValueError:
            continue
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=_UTC)
        gap_start = gap_end = parsed.isoformat()
        break
    _HTF_SEEN_KEYS.add(f"{symbol}|{timeframe}|{gap_start}|{gap_end}")
    if not alert_state.should_alert(symbol, timeframe, gap_start, gap_end):
        return
    detail = f"{timeframe} data unusable: {gaps}"
    d.bus.publish(ComponentError(at=now, component="data_provider", detail=detail))
    _admin(d, f"{symbol} {detail}")
    alert_state.record(symbol, timeframe, gap_start, gap_end)


@dataclass(frozen=True, slots=True)
class ActiveStrategy:
    strategy: Strategy
    mode: Literal["live", "shadow"] = "shadow"  # shadow: stored and logged, never sent


@dataclass
class Deps:
    data: DataProvider
    clock: Clock
    store: Store
    notify: Notifier
    strategies: list[ActiveStrategy]
    risk: RiskChain
    kill_switch: KillSwitch
    filters: FilterChain = field(default_factory=FilterChain)
    predictors: PredictorChain = field(default_factory=PredictorChain)
    execution: ExecutionRouter = field(default_factory=NoOpExecutionRouter)
    bus: EventBus = field(default_factory=EventBus)
    market: str = "forex"
    history_limit: int = 500
    max_gap_bars: int | None = None
    calendar: FxCalendar | None = None
    outcome_max_bars: int = 48
    slippage: float = 0.0
    overrides: OverrideStore | None = None
    archive: CandleArchive | None = None
    digest_state: DigestState | None = None
    config: AppConfig | None = None
    config_dir: Path | None = None
    data_dir: Path | None = None
    proposals: ProposalStore | None = None
    registry: ModelRegistry | None = None
    account_equity: float = 100.0  # from GitHub Secret, default for tests
    account_currency: str = "USD"  # from config
    risk_per_trade_pct: float = 0.5
    max_stop_distance_atr: float = 4.0
    lot_step_units: int = 1000  # broker's minimum step (0.01 lot at 100,000 units/lot)
    vol_sizer: VolatilityPositionSizer | None = None  # optional: adjusts size by ATR percentile
    market_regime: Any | None = None  # optional: MarketRegime adapter for regime-aware gating
    journal: Any | None = None  # optional: TradeJournal for expectancy tracking
    online_model: Any | None = None  # optional: OnlineModel for signal confidence suppression

    def __post_init__(self) -> None:
        self.bus.subscribe(self.store.log_event)  # every event is persisted

    def state(self) -> PortfolioState:
        return build_portfolio_state(self.store, self.clock.now())


def _effective_mode(
    d: Deps, active: ActiveStrategy, symbol: str, sessions: frozenset[str] | None
) -> str:
    """Override-resolved mode (demotions lower it), then blocked segments lower it further."""
    mode: str = active.mode
    if d.overrides is not None:
        mode = d.overrides.effective_mode(active.strategy.name, mode)
        if mode == "live" and d.overrides.is_blocked(active.strategy.name, symbol, sessions):
            mode = "shadow"
    return mode


def _is_live(d: Deps, strategy_name: str, symbol: str, at: datetime) -> bool:
    sessions = d.calendar.active_sessions(at) if d.calendar is not None else None
    return any(
        _effective_mode(d, a, symbol, sessions) == "live"
        for a in d.strategies
        if a.strategy.name == strategy_name
    )


def _model_veto(d: Deps, signal: Signal) -> str | None:
    """Reason to reject when an ACTIVE model scored the signal below its threshold."""
    model = d.overrides.model() if d.overrides is not None else None
    if model is None or model["mode"] != "active" or signal.confidence is None:
        return None  # shadow mode only scores; no score means fall back to the plain rules
    if signal.confidence < model["threshold"]:
        return (
            f"model {model['name']}@{model['version']} scored "
            f"{signal.confidence:.2f} < {model['threshold']:.2f}"
        )
    return None


def _admin(d: Deps, message: str) -> None:
    """Admin alerts must never crash the pipeline."""
    try:
        d.notify.send_admin(message)
    except Exception:
        logger.exception("admin notification failed")


@dataclass(frozen=True, slots=True)
class SizedSignal:
    """A position size, the risk it carries and the size it was calculated from."""

    units: int
    risk_pct: float
    target_units: int


def _size_signal(
    signal: Signal,
    d: Deps,
    candles: pd.DataFrame,
    lot_step_units: int = 1000,
    vol_sizer: VolatilityPositionSizer | None = None,
) -> SizedSignal | None:
    """Position size in units and the risk it carries, in percent of equity.

    The size is floored to the broker's lot step; a target below one step is raised to the
    minimum (a 0.01 lot still risks more than the budget on a small account - the message
    reports the real number). Returns None when the signal cannot be sized at all.

    When `vol_sizer` is provided, `risk_per_trade_pct` is replaced by the volatility-adjusted
    value so position size scales with recent ATR percentile.
    """
    spec = default_spec(signal.symbol)
    prices = {signal.symbol: signal.entry}
    try:
        quote_to_account = quote_to_account_rate(spec, d.account_currency, prices)
    except KeyError:
        # no cross rate available: treat the quote currency as the account currency
        quote_to_account = 1.0

    risk_pct = d.risk_per_trade_pct
    if vol_sizer is not None:
        risk_pct = vol_sizer.adjusted_risk_pct(candles)

    try:
        target = units_for_risk(
            d.account_equity,
            risk_pct,
            signal.risk_distance,
            quote_to_account,
        )
    except ValueError:
        return None

    units = floor_to_lot_step(target, lot_step_units)
    if units <= 0:
        return None
    risk = risk_for_units(units, signal.risk_distance, quote_to_account)
    return SizedSignal(
        units=units,
        risk_pct=risk / d.account_equity * 100.0,
        target_units=target,
    )


def _spread_of(candles: pd.DataFrame, symbol: str) -> tuple[float | None, bool]:
    """The spread of the last bar in pips, and whether it was assumed rather than quoted.

    Frames from a mid-price source carry an assumed spread (`synthetic_spread` marks them);
    only a real bid/ask feed gives a spread that was actually quoted.
    """
    if candles.empty or "bid_close" not in candles.columns or "ask_close" not in candles.columns:
        return None, False
    last = candles.iloc[-1]
    spread = price_to_pips(
        default_spec(symbol), float(last["ask_close"]) - float(last["bid_close"])
    )
    return spread, "synthetic_spread" in candles.columns


def _fetch_closed(
    d: Deps, symbol: str, timeframe: str, at: object
) -> tuple[pd.DataFrame | None, list[str]]:
    """Closed candles for one timeframe plus validation problems. (None, [...]) on failure."""
    try:
        candles = d.data.get_candles(symbol, timeframe, limit=d.history_limit)
    except Exception as exc:  # provider outage: skip, never crash the run loop
        return None, [f"data provider failed: {type(exc).__name__}: {exc}"]
    candles = drop_forming_candle(candles, d.clock.now(), timeframe)
    # max_bar_lag_bars (d.max_gap_bars) is the freshness window: how stale the newest bar may be.
    # It is applied as the lag_bars staleness check below in on_candle_closed. It is also passed to
    # validate_candles as the gap tolerance for a Deps without a calendar, where the size threshold
    # is the only way to tell a weekend from a fault. When a calendar is present the calendar
    # decides which gaps are real and this tolerance is ignored: the weekend hole inside a
    # 500-bar frame is explained, while a midweek hole is still reported.
    problems = validate_candles(
        candles, timeframe, max_gap_bars=d.max_gap_bars, calendar=d.calendar
    )
    return candles, problems


def _resolve_open_signals(event: CandleClosed, candles: pd.DataFrame, d: Deps) -> None:
    for signal in list(d.store.get_open_signals()):
        if signal.symbol != event.symbol or signal.timeframe != event.timeframe:
            continue
        after = candles[candles.index >= pd.Timestamp(signal.timestamp)]
        outcome = resolve_signal(signal, after, max_bars=d.outcome_max_bars, slippage=d.slippage)
        if outcome is None:
            continue
        d.store.save_outcome(outcome)
        d.bus.publish(OutcomeResolved(at=event.at, outcome=outcome))
        # Record in the trade journal for expectancy-by-slice tracking.
        if d.journal is not None:
            try:
                d.journal.record(
                    signal_id=signal.id,
                    symbol=signal.symbol,
                    strategy=signal.strategy,
                    strategy_version=signal.strategy_version,
                    side=signal.side.value,
                    session=session_of(d.calendar, signal.timestamp),
                    regime=getattr(signal, "regime", None),
                    entry=signal.entry,
                    stop_loss=signal.stop_loss,
                    take_profit=signal.take_profit,
                    r_multiple=outcome.r_multiple,
                    result=outcome.result,
                    bars=outcome.bars,
                    spread_pips=None,
                    resolved_at=outcome.resolved_at,
                )
            except Exception:  # journal is best-effort, never blocks the pipeline
                logger.exception("trade journal record failed")
        # Online model learns from every resolved signal (additive, never blocks).
        if d.online_model is not None:
            try:
                from tradingagent.learning.features import extract_features
                from tradingagent.learning.online_model import outcome_to_label

                feats = extract_features(signal, candles, None, None)
                if feats is not None:
                    d.online_model.learn_one(feats, outcome_to_label(outcome.r_multiple))
                    model_path = (d.data_dir or Path(".")) / "online_model.json"
                    d.online_model.save(model_path)
            except Exception:  # online model is additive; never blocks the pipeline
                logger.exception("online model learn failed")
        if _is_live(d, signal.strategy, signal.symbol, signal.timestamp):
            try:
                d.notify.send(
                    f"{signal.symbol} {signal.side.value} [{signal.strategy}] closed: "
                    f"{outcome.result.value} {outcome.r_multiple:+.2f}R"
                )
            except Exception as exc:
                detail = f"{type(exc).__name__}: {exc}"
                d.bus.publish(ComponentError(at=event.at, component="notifier", detail=detail))

    # Automatic drawdown / consecutive-loss halts (kill switch tiering).
    # Only losses on signals that were in LIVE mode engage the switch:
    # shadow outcomes never pause anything, so learning keeps its samples.
    if d.kill_switch is not None and d.store is not None:
        try:
            live_signal_ids = {s.id for s in d.store.all_signals() if s.mode == "live"}
            outcomes = list(d.store.get_outcomes())
            streak = 0
            for o in reversed(outcomes):
                if o.signal_id not in live_signal_ids:
                    continue  # shadow losses never pause anything
                if o.r_multiple < 0:
                    streak += 1
                else:
                    break
            if d.kill_switch.check_consecutive_losses(streak) is not None:
                _admin(d, f"Kill switch engaged: {d.kill_switch.reason}")
        except Exception:  # kill switch tiering is best-effort
            logger.exception("kill switch tiering failed")


def on_candle_closed(event: CandleClosed, d: Deps) -> list[Signal]:
    """Process one closed candle and return the signals that were approved."""
    approved: list[Signal] = []
    d.bus.publish(event)

    # market closed (weekend): nothing to do, and no false "stale data" alarms
    if d.calendar is not None and not d.calendar.is_market_open(event.at - timedelta(seconds=1)):
        _count_suppression(event.symbol, event.timeframe, "market closed", event.at)
        d.bus.publish(
            SignalSuppressed(
                at=event.at, symbol=event.symbol, timeframe=event.timeframe, reason="market closed"
            )
        )
        return approved

    candles, problems = _fetch_closed(d, event.symbol, event.timeframe, event.at)
    if candles is not None and not problems:
        last_close = candles.index[-1].to_pydatetime() + timeframe_to_timedelta(event.timeframe)
        tf_delta = timeframe_to_timedelta(event.timeframe)
        lag_bars = int((event.at - last_close).total_seconds() / tf_delta.total_seconds())
        if d.max_gap_bars is not None and lag_bars > d.max_gap_bars:
            problems.append(
                f"stale data: newest candle closed {last_close}, "
                f"expected {event.at} (lag {lag_bars} bars, max {d.max_gap_bars})"
            )
    if candles is None:
        d.bus.publish(ComponentError(at=event.at, component="data_provider", detail=problems[0]))
        _admin(d, f"Data provider failed for {event.symbol} {event.timeframe}: {problems[0]}")
        return approved
    if candles is not None and d.archive is not None and not candles.empty and not problems:
        # Archive the event timeframe (15m) tail and maintain the 1h file from it.
        # A 12-bar tail covers three whole hours, so at least one complete hour exists.
        # A frame that failed validation (dirty timestamps, inverted OHLC, stale data) never
        # reaches the archive: the project's fail-closed rule keeps invented/bad bars out of
        # the training corpus.
        try:
            tail = candles.tail(12)
            d.archive.add(event.symbol, event.timeframe, tail)
            d.archive.maintain_higher_timeframe(event.symbol, tail, "1h", "15m")
        except Exception:  # archiving is best-effort and never affects trading decisions
            logger.exception("candle archive failed")
    if problems:
        # Publish DataRejected event for all data quality issues
        d.bus.publish(
            DataRejected(
                at=event.at,
                symbol=event.symbol,
                timeframe=event.timeframe,
                problems=tuple(problems),
            )
        )
        # Reject on stale data (lag > max_gap_bars) to enforce fail-closed behavior
        stale_issues = [p for p in problems if p.startswith("stale data:")]
        if stale_issues:
            msg = (
                f"Rejected stale data for {event.symbol} {event.timeframe}: "
                f"{'; '.join(stale_issues)}"
            )
            _admin(d, msg)
            return approved
        # For other issues, log and continue to allow tracking of open signals.
        # Deduplicate so a persistent historical gap doesn't spam once per candle.
        # Key on the gap's first timestamp (stable across candles) rather than the
        # full problem string, whose gap count changes every cycle (3 -> 4 -> 5 ...).
        details = "; ".join(problems)
        gap_key = ""
        m = re.search(r"(\d{4}-\d{2}-\d{2}[\sT]\d{2}:\d{2}:\d{2}[^\s,]*)", details)
        if m:
            try:
                parsed = datetime.fromisoformat(m.group(1).replace(" ", "T"))
            except ValueError:
                parsed = None
            if parsed is not None and parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=UTC)
            gap_key = parsed.isoformat() if parsed else details
        warning_key = (event.symbol, event.timeframe, gap_key or details)
        if warning_key not in _DATA_WARNING_CACHE:
            logger.warning(
                "Data issues for %s %s (proceeding anyway): %s",
                event.symbol,
                event.timeframe,
                details,
            )
            _DATA_WARNING_CACHE.add(warning_key)

    # open signals keep being tracked even while paused or filtered
    _resolve_open_signals(event, candles, d)

    # Per-candle suppression event for the kill switch. One per candle while
    # engaged. Filters are skipped while blocked so exactly one suppression per
    # candle is emitted; shadow signals still store below so learning keeps
    # its samples while live delivery is blocked.
    kill_switch_blocked = d.kill_switch.engaged()
    kill_switch_reason = d.kill_switch.reason
    if kill_switch_blocked:
        _count_suppression(event.symbol, event.timeframe, "kill switch engaged", event.at)
        d.bus.publish(
            SignalSuppressed(
                at=event.at,
                symbol=event.symbol,
                timeframe=event.timeframe,
                reason=f"kill switch engaged ({kill_switch_reason})",
            )
        )

    reason = d.filters.blocked(event, candles) if not kill_switch_blocked else None
    if reason is not None:
        _count_suppression(event.symbol, event.timeframe, reason, event.at)
        d.bus.publish(
            SignalSuppressed(
                at=event.at, symbol=event.symbol, timeframe=event.timeframe, reason=reason
            )
        )
        return approved

    sessions = d.calendar.active_sessions(event.at) if d.calendar is not None else None
    spread_pips, spread_is_assumed = _spread_of(candles, event.symbol)
    htf_cache: dict[str, pd.DataFrame | None] = {}
    regime_now = None
    if d.market_regime is not None:
        try:
            regime_now = d.market_regime.regime(event.symbol, event.timeframe, candles)
        except Exception:
            regime_now = None
    for active in d.strategies:
        strategy = active.strategy
        if len(candles) < strategy.warmup_bars:
            continue
        htf: pd.DataFrame | None = None
        htf_tf = getattr(strategy, "higher_timeframe", None)
        if htf_tf:
            if htf_tf not in htf_cache:
                frame, htf_problems = _fetch_closed(d, event.symbol, htf_tf, event.at)
                if frame is None or htf_problems:
                    _maybe_alert_htf_problem(d, event.symbol, htf_tf, htf_problems)
                    frame = None
                htf_cache[htf_tf] = frame
            htf = htf_cache[htf_tf]
            if htf is None:
                continue  # cannot confirm the higher-timeframe trend: no signal
        ctx = StrategyContext(
            symbol=event.symbol,
            timeframe=event.timeframe,
            market=d.market,
            now=d.clock.now(),
            htf_candles=htf,
            active_sessions=sessions,
            regime=regime_now,
        )
        mode = _effective_mode(d, active, event.symbol, sessions)
        try:
            proposed = list(strategy.generate(candles, ctx))
        except Exception as exc:  # one failing strategy must never stop the others
            detail = f"{type(exc).__name__}: {exc}"
            d.bus.publish(ComponentError(at=event.at, component=strategy.name, detail=detail))
            _admin(d, f"Strategy {strategy.name} failed on {event.symbol}: {detail}")
            continue

        for proposed_signal in proposed:
            # The mode is part of the record: a shadow signal belongs in the daily digest,
            # a live one was alerted to the trader.
            signal = replace(proposed_signal, mode=mode)
            if d.store.exists(signal.id):
                continue  # idempotent: re-processing a candle never duplicates a signal
            d.bus.publish(SignalProposed(at=event.at, signal=signal))
            try:
                signal = d.predictors.apply(signal, PredictionContext(candles, htf, sessions))
            except Exception as exc:  # a broken model must never stop the agent: use plain rules
                detail = f"{type(exc).__name__}: {exc}"
                d.bus.publish(ComponentError(at=event.at, component="predictor", detail=detail))
            veto = _model_veto(d, signal)
            if veto is not None:
                d.bus.publish(
                    SignalRejected(at=event.at, signal=signal, rule="ml_filter", reason=veto)
                )
                continue

            # Online model confidence suppression: if an online model is running and it
            # scores this signal below a floor, suppress it (never force a trade).
            if d.online_model is not None and signal.confidence is None:
                try:
                    from tradingagent.learning.online_model import OnlineModel

                    if isinstance(d.online_model, OnlineModel):
                        from tradingagent.learning.features import extract_features

                        feats = extract_features(signal, candles, htf, sessions)
                        if feats is not None:
                            conf = d.online_model.predict(feats)
                            if conf is not None and conf < 0.45:
                                d.bus.publish(
                                    SignalRejected(
                                        at=event.at,
                                        signal=signal,
                                        rule="online_model_confidence",
                                        reason=(
                                            f"online model confidence {conf:.2f} below 0.45 floor"
                                        ),
                                    )
                                )
                                continue
                            signal = replace(signal, confidence=conf)
                except Exception:  # online model is additive; never blocks the pipeline
                    logger.exception("online model confidence check failed")

            # ATR bound: the stop may not be wider than N x ATR of the frame just used.
            # This is a signal-level limit, so it runs before the risk chain.
            stop_limit = check_stop_distance_atr(signal, candles, d.max_stop_distance_atr)
            if not stop_limit.approved:
                d.bus.publish(
                    SignalRejected(
                        at=event.at,
                        signal=signal,
                        rule=stop_limit.rule or "max_stop_distance_atr",
                        reason=stop_limit.reason or "",
                    )
                )
                continue

            # Size the position before the risk chain: the chain needs units and risk_pct
            # to judge the currency exposure this signal would create.
            sizing_result = _size_signal(
                signal, d, candles, lot_step_units=d.lot_step_units, vol_sizer=d.vol_sizer
            )
            if sizing_result is None:
                d.bus.publish(
                    SignalRejected(
                        at=event.at,
                        signal=signal,
                        rule="position_sizing",
                        reason="cannot size the position from the configured equity",
                    )
                )
                continue
            units, computed_risk_pct = sizing_result.units, sizing_result.risk_pct

            # Create a new signal with units and risk_pct (Signal is frozen, so recreate)
            signal = replace(signal, units=units, risk_pct=computed_risk_pct)

            decision = d.risk.check(signal, d.state())
            if not decision.approved:
                d.bus.publish(
                    SignalRejected(
                        at=event.at,
                        signal=signal,
                        rule=decision.rule or "unknown",
                        reason=decision.reason or "",
                    )
                )
                continue
            if kill_switch_blocked and signal.mode == "live":
                # Live signal blocked by the kill switch: not stored, not delivered.
                # Shadow signals still store below so learning keeps its samples
                # while live delivery is paused.
                continue
            d.store.save_signal(signal)

            # Shadow signals are stored for the digest; only messaged when shadow_alerts
            # is enabled, capped per trading day so the operator isn't flooded with
            # PAPER (shadow) alerts.
            delivered = False
            if mode == "shadow" and _settings_shadow_alerts(d):
                day = fx_trading_day(event.at)
                cap = d.config.settings.shadow_alerts_per_day if d.config is not None else 20
                if _shadow_alert_count(day) < cap:
                    try:
                        d.notify.send(_format_shadow_alert(signal, d))
                        delivered = True
                        _increment_shadow_alert(day)
                    except Exception:  # alert failure must never kill the signal
                        # Keep the raw exception out of the shared event bus; log it
                        # server-side only and publish an operator-safe detail.
                        logger.exception(
                            "shadow alert failed for %s %s", signal.symbol, signal.strategy
                        )
                        d.bus.publish(
                            ComponentError(
                                at=event.at,
                                component="notifier",
                                detail="shadow alert delivery failed",
                            )
                        )
            if mode == "live":
                try:
                    d.notify.send(
                        format_signal(
                            signal,
                            SignalContext(
                                equity=d.account_equity,
                                currency=d.account_currency,
                                now=d.clock.now(),
                                spread_pips=spread_pips,
                                spread_is_assumed=spread_is_assumed,
                                target_units=sizing_result.target_units,
                                lot_step_units=d.lot_step_units,
                            ),
                        )
                    )
                    delivered = True
                except Exception as exc:  # the signal is stored even if Telegram is down
                    detail = f"{type(exc).__name__}: {exc}"
                    d.bus.publish(ComponentError(at=event.at, component="notifier", detail=detail))
            d.bus.publish(SignalApproved(at=event.at, signal=signal, delivered=delivered))
            try:
                d.execution.route(signal)
            except Exception as exc:
                detail = f"{type(exc).__name__}: {exc}"
                d.bus.publish(ComponentError(at=event.at, component="execution", detail=detail))
            approved.append(signal)
    return approved
