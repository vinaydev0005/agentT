"""One pass of the pipeline for a closed candle.

CandleClosed -> kill switch -> data gate -> market filters -> strategies -> predictors
-> risk chain -> store/notify/execute. Every decision is published as an event.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Literal

import pandas as pd

from tradingagent.adapters.notify.formatting import format_signal
from tradingagent.adapters.storage.candle_archive import CandleArchive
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
from tradingagent.fx.calendar import FxCalendar
from tradingagent.guards.data_validator import validate_candles
from tradingagent.guards.kill_switch import KillSwitch
from tradingagent.learning.overrides import OverrideStore
from tradingagent.pipeline.event_bus import EventBus
from tradingagent.pipeline.execution import NoOpExecutionRouter
from tradingagent.pipeline.predictors import PredictionContext, PredictorChain
from tradingagent.ports import Clock, DataProvider, ExecutionRouter, Notifier, Store, Strategy
from tradingagent.risk.chain import RiskChain
from tradingagent.risk.state import build_portfolio_state
from tradingagent.utils.timeutils import drop_forming_candle, timeframe_to_timedelta

logger = logging.getLogger(__name__)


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

    def __post_init__(self) -> None:
        self.bus.subscribe(self.store.log_event)  # every event is persisted

    def state(self) -> PortfolioState:
        return build_portfolio_state(self.store, self.clock.now())


def _effective_mode(
    d: Deps, active: ActiveStrategy, symbol: str, sessions: frozenset[str] | None
) -> str:
    """Configured mode, lowered to shadow by learning-layer demotions or blocked segments."""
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


def _fetch_closed(
    d: Deps, symbol: str, timeframe: str, at: object
) -> tuple[pd.DataFrame | None, list[str]]:
    """Closed candles for one timeframe plus validation problems. (None, [...]) on failure."""
    try:
        candles = d.data.get_candles(symbol, timeframe, limit=d.history_limit)
    except Exception as exc:  # provider outage: skip, never crash the run loop
        return None, [f"data provider failed: {type(exc).__name__}: {exc}"]
    candles = drop_forming_candle(candles, d.clock.now(), timeframe)
    problems = validate_candles(
        candles, timeframe, max_gap_bars=d.max_gap_bars, calendar=d.calendar
    )
    if not problems and d.archive is not None:
        try:
            d.archive.add(symbol, timeframe, candles.tail(3))
        except Exception:  # archiving is best-effort and must never affect trading decisions
            logger.exception("candle archive failed")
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
        if _is_live(d, signal.strategy, signal.symbol, signal.timestamp):
            try:
                d.notify.send(
                    f"{signal.symbol} {signal.side.value} [{signal.strategy}] closed: "
                    f"{outcome.result.value} {outcome.r_multiple:+.2f}R"
                )
            except Exception as exc:
                detail = f"{type(exc).__name__}: {exc}"
                d.bus.publish(ComponentError(at=event.at, component="notifier", detail=detail))


def on_candle_closed(event: CandleClosed, d: Deps) -> list[Signal]:
    """Process one closed candle and return the signals that were approved."""
    approved: list[Signal] = []
    d.bus.publish(event)

    # market closed (weekend): nothing to do, and no false "stale data" alarms
    if d.calendar is not None and not d.calendar.is_market_open(event.at - timedelta(seconds=1)):
        d.bus.publish(
            SignalSuppressed(
                at=event.at, symbol=event.symbol, timeframe=event.timeframe, reason="market closed"
            )
        )
        return approved

    candles, problems = _fetch_closed(d, event.symbol, event.timeframe, event.at)
    if candles is not None and not problems:
        last_close = candles.index[-1].to_pydatetime() + timeframe_to_timedelta(event.timeframe)
        if last_close < event.at:
            problems.append(f"stale data: newest candle closed {last_close}, expected {event.at}")
    if candles is None or problems:
        if candles is None:
            d.bus.publish(
                ComponentError(at=event.at, component="data_provider", detail=problems[0])
            )
            _admin(d, f"Data provider failed for {event.symbol} {event.timeframe}: {problems[0]}")
        else:
            d.bus.publish(
                DataRejected(
                    at=event.at,
                    symbol=event.symbol,
                    timeframe=event.timeframe,
                    problems=tuple(problems),
                )
            )
            _admin(d, f"Data rejected for {event.symbol} {event.timeframe}: {problems}")
        return approved

    # open signals keep being tracked even while paused or filtered
    _resolve_open_signals(event, candles, d)

    if d.kill_switch.engaged():
        d.bus.publish(
            SignalSuppressed(
                at=event.at,
                symbol=event.symbol,
                timeframe=event.timeframe,
                reason=f"kill switch engaged ({d.kill_switch.reason})",
            )
        )
        return approved

    reason = d.filters.blocked(event, candles)
    if reason is not None:
        d.bus.publish(
            SignalSuppressed(
                at=event.at, symbol=event.symbol, timeframe=event.timeframe, reason=reason
            )
        )
        return approved

    sessions = d.calendar.active_sessions(event.at) if d.calendar is not None else None
    htf_cache: dict[str, pd.DataFrame | None] = {}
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
                    detail = f"{htf_tf} data unusable: {htf_problems}"
                    d.bus.publish(
                        ComponentError(at=event.at, component="data_provider", detail=detail)
                    )
                    _admin(d, f"{event.symbol} {detail}")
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
        )
        mode = _effective_mode(d, active, event.symbol, sessions)
        try:
            proposed = list(strategy.generate(candles, ctx))
        except Exception as exc:  # one failing strategy must never stop the others
            detail = f"{type(exc).__name__}: {exc}"
            d.bus.publish(ComponentError(at=event.at, component=strategy.name, detail=detail))
            _admin(d, f"Strategy {strategy.name} failed on {event.symbol}: {detail}")
            continue

        for signal in proposed:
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
            d.store.save_signal(signal)
            delivered = False
            if mode == "live":
                try:
                    d.notify.send(format_signal(signal))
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
