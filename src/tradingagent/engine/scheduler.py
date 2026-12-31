"""Candle scheduling: decide which candle closes are due, and loop on them.

Only the LATEST due close per (symbol, timeframe) is processed. After downtime we never replay
missed candles as if they were fresh: stale signals are worse than none.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta

from tradingagent.domain.events import CandleClosed
from tradingagent.domain.models import Signal
from tradingagent.engine.digest import check_daily_digest
from tradingagent.engine.learning_schedule import run_due_learning_cycles
from tradingagent.fx.calendar import fx_trading_day
from tradingagent.pipeline.orchestrator import (
    Deps,
    on_candle_closed,
    reconcile_alert_state,
    reset_shadow_alerts_for_day,
    reset_suppressions_for_day,
)
from tradingagent.ports import Clock
from tradingagent.utils.timeutils import ensure_utc, timeframe_to_timedelta

logger = logging.getLogger(__name__)
_DAY = 86400


def floor_to_boundary(moment: datetime, timeframe: str) -> datetime:
    """Latest candle boundary at or before `moment` (candles align to UTC midnight)."""
    step = int(timeframe_to_timedelta(timeframe).total_seconds())
    if _DAY % step != 0:
        raise ValueError(f"timeframe {timeframe!r} does not divide a day")
    moment = ensure_utc(moment)
    seconds = int(moment.timestamp())
    return datetime.fromtimestamp(seconds - seconds % step, tz=moment.tzinfo)


def next_boundary(moment: datetime, timeframe: str) -> datetime:
    return floor_to_boundary(moment, timeframe) + timeframe_to_timedelta(timeframe)


class CandleScheduler:
    def __init__(
        self, symbols: Sequence[str], timeframes: Sequence[str], delay_seconds: int = 5
    ) -> None:
        if delay_seconds < 0:
            raise ValueError("delay_seconds must be >= 0")
        self.pairs = [(s, tf) for s in symbols for tf in timeframes]
        self.delay = timedelta(seconds=delay_seconds)
        self._last_done: dict[tuple[str, str], datetime] = {}

    def due(self, now: datetime) -> list[CandleClosed]:
        """Candle closes whose boundary passed at least `delay` ago and were not handled yet."""
        events = []
        for symbol, timeframe in self.pairs:
            boundary = floor_to_boundary(ensure_utc(now) - self.delay, timeframe)
            last = self._last_done.get((symbol, timeframe))
            if last is None or boundary > last:
                events.append(CandleClosed(at=boundary, symbol=symbol, timeframe=timeframe))
        return events

    def mark_done(self, event: CandleClosed) -> None:
        self._last_done[(event.symbol, event.timeframe)] = event.at

    def seconds_until_next(self, now: datetime) -> float:
        soonest = min(next_boundary(now, tf) for _, tf in self.pairs) + self.delay
        return max(0.0, (soonest - ensure_utc(now)).total_seconds())


def run_once(deps: Deps, scheduler: CandleScheduler, now: datetime | None = None) -> list[Signal]:
    """Process the candles that are due. (Learning and the digest belong to the shutdown.)"""
    signals: list[Signal] = []
    for event in scheduler.due(now or deps.clock.now()):
        signals.extend(on_candle_closed(event, deps))
        scheduler.mark_done(event)
    return signals


def run_shutdown(deps: Deps, now: datetime | None = None) -> None:
    """The worker's shutdown phase: digest, learning cycles, then per-day counters reset.

    Spec §8.2: both learning phases run after the trading loop exits, so there is never a
    second writer and no learning run collides with a trading run. Never raises: a failure is
    logged so it cannot hide an earlier error or block exit.
    """
    today = fx_trading_day(deps.clock.now()) if now is None else fx_trading_day(now)
    try:
        check_daily_digest(deps)
        run_due_learning_cycles(deps, now)
        reconcile_alert_state()
        # Suppression counters and shadow-alert caps apply per trading day; drop
        # today's counters once its digest went out so tomorrow starts fresh.
        reset_suppressions_for_day(today)
        reset_shadow_alerts_for_day(today)
    except Exception:  # a failing shutdown must never raise
        logger.exception("shutdown phase failed")


def run_loop(
    deps: Deps,
    scheduler: CandleScheduler,
    *,
    clock: Clock,
    sleep: Callable[[float], None],
    heartbeat: Callable[[], object] | None = None,
    refresh: Callable[[], object] | None = None,
    max_iterations: int | None = None,
    max_minutes: float | None = None,
    poll_seconds: float = 10.0,
    heartbeat_interval: float = 300.0,
) -> None:
    """Run forever (or `max_iterations` times) until `max_minutes` elapses.

    Each pass: process due candles, run `refresh` (reload learning overrides, handle Telegram
    commands), ping the heartbeat at most every `heartbeat_interval` seconds, then sleep at most
    `poll_seconds` so commands are answered within seconds while candles stay on schedule.
    When the deadline passes the loop exits and the shutdown phase runs.
    """
    started = clock.now()
    iteration = 0
    last_beat: datetime | None = None
    try:
        while max_iterations is None or iteration < max_iterations:
            if max_minutes is not None and (clock.now() - started) >= timedelta(
                minutes=max_minutes
            ):
                logger.info("run deadline reached (%s minutes); shutting down", max_minutes)
                break
            iteration += 1
            try:
                run_once(deps, scheduler, clock.now())
            except Exception:  # pipeline errors are the last line of defence
                logger.exception("unexpected error in run loop")
            if refresh is not None:
                try:
                    refresh()
                except Exception:
                    logger.exception("refresh failed")
            now = clock.now()
            if heartbeat is not None and (
                last_beat is None or (now - last_beat).total_seconds() >= heartbeat_interval
            ):
                heartbeat()
                last_beat = now
            sleep(min(scheduler.seconds_until_next(clock.now()), poll_seconds))
    finally:
        run_shutdown(deps, clock.now())
