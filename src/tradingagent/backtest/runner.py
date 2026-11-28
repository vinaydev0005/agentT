"""Replay runner: feeds historical candles through the real pipeline, one close at a time.

Backtest and live use the identical `on_candle_closed`, so they cannot drift apart.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from tradingagent.adapters.clock import FakeClock
from tradingagent.adapters.data.replay_provider import ReplayProvider
from tradingagent.domain.events import CandleClosed
from tradingagent.domain.models import Signal
from tradingagent.pipeline.orchestrator import Deps, on_candle_closed


@dataclass(frozen=True, slots=True)
class ReplayResult:
    signals: tuple[Signal, ...]
    candles_processed: int


def run_replay(
    deps: Deps,
    clock: FakeClock,
    provider: ReplayProvider,
    symbol: str,
    timeframe: str,
    *,
    start: datetime | None = None,
    end: datetime | None = None,
) -> ReplayResult:
    signals: list[Signal] = []
    processed = 0
    for close_time in provider.close_times(symbol, timeframe):
        if (start is not None and close_time < start) or (end is not None and close_time > end):
            continue
        clock.set(close_time)
        signals.extend(
            on_candle_closed(CandleClosed(at=close_time, symbol=symbol, timeframe=timeframe), deps)
        )
        processed += 1
    return ReplayResult(signals=tuple(signals), candles_processed=processed)
