"""Ports: the stable interfaces that keep the bot upgradable.

Domain and pipeline code depend only on these Protocols, never on a concrete adapter.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Protocol, runtime_checkable

import pandas as pd

from tradingagent.domain.events import CandleClosed, Event
from tradingagent.domain.models import (
    Outcome,
    PortfolioState,
    RiskDecision,
    Signal,
    StrategyContext,
)


@runtime_checkable
class Clock(Protocol):
    def now(self) -> datetime: ...


@runtime_checkable
class DataProvider(Protocol):
    def get_candles(
        self,
        symbol: str,
        timeframe: str,
        limit: int,
        end: datetime | None = None,
        price: str = "M",
    ) -> pd.DataFrame:
        """Closed candles only, UTC index = candle open time, oldest first.

        Columns: open, high, low, close (+ optional bid_close/ask_close). `price` is
        "M" mid, "B" bid, "A" ask or "BA" both.
        """
        ...


@runtime_checkable
class Strategy(Protocol):
    name: str
    version: str
    warmup_bars: int

    def generate(self, candles: pd.DataFrame, ctx: StrategyContext) -> Sequence[Signal]:
        """Return signals for the most recent closed candle only."""
        ...


@runtime_checkable
class RiskRule(Protocol):
    name: str

    def check(self, signal: Signal, state: PortfolioState) -> RiskDecision: ...


@runtime_checkable
class MarketFilter(Protocol):
    name: str

    def blocked(self, event: CandleClosed, candles: pd.DataFrame) -> str | None:
        """Return a reason string to suppress signals, or None to allow them."""
        ...


@runtime_checkable
class Predictor(Protocol):
    """Used from Phase 7 (ML signal filter). Returns a 0..1 success probability."""

    name: str
    version: str

    def score(self, signal: Signal) -> float: ...


@runtime_checkable
class Notifier(Protocol):
    def send(self, message: str, level: str = "info") -> None: ...

    def send_admin(self, message: str) -> None: ...


@runtime_checkable
class Store(Protocol):
    def save_signal(self, signal: Signal) -> None: ...

    def exists(self, signal_id: str) -> bool: ...

    def get_open_signals(self) -> Sequence[Signal]: ...

    def all_signals(self) -> Sequence[Signal]: ...

    def log_event(self, event: Event) -> None: ...

    def save_outcome(self, outcome: Outcome) -> None: ...

    def get_outcomes(self) -> Sequence[Outcome]: ...


@runtime_checkable
class ExecutionRouter(Protocol):
    """Routes approved signals to a broker (Phase 9+). A no-op in signal-only mode."""

    def route(self, signal: Signal) -> None: ...
