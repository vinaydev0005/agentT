"""Immutable domain models. Invalid states cannot be constructed."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import StrEnum

import pandas as pd

from tradingagent.domain.errors import InvalidSignalError


class Side(StrEnum):
    BUY = "BUY"
    SELL = "SELL"


class SignalStatus(StrEnum):
    OPEN = "OPEN"
    TP_HIT = "TP_HIT"
    SL_HIT = "SL_HIT"
    EXPIRED = "EXPIRED"
    CANCELLED = "CANCELLED"


def make_signal_id(
    symbol: str, timeframe: str, strategy: str, side: Side, timestamp: datetime
) -> str:
    """Deterministic ID so re-running the same candle never creates a duplicate."""
    raw = f"{symbol}|{timeframe}|{strategy}|{side.value}|{timestamp.isoformat()}"
    return hashlib.sha1(raw.encode(), usedforsecurity=False).hexdigest()[:16]


@dataclass(frozen=True, slots=True)
class Signal:
    """A trade idea. `timestamp` is the close time (UTC) of the candle that triggered it."""

    timestamp: datetime
    symbol: str
    market: str
    timeframe: str
    strategy: str
    strategy_version: str
    side: Side
    entry: float
    stop_loss: float
    take_profit: float
    reason: str
    confidence: float | None = None
    model_version: str | None = None
    units: int = 0  # position size in units (e.g., 1000 = 0.01 lot for EURUSD)
    risk_pct: float = 0.0  # risk this signal carries, in percent of equity
    mode: str = "live"  # "live" (alerted to the trader) or "shadow" (kept for the digest)
    status: SignalStatus = SignalStatus.OPEN
    id: str = field(init=False)

    def __post_init__(self) -> None:
        if self.timestamp.tzinfo is None or self.timestamp.utcoffset() != timedelta(0):
            raise InvalidSignalError("timestamp must be timezone-aware UTC")
        for name in ("entry", "stop_loss", "take_profit"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise InvalidSignalError(f"{name} must be a positive finite number, got {value}")
        if self.side is Side.BUY and not (self.stop_loss < self.entry < self.take_profit):
            raise InvalidSignalError("BUY requires stop_loss < entry < take_profit")
        if self.side is Side.SELL and not (self.take_profit < self.entry < self.stop_loss):
            raise InvalidSignalError("SELL requires take_profit < entry < stop_loss")
        if self.confidence is not None and not (0.0 <= self.confidence <= 1.0):
            raise InvalidSignalError("confidence must be within [0, 1]")
        if not self.symbol or not self.strategy:
            raise InvalidSignalError("symbol and strategy must be non-empty")
        if self.units < 0:
            raise InvalidSignalError("units must be non-negative")
        if not (0.0 <= self.risk_pct <= 100.0):
            raise InvalidSignalError("risk_pct must be within [0, 100]")
        if self.mode not in ("live", "shadow"):
            raise InvalidSignalError("mode must be 'live' or 'shadow'")
        object.__setattr__(
            self,
            "id",
            make_signal_id(self.symbol, self.timeframe, self.strategy, self.side, self.timestamp),
        )

    @property
    def risk_distance(self) -> float:
        return abs(self.entry - self.stop_loss)

    @property
    def reward_distance(self) -> float:
        return abs(self.take_profit - self.entry)

    @property
    def risk_reward(self) -> float:
        return self.reward_distance / self.risk_distance


@dataclass(frozen=True, slots=True)
class RiskDecision:
    approved: bool
    rule: str | None = None
    reason: str | None = None

    @classmethod
    def approve(cls) -> RiskDecision:
        return cls(approved=True)

    @classmethod
    def reject(cls, rule: str, reason: str) -> RiskDecision:
        return cls(approved=False, rule=rule, reason=reason)


@dataclass(frozen=True, slots=True)
class PortfolioState:
    """Snapshot used by risk rules. Outcome-based fields are filled by the evaluator (Phase 4+).

    `net_currency_exposure` is the signed risk each currency carries, in percent of equity:
    a long signal adds its risk to the base currency and takes it off the quote currency
    (a long EUR_USD is long EUR and short USD), so opposite positions net out.
    `last_signal_at` remembers when a (symbol, strategy) pair last signalled - the
    cooldown rule needs exactly that.
    """

    open_signals: int = 0
    realized_r_today: float = 0.0
    consecutive_losses: int = 0
    net_currency_exposure: dict[str, float] = field(default_factory=dict, compare=False)
    last_signal_at: dict[tuple[str, str], datetime] = field(default_factory=dict, compare=False)


@dataclass(frozen=True, slots=True)
class StrategyContext:
    """Everything a strategy may look at besides its own candles.

    `htf_candles`: closed higher-timeframe candles (multi-timeframe confirmation).
    `active_sessions`: sessions active now; None means "unknown, do not gate by session".
    `regime`: current market regime (TRENDING / RANGING / VOLATILE / QUIET); None when
    no regime detector is configured. Strategies that do not read it are unaffected.
    """

    symbol: str
    timeframe: str
    market: str
    now: datetime
    htf_candles: pd.DataFrame | None = field(default=None, compare=False, repr=False)
    active_sessions: frozenset[str] | None = None
    regime: object | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True, slots=True)
class Outcome:
    """How a signal ended. `r_multiple` is profit/loss measured in units of the initial risk."""

    signal_id: str
    resolved_at: datetime
    result: SignalStatus
    r_multiple: float
    bars: int
