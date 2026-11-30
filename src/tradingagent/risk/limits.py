"""Signal-level limits that need market data, not portfolio state.

`max_stop_distance_atr` bounds how far the stop may sit from the entry: the stop may not be
wider than N x ATR(14) of the same candles the strategy just used. ATR belongs to the symbol,
not to the account, so this check runs *before* the risk chain instead of inside it - that is
why it is a module of its own rather than another rule.
"""

from __future__ import annotations

import pandas as pd

from tradingagent.domain.models import RiskDecision, Signal
from tradingagent.indicators.core import atr, true_range

_EPS = 1e-9


def atr_value(candles: pd.DataFrame, period: int = 14) -> float | None:
    """ATR of the last bar, or None when the frame carries no usable range.

    A frame shorter than the ATR period falls back to the mean true range of the bars it
    does have: the limit has to stay active on short frames instead of quietly switching
    itself off.
    """
    if candles is None or len(candles) < 2:
        return None
    high, low, close = candles["high"], candles["low"], candles["close"]
    value = atr(high, low, close, period).iloc[-1]
    if pd.isna(value):
        ranges = true_range(high, low, close).dropna()
        if ranges.empty:
            return None
        value = float(ranges.iloc[-min(len(ranges), period) :].mean())
    value = float(value)
    return value if value > 0 else None


def check_stop_distance_atr(
    signal: Signal, candles: pd.DataFrame, max_mult: float, period: int = 14
) -> RiskDecision:
    """Reject a signal whose stop is wider than `max_mult` x ATR."""
    if max_mult <= 0:
        raise ValueError("max_mult must be positive")
    volatility = atr_value(candles, period)
    if volatility is None:
        return RiskDecision.approve()  # no usable volatility to compare against
    limit = max_mult * volatility
    if signal.risk_distance > limit + _EPS:
        return RiskDecision.reject(
            "max_stop_distance_atr",
            f"stop {signal.risk_distance:.5f} wider than {max_mult:g} x ATR({period})"
            f" = {limit:.5f}",
        )
    return RiskDecision.approve()
