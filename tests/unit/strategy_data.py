"""Deterministic price series for strategy tests."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd

from tradingagent.domain.models import StrategyContext
from tradingagent.indicators.core import rsi

START = datetime(2024, 1, 8, 0, 0, tzinfo=UTC)  # a Monday


def frame_from_closes(
    closes: list[float], freq: str = "15min", start: datetime = START, spread: float | None = None
) -> pd.DataFrame:
    close = np.array(closes, dtype=float)
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) + 0.0002
    low = np.minimum(open_, close) - 0.0002
    index = pd.date_range(start, periods=len(close), freq=freq, tz="UTC")
    out = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close}, index=index)
    if spread is not None:
        for col in ("open", "high", "low", "close"):
            out[f"bid_{col}"] = out[col] - spread / 2
            out[f"ask_{col}"] = out[col] + spread / 2
    return out


def pullback_closes() -> list[float]:
    """Up-move, sharp dip (RSI collapses), then recovery."""
    closes = [1.10]
    for _ in range(60):
        closes.append(closes[-1] + 0.0002)
    for _ in range(14):
        closes.append(closes[-1] - 0.0006)
    for _ in range(30):
        closes.append(closes[-1] + 0.0003)
    return closes


def crossing_index(closes: list[float], level: float = 40.0, period: int = 14) -> int:
    """First bar where RSI crosses back up through `level` after the dip."""
    r = rsi(pd.Series(closes), period)
    for i in range(70, len(closes)):
        if r.iloc[i - 1] < level <= r.iloc[i]:
            return i
    raise AssertionError("no RSI crossing in test data")


def uptrend_htf(bars: int = 300, step: float = 0.0003) -> pd.DataFrame:
    closes = [1.00 + step * i for i in range(bars)]
    return frame_from_closes(closes, freq="1h", start=datetime(2023, 12, 20, tzinfo=UTC))


def downtrend_htf(bars: int = 300, step: float = 0.0003) -> pd.DataFrame:
    closes = [1.30 - step * i for i in range(bars)]
    return frame_from_closes(closes, freq="1h", start=datetime(2023, 12, 20, tzinfo=UTC))


def context(
    htf: pd.DataFrame | None, sessions: frozenset[str] | None = None, symbol: str = "EUR_USD"
) -> StrategyContext:
    return StrategyContext(
        symbol=symbol,
        timeframe="15m",
        market="forex",
        now=datetime(2024, 1, 9, tzinfo=UTC),
        htf_candles=htf,
        active_sessions=sessions,
    )


def mirror(closes: list[float]) -> list[float]:
    """Flip the price series around its first value (RSI becomes 100 - RSI)."""
    return [2 * closes[0] - c for c in closes]
