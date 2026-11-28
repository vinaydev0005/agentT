"""Small deterministic dataset with an independently computed expected result.

The expected signal times are derived by a plain loop here, NOT by the strategy code, so the
self-test would catch a bug introduced in the strategy or pipeline.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime

import pandas as pd

from tradingagent.utils.timeutils import timeframe_to_timedelta

GOLDEN_SYMBOL = "EUR_USD"
GOLDEN_TIMEFRAME = "15m"
GOLDEN_START = datetime(2024, 1, 2, 8, 0, tzinfo=UTC)


def golden_candles(n: int = 60) -> pd.DataFrame:
    index = pd.date_range(GOLDEN_START, periods=n, freq="15min", tz="UTC")
    closes = [round(1.10 + 0.003 * math.sin(i / 4), 6) for i in range(n)]
    opens = [1.10] + closes[:-1]
    highs = [round(max(o, c) + 0.0005, 6) for o, c in zip(opens, closes, strict=True)]
    lows = [round(min(o, c) - 0.0005, 6) for o, c in zip(opens, closes, strict=True)]
    return pd.DataFrame({"open": opens, "high": highs, "low": lows, "close": closes}, index=index)


def expected_dummy_signal_times(candles: pd.DataFrame, timeframe: str) -> list[datetime]:
    """Close times of candles (after the 2-bar warm-up) where close > open."""
    delta = timeframe_to_timedelta(timeframe)
    index = pd.DatetimeIndex(candles.index)
    opens = candles["open"].to_list()
    closes = candles["close"].to_list()
    return [index[i].to_pydatetime() + delta for i in range(1, len(index)) if closes[i] > opens[i]]
