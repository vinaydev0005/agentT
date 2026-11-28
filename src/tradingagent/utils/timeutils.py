"""Time helpers. All times are timezone-aware UTC."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd

_UNIT_SECONDS = {"m": 60, "h": 3600, "d": 86400}


def timeframe_to_timedelta(timeframe: str) -> timedelta:
    """'15m' -> 15 minutes, '1h' -> 1 hour, '1d' -> 1 day."""
    if len(timeframe) < 2 or timeframe[-1] not in _UNIT_SECONDS or not timeframe[:-1].isdigit():
        raise ValueError(f"invalid timeframe: {timeframe!r}")
    count = int(timeframe[:-1])
    if count <= 0:
        raise ValueError(f"invalid timeframe: {timeframe!r}")
    return timedelta(seconds=count * _UNIT_SECONDS[timeframe[-1]])


def ensure_utc(value: datetime) -> datetime:
    """Return `value` as UTC; naive datetimes are rejected (never guess a time zone)."""
    if value.tzinfo is None:
        raise ValueError("naive datetime not allowed; use timezone-aware UTC")
    return value.astimezone(UTC)


def candle_close_time(open_time: datetime, timeframe: str) -> datetime:
    return ensure_utc(open_time) + timeframe_to_timedelta(timeframe)


def close_times_of(index: pd.Index, timeframe: str) -> pd.DatetimeIndex:
    """Close time of every candle given the open-time index."""
    return pd.DatetimeIndex(index) + pd.Timedelta(timeframe_to_timedelta(timeframe))


def drop_forming_candle(candles: pd.DataFrame, now: datetime, timeframe: str) -> pd.DataFrame:
    """Keep only candles that have fully closed at `now` (index = candle open time)."""
    if candles.empty:
        return candles
    closed = close_times_of(candles.index, timeframe) <= pd.Timestamp(ensure_utc(now))
    return candles.loc[closed]


def gaps_seconds(index: pd.DatetimeIndex) -> np.ndarray:
    """Seconds between consecutive timestamps (independent of pandas' datetime unit)."""
    naive = index.tz_convert("UTC").tz_localize(None).to_numpy()
    return np.diff(naive) / np.timedelta64(1, "s")
