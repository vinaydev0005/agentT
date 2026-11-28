"""Serves historical candles as if they were live, driven by an injected Clock.

Only candles that have fully closed at the clock's current time are ever returned, so a
strategy cannot see the forming candle or any future data (no look-ahead by construction).
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime

import pandas as pd

from tradingagent.domain.errors import DataUnavailableError
from tradingagent.ports import Clock
from tradingagent.utils.timeutils import close_times_of, ensure_utc, timeframe_to_timedelta

_REQUIRED = ("open", "high", "low", "close")


class ReplayProvider:
    def __init__(self, data: Mapping[tuple[str, str], pd.DataFrame], clock: Clock) -> None:
        for key, frame in data.items():
            missing = [c for c in _REQUIRED if c not in frame.columns]
            if missing:
                raise ValueError(f"{key}: missing columns {missing}")
            if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None:
                raise ValueError(f"{key}: index must be a timezone-aware DatetimeIndex")
        self._data = {k: v.sort_index() for k, v in data.items()}
        self._close_times = {
            k: close_times_of(v.index, k[1]) for k, v in self._data.items()
        }  # precomputed: lookups are O(log n), which keeps long backtests fast
        self._clock = clock

    def get_candles(
        self,
        symbol: str,
        timeframe: str,
        limit: int,
        end: datetime | None = None,
        price: str = "M",
    ) -> pd.DataFrame:
        try:
            frame = self._data[(symbol, timeframe)]
        except KeyError as exc:
            raise DataUnavailableError(f"no data for {symbol} {timeframe}") from exc
        horizon = self._clock.now()
        if end is not None:
            horizon = min(horizon, ensure_utc(end))
        end_pos = int(
            self._close_times[(symbol, timeframe)].searchsorted(pd.Timestamp(horizon), "right")
        )
        return frame.iloc[max(0, end_pos - limit) : end_pos].copy()

    def close_times(self, symbol: str, timeframe: str) -> list[datetime]:
        """Close time of every candle in the dataset (used by the replay runner)."""
        try:
            frame = self._data[(symbol, timeframe)]
        except KeyError as exc:
            raise DataUnavailableError(f"no data for {symbol} {timeframe}") from exc
        delta = timeframe_to_timedelta(timeframe)
        return [ts.to_pydatetime() + delta for ts in frame.index]
