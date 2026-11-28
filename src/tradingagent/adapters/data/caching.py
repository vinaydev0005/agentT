"""Cache closed candles until the next candle can possibly have closed.

Closed candles never change, so a cached frame stays valid until `last_open + 2 x timeframe`.
This cuts requests dramatically (the 1h trend frame is fetched once an hour, not every 15 min),
which matters on free tiers.
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from tradingagent.ports import Clock, DataProvider
from tradingagent.utils.timeutils import timeframe_to_timedelta


class CachingProvider:
    def __init__(self, inner: DataProvider, clock: Clock) -> None:
        self._inner, self._clock = inner, clock
        self._cache: dict[tuple[str, str, str], tuple[pd.DataFrame, datetime, int]] = {}
        self.hits = 0
        self.misses = 0

    def get_candles(
        self,
        symbol: str,
        timeframe: str,
        limit: int,
        end: datetime | None = None,
        price: str = "M",
    ) -> pd.DataFrame:
        if end is not None:
            return self._inner.get_candles(symbol, timeframe, limit, end, price)
        key = (symbol, timeframe, price)
        entry = self._cache.get(key)
        if entry is not None:
            frame, valid_until, cached_limit = entry
            if cached_limit >= limit and self._clock.now() < valid_until:
                self.hits += 1
                return frame.tail(limit).copy()
        self.misses += 1
        frame = self._inner.get_candles(symbol, timeframe, limit, None, price)
        if len(frame):
            step = timeframe_to_timedelta(timeframe)
            valid_until = frame.index[-1].to_pydatetime() + 2 * step
            self._cache[key] = (frame, valid_until, limit)
        return frame
