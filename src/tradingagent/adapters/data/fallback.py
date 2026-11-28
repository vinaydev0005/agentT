"""Try several data sources in order; skip failing or stale ones."""

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd

from tradingagent.domain.errors import DataUnavailableError
from tradingagent.fx.calendar import FxCalendar
from tradingagent.ports import Clock, DataProvider
from tradingagent.utils.timeutils import timeframe_to_timedelta


class FallbackProvider:
    """Order of preference = order given. A source is skipped when it raises, or when its newest
    closed candle is older than the candle that should have just closed (and the market is open).
    If every source is stale the freshest result is returned (the pipeline's data gate then
    rejects it with a clear message); if every source fails, DataUnavailableError lists why."""

    def __init__(
        self,
        providers: list[tuple[str, DataProvider]],
        clock: Clock,
        calendar: FxCalendar | None = None,
    ) -> None:
        if not providers:
            raise ValueError("at least one provider is required")
        self._providers, self._clock, self._calendar = providers, clock, calendar
        self.last_source: str | None = None
        self.last_errors: list[str] = []

    def _expected_close(self, timeframe: str) -> datetime | None:
        step = int(timeframe_to_timedelta(timeframe).total_seconds())
        now = self._clock.now()
        boundary = datetime.fromtimestamp(int(now.timestamp()) // step * step, tz=now.tzinfo)
        if self._calendar is not None and not self._calendar.is_market_open(
            boundary - timedelta(seconds=1)
        ):
            return None  # market closed: nothing is "expected"
        return boundary

    def get_candles(
        self,
        symbol: str,
        timeframe: str,
        limit: int,
        end: datetime | None = None,
        price: str = "M",
    ) -> pd.DataFrame:
        expected = self._expected_close(timeframe) if end is None else None
        step = timeframe_to_timedelta(timeframe)
        self.last_errors = []
        freshest: tuple[pd.Timestamp, str, pd.DataFrame] | None = None
        for name, provider in self._providers:
            try:
                frame = provider.get_candles(symbol, timeframe, limit, end, price)
            except DataUnavailableError as exc:
                self.last_errors.append(f"{name}: {exc}")
                continue
            newest = frame.index[-1] + step if len(frame) else None
            if newest is not None and (freshest is None or newest > freshest[0]):
                freshest = (newest, name, frame)
            if expected is None or (newest is not None and newest >= pd.Timestamp(expected)):
                self.last_source = name
                return frame
            self.last_errors.append(f"{name}: stale (newest close {newest}, expected {expected})")
        if freshest is not None:
            self.last_source = freshest[1]
            return freshest[2]
        raise DataUnavailableError("all data sources failed: " + "; ".join(self.last_errors))
