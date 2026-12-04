"""Data gate: candles failing validation must never reach a strategy."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tradingagent.fx.calendar import FxCalendar
from tradingagent.utils.timeutils import gaps_seconds, timeframe_to_timedelta

_PRICE_COLS = ["open", "high", "low", "close"]


def validate_candles(
    candles: pd.DataFrame,
    timeframe: str,
    *,
    max_gap_bars: int | None = None,
    calendar: FxCalendar | None = None,
) -> list[str]:
    """Return a list of human-readable problems (empty list means the data is valid).

    `max_gap_bars` flags holes larger than that many bars. With a `calendar`, only gaps that the
    market calendar does NOT explain (weekends, holidays) are reported.
    """
    problems: list[str] = []
    if candles.empty:
        return ["no candles"]
    missing = [c for c in _PRICE_COLS if c not in candles.columns]
    if missing:
        return [f"missing columns: {missing}"]
    if not isinstance(candles.index, pd.DatetimeIndex) or candles.index.tz is None:
        return ["index must be a timezone-aware DatetimeIndex"]

    index = candles.index
    if not index.is_monotonic_increasing:
        problems.append("timestamps are not sorted ascending")
    if index.has_duplicates:
        problems.append("duplicate timestamps")

    values = candles[_PRICE_COLS].to_numpy(dtype=float)
    if np.isnan(values).any():
        problems.append("NaN values in OHLC")
        return problems  # later checks are meaningless with NaNs
    open_, high, low, close = values.T
    if (values <= 0).any():
        problems.append("non-positive prices")
    if (high < np.maximum(open_, close)).any():
        problems.append("high below open/close")
    if (low > np.minimum(open_, close)).any():
        problems.append("low above open/close")
    if (
        "bid_close" in candles.columns
        and "ask_close" in candles.columns
        and (candles["ask_close"].to_numpy() < candles["bid_close"].to_numpy()).any()
    ):
        problems.append("negative spread (ask < bid)")

    if len(index) > 1 and (max_gap_bars is not None or calendar is not None):
        step = timeframe_to_timedelta(timeframe).total_seconds()
        gaps = gaps_seconds(pd.DatetimeIndex(index))
        if calendar is not None:
            # The calendar knows which holes the market closure explains (weekends, holidays), so
            # only calendar-unexplained gaps are reported. The size threshold must not blame a hole
            # the closure explains; report each gap exactly once.
            if (gaps > step).any():
                holes = calendar.unexpected_gaps(pd.DatetimeIndex(index), timeframe)
                if holes:
                    problems.append(
                        f"{len(holes)} gap(s) unexplained by market closure, first {holes[0]}"
                    )
        elif max_gap_bars is not None and (gaps > step * max_gap_bars).any():
            # Without a calendar the size threshold is the only way to tell a weekend from a fault.
            problems.append(f"gap larger than {max_gap_bars} bars")
    return problems
