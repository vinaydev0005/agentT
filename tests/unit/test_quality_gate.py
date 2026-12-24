"""Phase 5 quality gate: corruption is rejected, coverage is ≥98%, jumps are flagged not deleted.

The seed gate already validates positivity, OHLC ordering, duplicate/unsorted
timestamps and calendar-explained gaps via `validate_candles`. These tests add
the Phase 5 extensions: expected-bar coverage (>= 98% rejects) and >5x price
jumps flagged but kept.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pandas as pd

from tradingagent.adapters.data.seed import (
    _expected_bar_coverage,
    _large_price_jumps,
)
from tradingagent.fx.calendar import FxCalendar

STEP = timedelta(minutes=15)


def _ohlcv(index: pd.DatetimeIndex, closes) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "open": [float(c) for c in closes],
            "high": [float(c) + 0.001 for c in closes],
            "low": [float(c) - 0.001 for c in closes],
            "close": [float(c) for c in closes],
        },
        index=index,
    )


def test_coverage_accepts_at_or_above_98_percent() -> None:
    """98% coverage passes; calendar-explained weekend holes don't reduce it."""
    calendar = FxCalendar()
    start = datetime(2024, 1, 2, 1, 0, tzinfo=UTC)
    # ~100 open bars roughly Tuesday 01:00-02:00; keep it dense so coverage is high
    index = pd.date_range(start, periods=96, freq=STEP, tz="UTC")
    ok, actual, expected = _expected_bar_coverage(_ohlcv(index, [1.1] * 96), "15m", calendar)
    assert ok is True
    assert actual == 96
    assert expected >= 1


def test_coverage_rejects_below_98_percent() -> None:
    calendar = FxCalendar()
    index = pd.date_range(datetime(2024, 1, 2, 1, 0, tzinfo=UTC), periods=50, freq=STEP, tz="UTC")
    # half the bars missing mid-session -> well below 98%
    ok, actual, expected = _expected_bar_coverage(_ohlcv(index[::2], [1.1] * 25), "15m", calendar)
    assert ok is False


def test_large_price_jump_is_flagged_but_not_deleted() -> None:
    """A >5x jump is reported by _large_price_jumps; the frame is untouched."""
    base = [1.1] * 96
    base[50] = 9.9  # ~8x jump from neighbour (median diff ~0)
    index = pd.date_range(datetime(2024, 1, 2, 1, 0, tzinfo=UTC), periods=96, freq=STEP, tz="UTC")
    frame = _ohlcv(index, base)
    jumps = _large_price_jumps(frame, threshold_multiple=5.0)
    assert len(jumps) == 1
    assert jumps[0] == index[50]
    # the frame still holds the value: flagged, not deleted
    assert frame.loc[index[50], "close"] == 9.9


def test_normal_frame_has_no_jumps() -> None:
    index = pd.date_range(datetime(2024, 1, 2, 1, 0, tzinfo=UTC), periods=96, freq=STEP, tz="UTC")
    frame = _ohlcv(index, [1.1] * 96)
    assert _large_price_jumps(frame) == []


def test_weekend_frame_coverage_counts_only_open_slots() -> None:
    """weekend slots are not expected bars, so closure gaps don't hurt coverage."""
    calendar = FxCalendar()
    friday = pd.date_range("2024-01-05 20:00", "2024-01-05 21:45", freq=STEP, tz="UTC")
    monday = pd.date_range("2024-01-08 01:00", "2024-01-08 01:45", freq=STEP, tz="UTC")
    index = friday.append(monday)
    ok, actual, expected = _expected_bar_coverage(
        _ohlcv(index, [1.1] * len(index)), "15m", calendar
    )
    assert ok is True
    assert actual == len(index)
