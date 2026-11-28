from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from tradingagent.utils.timeutils import (
    candle_close_time,
    drop_forming_candle,
    ensure_utc,
    timeframe_to_timedelta,
)


@pytest.mark.parametrize(
    ("tf", "expected"),
    [
        ("1m", timedelta(minutes=1)),
        ("15m", timedelta(minutes=15)),
        ("1h", timedelta(hours=1)),
        ("4h", timedelta(hours=4)),
        ("1d", timedelta(days=1)),
    ],
)
def test_timeframes(tf: str, expected: timedelta) -> None:
    assert timeframe_to_timedelta(tf) == expected


@pytest.mark.parametrize("bad", ["", "m", "15", "0m", "-5m", "1w", "abc", "1.5h"])
def test_invalid_timeframes(bad: str) -> None:
    with pytest.raises(ValueError):
        timeframe_to_timedelta(bad)


def test_naive_datetime_rejected() -> None:
    with pytest.raises(ValueError):
        ensure_utc(datetime(2024, 1, 1))


def test_close_time() -> None:
    open_time = datetime(2024, 1, 1, 10, 0, tzinfo=UTC)
    assert candle_close_time(open_time, "15m") == datetime(2024, 1, 1, 10, 15, tzinfo=UTC)


def test_drop_forming_candle() -> None:
    idx = pd.date_range("2024-01-01 10:00", periods=4, freq="15min", tz="UTC")
    df = pd.DataFrame({"close": [1, 2, 3, 4]}, index=idx)
    # at 10:30 the 10:15 candle (closes 10:30) is closed, the 10:30 candle is still forming
    kept = drop_forming_candle(df, datetime(2024, 1, 1, 10, 30, tzinfo=UTC), "15m")
    assert list(kept["close"]) == [1, 2]
    just_before = drop_forming_candle(df, datetime(2024, 1, 1, 10, 29, 59, tzinfo=UTC), "15m")
    assert list(just_before["close"]) == [1]
    assert drop_forming_candle(df.iloc[0:0], datetime(2024, 1, 1, tzinfo=UTC), "15m").empty
