from datetime import UTC, datetime

import pandas as pd
import pytest

from tradingagent.fx.calendar import OVERLAP, FxCalendar

CAL = FxCalendar()


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


@pytest.mark.parametrize(
    ("moment", "expected"),
    [
        # winter (EST = UTC-5): Friday close 22:00 UTC; Sunday open 20:00 EST = 01:00 UTC Monday
        (utc(2024, 1, 5, 21, 59), True),
        (utc(2024, 1, 5, 22, 0), False),
        (utc(2024, 1, 6, 12, 0), False),
        (utc(2024, 1, 8, 0, 59), False),  # Sunday just before the 20:00 EST open
        (utc(2024, 1, 8, 1, 0), True),  # exactly at the 20:00 EST open
        # summer (EDT = UTC-4): Sunday open at 20:00 EDT = 00:00 UTC Monday
        (utc(2024, 7, 5, 20, 59), True),
        (utc(2024, 7, 5, 21, 0), False),
        (utc(2024, 7, 7, 23, 0), False),  # Sunday just before the 20:00 EDT open
        (utc(2024, 7, 8, 0, 0), True),  # exactly at the 20:00 EDT open
        # US DST starts Sunday 2024-03-10: the Sunday open moves to 20:00 EDT = 00:00 UTC Monday
        (utc(2024, 3, 10, 23, 59), False),
        (utc(2024, 3, 11, 0, 0), True),
        # US DST ends Sunday 2024-11-03: the Sunday open is 20:00 EST = 01:00 UTC Monday
        (utc(2024, 11, 4, 0, 59), False),
        (utc(2024, 11, 4, 1, 0), True),
        # mid-week is always open
        (utc(2024, 1, 3, 3, 0), True),
        # mid-week is always open
        (utc(2024, 1, 3, 3, 0), True),
    ],
)
def test_weekly_open_close_across_dst(moment: datetime, expected: bool) -> None:
    assert CAL.is_market_open(moment) is expected


def test_naive_datetime_rejected() -> None:
    with pytest.raises(ValueError):
        CAL.is_market_open(datetime(2024, 1, 3, 12, 0))


@pytest.mark.parametrize(
    ("moment", "expected"),
    [
        (utc(2024, 7, 2, 20, 44), False),  # 17:00 EDT = 21:00 UTC, window starts 15 min earlier
        (utc(2024, 7, 2, 20, 45), True),
        (utc(2024, 7, 2, 21, 30), True),
        (utc(2024, 7, 2, 21, 31), False),
        (utc(2024, 1, 2, 21, 44), False),  # winter: 22:00 UTC
        (utc(2024, 1, 2, 21, 45), True),
        (utc(2024, 1, 2, 22, 30), True),
        (utc(2024, 1, 2, 22, 31), False),
        (utc(2024, 1, 2, 12, 0), False),
    ],
)
def test_rollover_window(moment: datetime, expected: bool) -> None:
    assert CAL.in_rollover_window(moment) is expected


@pytest.mark.parametrize(
    ("moment", "london", "new_york", "tokyo", "overlap"),
    [
        (
            utc(2024, 1, 2, 7, 59),
            False,
            False,
            True,
            False,
        ),  # London opens 08:00 UTC; Tokyo runs to 09:00 UTC
        (utc(2024, 1, 2, 8, 0), True, False, True, False),
        (utc(2024, 1, 2, 13, 0), True, True, False, True),  # NY 08:00 EST = 13:00 UTC
        (utc(2024, 1, 2, 16, 59), True, True, False, True),
        (utc(2024, 1, 2, 17, 0), False, True, False, False),
        (utc(2024, 7, 2, 6, 59), False, False, True, False),  # summer London opens 07:00 UTC (BST)
        (utc(2024, 7, 2, 7, 0), True, False, True, False),
        (utc(2024, 7, 2, 12, 0), True, True, False, True),  # NY 08:00 EDT = 12:00 UTC
        (utc(2024, 7, 2, 0, 0), False, False, True, False),  # Tokyo 09:00 JST = 00:00 UTC
        # US already on summer time, UK not yet (2024-03-10 .. 03-30): overlap is 5 hours
        (utc(2024, 3, 20, 11, 59), True, False, False, False),
        (utc(2024, 3, 20, 12, 0), True, True, False, True),
        (utc(2024, 3, 20, 16, 59), True, True, False, True),
        (utc(2024, 3, 20, 17, 0), False, True, False, False),
    ],
)
def test_sessions_follow_local_time_and_dst(
    moment: datetime, london: bool, new_york: bool, tokyo: bool, overlap: bool
) -> None:
    sessions = CAL.active_sessions(moment)
    assert ("london" in sessions) is london
    assert ("new_york" in sessions) is new_york
    assert ("tokyo" in sessions) is tokyo
    assert (OVERLAP in sessions) is overlap


def test_no_sessions_when_market_closed() -> None:
    assert CAL.active_sessions(utc(2024, 1, 6, 12, 0)) == frozenset()


def test_holidays() -> None:
    assert CAL.is_holiday(utc(2024, 12, 25, 12, 0))
    assert CAL.is_holiday(utc(2024, 1, 1, 12, 0))
    assert not CAL.is_holiday(utc(2024, 12, 24, 12, 0))
    assert not FxCalendar(holidays=[]).is_holiday(utc(2024, 12, 25, 12, 0))


def test_weekend_gap_is_expected_but_midweek_gap_is_not() -> None:
    step = pd.Timedelta(minutes=15)
    friday = pd.date_range("2024-01-05 20:00", "2024-01-05 21:45", freq=step, tz="UTC")
    # Sunday evening bars, after the new week open (20:00 EST = 2024-01-08 01:00 UTC)
    sunday = pd.date_range("2024-01-08 01:00", "2024-01-08 02:00", freq=step, tz="UTC")
    assert CAL.unexpected_gaps(friday.append(sunday), "15m") == []
    tuesday = pd.date_range("2024-01-02 10:00", "2024-01-02 12:00", freq=step, tz="UTC")
    holed = tuesday.delete(slice(3, 6))
    assert len(CAL.unexpected_gaps(holed, "15m")) == 1
