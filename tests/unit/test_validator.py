import numpy as np
import pandas as pd

from tradingagent.fx.calendar import FxCalendar
from tradingagent.guards.data_validator import validate_candles


def test_golden_data_is_valid(candles: pd.DataFrame) -> None:
    assert validate_candles(candles, "15m") == []


def test_empty_and_missing_columns(candles: pd.DataFrame) -> None:
    assert validate_candles(candles.iloc[0:0], "15m") == ["no candles"]
    assert "missing columns" in validate_candles(candles.drop(columns=["close"]), "15m")[0]


def test_naive_index_rejected(candles: pd.DataFrame) -> None:
    naive = candles.copy()
    naive.index = naive.index.tz_localize(None)
    assert "timezone-aware" in validate_candles(naive, "15m")[0]


def test_detects_unsorted_and_duplicates(candles: pd.DataFrame) -> None:
    unsorted = candles.iloc[::-1]
    assert any("not sorted" in p for p in validate_candles(unsorted, "15m"))
    dup = pd.concat([candles, candles.iloc[[3]]]).sort_index()
    assert any("duplicate" in p for p in validate_candles(dup, "15m"))


def test_detects_nan_and_non_positive(candles: pd.DataFrame) -> None:
    bad = candles.copy()
    bad.iloc[4, bad.columns.get_loc("close")] = np.nan
    assert any("NaN" in p for p in validate_candles(bad, "15m"))
    neg = candles.copy()
    neg.iloc[4, neg.columns.get_loc("low")] = -1.0
    assert any("non-positive" in p for p in validate_candles(neg, "15m"))


def test_detects_impossible_candles(candles: pd.DataFrame) -> None:
    bad = candles.copy()
    bad.iloc[2, bad.columns.get_loc("high")] = bad.iloc[2]["close"] - 0.01
    assert any("high below" in p for p in validate_candles(bad, "15m"))
    bad2 = candles.copy()
    bad2.iloc[2, bad2.columns.get_loc("low")] = bad2.iloc[2]["open"] + 0.01
    assert any("low above" in p for p in validate_candles(bad2, "15m"))


def test_negative_spread_detected(candles: pd.DataFrame) -> None:
    df = candles.copy()
    df["bid_close"] = df["close"]
    df["ask_close"] = df["close"] + 0.0001
    assert validate_candles(df, "15m") == []
    df.iloc[1, df.columns.get_loc("ask_close")] = df.iloc[1]["bid_close"] - 0.0001
    assert any("negative spread" in p for p in validate_candles(df, "15m"))


def test_gap_detection_is_opt_in(candles: pd.DataFrame) -> None:
    gappy = candles.drop(candles.index[10:20])
    assert validate_candles(gappy, "15m") == []
    assert any("gap" in p for p in validate_candles(gappy, "15m", max_gap_bars=3))


def test_calendar_aware_gap_check_accepts_weekends_but_flags_midweek_holes() -> None:
    from tradingagent.fx.calendar import FxCalendar

    step = pd.Timedelta(minutes=15)
    friday = pd.date_range("2024-01-05 20:00", "2024-01-05 21:45", freq=step, tz="UTC")
    # Sunday evening bars, after the new week open (20:00 EST = 2024-01-08 01:00 UTC)
    sunday = pd.date_range("2024-01-08 01:00", "2024-01-08 02:00", freq=step, tz="UTC")
    weekend = friday.append(sunday)

    def frame(index: pd.DatetimeIndex) -> pd.DataFrame:
        n = len(index)
        return pd.DataFrame(
            {"open": [1.1] * n, "high": [1.2] * n, "low": [1.0] * n, "close": [1.1] * n},
            index=index,
        )

    calendar = FxCalendar()
    assert validate_candles(frame(weekend), "15m", calendar=calendar) == []
    tuesday = pd.date_range("2024-01-02 10:00", "2024-01-02 12:00", freq=step, tz="UTC")
    holed = tuesday.delete(slice(3, 6))
    problems = validate_candles(frame(holed), "15m", calendar=calendar)
    assert len(problems) == 1 and "unexplained" in problems[0]
    assert validate_candles(frame(holed), "15m") == []  # without a calendar gaps are not checked


def _weekend_frame() -> pd.DataFrame:
    """Friday close followed by Monday open with the whole weekend dropped between them."""
    step = pd.Timedelta(minutes=15)
    friday = pd.date_range("2024-01-05 20:00", "2024-01-05 21:45", freq=step, tz="UTC")
    # Monday after the new week open (20:00 EST = 2024-01-08 01:00 UTC)
    monday = pd.date_range("2024-01-08 01:00", "2024-01-08 02:00", freq=step, tz="UTC")
    index = friday.append(monday)
    return pd.DataFrame(
        {
            "open": [1.1] * len(index),
            "high": [1.2] * len(index),
            "low": [1.0] * len(index),
            "close": [1.1] * len(index),
        },  # noqa: E501
        index=index,
    )


def test_weekend_spanning_frame_is_accepted() -> None:
    # Regression test for the deployment blocker: a live-style frame that spans a weekend gap is
    # accepted (no problems) when the calendar decides which gaps are real.
    calendar = FxCalendar()
    assert validate_candles(_weekend_frame(), "15m", calendar=calendar) == []


def test_weekend_spanning_frame_ignores_max_gap_bars() -> None:
    # Even with max_gap_bars=2 supplied, a calendar present must not report "gap larger than 2 bars"
    # for the weekend hole inside a 500-bar-style window.
    calendar = FxCalendar()
    problems = validate_candles(_weekend_frame(), "15m", calendar=calendar, max_gap_bars=2)
    assert not any("gap larger than" in p for p in problems)


def test_midweek_hole_still_reported_with_calendar() -> None:
    # Fail-closed must survive the fix: a Tuesday hole inside the market session is still
    # "unexplained by market closure".
    calendar = FxCalendar()
    step = pd.Timedelta(minutes=15)
    tuesday = pd.date_range("2024-01-02 10:00", "2024-01-02 12:00", freq=step, tz="UTC")
    holed = tuesday.delete(slice(3, 6))
    df = pd.DataFrame(
        {
            "open": [1.1] * len(holed),
            "high": [1.2] * len(holed),
            "low": [1.0] * len(holed),
            "close": [1.1] * len(holed),
        },  # noqa: E501
        index=holed,
    )
    problems = validate_candles(df, "15m", calendar=calendar)
    assert len(problems) == 1 and "unexplained" in problems[0]
