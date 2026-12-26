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
        },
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
        },
        index=holed,
    )
    problems = validate_candles(df, "15m", calendar=calendar)
    assert len(problems) == 1 and "unexplained" in problems[0]


def test_price_jump_is_rejected_by_quality_gate() -> None:
    """Extreme close-to-close price jumps (>5x typical move) must fail validation.

    Corrupted payloads (e.g. a 15m EUR_USD bar printing at 36071 instead of ~1.1)
    pass positivity/OHLC checks but poison the backtest and starve ML of samples.
    The quality gate must reject them before they reach the archive.
    """
    index = pd.date_range("2024-01-02 10:00", periods=20, freq="15min", tz="UTC")
    closes = [1.1] * 20
    closes[10] = 360.71  # ~327x typical move: data corruption, not a real quote
    df = pd.DataFrame(
        {
            "open": closes,
            "high": [c + 0.001 for c in closes],
            "low": [c - 0.001 for c in closes],
            "close": closes,
        },
        index=index,
    )
    problems = validate_candles(df, "15m", max_price_jump_multiple=5.0)
    assert any("jump" in p.lower() for p in problems), problems


def test_legitimate_small_move_passes_jump_gate() -> None:
    """A normal EUR_USD 15m move (~2 pips, well under 5x typical) passes validation."""
    index = pd.date_range("2024-01-02 10:00", periods=20, freq="15min", tz="UTC")
    closes = [1.1] * 10 + [1.1002] * 10  # 2 pip step, normal forex move
    df = pd.DataFrame(
        {
            "open": closes,
            "high": [c + 0.001 for c in closes],
            "low": [c - 0.001 for c in closes],
            "close": closes,
        },
        index=index,
    )
    problems = validate_candles(df, "15m", max_price_jump_multiple=5.0)
    assert problems == [], f"expected no problems, got: {problems}"


def test_jump_gate_optional_by_default() -> None:
    """Without max_price_jump_multiple, price jumps are not flagged (backward compatible)."""
    index = pd.date_range("2024-01-02 10:00", periods=20, freq="15min", tz="UTC")
    closes = [1.1] * 20
    closes[10] = 360.71
    df = pd.DataFrame(
        {
            "open": closes,
            "high": [c + 0.001 for c in closes],
            "low": [c - 0.001 for c in closes],
            "close": closes,
        },
        index=index,
    )
    problems = validate_candles(df, "15m")
    assert not any("jump" in p.lower() for p in problems)


def test_drop_price_jumps_removes_corrupt_bars_only() -> None:
    """drop_price_jumps removes only the bars whose close-to-close move is anomalous.

    The frame on disk is left untouched; only the returned copy changes.
    With enough normal bars, the median typical move stays small and the spike
    is removed.
    """
    from tradingagent.guards.data_validator import drop_price_jumps

    index = pd.date_range("2024-01-02 10:00", periods=100, freq="15min", tz="UTC")
    closes = [1.1] * 100
    closes[50] = 360.71  # single extreme spike
    df = pd.DataFrame(
        {
            "open": closes,
            "high": [c + 0.001 for c in closes],
            "low": [c - 0.001 for c in closes],
            "close": closes,
        },
        index=index,
    )
    cleaned = drop_price_jumps(df, multiple=5.0)
    assert len(cleaned) == 99  # the corrupt bar at index[50] removed
    assert index[50] not in cleaned.index
    assert index[0] in cleaned.index and index[99] in cleaned.index
    # the input frame itself is unchanged
    assert df.loc[index[50], "close"] == 360.71


def test_drop_price_jumps_leaves_clean_frame_alone() -> None:
    """A normal frame passes through drop_price_jumps unchanged."""
    from tradingagent.guards.data_validator import drop_price_jumps

    index = pd.date_range("2024-01-02 10:00", periods=50, freq="15min", tz="UTC")
    closes = [1.1 + i * 0.0001 for i in range(50)]
    df = pd.DataFrame(
        {
            "open": closes,
            "high": [c + 0.001 for c in closes],
            "low": [c - 0.001 for c in closes],
            "close": closes,
        },
        index=index,
    )
    cleaned = drop_price_jumps(df)
    assert len(cleaned) == 50


def test_drop_price_jumps_handles_bid_ask_frame() -> None:
    """Archive frames may arrive raw bid/ask (bid_close) instead of a
    normalized close column; drop_price_jumps must still clean them."""
    from tradingagent.guards.data_validator import drop_price_jumps

    index = pd.date_range("2024-01-02 10:00", periods=100, freq="15min", tz="UTC")
    closes = [1.1] * 100
    closes[50] = 360.71  # single extreme spike
    df = pd.DataFrame(
        {
            "bid_open": closes,
            "bid_high": [c + 0.001 for c in closes],
            "bid_low": [c - 0.001 for c in closes],
            "bid_close": closes,
            "ask_open": [c + 0.0001 for c in closes],
            "ask_high": [c + 0.0011 for c in closes],
            "ask_low": [c - 0.001 for c in closes],
            "ask_close": [c + 0.0001 for c in closes],
            "volume": [1000] * 100,
        },
        index=index,
    )
    cleaned = drop_price_jumps(df, multiple=5.0)
    assert len(cleaned) == 99  # the corrupt bar at index[50] removed
    assert index[50] not in cleaned.index
    assert index[0] in cleaned.index and index[99] in cleaned.index
    # bid-side column name preserved
    assert "bid_close" in cleaned.columns
