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
    max_price_jump_multiple: float | None = None,
) -> list[str]:
    """Return a list of human-readable problems (empty list means the data is valid).

    `max_gap_bars` flags holes larger than that many bars. With a `calendar`, only gaps that the
    market calendar does NOT explain (weekends, holidays) are reported.
    `max_price_jump_multiple`, when set, rejects close-to-close moves larger than that multiple
    of the typical bar move (median absolute close-to-close diff). Corrupted payloads that pass
    positivity/OHLC checks (e.g. a 15m EUR_USD bar printing at 36071 instead of ~1.1) poison the
    backtest and starve ML of samples, so the quality gate must reject them before they reach
    the archive.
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

    if len(index) > 1 and max_price_jump_multiple is not None:
        close_series = candles["close"].astype(float)
        level = float(close_series.median())
        if level > 0:
            # Layer 1: corrupt payloads print at a wildly wrong price level
            # (e.g. a 15m EUR_USD bar at 36071 instead of ~1.1). Detecting
            # deviation from the *global* price level catches clustered bad
            # feed days that a rolling/windowed median would miss.
            deviated = (
                (close_series < level / max_price_jump_multiple)
                | (close_series > level * max_price_jump_multiple)
            )
            bad_level = int(deviated.sum())
            if bad_level:
                problems.append(
                    f"{bad_level} bar(s) with close price deviating > "
                    f"{max_price_jump_multiple:g}x from typical price level"
                )

        # Layer 2: an instantaneous close-to-close move far beyond the
        # typical bar move is a single-bar anomaly (corrupt spike or a gap
        # event). Keep this as an additional detector even though legitimate
        # news can also exceed 5x the typical quiet-period move; Layer 1 is
        # the hard price-level corruption gate.
        diffs = close_series.diff().abs()
        typical = float(diffs.median())
        if typical <= 0:
            # Flat baseline: an absolute move larger than 0.5% of the price
            # level already counts as anomalous.
            typical = float(close_series.abs().median()) * 0.005
        if typical > 0:
            threshold = max_price_jump_multiple * typical
            bad_jump = int((diffs > threshold).sum())
            if bad_jump:
                problems.append(
                    f"{bad_jump} bar(s) with close-to-close price jump "
                    f"> {max_price_jump_multiple:g}x typical move"
                )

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


def drop_price_jumps(frame: pd.DataFrame, multiple: float = 5.0) -> pd.DataFrame:
    """Return a copy of `frame` with bars whose close deviates from the global
    typical price removed. These are corrupted payloads, not real quotes.

    Corruption shows up as a single bar printing at 10x-100x the prevailing
    price level (e.g. a 15m EUR_USD bar at 36071 instead of ~1.1). Corrupt
    bars often cluster (bad feed days), so comparing against a *local* rolling
    median lets them hide inside each other's window. Comparing against the
    *global* median catches them all regardless of clustering.

    A bar is corrupt when its close is more than `multiple` x away from the
    global median close (e.g. >6x or <1/6x of typical price at multiple=5).

    Unlike validate_candles (which rejects the whole frame so bad data never
    reaches the archive), this drops only the offending bars so the rest of
    history can still be used. Called at read time in load_frames so learning
    can proceed even when legacy archive files contain a few corrupt bars.
    The original frame and every archive file on disk are left untouched.
    """
    if len(frame) < 3:
        return frame.copy()
    # Archive frames arrive either normalized (a "close" column) or raw
    # bid/ask ("bid_close"). Read whichever close column is present so the
    # read-time cleaner works regardless of how the frame was stored.
    close_col = "close" if "close" in frame.columns else "bid_close"
    close = frame[close_col].astype(float)
    level = float(close.median())
    if level <= 0:
        return frame.copy()
    # Corrupt bars are multiple(s) away from typical price; normal forex
    # moves never reach this. Drop every whose close is outside the band.
    deviated = (close < level / multiple) | (close > level * multiple)
    to_drop = list(deviated.index[deviated])
    if not to_drop:
        return frame.copy()
    return frame.drop(index=to_drop).copy()
