"""Indicators implemented with Wilder's exact definitions (SMA-seeded smoothing).

All functions are causal: the value at bar i depends only on bars <= i (tested explicitly).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def sma(values: pd.Series, period: int) -> pd.Series:
    return values.rolling(period, min_periods=period).mean()


def ema(values: pd.Series, period: int) -> pd.Series:
    """Exponential moving average, alpha = 2 / (period + 1), seeded with the first value."""
    return values.ewm(span=period, adjust=False, min_periods=period).mean()


def wilder(values: pd.Series, period: int) -> pd.Series:
    """Wilder smoothing: first output is the SMA of the first `period` valid values, then
    avg = prev * (period - 1) / period + value / period."""
    x = values.astype(float)
    valid = np.flatnonzero(x.notna().to_numpy())
    out = pd.Series(np.nan, index=x.index, dtype=float)
    if len(valid) < period:
        return out
    first = int(valid[0])
    seed_pos = first + period - 1
    seeded = pd.Series(np.nan, index=x.index, dtype=float)
    seeded.iloc[seed_pos] = x.iloc[first : first + period].mean()
    seeded.iloc[seed_pos + 1 :] = x.iloc[seed_pos + 1 :]
    return seeded.ewm(alpha=1.0 / period, adjust=False).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.astype(float).diff()
    avg_gain = wilder(delta.clip(lower=0.0), period)
    avg_loss = wilder((-delta).clip(lower=0.0), period)
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = avg_gain / avg_loss
        out = 100.0 - 100.0 / (1.0 + rs)
    out = out.where(avg_loss != 0.0, 100.0)  # no losses -> 100
    out = out.where(~((avg_loss == 0.0) & (avg_gain == 0.0)), 50.0)  # flat -> 50
    return out.where(avg_gain.notna() & avg_loss.notna())


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_close = close.shift(1)
    parts = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1)
    return parts.max(axis=1)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    return wilder(true_range(high, low, close), period)


def adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    up = high.diff()
    down = -low.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=high.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=high.index)
    tr = true_range(high, low, close)
    for series in (plus_dm, minus_dm, tr):
        series.iloc[0] = np.nan  # Wilder starts at the second bar (needs a previous close)
    smooth_tr = wilder(tr, period)
    plus_di = 100.0 * wilder(plus_dm, period) / smooth_tr
    minus_di = 100.0 * wilder(minus_dm, period) / smooth_tr
    with np.errstate(divide="ignore", invalid="ignore"):
        dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    return wilder(dx, period)
