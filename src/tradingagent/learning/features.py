"""Features for the ML signal filter.

ONE function builds them for both training (history) and live use, so there can be no
training/serving skew. Every feature is causal: it only uses candles that had closed at the
signal's decision time.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from tradingagent.domain.models import Side, Signal
from tradingagent.fx.calendar import OVERLAP
from tradingagent.indicators.core import adx, atr, ema, rsi

FEATURE_NAMES = (
    "rsi",
    "rsi_change",
    "atr_pct",
    "atr_rank",
    "ema50_dist_atr",
    "ret4_atr",
    "ret16_atr",
    "adx",
    "has_htf",
    "htf_dist_atr",
    "htf_slope_atr",
    "has_spread",
    "spread_atr",
    "side",
    "risk_reward",
    "stop_atr",
    "trend_align",
    "side_ret4",
    "side_rsi_dev",
    "s_london",
    "s_new_york",
    "s_tokyo",
    "s_overlap",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
)
MIN_CANDLES = 60


def _last(series: pd.Series, back: int = 1) -> float:
    return float(series.iloc[-back])


def extract_features(
    signal: Signal,
    candles: pd.DataFrame,
    htf: pd.DataFrame | None,
    sessions: frozenset[str] | None,
) -> dict[str, float] | None:
    """Feature dict, or None when there is not enough clean data (the filter then abstains)."""
    if len(candles) < MIN_CANDLES:
        return None
    close, high, low = candles["close"], candles["high"], candles["low"]
    atr_series = atr(high, low, close, 14)
    rsi_series = rsi(close, 14)
    adx_series = adx(high, low, close, 14)
    ema50 = ema(close, 50)
    atr_now, px = _last(atr_series), _last(close)
    values = [atr_now, _last(rsi_series), _last(rsi_series, 4), _last(adx_series), _last(ema50)]
    if any(math.isnan(v) for v in values) or atr_now <= 0:
        return None

    window = atr_series.dropna().tail(200)
    atr_rank = float((window <= atr_now).mean())
    side = 1.0 if signal.side is Side.BUY else -1.0
    ret4 = (px - float(close.iloc[-5])) / atr_now
    ret16 = (px - float(close.iloc[-17])) / atr_now if len(close) >= 17 else 0.0

    has_htf, htf_dist, htf_slope = 0.0, 0.0, 0.0
    if htf is not None and len(htf) >= 70:
        h_close = htf["close"]
        h_atr = _last(atr(htf["high"], htf["low"], h_close, 14))
        h_ema = ema(h_close, 50)
        if h_atr > 0 and not math.isnan(_last(h_ema)) and not math.isnan(_last(h_ema, 6)):
            has_htf = 1.0
            htf_dist = (_last(h_close) - _last(h_ema)) / h_atr
            htf_slope = (_last(h_ema) - _last(h_ema, 6)) / h_atr

    has_spread, spread_atr = 0.0, 0.0
    if "bid_close" in candles.columns and "ask_close" in candles.columns:
        gap = float(candles["ask_close"].iloc[-1] - candles["bid_close"].iloc[-1])
        has_spread = 1.0
        spread_atr = gap / atr_now

    ts = signal.timestamp
    hour = ts.hour + ts.minute / 60
    sess = sessions or frozenset()
    rsi_now = _last(rsi_series)
    return {
        "rsi": rsi_now,
        "rsi_change": rsi_now - _last(rsi_series, 4),
        "atr_pct": atr_now / px * 100,
        "atr_rank": atr_rank,
        "ema50_dist_atr": (px - _last(ema50)) / atr_now,
        "ret4_atr": ret4,
        "ret16_atr": ret16,
        "adx": _last(adx_series),
        "has_htf": has_htf,
        "htf_dist_atr": htf_dist,
        "htf_slope_atr": htf_slope,
        "has_spread": has_spread,
        "spread_atr": spread_atr,
        "side": side,
        "risk_reward": signal.risk_reward,
        "stop_atr": signal.risk_distance / atr_now,
        "trend_align": side * htf_dist,
        "side_ret4": side * ret4,
        "side_rsi_dev": side * (rsi_now - 50) / 50,
        "s_london": float("london" in sess),
        "s_new_york": float("new_york" in sess),
        "s_tokyo": float("tokyo" in sess),
        "s_overlap": float(OVERLAP in sess),
        "hour_sin": math.sin(2 * math.pi * hour / 24),
        "hour_cos": math.cos(2 * math.pi * hour / 24),
        "dow_sin": math.sin(2 * math.pi * ts.weekday() / 7),
        "dow_cos": math.cos(2 * math.pi * ts.weekday() / 7),
    }


def to_vector(features: dict[str, float]) -> np.ndarray:
    return np.array([features[name] for name in FEATURE_NAMES], dtype=float)
