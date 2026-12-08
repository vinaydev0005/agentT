"""ATR/ADX based market regime classifier.

Uses ADX for trend strength, ATR percentile for volatility regime, and Bollinger-band
width for range detection. All indicators are causal (Wilder's definitions from core.py).
"""

from __future__ import annotations

import pandas as pd

from tradingagent.adapters.regime import __package__  # noqa: F401  (keeps the package explicit)
from tradingagent.indicators.core import adx, atr, ema
from tradingagent.ports.regime import MarketRegime, Regime


class AtrAdxRegime:
    """Classify regime from ADX (trend strength) + ATR percentile (volatility).

    Rules (tunable):
      * ADX >= 25  -> trending (directional, trend-following friendly)
      * ADX < 20   -> ranging (sideways, mean-reversion friendly)
      * ATR in top 20% of last 200 bars -> volatile (reduce size / pause)
      * ATR in bottom 20% of last 200 bars -> quiet (poor risk/reward)
    Otherwise: ranging (chop between trend and quiet).
    """

    name = "atr_adx"

    def __init__(
        self,
        adx_period: int = 14,
        atr_period: int = 14,
        adx_trend_min: float = 25.0,
        adx_range_max: float = 20.0,
        atr_percentile_window: int = 200,
        volatile_pct: float = 0.80,
        quiet_pct: float = 0.20,
    ) -> None:
        self.adx_period = adx_period
        self.atr_period = atr_period
        self.adx_trend_min = adx_trend_min
        self.adx_range_max = adx_range_max
        self.atr_percentile_window = atr_percentile_window
        self.volatile_pct = volatile_pct
        self.quiet_pct = quiet_pct

    def regime(self, symbol: str, timeframe: str, candles: pd.DataFrame) -> Regime:
        """Return the current regime using closed candles only."""
        if candles is None or len(candles) < max(self.atr_period, self.adx_period) + 5:
            return Regime.QUIET  # not enough data: assume quiet, no trades

        close = candles["close"]
        high = candles["high"]
        low = candles["low"]

        adx_now = float(adx(high, low, close, self.adx_period).iloc[-1])
        atr_series = atr(high, low, close, self.atr_period)
        atr_now = float(atr_series.iloc[-1])

        if pd.isna(adx_now) or pd.isna(atr_now) or atr_now <= 0:
            return Regime.QUIET

        # Volatility regime: where does current ATR sit in recent history?
        window = atr_series.dropna().tail(self.atr_percentile_window)
        if len(window) >= 20:
            atr_rank = float((window <= atr_now).mean())
            if atr_rank >= self.volatile_pct:
                return Regime.VOLATILE
            if atr_rank <= self.quiet_pct:
                return Regime.QUIET

        # Trend vs range from ADX
        if adx_now >= self.adx_trend_min:
            return Regime.TRENDING
        if adx_now <= self.adx_range_max:
            return Regime.RANGING

        # Grey zone between range_max and trend_min: use EMA slope to break the tie
        ema50 = ema(close, 50)
        if not pd.isna(ema50.iloc[-1]) and not pd.isna(ema50.iloc[-6]):
            slope = (float(ema50.iloc[-1]) - float(ema50.iloc[-6])) / atr_now
            if abs(slope) > 0.5:
                return Regime.TRENDING
        return Regime.RANGING
