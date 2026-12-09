"""Volatility-adjusted position sizing.

Risk a smaller fraction of equity when volatility is elevated (ATR in the upper
percentile of recent history) and a larger fraction when volatility is subdued.
This keeps the dollar risk per trade roughly constant in R-multiple terms even as
market volatility expands and contracts.

Purely additive: the existing fixed `risk_per_trade_pct` is used when no
`VolatilityPositionSizer` is configured.
"""

from __future__ import annotations

import math

import pandas as pd

from tradingagent.domain.models import PortfolioState, RiskDecision, Signal
from tradingagent.indicators.core import atr


class VolatilityPositionSizer:
    """Adjusts `risk_per_trade_pct` based on where current ATR sits in recent history.

    When ATR is in the top `volatile_pct` of the last N bars, risk is scaled down
    toward `min_risk_pct`. When ATR is in the bottom `quiet_pct`, risk scales up
    toward `max_risk_pct`. In between, risk interpolates linearly.
    """

    def __init__(
        self,
        base_risk_pct: float = 0.5,
        min_risk_pct: float = 0.25,
        max_risk_pct: float = 1.0,
        atr_period: int = 14,
        window: int = 200,
        volatile_pct: float = 0.80,
        quiet_pct: float = 0.20,
    ) -> None:
        if not 0 < min_risk_pct <= base_risk_pct <= max_risk_pct:
            raise ValueError("need 0 < min_risk_pct <= base_risk_pct <= max_risk_pct")
        if not 0 < quiet_pct < volatile_pct < 1:
            raise ValueError("need 0 < quiet_pct < volatile_pct < 1")
        self.base_risk_pct = base_risk_pct
        self.min_risk_pct = min_risk_pct
        self.max_risk_pct = max_risk_pct
        self.atr_period = atr_period
        self.window = window
        self.volatile_pct = volatile_pct
        self.quiet_pct = quiet_pct

    def adjusted_risk_pct(self, candles: pd.DataFrame) -> float:
        """Return the volatility-adjusted risk percent for the latest bar."""
        if candles is None or len(candles) < self.atr_period + 2:
            return self.base_risk_pct

        atr_series = atr(candles["high"], candles["low"], candles["close"], self.atr_period)
        atr_now = float(atr_series.iloc[-1])
        if math.isnan(atr_now) or atr_now <= 0:
            return self.base_risk_pct

        window = atr_series.dropna().tail(self.window)
        if len(window) < 20:
            return self.base_risk_pct

        rank = float((window <= atr_now).mean())  # 0 = lowest vol ever, 1 = highest

        if rank >= self.volatile_pct:
            # High volatility: scale down toward min
            t = min(1.0, (rank - self.volatile_pct) / (1.0 - self.volatile_pct))
            return self.base_risk_pct - t * (self.base_risk_pct - self.min_risk_pct)
        if rank <= self.quiet_pct:
            # Low volatility: scale up toward max
            t = min(1.0, rank / self.quiet_pct)
            return self.base_risk_pct + t * (self.max_risk_pct - self.base_risk_pct)

        # Mid volatility: interpolate between quiet and volatile bounds
        t = (rank - self.quiet_pct) / (self.volatile_pct - self.quiet_pct)
        low = self.base_risk_pct
        high = self.base_risk_pct  # base is the anchor in the middle
        # Slight tilt: below base in upper-mid, above base in lower-mid
        if t < 0.5:
            return low - (low - self.min_risk_pct) * (0.5 - t) * 2
        return high + (self.max_risk_pct - high) * (t - 0.5) * 2


class VolatilitySizingRule:
    """Risk rule: reject signals whose volatility-adjusted risk would exceed safety caps.

    Works alongside `VolatilityPositionSizer`: the sizer adjusts size before the chain,
    this rule guarantees the adjusted size never breaches the configured caps.
    """

    name = "volatility_sizing"

    def __init__(
        self,
        sizer: VolatilityPositionSizer,
        max_risk_pct: float = 1.0,
    ) -> None:
        self._sizer = sizer
        self.max_risk_pct = max_risk_pct

    def check(self, signal: Signal, state: PortfolioState) -> RiskDecision:
        del state  # portfolio state not needed for this rule
        # The signal's risk_pct was already set by _size_signal using the adjusted pct.
        # Just verify it does not exceed the cap.
        if signal.risk_pct > self.max_risk_pct:
            return RiskDecision.reject(
                self.name,
                f"vol-adjusted risk {signal.risk_pct:.2f}% exceeds cap {self.max_risk_pct:.2f}%",
            )
        return RiskDecision.approve()
