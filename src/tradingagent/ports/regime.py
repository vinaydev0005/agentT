"""Market regime port: classify the market as TRENDING, RANGING, VOLATILE or QUIET.

Strategies read `ctx.regime` to avoid trading regimes where their edge does not work.
This port is purely additive: existing strategies that never read `regime` are unaffected.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Protocol, runtime_checkable

import pandas as pd


class Regime(StrEnum):
    TRENDING = "trending"      # clear directional move, trend-following strategies excel
    RANGING = "ranging"        # sideways chop, mean-reversion strategies excel
    VOLATILE = "volatile"      # wide swings, stop-hunting risk, reduce size or pause
    QUIET = "quiet"            # low volume, low ATR, poor risk/reward


@runtime_checkable
class MarketRegime(Protocol):
    """Classify the current market regime for a symbol/timeframe.

    Implementations must be causal: they only use candles that had closed at the decision
    time. Never look ahead.
    """

    name: str

    def regime(self, symbol: str, timeframe: str, candles: pd.DataFrame) -> Regime:
        """Return the current regime for `symbol` on `timeframe` using closed candles only."""
        ...
