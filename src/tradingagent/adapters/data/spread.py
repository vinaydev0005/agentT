"""Adds an ASSUMED bid/ask spread to mid-price-only sources (Yahoo, Twelve Data).

BUY signals then fill at the ask and SELL at the bid, so outcome tracking pays a realistic cost.
The column `synthetic_spread` marks the frames so the candle archive never stores invented quotes.
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from tradingagent.adapters.data.history import add_synthetic_spread
from tradingagent.fx.pips import default_spec
from tradingagent.ports import DataProvider


class AssumedSpreadProvider:
    def __init__(self, inner: DataProvider, spread_pips: float) -> None:
        if spread_pips < 0:
            raise ValueError("spread_pips must be >= 0")
        self._inner, self._pips = inner, spread_pips

    def get_candles(
        self,
        symbol: str,
        timeframe: str,
        limit: int,
        end: datetime | None = None,
        price: str = "M",
    ) -> pd.DataFrame:
        frame = self._inner.get_candles(symbol, timeframe, limit, end, price)
        if frame.empty or "bid_close" in frame.columns:
            return frame
        out = add_synthetic_spread(frame, default_spec(symbol), self._pips)
        out["synthetic_spread"] = 1.0
        return out
