"""Market filters (session, rollover, spread, news arrive in later phases)."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from tradingagent.domain.events import CandleClosed
from tradingagent.ports import MarketFilter


class FilterChain:
    def __init__(self, filters: Sequence[MarketFilter] = ()) -> None:
        self._filters = list(filters)

    def blocked(self, event: CandleClosed, candles: pd.DataFrame) -> str | None:
        for market_filter in self._filters:
            reason = market_filter.blocked(event, candles)
            if reason is not None:
                return f"{market_filter.name}: {reason}"
        return None
