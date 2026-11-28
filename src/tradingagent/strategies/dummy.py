"""Pipeline-proving strategy. NOT a trading strategy: it exists so the whole pipeline,
replay, risk chain and self-test can be exercised before real strategies arrive (Week 2).

Rule: BUY when the latest closed candle is bullish; stop = 1x candle range, target = 2x.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from tradingagent.domain.models import Side, Signal, StrategyContext
from tradingagent.strategies.registry import register_strategy
from tradingagent.utils.timeutils import candle_close_time


@register_strategy("dummy_bullish")
class DummyBullish:
    name = "dummy_bullish"
    version = "0.0.1"
    warmup_bars = 2

    def generate(self, candles: pd.DataFrame, ctx: StrategyContext) -> Sequence[Signal]:
        if len(candles) < self.warmup_bars:
            return []
        last = candles.iloc[-1]
        candle_range = float(last["high"] - last["low"])
        if not (last["close"] > last["open"]) or candle_range <= 0:
            return []
        entry = float(last["close"])
        return [
            Signal(
                timestamp=candle_close_time(candles.index[-1].to_pydatetime(), ctx.timeframe),
                symbol=ctx.symbol,
                market=ctx.market,
                timeframe=ctx.timeframe,
                strategy=self.name,
                strategy_version=self.version,
                side=Side.BUY,
                entry=entry,
                stop_loss=entry - candle_range,
                take_profit=entry + 2 * candle_range,
                reason="Latest candle closed bullish (pipeline test strategy)",
            )
        ]
