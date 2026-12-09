"""Mean reversion: trade AGAINST the short-term extreme when the regime is ranging.

  * Regime gate: only trades when `ctx.regime == Regime.RANGING` — in trending
    or volatile regimes it stays silent (trend strategies own those).
  * Entry: price touches the lower Bollinger band (mean long) or upper band
    (mean short), confirmed by RSI exhaustion (< 30 long / > 70 short).
  * Exit: middle band (SMA20) as target; stop beyond the band (2.0 x band width).
  * Sessions: defaults to London + NY overlap where mean reversion has real liquidity.
Only candles closed at the decision time are used (the orchestrator guarantees it).
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from tradingagent.domain.models import Side, Signal, StrategyContext
from tradingagent.fx.pips import default_spec, price_to_pips
from tradingagent.indicators.core import atr, rsi, sma
from tradingagent.ports.regime import Regime
from tradingagent.strategies.registry import register_strategy
from tradingagent.utils.timeutils import candle_close_time


@register_strategy("bollinger_reversion")
class BollingerReversion:
    name = "bollinger_reversion"
    higher_timeframe = None  # single timeframe; regime comes from ctx.regime

    def __init__(
        self,
        version: str = "1.0.0",
        sessions: Sequence[str] = ("london", "london_ny_overlap"),
        bb_period: int = 20,
        bb_std: float = 2.0,
        rsi_period: int = 14,
        rsi_long_max: float = 30.0,
        rsi_short_min: float = 70.0,
        sl_atr_mult: float = 1.5,
        tp_atr_mult: float = 2.0,
        max_spread_pips: float = 1.5,
    ) -> None:
        if not 0 < rsi_long_max < 50:
            raise ValueError("rsi_long_max must be between 0 and 50")
        if not 50 < rsi_short_min < 100:
            raise ValueError("rsi_short_min must be between 50 and 100")
        if sl_atr_mult <= 0 or tp_atr_mult <= 0:
            raise ValueError("ATR multiples must be positive")
        self.version = version
        self.sessions = tuple(sessions)
        self.bb_period, self.bb_std = bb_period, bb_std
        self.rsi_period = rsi_period
        self.rsi_long_max, self.rsi_short_min = rsi_long_max, rsi_short_min
        self.sl_mult, self.tp_mult = sl_atr_mult, tp_atr_mult
        self.max_spread_pips = max_spread_pips
        self.warmup_bars = bb_period + rsi_period + 5

    def explain(self, candles: pd.DataFrame, ctx: StrategyContext) -> str:
        """One line on the current state. For humans; never trades."""
        if len(candles) < self.warmup_bars:
            return f"needs {self.warmup_bars} candles, has {len(candles)}"
        if ctx.regime is not None and ctx.regime != Regime.RANGING:
            return (
                f"regime is {ctx.regime.value}; mean reversion only trades ranging "
                f"markets (need RANGING)"
            )
        close = candles["close"]
        mid = sma(close, self.bb_period).iloc[-1]
        last = float(close.iloc[-1])
        now_rsi = float(rsi(close, self.rsi_period).iloc[-1])
        gate = ctx.regime is None or ctx.regime == Regime.RANGING
        return (
            f"price {last:.5f} vs mid {mid:.5f}; RSI{self.rsi_period} {now_rsi:.0f}; "
            f"regime gate={'open' if gate else 'closed'}"
        )

    def generate(self, candles: pd.DataFrame, ctx: StrategyContext) -> Sequence[Signal]:
        # Regime gate: mean reversion only works in ranging markets.
        if ctx.regime is not None and ctx.regime != Regime.RANGING:
            return []

        if len(candles) < self.warmup_bars:
            return []
        if (
            self.sessions
            and ctx.active_sessions is not None
            and not set(self.sessions) & ctx.active_sessions
        ):
            return []

        close = candles["close"]
        high = candles["high"]
        low = candles["low"]

        mid = sma(close, self.bb_period)
        dev = close.rolling(self.bb_period, min_periods=self.bb_period).std()
        upper = mid + self.bb_std * dev
        lower = mid - self.bb_std * dev

        volatility = atr(high, low, close, 14)
        momentum = rsi(close, self.rsi_period)

        prev_close, last_close = float(close.iloc[-2]), float(close.iloc[-1])
        prev_rsi, last_rsi = (
            float(momentum.iloc[-2]),
            float(momentum.iloc[-1]),
        )
        prev_upper, last_upper = float(upper.iloc[-2]), float(upper.iloc[-1])
        prev_lower, last_lower = float(lower.iloc[-2]), float(lower.iloc[-1])
        prev_mid, last_mid = float(mid.iloc[-2]), float(mid.iloc[-1])
        atr_now = float(volatility.iloc[-1])

        if (
            any(
                pd.isna(v)
                for v in (
                    prev_close,
                    last_close,
                    prev_rsi,
                    last_rsi,
                    prev_upper,
                    last_upper,
                    prev_mid,
                    last_mid,
                    atr_now,
                )
            )
            or atr_now <= 0
        ):
            return []

        buy = (
            prev_close <= prev_lower and last_close > last_lower and last_rsi < self.rsi_long_max
        )  # pierced lower band, recovering, RSI oversold
        sell = (
            prev_close >= prev_upper and last_close < last_upper and last_rsi > self.rsi_short_min
        )  # pierced upper band, fading, RSI overbought
        if not (buy or sell):
            return []

        last_bar = candles.iloc[-1]
        if "bid_close" in candles.columns and "ask_close" in candles.columns:
            spread = price_to_pips(
                default_spec(ctx.symbol), float(last_bar["ask_close"] - last_bar["bid_close"])
            )
            if spread > self.max_spread_pips:
                return []
            entry = float(last_bar["ask_close"] if buy else last_bar["bid_close"])
        else:
            entry = float(last_bar["close"])

        side = Side.BUY if buy else Side.SELL
        sign = 1.0 if buy else -1.0
        stop = entry - sign * self.sl_mult * atr_now
        target = entry + sign * self.tp_mult * atr_now
        return [
            Signal(
                timestamp=candle_close_time(candles.index[-1].to_pydatetime(), ctx.timeframe),
                symbol=ctx.symbol,
                market=ctx.market,
                timeframe=ctx.timeframe,
                strategy=self.name,
                strategy_version=self.version,
                side=side,
                entry=entry,
                stop_loss=stop,
                take_profit=target,
                reason=(
                    f"Bollinger {'lower' if buy else 'upper'} band touch, "
                    f"RSI{self.rsi_period} {prev_rsi:.0f}->{last_rsi:.0f}; "
                    f"ATR {atr_now:.5f}; regime ranging"
                ),
            )
        ]
