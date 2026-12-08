"""EMA cross filtered by ADX: take fast/slow EMA crosses only when ADX shows a real trend."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from tradingagent.domain.models import Side, Signal, StrategyContext
from tradingagent.ports.regime import Regime
from tradingagent.fx.pips import default_spec, price_to_pips
from tradingagent.indicators.core import adx, atr, ema
from tradingagent.strategies.registry import register_strategy
from tradingagent.utils.timeutils import candle_close_time


@register_strategy("ema_adx")
class EmaAdx:
    name = "ema_adx"
    higher_timeframe = None

    def __init__(
        self,
        version: str = "1.0.0",
        sessions: Sequence[str] = (),
        fast: int = 20,
        slow: int = 50,
        adx_period: int = 14,
        adx_min: float = 20.0,
        atr_period: int = 14,
        sl_atr_mult: float = 1.5,
        tp_atr_mult: float = 3.0,
        max_spread_pips: float = 1.5,
    ) -> None:
        if fast >= slow:
            raise ValueError("fast EMA period must be smaller than slow")
        self.version = version
        self.sessions = tuple(sessions)
        self.fast, self.slow = fast, slow
        self.adx_period, self.adx_min = adx_period, adx_min
        self.atr_period = atr_period
        self.sl_mult, self.tp_mult = sl_atr_mult, tp_atr_mult
        self.max_spread_pips = max_spread_pips
        self.warmup_bars = slow + 2 * adx_period + 2

    def explain(self, candles: pd.DataFrame, ctx: StrategyContext) -> str:
        """One line on the current state. For humans; never trades."""
        if len(candles) < self.warmup_bars:
            return f"needs {self.warmup_bars} candles, has {len(candles)}"
        close = candles["close"]
        fast, slow = ema(close, self.fast), ema(close, self.slow)
        strength = float(adx(candles["high"], candles["low"], close, self.adx_period).iloc[-1])
        side = "above" if fast.iloc[-1] > slow.iloc[-1] else "below"
        return (
            f"EMA{self.fast} is {side} EMA{self.slow}; ADX {strength:.0f} (needs >= "
            f"{self.adx_min:g}); signals only on a fresh cross"
        )

    def generate(self, candles: pd.DataFrame, ctx: StrategyContext) -> Sequence[Signal]:
        if len(candles) < self.warmup_bars:
            return []
        if (
            self.sessions
            and ctx.active_sessions is not None
            and not set(self.sessions) & ctx.active_sessions
        ):
            return []
        # Regime gate: avoid trend-following in volatile/choppy markets.
        if ctx.regime is not None and ctx.regime in (Regime.VOLATILE, Regime.QUIET):
            return []
        close = candles["close"]
        fast, slow = ema(close, self.fast), ema(close, self.slow)
        strength = adx(candles["high"], candles["low"], close, self.adx_period)
        volatility = atr(candles["high"], candles["low"], close, self.atr_period)
        values = (
            fast.iloc[-2],
            slow.iloc[-2],
            fast.iloc[-1],
            slow.iloc[-1],
            strength.iloc[-1],
            volatility.iloc[-1],
        )
        if any(pd.isna(v) for v in values):
            return []
        f_prev, s_prev, f_now, s_now, adx_now, atr_now = (float(v) for v in values)
        if adx_now < self.adx_min or atr_now <= 0:
            return []
        buy = f_prev <= s_prev and f_now > s_now
        sell = f_prev >= s_prev and f_now < s_now
        if not (buy or sell):
            return []

        last = candles.iloc[-1]
        if "bid_close" in candles.columns and "ask_close" in candles.columns:
            spread = price_to_pips(
                default_spec(ctx.symbol), float(last["ask_close"] - last["bid_close"])
            )
            if spread > self.max_spread_pips:
                return []
            entry = float(last["ask_close"] if buy else last["bid_close"])
        else:
            entry = float(last["close"])
        sign = 1 if buy else -1
        return [
            Signal(
                timestamp=candle_close_time(candles.index[-1].to_pydatetime(), ctx.timeframe),
                symbol=ctx.symbol,
                market=ctx.market,
                timeframe=ctx.timeframe,
                strategy=self.name,
                strategy_version=self.version,
                side=Side.BUY if buy else Side.SELL,
                entry=entry,
                stop_loss=entry - sign * self.sl_mult * atr_now,
                take_profit=entry + sign * self.tp_mult * atr_now,
                reason=f"EMA{self.fast}/{self.slow} cross, ADX {adx_now:.0f} >= {self.adx_min:.0f}",
            )
        ]
