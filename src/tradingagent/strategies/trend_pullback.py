"""Trend pullback: trade WITH the higher-timeframe trend after a momentum pullback recovers.

  * Trend (higher timeframe, default 1h): close above a rising EMA(200) -> up; mirror for down.
  * Entry (entry timeframe, default 15m): RSI recovers through `rsi_pullback_level` (e.g. crosses
    back above 40 in an up-trend; below 60 in a down-trend).
  * Exit levels from ATR: stop = sl_atr_mult x ATR, target = tp_atr_mult x ATR.
  * Fills: BUY at the ask, SELL at the bid when bid/ask data exists.
Only candles closed at the decision time are used (the orchestrator guarantees it).
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from tradingagent.domain.models import Side, Signal, StrategyContext
from tradingagent.ports.regime import Regime
from tradingagent.fx.pips import default_spec, price_to_pips
from tradingagent.indicators.core import atr, ema, rsi
from tradingagent.strategies.registry import register_strategy
from tradingagent.utils.timeutils import candle_close_time


@register_strategy("trend_pullback")
class TrendPullback:
    name = "trend_pullback"

    def __init__(
        self,
        version: str = "1.0.0",
        sessions: Sequence[str] = (),
        trend_tf: str = "1h",
        ema_trend: int = 200,
        slope_bars: int = 5,
        rsi_period: int = 14,
        rsi_pullback_level: float = 40.0,
        atr_period: int = 14,
        sl_atr_mult: float = 1.5,
        tp_atr_mult: float = 3.0,
        max_spread_pips: float = 1.5,
    ) -> None:
        if not 0 < rsi_pullback_level < 50:
            raise ValueError("rsi_pullback_level must be between 0 and 50")
        if sl_atr_mult <= 0 or tp_atr_mult <= 0:
            raise ValueError("ATR multiples must be positive")
        self.version = version
        self.sessions = tuple(sessions)
        self.higher_timeframe = trend_tf
        self.ema_trend, self.slope_bars = ema_trend, slope_bars
        self.rsi_period, self.rsi_level = rsi_period, rsi_pullback_level
        self.atr_period = atr_period
        self.sl_mult, self.tp_mult = sl_atr_mult, tp_atr_mult
        self.max_spread_pips = max_spread_pips
        self.warmup_bars = max(rsi_period, atr_period) + 5
        self.htf_warmup_bars = ema_trend + slope_bars + 1

    def _trend(self, htf: pd.DataFrame) -> int:
        """+1 up-trend, -1 down-trend, 0 none."""
        line = ema(htf["close"], self.ema_trend)
        now, before = line.iloc[-1], line.iloc[-1 - self.slope_bars]
        close = htf["close"].iloc[-1]
        if pd.isna(now) or pd.isna(before):
            return 0
        if close > now and now > before:
            return 1
        if close < now and now < before:
            return -1
        return 0

    def explain(self, candles: pd.DataFrame, ctx: StrategyContext) -> str:
        """One line on why there is (or is not) a signal right now. For humans; never trades."""
        htf = ctx.htf_candles
        have = 0 if htf is None else len(htf)
        if htf is None or have < self.htf_warmup_bars:
            return (
                f"needs {self.htf_warmup_bars} closed {self.higher_timeframe} candles for the "
                f"trend, has {have}"
            )
        if len(candles) < self.warmup_bars:
            return f"needs {self.warmup_bars} entry candles, has {len(candles)}"
        if (
            self.sessions
            and ctx.active_sessions is not None
            and not set(self.sessions) & ctx.active_sessions
        ):
            return (
                f"outside its sessions {list(self.sessions)} "
                f"(active: {sorted(ctx.active_sessions)})"
            )
        trend = self._trend(htf)
        if trend == 0:
            return (
                f"no clear {self.higher_timeframe} trend "
                f"(needs close beyond a sloping EMA{self.ema_trend})"
            )
        momentum = rsi(candles["close"], self.rsi_period)
        previous, latest = float(momentum.iloc[-2]), float(momentum.iloc[-1])
        if trend == 1:
            return (
                f"{self.higher_timeframe} up-trend; waiting for RSI{self.rsi_period} to recover "
                f"through {self.rsi_level:g} (now {previous:.1f} -> {latest:.1f})"
            )
        return (
            f"{self.higher_timeframe} down-trend; waiting for RSI{self.rsi_period} to fall back "
            f"through {100 - self.rsi_level:g} (now {previous:.1f} -> {latest:.1f})"
        )

    def generate(self, candles: pd.DataFrame, ctx: StrategyContext) -> Sequence[Signal]:
        htf = ctx.htf_candles
        if len(candles) < self.warmup_bars or htf is None or len(htf) < self.htf_warmup_bars:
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
        trend = self._trend(htf)
        if trend == 0:
            return []

        momentum = rsi(candles["close"], self.rsi_period)
        volatility = atr(candles["high"], candles["low"], candles["close"], self.atr_period)
        previous, latest = momentum.iloc[-2], momentum.iloc[-1]
        atr_now = volatility.iloc[-1]
        if pd.isna(previous) or pd.isna(latest) or pd.isna(atr_now) or atr_now <= 0:
            return []
        level = self.rsi_level
        buy = trend == 1 and previous < level <= latest
        sell = trend == -1 and previous > 100 - level >= latest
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
        atr_now = float(atr_now)
        if buy:
            side, stop, target = (
                Side.BUY,
                entry - self.sl_mult * atr_now,
                entry + self.tp_mult * atr_now,
            )
            word = "up-trend"
        else:
            side, stop, target = (
                Side.SELL,
                entry + self.sl_mult * atr_now,
                entry - self.tp_mult * atr_now,
            )
            word = "down-trend"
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
                    f"{self.higher_timeframe} {word} (EMA{self.ema_trend}); RSI{self.rsi_period} "
                    f"{previous:.0f}->{latest:.0f}; ATR {atr_now:.5f}"
                ),
            )
        ]
