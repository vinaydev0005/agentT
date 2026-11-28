"""Decides how an open signal ended, using the candles that closed after it.

Fill rules (deliberately conservative):
  * BUY exits at the BID and SELL exits at the ASK (bid/ask columns when present, else mid).
  * If stop-loss and take-profit are both touched inside one candle, the STOP is assumed first.
  * `slippage` (price units) worsens the entry and any stop-out; take-profit is a limit fill.
  * No result within `max_bars` candles -> EXPIRED at the last candle's closing exit price.
"""

from __future__ import annotations

import pandas as pd

from tradingagent.domain.models import Outcome, Side, Signal, SignalStatus
from tradingagent.utils.timeutils import timeframe_to_timedelta


def _col(row: pd.Series, name: str, fallback: str) -> float:
    return float(row[name]) if name in row.index and pd.notna(row[name]) else float(row[fallback])


def resolve_signal(
    signal: Signal,
    candles_after: pd.DataFrame,
    *,
    max_bars: int = 48,
    slippage: float = 0.0,
) -> Outcome | None:
    """`candles_after`: closed candles that opened at/after the signal's timestamp, oldest first."""
    if max_bars < 1 or slippage < 0:
        raise ValueError("max_bars must be >= 1 and slippage >= 0")
    risk = signal.risk_distance
    delta = timeframe_to_timedelta(signal.timeframe)
    buy = signal.side is Side.BUY
    entry_fill = signal.entry + slippage if buy else signal.entry - slippage

    window = candles_after.head(max_bars)
    stamps = pd.DatetimeIndex(window.index)
    for bars, (stamp, (_, row)) in enumerate(zip(stamps, window.iterrows(), strict=True), start=1):
        if buy:
            low, high = _col(row, "bid_low", "low"), _col(row, "bid_high", "high")
            hit_sl, hit_tp = low <= signal.stop_loss, high >= signal.take_profit
        else:
            low, high = _col(row, "ask_low", "low"), _col(row, "ask_high", "high")
            hit_sl, hit_tp = high >= signal.stop_loss, low <= signal.take_profit
        resolved_at = pd.Timestamp(stamp).to_pydatetime() + delta
        if hit_sl:  # checked first: conservative when both levels are touched in one candle
            exit_price = signal.stop_loss - slippage if buy else signal.stop_loss + slippage
            r = ((exit_price - entry_fill) if buy else (entry_fill - exit_price)) / risk
            return Outcome(signal.id, resolved_at, SignalStatus.SL_HIT, r, bars)
        if hit_tp:
            r = (
                (signal.take_profit - entry_fill) if buy else (entry_fill - signal.take_profit)
            ) / risk
            return Outcome(signal.id, resolved_at, SignalStatus.TP_HIT, r, bars)
        if bars == max_bars:
            exit_price = _col(row, "bid_close", "close") if buy else _col(row, "ask_close", "close")
            r = ((exit_price - entry_fill) if buy else (entry_fill - exit_price)) / risk
            return Outcome(signal.id, resolved_at, SignalStatus.EXPIRED, r, bars)
    return None
