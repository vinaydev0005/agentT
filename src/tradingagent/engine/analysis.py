"""One-shot market analysis from a live data source: what the agent sees right now."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd

from tradingagent.domain.errors import DataUnavailableError
from tradingagent.domain.models import StrategyContext
from tradingagent.fx.calendar import FxCalendar
from tradingagent.fx.pips import default_spec, price_to_pips
from tradingagent.guards.data_validator import validate_candles
from tradingagent.indicators.core import adx, atr, ema, rsi
from tradingagent.pipeline.orchestrator import ActiveStrategy
from tradingagent.ports import Clock, DataProvider
from tradingagent.utils.timeutils import drop_forming_candle, timeframe_to_timedelta

HISTORY = 500


@dataclass(frozen=True, slots=True)
class Analysis:
    text: str
    ok: bool  # False when the data was missing, stale or invalid


def _fetch(
    provider: DataProvider, clock: Clock, symbol: str, timeframe: str, calendar: FxCalendar
) -> tuple[pd.DataFrame | None, list[str], float]:
    started = time.monotonic()
    try:
        raw = provider.get_candles(symbol, timeframe, HISTORY)
    except DataUnavailableError as exc:
        return None, [str(exc)], time.monotonic() - started
    candles = drop_forming_candle(raw, clock.now(), timeframe)
    problems = validate_candles(candles, timeframe, calendar=calendar)
    return candles, problems, time.monotonic() - started


def analyze_symbol(
    provider: DataProvider,
    clock: Clock,
    calendar: FxCalendar,
    strategies: Sequence[ActiveStrategy],
    symbol: str,
    entry_tf: str,
) -> Analysis:
    now = clock.now()
    spec = default_spec(symbol)
    lines = [f"{symbol} {entry_tf} analysis at {now:%Y-%m-%d %H:%M} UTC"]
    sessions = calendar.active_sessions(now)
    is_open = calendar.is_market_open(now)
    flags = [
        name
        for name, on in (
            ("rollover window", calendar.in_rollover_window(now)),
            ("holiday blackout", calendar.is_holiday(now)),
        )
        if on
    ]
    lines.append(
        f"Market: {'OPEN' if is_open else 'CLOSED'}; sessions: {sorted(sessions) or 'none'}"
        + (f"; blocked by: {', '.join(flags)}" if flags else "")
    )

    candles, problems, seconds = _fetch(provider, clock, symbol, entry_tf, calendar)
    source = getattr(provider, "last_source", None)
    if candles is None:
        lines.append(f"Data: FAILED ({problems[0]})")
        return Analysis("\n".join(lines), False)
    if candles.empty:
        lines.append("Data: no closed candles returned")
        return Analysis("\n".join(lines), False)

    step = timeframe_to_timedelta(entry_tf)
    newest_close = candles.index[-1].to_pydatetime() + step
    age = (now - newest_close).total_seconds() / 60
    stale = is_open and age > step.total_seconds() / 60 + 1
    lines.append(
        f"Data: {len(candles)} closed candles"
        + (f" from {source}" if source else "")
        + f" in {seconds:.1f}s; newest closed {newest_close:%H:%M} UTC ({age:.0f} min ago)"
        + (" - STALE" if stale else "")
    )
    if problems:
        lines.append(f"Data problems: {problems}")
    last = candles.iloc[-1]
    spread_note = (
        f", spread {price_to_pips(spec, float(last['ask_close'] - last['bid_close'])):.1f} pips"
        + (" (assumed)" if "synthetic_spread" in candles.columns else "")
        if "bid_close" in candles.columns
        else ""
    )
    lines.append(f"Price: close {float(last['close']):.5f}{spread_note}")

    if len(candles) >= 60:
        close, high, low = candles["close"], candles["high"], candles["low"]
        atr_now = float(atr(high, low, close, 14).iloc[-1])
        distance = (float(close.iloc[-1]) - float(ema(close, 50).iloc[-1])) / atr_now
        lines.append(
            f"Indicators: RSI14 {float(rsi(close, 14).iloc[-1]):.1f}, "
            f"ATR14 {price_to_pips(spec, atr_now):.1f} pips, "
            f"ADX14 {float(adx(high, low, close, 14).iloc[-1]):.0f}, "
            f"close vs EMA50 {distance:+.1f} ATR"
        )

    htf_cache: dict[str, pd.DataFrame | None] = {}
    for active in strategies:
        strategy = active.strategy
        htf = None
        htf_tf = getattr(strategy, "higher_timeframe", None)
        if htf_tf:
            if htf_tf not in htf_cache:
                frame, htf_problems, _ = _fetch(provider, clock, symbol, htf_tf, calendar)
                htf_cache[htf_tf] = None if frame is None or htf_problems else frame
            htf = htf_cache[htf_tf]
        ctx = StrategyContext(
            symbol, entry_tf, "forex", now, htf, sessions if is_open else frozenset()
        )
        header = f"Strategy {strategy.name} [{active.mode}]"
        if htf_tf and htf is None:
            lines.append(f"{header}: higher-timeframe ({htf_tf}) data unavailable")
            continue
        try:
            signals = list(strategy.generate(candles, ctx))
        except Exception as exc:
            lines.append(f"{header}: error {type(exc).__name__}: {exc}")
            continue
        if signals:
            for s in signals:
                lines.append(
                    f"{header}: SIGNAL {s.side.value} entry {s.entry:.5f} SL {s.stop_loss:.5f} "
                    f"TP {s.take_profit:.5f} (R:R {s.risk_reward:.1f}) - {s.reason}"
                )
        else:
            explain = getattr(strategy, "explain", None)
            why = explain(candles, ctx) if callable(explain) else "conditions not met"
            lines.append(f"{header}: no signal - {why}")
    ok = not problems and not stale
    return Analysis("\n".join(lines), ok)
