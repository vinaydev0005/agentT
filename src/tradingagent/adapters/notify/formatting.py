"""Human-readable signal messages."""

from __future__ import annotations

from tradingagent.domain.models import Signal


def _price(value: float) -> str:
    return f"{value:.5f}".rstrip("0").rstrip(".") if value < 1000 else f"{value:,.2f}"


def format_signal(signal: Signal) -> str:
    risk_pct = signal.risk_distance / signal.entry * 100
    reward_pct = signal.reward_distance / signal.entry * 100
    lines = [
        f"{signal.side.value} {signal.symbol} ({signal.timeframe})  [{signal.strategy}]",
        f"Entry: {_price(signal.entry)}",
        f"SL:    {_price(signal.stop_loss)}  (-{risk_pct:.2f}%)",
        f"TP:    {_price(signal.take_profit)}  (+{reward_pct:.2f}%)",
        f"R:R    {signal.risk_reward:.2f}",
        f"Reason: {signal.reason}",
        f"Time (UTC): {signal.timestamp:%Y-%m-%d %H:%M}",
    ]
    if signal.confidence is not None:
        lines.insert(5, f"Confidence: {signal.confidence:.0%}")
    return "\n".join(lines)
