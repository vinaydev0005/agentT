"""Builds the PortfolioState that risk rules see, from the store's signals and outcomes."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime

from tradingagent.domain.models import PortfolioState, Side, Signal
from tradingagent.fx.calendar import fx_trading_day
from tradingagent.ports import Store


def currency_exposure(signal: Signal) -> dict[str, float]:
    """Signed risk one signal carries per currency, in percent of equity.

    A long (BUY) adds its risk to the base currency and takes it off the quote currency -
    a long EUR_USD is long EUR and short USD - and a short mirrors that. Two positions in
    opposite directions on the same currency therefore net out.
    """
    base, _, quote = signal.symbol.partition("_")
    sign = 1.0 if signal.side is Side.BUY else -1.0
    amount = sign * signal.risk_pct
    exposure: dict[str, float] = {}
    if base:
        exposure[base] = exposure.get(base, 0.0) + amount
    if quote:
        exposure[quote] = exposure.get(quote, 0.0) - amount
    return exposure


def net_currency_exposure(signals: Iterable[Signal]) -> dict[str, float]:
    """Signed risk per currency across all given signals."""
    total: dict[str, float] = {}
    for signal in signals:
        for currency, amount in currency_exposure(signal).items():
            total[currency] = total.get(currency, 0.0) + amount
    return total


def last_signal_times(signals: Iterable[Signal]) -> dict[tuple[str, str], datetime]:
    """When each (symbol, strategy) pair last produced a signal."""
    last: dict[tuple[str, str], datetime] = {}
    for signal in signals:
        key = (signal.symbol, signal.strategy)
        if key not in last or signal.timestamp > last[key]:
            last[key] = signal.timestamp
    return last


def build_portfolio_state(store: Store, now: datetime) -> PortfolioState:
    outcomes = sorted(store.get_outcomes(), key=lambda o: o.resolved_at)
    today = fx_trading_day(now)
    realized_today = sum(o.r_multiple for o in outcomes if fx_trading_day(o.resolved_at) == today)
    streak = 0
    for outcome in reversed(outcomes):
        if outcome.r_multiple < 0:
            streak += 1
        else:
            break
    open_signals = list(store.get_open_signals())
    return PortfolioState(
        open_signals=len(open_signals),
        realized_r_today=realized_today,
        consecutive_losses=streak,
        # only open signals still carry risk; a closed one no longer ties up the account
        net_currency_exposure=net_currency_exposure(open_signals),
        last_signal_at=last_signal_times(store.all_signals()),
    )
