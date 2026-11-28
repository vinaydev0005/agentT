"""Builds the PortfolioState that risk rules see, from the store's signals and outcomes."""

from __future__ import annotations

from datetime import datetime

from tradingagent.domain.models import PortfolioState
from tradingagent.fx.calendar import fx_trading_day
from tradingagent.ports import Store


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
    return PortfolioState(
        open_signals=len(store.get_open_signals()),
        realized_r_today=realized_today,
        consecutive_losses=streak,
    )
