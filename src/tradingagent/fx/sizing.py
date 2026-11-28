"""Position sizing: risk a fixed fraction of equity per signal."""

from __future__ import annotations

from collections.abc import Mapping

from tradingagent.fx.pips import InstrumentSpec


def quote_to_account_rate(
    spec: InstrumentSpec, account_currency: str, prices: Mapping[str, float]
) -> float:
    """Account-currency value of one unit of the quote currency.

    Supports quote == account (EUR_USD, USD account -> 1), base == account (USD_JPY -> 1/price)
    and cross conversion through `{quote}_{account}` or `{account}_{quote}` in `prices`.
    """
    quote, base = spec.quote, spec.base
    if quote == account_currency:
        return 1.0
    if base == account_currency:
        return 1.0 / prices[spec.symbol]
    direct = f"{quote}_{account_currency}"
    if direct in prices:
        return prices[direct]
    inverse = f"{account_currency}_{quote}"
    if inverse in prices:
        return 1.0 / prices[inverse]
    raise KeyError(f"no price available to convert {quote} to {account_currency}")


def units_for_risk(
    equity: float, risk_pct: float, stop_distance: float, quote_to_account: float
) -> int:
    """Units to trade so that hitting the stop loses `risk_pct` percent of equity."""
    if equity <= 0 or risk_pct <= 0 or stop_distance <= 0 or quote_to_account <= 0:
        raise ValueError("equity, risk_pct, stop_distance and quote_to_account must be positive")
    risk_amount = equity * risk_pct / 100.0
    return int(risk_amount / (stop_distance * quote_to_account))
