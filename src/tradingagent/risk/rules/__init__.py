"""Risk rules. Each rule is small, pure and independently tested.

Every rule sees the same two things: the signal it is judging and the `PortfolioState`
snapshot. Rules that need market data (ATR) do not live here - see `risk/limits.py`.
"""

from __future__ import annotations

_EPS = 1e-9  # float noise must not reject a signal that sits exactly on a limit

from tradingagent.domain.models import PortfolioState, RiskDecision, Signal
from tradingagent.risk.state import currency_exposure
from tradingagent.utils.timeutils import timeframe_to_timedelta


class MinRiskReward:
    name = "min_risk_reward"

    def __init__(self, minimum: float) -> None:
        if minimum <= 0:
            raise ValueError("minimum must be positive")
        self.minimum = minimum

    def check(self, signal: Signal, state: PortfolioState) -> RiskDecision:
        if signal.risk_reward < self.minimum - _EPS:
            return RiskDecision.reject(
                self.name, f"R:R {signal.risk_reward:.2f} below minimum {self.minimum:.2f}"
            )
        return RiskDecision.approve()


class MaxOpenSignals:
    name = "max_open_signals"

    def __init__(self, maximum: int) -> None:
        if maximum < 1:
            raise ValueError("maximum must be at least 1")
        self.maximum = maximum

    def check(self, signal: Signal, state: PortfolioState) -> RiskDecision:
        if state.open_signals >= self.maximum:
            return RiskDecision.reject(
                self.name, f"{state.open_signals} open signals (max {self.maximum})"
            )
        return RiskDecision.approve()


class DailyLossLimit:
    name = "daily_loss_limit"

    def __init__(self, limit_r: float) -> None:
        if limit_r <= 0:
            raise ValueError("limit_r must be positive")
        self.limit_r = limit_r

    def check(self, signal: Signal, state: PortfolioState) -> RiskDecision:
        if state.realized_r_today <= -self.limit_r:
            return RiskDecision.reject(
                self.name, f"daily result {state.realized_r_today:.2f}R hit -{self.limit_r:.2f}R"
            )
        return RiskDecision.approve()


class ConsecutiveLossPause:
    name = "consecutive_loss_pause"

    def __init__(self, losses: int) -> None:
        if losses < 1:
            raise ValueError("losses must be at least 1")
        self.losses = losses

    def check(self, signal: Signal, state: PortfolioState) -> RiskDecision:
        if state.consecutive_losses >= self.losses:
            return RiskDecision.reject(
                self.name, f"{state.consecutive_losses} consecutive losses (pause at {self.losses})"
            )
        return RiskDecision.approve()


class CooldownCandles:
    """The same strategy on the same pair cannot signal again within `candles` candles.

    Four 15m candles is one hour: the rule stops a strategy from repeating itself on one
    pair every 15 minutes.
    """

    name = "cooldown_candles"

    def __init__(self, candles: int) -> None:
        if candles < 0:
            raise ValueError("candles must be non-negative")
        self.candles = candles

    def check(self, signal: Signal, state: PortfolioState) -> RiskDecision:
        if self.candles == 0:
            return RiskDecision.approve()
        last = state.last_signal_at.get((signal.symbol, signal.strategy))
        if last is None:
            return RiskDecision.approve()
        window = self.candles * timeframe_to_timedelta(signal.timeframe)
        age = signal.timestamp - last
        if age < window:
            minutes = age.total_seconds() / 60.0
            return RiskDecision.reject(
                self.name,
                f"{signal.strategy} on {signal.symbol} signalled {minutes:.0f} min ago "
                f"(cooldown {self.candles} x {signal.timeframe})",
            )
        return RiskDecision.approve()


class MaxCurrencyExposure:
    """Cap the net risk every currency carries at `max_pct` percent of equity.

    Exposure is *risk*, not notional: at a 100 USD balance the notional is roughly a
    thousand times the equity, so a notional-percentage cap would block every trade.
    Each open signal adds its risk to the base currency and takes it off the quote
    currency, so positions in opposite directions on one currency net out and only the
    currency that is really exposed counts.
    """

    name = "max_currency_exposure"

    def __init__(self, max_pct: float) -> None:
        if max_pct <= 0:
            raise ValueError("max_pct must be positive")
        self.max_pct = max_pct

    def check(self, signal: Signal, state: PortfolioState) -> RiskDecision:
        exposure = dict(state.net_currency_exposure)
        for currency, amount in currency_exposure(signal).items():
            exposure[currency] = exposure.get(currency, 0.0) + amount
        for currency, net in sorted(exposure.items()):
            if abs(net) > self.max_pct + _EPS:
                return RiskDecision.reject(
                    self.name,
                    f"{currency} net exposure {net:.2f}% of equity (max {self.max_pct:.2f}%)",
                )
        return RiskDecision.approve()


# Volatility-adjusted sizing - additive upgrade, not part of the default risk chain.
from tradingagent.risk.rules.volatility_sizing import (  # noqa: E402
    VolatilityPositionSizer,
    VolatilitySizingRule,
)

__all__ = [
    "MinRiskReward",
    "MaxOpenSignals",
    "DailyLossLimit",
    "ConsecutiveLossPause",
    "CooldownCandles",
    "MaxCurrencyExposure",
    "VolatilityPositionSizer",
    "VolatilitySizingRule",
]
