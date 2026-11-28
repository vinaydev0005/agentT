"""Risk rules. Each rule is small, pure and independently tested."""

from __future__ import annotations

from tradingagent.domain.models import PortfolioState, RiskDecision, Signal

_EPS = 1e-9  # float noise must not reject a signal that sits exactly on a limit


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
