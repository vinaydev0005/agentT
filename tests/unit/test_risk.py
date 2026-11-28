import pytest

from tests.unit.test_models import make
from tradingagent.domain.models import PortfolioState
from tradingagent.risk.chain import RiskChain
from tradingagent.risk.rules import (
    ConsecutiveLossPause,
    DailyLossLimit,
    MaxOpenSignals,
    MinRiskReward,
)


def test_min_risk_reward() -> None:
    rule = MinRiskReward(1.5)
    assert rule.check(make(take_profit=1.12), PortfolioState()).approved  # R:R 2.0
    decision = rule.check(make(take_profit=1.105), PortfolioState())  # R:R 0.5
    assert not decision.approved and decision.rule == "min_risk_reward"
    assert rule.check(make(take_profit=1.115), PortfolioState()).approved  # exactly 1.5


def test_max_open_signals_boundary() -> None:
    rule = MaxOpenSignals(3)
    assert rule.check(make(), PortfolioState(open_signals=2)).approved
    assert not rule.check(make(), PortfolioState(open_signals=3)).approved


def test_daily_loss_limit_boundary() -> None:
    rule = DailyLossLimit(3)
    assert rule.check(make(), PortfolioState(realized_r_today=-2.99)).approved
    assert not rule.check(make(), PortfolioState(realized_r_today=-3.0)).approved
    assert rule.check(make(), PortfolioState(realized_r_today=5.0)).approved


def test_consecutive_loss_pause_boundary() -> None:
    rule = ConsecutiveLossPause(4)
    assert rule.check(make(), PortfolioState(consecutive_losses=3)).approved
    assert not rule.check(make(), PortfolioState(consecutive_losses=4)).approved


def test_chain_first_rejection_wins() -> None:
    chain = RiskChain([MinRiskReward(1.5), MaxOpenSignals(1)])
    decision = chain.check(make(take_profit=1.105), PortfolioState(open_signals=5))
    assert decision.rule == "min_risk_reward"
    assert chain.check(make(), PortfolioState()).approved
    assert RiskChain().check(make(), PortfolioState(open_signals=99)).approved


@pytest.mark.parametrize("factory", [MinRiskReward, DailyLossLimit])
def test_non_positive_parameters_rejected(factory: type) -> None:
    with pytest.raises(ValueError):
        factory(0)


@pytest.mark.parametrize("factory", [MaxOpenSignals, ConsecutiveLossPause])
def test_counts_must_be_positive(factory: type) -> None:
    with pytest.raises(ValueError):
        factory(0)
