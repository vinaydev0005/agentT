"""Risk rules: the four limits that used to be dead, plus the ATR-bounded stop."""

from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from tests.unit.test_models import make
from tradingagent.domain.models import PortfolioState, Side
from tradingagent.risk.chain import RiskChain
from tradingagent.risk.limits import atr_value, check_stop_distance_atr
from tradingagent.risk.rules import (
    ConsecutiveLossPause,
    CooldownCandles,
    DailyLossLimit,
    MaxCurrencyExposure,
    MaxOpenSignals,
    MinRiskReward,
)
from tradingagent.risk.state import currency_exposure, net_currency_exposure

LAST = datetime(2024, 1, 2, 9, 0, tzinfo=UTC)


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


# ---------------------------------------------------------------- currency exposure
def test_a_long_signal_is_long_the_base_and_short_the_quote() -> None:
    long_eur = make(symbol="EUR_USD", side=Side.BUY, risk_pct=0.5)
    assert currency_exposure(long_eur) == {"EUR": 0.5, "USD": -0.5}
    short_eur = make(
        symbol="EUR_USD", side=Side.SELL, stop_loss=1.11, take_profit=1.08, risk_pct=0.5
    )
    assert currency_exposure(short_eur) == {"EUR": -0.5, "USD": 0.5}


def test_net_currency_exposure_blocks_a_fourth_eur_trade() -> None:
    rule = MaxCurrencyExposure(1.5)  # 1.5% of equity = three trades of 0.5%
    three_longs = net_currency_exposure([make(symbol="EUR_USD", risk_pct=0.5) for _ in range(3)])
    state = PortfolioState(net_currency_exposure=three_longs)
    assert three_longs["EUR"] == pytest.approx(1.5)
    assert three_longs["USD"] == pytest.approx(-1.5)

    fourth = rule.check(make(symbol="EUR_USD", risk_pct=0.5), state)
    assert not fourth.approved and fourth.rule == "max_currency_exposure"
    assert "EUR" in (fourth.reason or "")

    # two trades are still within the cap, and another currency is untouched by EUR risk
    two_longs = net_currency_exposure([make(symbol="EUR_USD", risk_pct=0.5)] * 2)
    assert rule.check(
        make(symbol="EUR_USD", risk_pct=0.5), PortfolioState(net_currency_exposure=two_longs)
    ).approved
    assert rule.check(make(symbol="GBP_JPY", risk_pct=0.5), state).approved


def test_opposite_positions_on_one_currency_net_out() -> None:
    rule = MaxCurrencyExposure(1.0)
    long_eur = make(symbol="EUR_USD", side=Side.BUY, risk_pct=0.8)
    short_eur = make(
        symbol="EUR_USD", side=Side.SELL, stop_loss=1.11, take_profit=1.08, risk_pct=0.8
    )
    state = PortfolioState(net_currency_exposure=net_currency_exposure([long_eur, short_eur]))
    assert state.net_currency_exposure["EUR"] == pytest.approx(0.0)
    assert state.net_currency_exposure["USD"] == pytest.approx(0.0)
    assert rule.check(make(symbol="EUR_USD", risk_pct=0.8), state).approved


# ---------------------------------------------------------------- cooldown
def test_cooldown_blocks_a_repeat_within_four_candles() -> None:
    rule = CooldownCandles(4)  # four 15m candles = one hour
    state = PortfolioState(last_signal_at={("EUR_USD", "s"): LAST})

    inside = rule.check(make(timestamp=LAST + timedelta(minutes=45)), state)
    assert not inside.approved and inside.rule == "cooldown_candles"
    assert "min ago" in (inside.reason or "")

    assert rule.check(make(timestamp=LAST + timedelta(minutes=60)), state).approved  # window over
    other_strategy = make(timestamp=LAST + timedelta(minutes=15), strategy="other")
    assert rule.check(other_strategy, state).approved
    other_pair = make(timestamp=LAST + timedelta(minutes=15), symbol="GBP_USD")
    assert rule.check(other_pair, state).approved


def test_cooldown_without_a_previous_signal_passes() -> None:
    assert CooldownCandles(4).check(make(), PortfolioState()).approved
    assert (
        CooldownCandles(0)
        .check(
            make(timestamp=LAST + timedelta(minutes=1)),
            PortfolioState(last_signal_at={("EUR_USD", "s"): LAST}),
        )
        .approved
    )


def test_cooldown_must_be_non_negative() -> None:
    with pytest.raises(ValueError):
        CooldownCandles(-1)


# ---------------------------------------------------------------- ATR-bounded stop
def _flat_candles(n: int = 30, range_: float = 0.0010) -> pd.DataFrame:
    index = pd.date_range("2024-01-02 08:00", periods=n, freq="15min", tz="UTC")
    close = 1.1
    return pd.DataFrame(
        {
            "open": [close] * n,
            "high": [close + range_ / 2] * n,
            "low": [close - range_ / 2] * n,
            "close": [close] * n,
        },
        index=index,
    )


def test_a_stop_wider_than_four_atr_is_rejected() -> None:
    candles = _flat_candles()  # true range 0.0010 -> ATR(14) = 0.0010
    assert atr_value(candles) == pytest.approx(0.0010)

    wide = make(entry=1.1, stop_loss=1.095)  # 0.0050 = 5 x ATR
    decision = check_stop_distance_atr(wide, candles, 4.0)
    assert not decision.approved and decision.rule == "max_stop_distance_atr"
    assert "0.00500" in (decision.reason or "")

    tight = make(entry=1.1, stop_loss=1.099)  # 0.0010 < 4 x ATR
    assert check_stop_distance_atr(tight, candles, 4.0).approved
    # exactly on the limit is allowed
    assert check_stop_distance_atr(make(entry=1.1, stop_loss=1.096), candles, 4.0).approved


def test_the_atr_limit_stays_active_on_short_frames() -> None:
    short = _flat_candles(n=3)
    # ATR(14) cannot be computed on three bars: the limit falls back to the mean true range
    assert atr_value(short) == pytest.approx(0.0010)
    decision = check_stop_distance_atr(make(entry=1.1, stop_loss=1.095), short, 4.0)
    assert not decision.approved and decision.rule == "max_stop_distance_atr"


def test_the_atr_limit_approves_when_there_is_no_volatility_to_compare() -> None:
    empty = pd.DataFrame({"open": [], "high": [], "low": [], "close": []})
    assert atr_value(empty) is None
    assert check_stop_distance_atr(make(entry=1.1, stop_loss=1.095), empty, 4.0).approved
    with pytest.raises(ValueError):
        check_stop_distance_atr(make(), _flat_candles(), 0)
