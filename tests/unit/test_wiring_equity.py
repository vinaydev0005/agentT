"""The account balance and the broker's lot step come from config + secrets."""

import pytest

from tradingagent.config.schemas import RiskConfig
from tradingagent.domain.errors import ConfigError
from tradingagent.wiring import _account_equity


def risk_config(**overrides: object) -> RiskConfig:
    defaults: dict[str, object] = {
        "risk_per_trade_pct": 0.5,
        "min_risk_reward": 1.5,
        "max_open_signals": 5,
        "max_net_currency_exposure_pct": 1.5,
        "daily_loss_limit_r": 3,
        "consecutive_loss_pause": 4,
        "cooldown_candles": 4,
        "max_stop_distance_atr": 4,
    }
    defaults.update(overrides)
    return RiskConfig(**defaults)  # type: ignore[arg-type]


def test_the_secret_wins_over_the_fallback() -> None:
    risk = risk_config()
    assert _account_equity(risk, {"ACCOUNT_EQUITY": "2500.50"}) == 2500.50


def test_the_fallback_is_used_until_the_secret_is_set() -> None:
    risk = risk_config()
    assert _account_equity(risk, {}) == 100.0  # equity_fallback default
    assert _account_equity(risk, {"ACCOUNT_EQUITY": ""}) == 100.0
    assert _account_equity(risk, {"ACCOUNT_EQUITY": "   "}) == 100.0
    assert _account_equity(risk_config(equity_fallback=250.0), {}) == 250.0


def test_the_env_variable_name_is_configurable() -> None:
    risk = risk_config(equity_env="BROKER_BALANCE")
    assert _account_equity(risk, {"BROKER_BALANCE": "42"}) == 42.0
    assert _account_equity(risk, {"ACCOUNT_EQUITY": "42"}) == 100.0  # the other name is ignored


def test_a_bad_balance_is_a_config_error() -> None:
    risk = risk_config()
    with pytest.raises(ConfigError, match="must be a number"):
        _account_equity(risk, {"ACCOUNT_EQUITY": "not a number"})
    with pytest.raises(ConfigError, match="must be positive"):
        _account_equity(risk, {"ACCOUNT_EQUITY": "0"})
    with pytest.raises(ConfigError, match="must be positive"):
        _account_equity(risk, {"ACCOUNT_EQUITY": "-5"})


def test_the_lot_step_and_the_account_currency_are_config() -> None:
    risk = risk_config(account_currency="INR", lot_step_units=1000)
    assert risk.account_currency == "INR"
    assert risk.lot_step_units == 1000
    assert risk.lot_step_units >= 1  # a zero step would be rejected by the schema
