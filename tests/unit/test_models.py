from datetime import UTC, datetime, timedelta, timezone

import pytest

from tradingagent.domain.errors import InvalidSignalError
from tradingagent.domain.models import Side, Signal

TS = datetime(2024, 1, 2, 9, 0, tzinfo=UTC)


def make(**overrides: object) -> Signal:
    base: dict[str, object] = {
        "timestamp": TS,
        "symbol": "EUR_USD",
        "market": "forex",
        "timeframe": "15m",
        "strategy": "s",
        "strategy_version": "1",
        "side": Side.BUY,
        "entry": 1.1,
        "stop_loss": 1.09,
        "take_profit": 1.12,
        "reason": "test",
    }
    base.update(overrides)
    return Signal(**base)  # type: ignore[arg-type]


def test_valid_buy_and_sell() -> None:
    assert make().risk_reward == pytest.approx(2.0)
    sell = make(side=Side.SELL, stop_loss=1.11, take_profit=1.08)
    assert sell.risk_reward == pytest.approx(2.0)


@pytest.mark.parametrize(
    "overrides",
    [
        {"stop_loss": 1.11},  # BUY stop above entry
        {"take_profit": 1.05},  # BUY target below entry
        {"side": Side.SELL},  # SELL with BUY levels
        {"entry": float("nan")},
        {"entry": 0.0},
        {"entry": -1.0},
        {"confidence": 1.5},
        {"symbol": ""},
        {"timestamp": datetime(2024, 1, 2, 9, 0)},  # naive
        {"timestamp": datetime(2024, 1, 2, 9, 0, tzinfo=timezone(timedelta(hours=2)))},
    ],
)
def test_invalid_signals_cannot_be_built(overrides: dict[str, object]) -> None:
    with pytest.raises(InvalidSignalError):
        make(**overrides)


def test_id_is_deterministic_and_ignores_confidence() -> None:
    assert make().id == make().id
    assert make().id == make(confidence=0.7).id
    assert make().id != make(side=Side.SELL, stop_loss=1.11, take_profit=1.08).id
    assert make().id != make(timestamp=TS + timedelta(minutes=15)).id


def test_signal_is_immutable() -> None:
    with pytest.raises(AttributeError):
        make().entry = 2.0  # type: ignore[misc]
