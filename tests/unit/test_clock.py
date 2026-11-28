from datetime import UTC, datetime, timedelta

import pytest

from tradingagent.adapters.clock import FakeClock, SystemClock

T0 = datetime(2024, 1, 1, tzinfo=UTC)


def test_fake_clock_moves_forward_only() -> None:
    clock = FakeClock(T0)
    clock.advance(timedelta(minutes=5))
    assert clock.now() == T0 + timedelta(minutes=5)
    clock.set(T0 + timedelta(hours=1))
    with pytest.raises(ValueError):
        clock.set(T0)
    with pytest.raises(ValueError):
        clock.advance(timedelta(seconds=-1))


def test_fake_clock_rejects_naive() -> None:
    with pytest.raises(ValueError):
        FakeClock(datetime(2024, 1, 1))


def test_system_clock_is_utc_aware() -> None:
    now = SystemClock().now()
    assert now.utcoffset() == timedelta(0)
