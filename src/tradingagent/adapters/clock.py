"""Clock adapters. The agent never calls datetime.now() directly."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from tradingagent.utils.timeutils import ensure_utc


class SystemClock:
    def now(self) -> datetime:
        return datetime.now(UTC)


class FakeClock:
    """Controllable clock for tests and replay. Time can only move forward."""

    def __init__(self, start: datetime) -> None:
        self._now = ensure_utc(start)

    def now(self) -> datetime:
        return self._now

    def set(self, value: datetime) -> None:
        value = ensure_utc(value)
        if value < self._now:
            raise ValueError(f"clock cannot move backwards ({value} < {self._now})")
        self._now = value

    def advance(self, delta: timedelta) -> None:
        if delta < timedelta(0):
            raise ValueError("clock cannot move backwards")
        self._now += delta
