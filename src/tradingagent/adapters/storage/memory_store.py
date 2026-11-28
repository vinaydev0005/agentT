"""In-memory store used for tests, replay and self-test. SQLite arrives in a later phase."""

from __future__ import annotations

from collections.abc import Sequence

from tradingagent.domain.events import Event
from tradingagent.domain.models import Outcome, Signal


class InMemoryStore:
    def __init__(self) -> None:
        self._signals: dict[str, Signal] = {}
        self._outcomes: dict[str, Outcome] = {}
        self.events: list[Event] = []

    def save_signal(self, signal: Signal) -> None:
        if signal.id in self._signals:
            raise ValueError(f"duplicate signal id {signal.id}")
        self._signals[signal.id] = signal

    def exists(self, signal_id: str) -> bool:
        return signal_id in self._signals

    def get_open_signals(self) -> Sequence[Signal]:
        return [s for s in self._signals.values() if s.id not in self._outcomes]

    def all_signals(self) -> Sequence[Signal]:
        return list(self._signals.values())

    def log_event(self, event: Event) -> None:
        self.events.append(event)

    def save_outcome(self, outcome: Outcome) -> None:
        if outcome.signal_id not in self._signals:
            raise ValueError(f"unknown signal {outcome.signal_id}")
        if outcome.signal_id in self._outcomes:
            raise ValueError(f"outcome already recorded for {outcome.signal_id}")
        self._outcomes[outcome.signal_id] = outcome

    def get_outcomes(self) -> Sequence[Outcome]:
        return list(self._outcomes.values())

    def count_events(self, event_type: str) -> int:
        return sum(1 for e in self.events if type(e).__name__ == event_type)
