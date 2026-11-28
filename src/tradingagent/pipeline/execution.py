from __future__ import annotations

from tradingagent.domain.models import Signal


class NoOpExecutionRouter:
    """Signal-only mode: approved signals are never turned into orders."""

    def route(self, signal: Signal) -> None:
        return None
