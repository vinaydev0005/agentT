"""Tiny in-process event bus. A failing subscriber never breaks the trading pipeline."""

from __future__ import annotations

import logging
from collections.abc import Callable

from tradingagent.domain.events import Event

logger = logging.getLogger(__name__)
Handler = Callable[[Event], None]


class EventBus:
    def __init__(self) -> None:
        self._handlers: list[Handler] = []
        self.subscriber_errors: list[str] = []

    def subscribe(self, handler: Handler) -> None:
        self._handlers.append(handler)

    def publish(self, event: Event) -> None:
        for handler in self._handlers:
            try:
                handler(event)
            except Exception as exc:  # isolate subscriber failures
                self.subscriber_errors.append(f"{type(exc).__name__}: {exc}")
                logger.exception("event subscriber failed")
