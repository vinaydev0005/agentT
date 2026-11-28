"""Request budgets for free-tier APIs (per-minute pacing and a per-day cap)."""

from __future__ import annotations

import json
import time
from collections import deque
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path

from tradingagent.adapters.http import HttpGet
from tradingagent.domain.errors import DataUnavailableError
from tradingagent.ports import Clock


class RequestBudget:
    """Spaces requests so at most `per_minute` start in any 60 s window and at most `per_day`
    per UTC day. A request that would break the daily cap is refused (the caller can then fall
    back to another source). The daily count survives restarts when `state_path` is given."""

    def __init__(
        self,
        per_minute: int,
        per_day: int | None,
        clock: Clock,
        *,
        sleep: Callable[[float], None] = time.sleep,
        max_wait: float = 90.0,
        state_path: Path | None = None,
    ) -> None:
        if per_minute < 1 or (per_day is not None and per_day < 1):
            raise ValueError("limits must be at least 1")
        self._per_minute, self._per_day = per_minute, per_day
        self._clock, self._sleep, self._max_wait = clock, sleep, max_wait
        self._recent: deque[datetime] = deque()
        self._state_path = state_path
        self._day, self._count = self._load()

    def _load(self) -> tuple[str, int]:
        if self._state_path is not None and self._state_path.is_file():
            try:
                data = json.loads(self._state_path.read_text())
                return str(data["day"]), int(data["count"])
            except (ValueError, KeyError):
                pass
        return "", 0

    def _save(self) -> None:
        if self._state_path is not None:
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            self._state_path.write_text(json.dumps({"day": self._day, "count": self._count}))

    @property
    def used_today(self) -> int:
        return self._count if self._day == self._clock.now().date().isoformat() else 0

    def acquire(self) -> None:
        now = self._clock.now()
        today = now.date().isoformat()
        if today != self._day:
            self._day, self._count = today, 0
        if self._per_day is not None and self._count >= self._per_day:
            raise DataUnavailableError(f"daily request budget exhausted ({self._per_day})")
        while True:
            now = self._clock.now()
            while self._recent and now - self._recent[0] >= timedelta(seconds=60):
                self._recent.popleft()
            if len(self._recent) < self._per_minute:
                break
            wait = 60.0 - (now - self._recent[0]).total_seconds() + 0.05
            if wait > self._max_wait:
                raise DataUnavailableError("request pacing would wait too long")
            self._sleep(wait)
        self._recent.append(self._clock.now())
        self._count += 1
        self._save()


def budgeted_get(get: HttpGet, budget: RequestBudget) -> HttpGet:
    def wrapped(url: str, headers: dict[str, str] | object) -> tuple[int, str]:
        budget.acquire()
        return get(url, headers)  # type: ignore[arg-type]

    return wrapped
