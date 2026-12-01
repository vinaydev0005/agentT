"""Remembers the last trading day that was digested.

The worker runs as a chain of short-lived processes (GitHub Actions), so this state has to
survive a restart: without it every process would think the trading day just started and
the daily digest would never be sent.
"""

from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path

logger = logging.getLogger(__name__)


class DigestState:
    """The last FX trading day that was digested, kept in a small JSON file."""

    def __init__(self, path: Path | str | None = None) -> None:
        self._path = None if path is None else Path(path)
        self._last: date | None = None
        self._load()

    def _load(self) -> None:
        if self._path is None or not self._path.is_file():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            self._last = date.fromisoformat(str(raw["last_digest_day"]))
        except (OSError, ValueError, KeyError, TypeError):
            logger.warning("digest state unreadable (%s); starting a fresh day", self._path)

    @property
    def path(self) -> Path | None:
        return self._path

    @property
    def last_day(self) -> date | None:
        """The last trading day whose digest was sent; None when nothing was digested yet."""
        return self._last

    def mark(self, day: date) -> None:
        self._last = day
        self._save(day)

    def _save(self, day: date) -> None:
        if self._path is None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self._path.with_name(self._path.name + ".tmp")
        temporary.write_text(json.dumps({"last_digest_day": day.isoformat()}), encoding="utf-8")
        temporary.replace(self._path)
