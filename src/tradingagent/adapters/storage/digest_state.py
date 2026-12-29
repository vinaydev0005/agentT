"""Remembers the last trading day that was digested and persists HTF alert
de-duplication state across short-lived worker processes.

The worker runs as a chain of short-lived processes (GitHub Actions), so this
state has to survive a restart: without it every process would think the trading
day just started and would re-alert on the same historical gap every cycle.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

logger = logging.getLogger(__name__)

# Re-alert window: a healed gap can re-alert after this many hours.
REALERT_WINDOW_HOURS = 24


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


class AlertState:
    """Persist HTF data-problem alert de-duplication across process restarts.

    Key: ``(symbol, timeframe, gap_start, gap_end)`` — one entry per unique gap.
    Value: the last alert time (UTC ISO). A gap that was already alerted and
    has not healed is never re-sent within ``REALERT_WINDOW_HOURS``; a gap whose
    key disappears from the current cycle is considered healed and its entry is
    dropped so a future re-occurrence alerts again.

    Stored next to digest state in a parallel JSON file so the worker's DB /
    journal cache is never overwritten (additive only).
    """

    def __init__(self, path: Path | str | None = None) -> None:
        self._path = None if path is None else Path(path)
        self._entries: dict[str, datetime] = {}
        self._load()

    def _key(self, symbol: str, timeframe: str, gap_start: str, gap_end: str) -> str:
        return f"{symbol}|{timeframe}|{gap_start}|{gap_end}"

    def _load(self) -> None:
        if self._path is None or not self._path.is_file():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            entries = raw.get("alerts", {})
            now = datetime.now(UTC)
            window = timedelta(hours=REALERT_WINDOW_HOURS)
            for k, v in entries.items():
                try:
                    ts = datetime.fromisoformat(str(v))
                    if ts.tzinfo is None:
                        ts = ts.replace(tzinfo=UTC)
                    if now - ts <= window:
                        self._entries[k] = ts
                except (ValueError, TypeError):
                    continue
        except (OSError, ValueError, KeyError, TypeError):
            logger.warning("alert state unreadable (%s); starting fresh", self._path)

    @property
    def path(self) -> Path | None:
        return self._path

    def should_alert(self, symbol: str, timeframe: str, gap_start: str, gap_end: str) -> bool:
        """True when this gap has not been alerted within the re-alert window."""
        key = self._key(symbol, timeframe, gap_start, gap_end)
        return key not in self._entries

    def record(self, symbol: str, timeframe: str, gap_start: str, gap_end: str) -> None:
        """Mark this gap as alerted now (persisted)."""
        key = self._key(symbol, timeframe, gap_start, gap_end)
        self._entries[key] = datetime.now(UTC)
        self._save()

    def reconcile(self, seen_keys: set[str]) -> None:
        """Drop entries for gaps not seen in this cycle — they are considered healed."""
        self._entries = {k: v for k, v in self._entries.items() if k in seen_keys}
        self._save()

    def _save(self) -> None:
        if self._path is None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self._path.with_name(self._path.name + ".tmp")
        payload = {"alerts": {k: v.isoformat() for k, v in self._entries.items()}}
        temporary.write_text(json.dumps(payload), encoding="utf-8")
        temporary.replace(self._path)


__all__ = ["DigestState", "AlertState", "REALERT_WINDOW_HOURS"]
