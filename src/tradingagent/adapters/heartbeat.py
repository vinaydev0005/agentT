"""Heartbeat ping for a free uptime monitor (e.g. healthchecks.io). Never raises."""

from __future__ import annotations

from tradingagent.adapters.http import HttpGet, default_get


class Heartbeat:
    def __init__(self, url: str | None, get: HttpGet = default_get) -> None:
        self._url = url
        self._get = get

    def ping(self) -> bool:
        if not self._url:
            return False
        try:
            status, _ = self._get(self._url, {})
        except Exception:
            return False
        return 200 <= status < 300

    __call__ = ping
