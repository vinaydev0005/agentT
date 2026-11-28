"""Receives commands sent to the bot (long-poll style, no webhook needed) and replies.

Security: only messages from the configured chat are obeyed; everything else is ignored.
Stale messages (older than `max_age_seconds`) are skipped so an old /approve can never fire late.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from tradingagent.adapters.http import HttpGet, HttpPost, default_get, default_post
from tradingagent.ports import Clock

logger = logging.getLogger(__name__)
Handler = Callable[[str, list[str]], str]


class TelegramCommands:
    def __init__(
        self,
        token: str,
        chat_id: str,
        handler: Handler,
        clock: Clock,
        *,
        get: HttpGet = default_get,
        post: HttpPost = default_post,
        offset_path: Path | None = None,
        max_age_seconds: int = 3600,
    ) -> None:
        if not token or not chat_id:
            raise ValueError("token and chat_id are required")
        self._base = f"https://api.telegram.org/bot{token}"
        self._chat_id, self._handler, self._clock = str(chat_id), handler, clock
        self._get, self._post = get, post
        self._offset_path, self._max_age = offset_path, max_age_seconds
        self._offset = self._read_offset()

    def _read_offset(self) -> int | None:
        if self._offset_path is not None and self._offset_path.is_file():
            try:
                return int(self._offset_path.read_text().strip())
            except ValueError:
                return None
        return None

    def _save_offset(self, offset: int) -> None:
        self._offset = offset
        if self._offset_path is not None:
            self._offset_path.parent.mkdir(parents=True, exist_ok=True)
            self._offset_path.write_text(str(offset))

    def _reply(self, text: str) -> None:
        self._post(
            f"{self._base}/sendMessage",
            {"chat_id": self._chat_id, "text": text[:4000], "disable_web_page_preview": True},
        )

    def poll(self) -> int:
        """Handle new commands; returns how many were executed. Never raises."""
        url = f"{self._base}/getUpdates?timeout=0"
        if self._offset is not None:
            url += f"&offset={self._offset}"
        try:
            status, body = self._get(url, {})
            if status != 200:
                return 0
            updates: list[dict[str, Any]] = json.loads(body).get("result", [])
        except Exception as exc:  # never include the URL (it holds the token)
            logger.warning("telegram poll failed: %s", type(exc).__name__)
            return 0
        handled = 0
        now = self._clock.now().timestamp()
        for update in updates:
            self._save_offset(int(update["update_id"]) + 1)
            message = update.get("message") or {}
            if str(message.get("chat", {}).get("id")) != self._chat_id:
                continue  # not the owner: ignore silently
            if now - float(message.get("date", 0)) > self._max_age:
                continue
            text = str(message.get("text", "")).strip()
            if not text.startswith("/"):
                continue
            parts = text.split()
            command = parts[0][1:].split("@")[0]
            try:
                reply = self._handler(command, parts[1:])
                self._reply(reply)
            except Exception as exc:
                logger.warning("command failed: %s", type(exc).__name__)
                continue
            handled += 1
        return handled
