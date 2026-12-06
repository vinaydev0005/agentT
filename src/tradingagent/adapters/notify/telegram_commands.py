"""Receives commands sent to the bot (long-poll style, no webhook needed) and replies.

Security: only messages from the configured chat are obeyed; everything else is ignored.
Stale messages (older than `max_age_seconds`) are skipped so an old /approve can never fire late.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from tradingagent.adapters.http import HttpGet, HttpPost, default_get, default_post
from tradingagent.ports import Clock

logger = logging.getLogger(__name__)
Handler = Callable[[str, list[str]], str]

# A "token-like" run is 20+ characters of the URL-safe alphabet; redacting before logging
# keeps secrets out of the Actions log. The chat id is not a secret and is logged as-is.
_TOKEN_LIKE = re.compile(r"[A-Za-z0-9_-]{20,}")
# One warning per kind at most every 15 minutes; the first occurrence is logged immediately.
_WARNING_INTERVAL_SECONDS = 15 * 60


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
        # Last time each warning kind was logged, keyed by kind, for rate limiting.
        self._last_warning: dict[str, float] = {}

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

    def _redact(self, body: str) -> str:
        """Strip anything that could look like a token, then keep the excerpt short."""
        return _TOKEN_LIKE.sub("***", body)[:200]

    def _warn(self, kind: str, message: str, *args: object) -> None:
        """Log `message` at warning level, rate-limited to once per interval per kind.

        `message` may contain `%s` placeholders filled by `args` on logging, so the
        rate-limit decision is made on the template, not the rendered text.
        """
        now = self._clock.now().timestamp()
        last = self._last_warning.get(kind)
        if last is None or now - last >= _WARNING_INTERVAL_SECONDS:
            self._last_warning[kind] = now
            logger.warning(message, *args)

    def _reply(self, text: str) -> None:
        try:
            status, body = self._post(
                f"{self._base}/sendMessage",
                {"chat_id": self._chat_id, "text": text[:4000], "disable_web_page_preview": True},
            )
        except Exception as exc:  # transport failure: log the type only
            logger.warning("telegram reply failed: %s", type(exc).__name__)
            return
        if status != 200:
            logger.warning("telegram sendMessage returned HTTP %s: %s", status, self._redact(body))

    def poll(self) -> int:
        """Handle new commands; returns how many were executed. Never raises."""
        url = f"{self._base}/getUpdates?timeout=0"
        if self._offset is not None:
            url += f"&offset={self._offset}"
        try:
            status, body = self._get(url, {})
            if status != 200:
                self._warn(
                    "poll",
                    f"telegram poll returned HTTP {status} (the bot token looks wrong) — "
                    "commands are not being answered",
                )
                return 0
            updates: list[dict[str, Any]] = json.loads(body).get("result", [])
        except Exception as exc:  # never include the URL (it holds the token)
            self._warn("poll", f"telegram poll failed: {type(exc).__name__}")
            return 0
        handled = 0
        now = self._clock.now().timestamp()
        for update in updates:
            try:
                update_id = int(update["update_id"])
            except (TypeError, ValueError, KeyError):
                # A malformed update must not wedge the poll: skip it, but keep going so a
                # later update still advances the offset past it.
                self._warn(
                    "poll",
                    "telegram poll received an update without a usable update_id; ignored",
                )
                continue
            self._save_offset(update_id + 1)
            try:
                message = update.get("message") or {}
                chat_id_seen = (message.get("chat") or {}).get("id")
                if str(chat_id_seen) != self._chat_id:
                    self._warn(
                        "foreign_chat",
                        "telegram message from chat %s ignored: it did not come from "
                        "the chat the agent is configured for "
                        "(the configured chat id is never logged)",
                        str(chat_id_seen),
                    )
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
            except Exception as exc:
                # One malformed update must never stop the poll: the channel stays alive.
                self._warn("poll", "telegram update ignored after an error: %s", type(exc).__name__)
                continue
        return handled
