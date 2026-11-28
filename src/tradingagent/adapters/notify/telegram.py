"""Telegram notifier (Bot API sendMessage). Plain text only, so no escaping bugs."""

from __future__ import annotations

from tradingagent.adapters.http import HttpPost, default_post
from tradingagent.domain.errors import TradingAgentError

_MAX = 4000  # Telegram's hard limit is 4096 characters per message


class NotifierError(TradingAgentError):
    pass


class TelegramNotifier:
    def __init__(
        self,
        token: str,
        chat_id: str,
        admin_chat_id: str | None = None,
        post: HttpPost = default_post,
    ) -> None:
        if not token or not chat_id:
            raise ValueError("token and chat_id are required")
        self._url = f"https://api.telegram.org/bot{token}/sendMessage"
        self._chat_id = chat_id
        self._admin_chat_id = admin_chat_id or chat_id
        self._post = post

    def _deliver(self, chat_id: str, text: str) -> None:
        for start in range(0, max(len(text), 1), _MAX):
            chunk = text[start : start + _MAX]
            try:
                status, body = self._post(
                    self._url,
                    {"chat_id": chat_id, "text": chunk, "disable_web_page_preview": True},
                )
            except Exception as exc:  # never include the URL: it contains the bot token
                raise NotifierError(f"Telegram request failed: {type(exc).__name__}") from None
            if status != 200:
                raise NotifierError(f"Telegram returned HTTP {status}: {body[:200]}")

    def send(self, message: str, level: str = "info") -> None:
        self._deliver(self._chat_id, message)

    def send_admin(self, message: str) -> None:
        self._deliver(self._admin_chat_id, f"[ADMIN] {message}")
