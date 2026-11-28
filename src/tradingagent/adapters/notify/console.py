"""Notifier adapters that need no network: console output and a recording fake."""

from __future__ import annotations


class ConsoleNotifier:
    def send(self, message: str, level: str = "info") -> None:
        print(f"[{level.upper()}]\n{message}\n")

    def send_admin(self, message: str) -> None:
        print(f"[ADMIN] {message}\n")


class RecordingNotifier:
    """Collects messages in memory; used by tests and the self-test."""

    def __init__(self) -> None:
        self.messages: list[tuple[str, str]] = []
        self.admin_messages: list[str] = []

    def send(self, message: str, level: str = "info") -> None:
        self.messages.append((level, message))

    def send_admin(self, message: str) -> None:
        self.admin_messages.append(message)
