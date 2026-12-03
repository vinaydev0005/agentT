"""The log formatter redacts secrets; it must not rewrite ordinary text."""

from __future__ import annotations

import logging

from tradingagent.adapters.logging.setup import SecretRedactingFormatter


def _format(message: str, env: dict[str, str]) -> str:
    record = logging.LogRecord("test", logging.INFO, "setup.py", 1, message, None, None)
    return SecretRedactingFormatter(env).format(record)


def test_a_secret_value_is_redacted() -> None:
    out = _format("posting with token abc123", {"TELEGRAM_BOT_TOKEN": "abc123"})
    assert "abc123" not in out
    assert "***" in out


def test_the_name_of_a_sensitive_key_is_masked() -> None:
    """A log line must not disclose which secrets exist either."""
    out = _format("Token is TELEGRAM_BOT_TOKEN", {"TELEGRAM_BOT_TOKEN": "abc123"})
    assert "TELEGRAM_BOT_TOKEN" not in out
    assert "***" in out


def test_an_ordinary_environment_variable_does_not_rewrite_the_message() -> None:
    """bash exports `_` (the path of the last command): it must not touch the text."""
    out = _format("trend_pullback is now LIVE for EUR_USD", {"_": "/usr/bin/timeout"})
    assert "trend_pullback is now LIVE for EUR_USD" in out


def test_an_empty_secret_does_not_insert_the_mask_everywhere() -> None:
    out = _format("the token is not set", {"TELEGRAM_BOT_TOKEN": ""})
    assert out.endswith("the token is not set")
    assert "***" not in out


def test_a_non_sensitive_value_is_left_alone() -> None:
    out = _format("public value is value", {"APP_PUBLIC": "value"})
    assert "public value is value" in out
