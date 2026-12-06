from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

from dotenv import dotenv_values

"""Credential keys and identifier keys live in separate buckets.

`_SECRET_KEYS` are real credentials (tokens, API keys, equity, URLs): their values must never
reach a log line. `_IDENTIFIER_KEYS` (the Telegram chat ids) are identifiers, not credentials:
on their own they grant no access — only the bot token does. They stay in `_SENSITIVE_KEYS` so
`mask_secrets` still hides them in a whole-environment dump, but they are not redacted out of
free text: a chat id is a plain number, and redacting it corrupts every log line that happens
to contain the same digits.
"""
_SECRET_KEYS = {
    "TELEGRAM_BOT_TOKEN",
    "TWELVEDATA_API_KEY",
    "OANDA_API_KEY",
    "ACCOUNT_EQUITY",
    "HEALTHCHECK_URL",
}
_IDENTIFIER_KEYS = {
    "TELEGRAM_CHAT_ID",
    "TELEGRAM_ADMIN_CHAT_ID",
}
_SENSITIVE_KEYS = _SECRET_KEYS | _IDENTIFIER_KEYS


def load_env(config_dir: Path) -> dict[str, str]:
    """Merge the process environment with `config_dir/.env` and return it.

    The real environment wins over the file (a GitHub Secret must never be overridden by a
    committed .env), and the process environment is never mutated: reading a config directory
    must not leak its secrets into unrelated code.
    """
    env = dict(os.environ)
    env_path = config_dir / ".env"
    if env_path.is_file():
        for key, value in dotenv_values(env_path).items():
            if value is not None:
                env.setdefault(key, value)
    return env


def mask_secrets(env: Mapping[str, str]) -> dict[str, str]:
    """Return copy with sensitive values masked for safe logging."""
    return {k: ("***" if k in _SENSITIVE_KEYS else v) for k, v in env.items()}


def secret_values(env: Mapping[str, str]) -> list[str]:
    """The values of the credential keys, so they can be redacted out of a log line.

    Empty values are skipped: redacting "" would insert the mask between every character
    of the message. Identifier keys (chat ids) are excluded: they are not stressed, and their
    plain-number values would otherwise corrupt unrelated log text.
    """
    return [v for k, v in env.items() if k in _SECRET_KEYS and v]


def sensitive_names(env: Mapping[str, str]) -> list[str]:
    """The names of the sensitive keys that carry a value.

    A key with no value holds no secret to protect, and naming it is exactly what tells the
    operator which secret to configure — so the name stays visible.
    """
    return [k for k, v in env.items() if k in _SENSITIVE_KEYS and v]
