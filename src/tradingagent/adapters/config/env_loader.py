from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

from dotenv import dotenv_values

_SENSITIVE_KEYS = {
    "TELEGRAM_BOT_TOKEN",
    "TELEGRAM_CHAT_ID",
    "TELEGRAM_ADMIN_CHAT_ID",
    "TWELVEDATA_API_KEY",
    "OANDA_API_KEY",
    "ACCOUNT_EQUITY",
    "HEALTHCHECK_URL",
}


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
    """The values of the sensitive keys, so they can be redacted out of a log line.

    Empty values are skipped: redacting "" would insert the mask between every character
    of the message.
    """
    return [v for k, v in env.items() if k in _SENSITIVE_KEYS and v]


def sensitive_names(env: Mapping[str, str]) -> list[str]:
    """The names of the sensitive keys, so a log line cannot disclose which secrets exist."""
    return [k for k in env if k in _SENSITIVE_KEYS]
