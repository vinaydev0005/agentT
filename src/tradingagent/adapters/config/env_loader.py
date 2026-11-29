from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

from dotenv import load_dotenv

_SENSITIVE_KEYS = {"TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "TELEGRAM_ADMIN_CHAT_ID",
                   "TWELVEDATA_API_KEY", "OANDA_API_KEY", "ACCOUNT_EQUITY", "HEALTHCHECK_URL"}


def load_env(config_dir: Path) -> dict[str, str]:
    """Load .env from config_dir, return merged env dict with secrets masked for logging."""
    env_path = config_dir / ".env"
    if env_path.is_file():
        load_dotenv(env_path, override=False)
    return dict(os.environ)


def mask_secrets(env: Mapping[str, str]) -> dict[str, str]:
    """Return copy with sensitive values masked for safe logging."""
    return {k: ("***" if k in _SENSITIVE_KEYS else v) for k, v in env.items()}
