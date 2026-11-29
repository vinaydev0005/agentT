from __future__ import annotations

import logging
import sys
from collections.abc import Mapping

from tradingagent.adapters.config.env_loader import mask_secrets


class SecretRedactingFormatter(logging.Formatter):
    def __init__(self, env: Mapping[str, str] | None = None):
        super().__init__("%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
        self._masked = mask_secrets(env) if env else {}

    def format(self, record: logging.LogRecord) -> str:
        msg = super().format(record)
        for secret, masked in self._masked.items():
            if secret in msg:
                msg = msg.replace(secret, masked)
        return msg


def setup_logging(level: str = "INFO", env: Mapping[str, str] | None = None) -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(SecretRedactingFormatter(env))
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)
