from __future__ import annotations

import logging
import sys
from collections.abc import Mapping

from tradingagent.adapters.config.env_loader import secret_values, sensitive_names


class SecretRedactingFormatter(logging.Formatter):
    """Redacts the secrets out of a log line.

    Two things are replaced, and only these: the name of a sensitive key (so a log line cannot
    disclose which secrets exist) and the value of a sensitive key (so the secret itself never
    reaches the log). Nothing else takes part: substituting unrelated environment variables
    would corrupt the text (bash exports `_`, the path of the last command, and every underscore
    in every message would be rewritten).
    """

    def __init__(self, env: Mapping[str, str] | None = None):
        super().__init__("%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
        env = env or {}
        # Names first: a value that is a substring of a name would otherwise break the name.
        self._secrets = sensitive_names(env) + secret_values(env)

    def format(self, record: logging.LogRecord) -> str:
        msg = super().format(record)
        for secret in self._secrets:
            if secret in msg:
                msg = msg.replace(secret, "***")
        return msg


def setup_logging(level: str = "INFO", env: Mapping[str, str] | None = None) -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(SecretRedactingFormatter(env))
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)
