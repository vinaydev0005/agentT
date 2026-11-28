"""Global kill switch: when engaged, no signals are produced and no orders are routed."""

from __future__ import annotations

from pathlib import Path


class KillSwitch:
    """Engaged in memory (engage/release) or externally by creating the flag file."""

    def __init__(self, flag_file: Path | None = None) -> None:
        self._flag_file = flag_file
        self._engaged = False
        self._reason: str | None = None

    def engage(self, reason: str) -> None:
        self._engaged = True
        self._reason = reason

    def release(self) -> None:
        self._engaged = False
        self._reason = None

    def engaged(self) -> bool:
        return self._engaged or (self._flag_file is not None and self._flag_file.exists())

    @property
    def reason(self) -> str | None:
        if self._engaged:
            return self._reason
        if self._flag_file is not None and self._flag_file.exists():
            return f"flag file present: {self._flag_file}"
        return None
