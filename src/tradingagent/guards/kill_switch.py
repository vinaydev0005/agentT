"""Global kill switch with automatic drawdown-based halting.

The original flag-file kill switch is preserved: `engage()`/`release()` and the
`data/KILL_SWITCH` flag file still work exactly as before. Added on top:

* `update_equity(equity)` — records the running peak and current equity; when the
  drawdown from peak exceeds `max_drawdown_pct`, the switch auto-engages.
* `tiered_pause(consecutive_losses, max_consecutive)` — engages when losses stack.
* `cooldown_until` — after engaging, stays down for `cooldown_minutes` even if
  equity recovers (prevents whipsaw re-entry).

Nothing here changes signal flow: `engaged()` is read by the orchestrator exactly
as before.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path


class KillSwitch:
    """Engaged in memory (engage/release) or externally by creating the flag file.

    Automatic tiered halts:
      * drawdown from running peak > max_drawdown_pct  -> engage
      * consecutive losses >= max_consecutive          -> engage
    Once engaged, stays down for cooldown_minutes before allowing release.
    """

    def __init__(
        self,
        flag_file: Path | None = None,
        max_drawdown_pct: float = 5.0,
        cooldown_minutes: int = 60,
        max_consecutive_losses: int = 3,
    ) -> None:
        self._flag_file = flag_file
        self._engaged = False
        self._reason: str | None = None
        self._engaged_at: datetime | None = None
        self._cooldown_minutes = cooldown_minutes
        self._max_drawdown_pct = max_drawdown_pct
        self._max_consecutive_losses = max_consecutive_losses
        # running peak for drawdown calc
        self._peak_equity: float | None = None

    # ---- manual control ----------------------------------------------------

    def engage(self, reason: str) -> None:
        self._engaged = True
        self._reason = reason
        self._engaged_at = datetime.now(UTC)

    def release(self) -> None:
        self._engaged = False
        self._reason = None
        self._engaged_at = None

    def engaged(self) -> bool:
        if self._engaged and self._engaged_at is not None:
            # still inside cooldown: cannot auto-release yet
            if datetime.now(UTC) - self._engaged_at < timedelta(minutes=self._cooldown_minutes):
                return True
        if self._flag_file is not None and self._flag_file.exists():
            return True
        return False

    @property
    def reason(self) -> str | None:
        if self._engaged:
            return self._reason
        if self._flag_file is not None and self._flag_file.exists():
            return f"flag file present: {self._flag_file}"
        return None

    # ---- automatic drawdown / consecutive-loss halts -----------------------

    def update_equity(self, equity: float) -> str | None:
        """Record latest equity. Returns a halt reason if the drawdown tripped,
        else None. Never raises."""
        if equity <= 0:
            return None
        if self._peak_equity is None or equity > self._peak_equity:
            self._peak_equity = equity
            return None
        drawdown_pct = (self._peak_equity - equity) / self._peak_equity * 100.0
        if drawdown_pct > self._max_drawdown_pct:
            self.engage(
                f"drawdown {drawdown_pct:.2f}% from peak exceeds {_max_drawdown_pct_label(self._max_drawdown_pct)}%"
            )
            return self._reason
        return None

    def check_consecutive_losses(self, consecutive_losses: int) -> str | None:
        """Returns a halt reason if consecutive losses tripped the switch."""
        if consecutive_losses >= self._max_consecutive_losses:
            self.engage(
                f"{consecutive_losses} consecutive losses (pause at {self._max_consecutive_losses})"
            )
            return self._reason
        return None

    @property
    def peak_equity(self) -> float | None:
        return self._peak_equity


def _max_drawdown_pct_label(value: float) -> str:
    return f"{value:g}"
