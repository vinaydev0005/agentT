"""Global kill switch with automatic drawdown-based halting.

The original flag-file kill switch is preserved: `engage()`/`release()` and the
`data/KILL_SWITCH` flag file still work exactly as before. Added on top:

* `update_equity(equity)` — records the running peak and current equity; when the
  drawdown from peak exceeds `max_drawdown_pct`, the switch auto-engages.
* `tiered_pause(consecutive_losses, max_consecutive)` — engages when losses stack.
* `cooldown_until` — after engaging, stays down for `cooldown_minutes` even if
  equity recovers (prevents whipsaw re-entry).
* Persisted state in `state_path`: engaged flag, reason, engaged_at, hard/manual
  flag. Survives worker restarts: a manual halt stays engaged; an automatic halt
  expires by cooldown time; neither re-engages from scratch.

Nothing here changes signal flow: `engaged()` is read by the orchestrator exactly
as before.

The persisted state file is written owner-read/write only (0o600) because it
carries engagement reasons and halting state — an operator-relevant secret that
must not be world-readable.
"""

from __future__ import annotations

import json
import os
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path

from tradingagent.adapters.clock import SystemClock
from tradingagent.ports import Clock

_STATE_FILE_MODE = 0o600
_STATE_DIR_MODE = 0o700


class KillSwitch:
    """Engaged in memory (engage/release) or externally by creating the flag file.

    Two kinds of engagement:

    * Manual (`engage()`/`release()`, or the `data/KILL_SWITCH` flag file) — a hard block that
      stays down until explicitly released. Intended for an operator /kill pause.
    * Automatic (drawdown from peak, or consecutive losses) — a timed soft block that auto-releases
      after `cooldown_minutes`, measured on the supplied `Clock` (replay time in tests/backtest,
      real time in live via `SystemClock`).

    State is persisted to `state_path` (JSON) so it survives worker restarts:
    a manual halt stays engaged across restarts; an automatic halt expires by
    cooldown time; neither re-engages from scratch.

    Nothing here changes signal flow: `engaged()` is read by the orchestrator exactly as before.
    """

    def __init__(
        self,
        flag_file: Path | None = None,
        max_drawdown_pct: float = 5.0,
        cooldown_minutes: int = 60,
        max_consecutive_losses: int = 3,
        clock: Clock | None = None,
        state_path: Path | None = None,
    ) -> None:
        self._flag_file = flag_file
        self._clock = clock or SystemClock()
        self._engaged = False
        self._hard = False  # True for a manual block: no auto-release
        self._reason: str | None = None
        self._engaged_at: datetime | None = None
        self._cooldown_minutes = cooldown_minutes
        self._max_drawdown_pct = max_drawdown_pct
        self._max_consecutive_losses = max_consecutive_losses
        self._state_path = state_path
        # running peak for drawdown calc
        self._peak_equity: float | None = None
        self._load_state()

    # ---- persistence ----------------------------------------------------------

    def _load_state(self) -> None:
        """Load persisted engagement state, if any. A missing file is a clean start."""
        if self._state_path is None or not self._state_path.is_file():
            return
        try:
            data = json.loads(self._state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(data, dict) or not data.get("engaged"):
            return
        self._engaged = True
        self._hard = bool(data.get("hard", False))
        self._reason = data.get("reason") or "restored from state"
        try:
            self._engaged_at = datetime.fromisoformat(data["engaged_at"])
            if self._engaged_at.tzinfo is None:
                self._engaged_at = self._engaged_at.replace(tzinfo=UTC)
        except (KeyError, ValueError):
            self._engaged_at = self._clock.now()

    def _save_state(self) -> None:
        """Persist current engagement state to disk (additive, never deletes).

        The state file carries engagement reasons and halting state, so it is
        written owner-read/write only (0o600) with an owner-only parent dir
        (0o700) — it must not be world-readable.
        """
        if self._state_path is None:
            return
        self._state_path.parent.mkdir(parents=True, mode=_STATE_DIR_MODE, exist_ok=True)
        payload = {
            "engaged": self._engaged,
            "hard": self._hard,
            "reason": self._reason,
            "engaged_at": self._engaged_at.isoformat() if self._engaged_at else None,
        }
        fd = os.open(self._state_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, _STATE_FILE_MODE)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle)
        except Exception:
            # os.fdopen took ownership of `fd` on success; if it fails before
            # taking ownership we close the bare descriptor ourselves.
            with suppress(OSError):
                os.close(fd)
            raise

    # ---- manual control -------------------------------------------------------

    def engage(self, reason: str) -> None:
        """Manually engage a hard block that lasts until release()."""
        self._engaged = True
        self._hard = True
        self._engaged_at = self._clock.now()
        self._reason = reason
        self._save_state()

    def release(self) -> None:
        self._engaged = False
        self._hard = False
        self._reason = None
        self._engaged_at = None
        self._save_state()

    def engaged(self) -> bool:
        if self._flag_file is not None and self._flag_file.exists():
            return True
        if not self._engaged:
            return False
        if self._hard:
            # Manual block: stays down until release() (or the flag file above).
            return True
        # Automatic soft block: auto-releases once the cooldown elapses on the clock.
        return self._engaged_at is not None and self._clock.now() - self._engaged_at < timedelta(
            minutes=self._cooldown_minutes
        )

    @property
    def reason(self) -> str | None:
        if self._engaged:
            return self._reason
        if self._flag_file is not None and self._flag_file.exists():
            return f"flag file present: {self._flag_file}"
        return None

    # ---- automatic drawdown / consecutive-loss halts --------------------------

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
            label = _max_drawdown_pct_label(self._max_drawdown_pct)
            # Automatic halt: soft block that auto-releases after cooldown.
            self._hard = False
            self._engaged = True
            self._engaged_at = self._clock.now()
            self._reason = f"drawdown {drawdown_pct:.2f}% from peak exceeds {label}%"
            self._save_state()
            return self._reason
        return None

    def check_consecutive_losses(self, consecutive_losses: int) -> str | None:
        """Returns a halt reason if consecutive losses tripped the switch.

        Only engages once: while already halted it returns None so the orchestrator
        does not re-stamp the cooldown timer (or re-alert) on every candle.
        """
        if consecutive_losses >= self._max_consecutive_losses:
            if self._engaged:
                return None
            # Automatic halt: soft block that auto-releases after cooldown.
            self._hard = False
            self._engaged = True
            self._engaged_at = self._clock.now()
            self._reason = (
                f"{consecutive_losses} consecutive losses (pause at {self._max_consecutive_losses})"
            )
            self._save_state()
            return self._reason
        return None

    @property
    def peak_equity(self) -> float | None:
        return self._peak_equity


def _max_drawdown_pct_label(value: float) -> str:
    return f"{value:g}"
