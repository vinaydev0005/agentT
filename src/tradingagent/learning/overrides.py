"""Persistent, bounded overrides written by the learning layer and read by the live agent.

One small JSON file (default data/overrides.json). The learning job (a separate process) writes it
atomically; the running agent notices changes through the file's modification time and reloads.
Learning may ONLY change what is stored here: strategy demotions, blocked segments, strategy
parameters and the active model pointer. It can never touch risk limits or the kill switch.
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

_EMPTY: dict[str, Any] = {
    "version": 0,
    "demoted": {},
    "blocked": [],
    "params": {},
    "model": None,
    "modes": {},  # strategy -> "live"|"shadow"
}


class OverrideStore:
    def __init__(self, path: Path | str) -> None:
        self._path = Path(path)
        self._cache: dict[str, Any] | None = None
        self._mtime: float | None = None

    # ---- persistence ----
    def _load(self) -> dict[str, Any]:
        try:
            mtime = self._path.stat().st_mtime
        except FileNotFoundError:
            self._cache, self._mtime = json.loads(json.dumps(_EMPTY)), None
            return self._cache
        if self._cache is None or mtime != self._mtime:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            self._cache = {**json.loads(json.dumps(_EMPTY)), **data}
            self._mtime = mtime
        return self._cache

    def _save(self, data: dict[str, Any]) -> None:
        data["version"] = int(data.get("version", 0)) + 1
        self._path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self._path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(data, handle, indent=1, sort_keys=True)
            os.replace(tmp, self._path)  # atomic: a reader never sees a half-written file
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        self._cache, self._mtime = data, self._path.stat().st_mtime

    def _edit(self) -> dict[str, Any]:
        copy: dict[str, Any] = json.loads(json.dumps(self._load()))
        return copy

    @property
    def version(self) -> int:
        return int(self._load().get("version", 0))

    # ---- strategy demotion (live -> shadow) ----
    def demote(self, strategy: str, reason: str, at: datetime) -> None:
        data = self._edit()
        data["demoted"][strategy] = {"reason": reason, "at": at.isoformat()}
        self._save(data)

    def restore_strategy(self, strategy: str) -> None:
        data = self._edit()
        data["demoted"].pop(strategy, None)
        self._save(data)

    def demoted(self) -> dict[str, dict[str, str]]:
        return dict(self._load()["demoted"])

    def effective_mode(self, strategy: str, configured: str) -> str:
        # Check explicit mode override first (from /live command)
        override = self.get_mode_override(strategy)
        if override is not None:
            return override
        # Fall back to demotion logic
        if configured == "live" and strategy in self._load()["demoted"]:
            return "shadow"
        return configured

    # ---- blocked segments (strategy x symbol x session -> shadow) ----
    @staticmethod
    def _match(seg: dict[str, Any], strategy: str, symbol: str | None, session: str | None) -> bool:
        return (
            seg["strategy"] == strategy
            and seg.get("symbol") == symbol
            and seg.get("session") == session
        )

    def block_segment(
        self, strategy: str, symbol: str | None, session: str | None, reason: str, at: datetime
    ) -> None:
        data = self._edit()
        if not any(self._match(s, strategy, symbol, session) for s in data["blocked"]):
            data["blocked"].append(
                {
                    "strategy": strategy,
                    "symbol": symbol,
                    "session": session,
                    "reason": reason,
                    "at": at.isoformat(),
                }
            )
            self._save(data)

    def unblock_segment(self, strategy: str, symbol: str | None, session: str | None) -> None:
        data = self._edit()
        data["blocked"] = [
            s for s in data["blocked"] if not self._match(s, strategy, symbol, session)
        ]
        self._save(data)

    def blocked_segments(self) -> list[dict[str, Any]]:
        return list(self._load()["blocked"])

    def is_blocked(self, strategy: str, symbol: str, sessions: frozenset[str] | None) -> bool:
        for seg in self._load()["blocked"]:
            if seg["strategy"] != strategy:
                continue
            if seg.get("symbol") not in (None, symbol):
                continue
            wanted = seg.get("session")
            if wanted is not None and (sessions is None or wanted not in sessions):
                continue
            return True
        return False

    # ---- strategy parameter overrides ----
    def set_params(self, strategy: str, params: dict[str, Any]) -> None:
        data = self._edit()
        data["params"][strategy] = dict(params)
        self._save(data)

    def get_params(self, strategy: str) -> dict[str, Any]:
        return dict(self._load()["params"].get(strategy, {}))

    # ---- active ML model pointer ----
    def set_model(
        self,
        name: str,
        version: str,
        mode: str,
        threshold: float,
        at: datetime | None = None,
        strategy: str | None = None,
    ) -> None:
        if mode not in {"shadow", "active"}:
            raise ValueError("model mode must be 'shadow' or 'active'")
        data = self._edit()
        pointer: dict[str, Any] = {
            "name": name,
            "version": version,
            "mode": mode,
            "threshold": threshold,
        }
        if at is not None:
            pointer["at"] = at.isoformat()
        if strategy is not None:
            pointer["strategy"] = strategy
        data["model"] = pointer
        self._save(data)

    def clear_model(self) -> None:
        data = self._edit()
        data["model"] = None
        self._save(data)

    def model(self) -> dict[str, Any] | None:
        model = self._load()["model"]
        return dict(model) if model else None

    # ---- explicit strategy mode overrides (from /live command) ----
    def promote_strategy(self, strategy: str, at: datetime) -> None:
        """Promote strategy to LIVE mode (bypasses demotion)."""
        data = self._edit()
        data["modes"][strategy] = "live"
        data["demoted"].pop(strategy, None)  # clear demotion if exists
        self._save(data)

    def demote_to_shadow(self, strategy: str, reason: str, at: datetime) -> None:
        """Demote strategy to SHADOW mode."""
        data = self._edit()
        data["modes"][strategy] = "shadow"
        data["demoted"][strategy] = {"reason": reason, "at": at.isoformat()}
        self._save(data)

    def get_mode_override(self, strategy: str) -> str | None:
        """Get explicit mode override if set, else None."""
        modes: dict[str, str] = self._load()["modes"]
        return modes.get(strategy)
