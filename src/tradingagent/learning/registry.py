"""Versioned model files (JSON). The ACTIVE pointer lives in the overrides file."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from tradingagent.learning.model import LogisticModel


class ModelRegistry:
    def __init__(self, directory: Path | str) -> None:
        self._dir = Path(directory)

    def _folder(self, name: str) -> Path:
        if not name.replace("_", "").replace("-", "").isalnum():
            raise ValueError("invalid model name")
        return self._dir / name

    def versions(self, name: str) -> list[str]:
        folder = self._folder(name)
        if not folder.exists():
            return []
        return sorted((p.stem for p in folder.glob("v*.json")), key=lambda v: int(v[1:]))

    def save(self, name: str, model: LogisticModel, metadata: dict[str, Any], now: datetime) -> str:
        folder = self._folder(name)
        folder.mkdir(parents=True, exist_ok=True)
        existing = self.versions(name)
        version = f"v{int(existing[-1][1:]) + 1 if existing else 1}"
        payload = {"created_at": now.isoformat(), "metadata": metadata, "model": model.to_dict()}
        (folder / f"{version}.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
        return version

    def load(self, name: str, version: str) -> LogisticModel:
        return LogisticModel.from_dict(self._payload(name, version)["model"])

    def metadata(self, name: str, version: str) -> dict[str, Any]:
        meta: dict[str, Any] = self._payload(name, version)["metadata"]
        return meta

    def _payload(self, name: str, version: str) -> dict[str, Any]:
        if not version.startswith("v") or not version[1:].isdigit():
            raise ValueError("invalid model version")
        path = self._folder(name) / f"{version}.json"
        if not path.is_file():
            raise KeyError(f"no model {name}/{version}")
        payload: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return payload
