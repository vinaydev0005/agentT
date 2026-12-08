"""Online (incremental) signal-quality model.

Updates after every resolved signal via `partial_fit`-style SGD, so the model
stays current between the weekly batch retrains. Outputs a 0..1 confidence that
a rule-generated signal will end in positive R; the orchestrator uses it only to
suppress low-confidence signals (never to force a trade).

Persisted as JSON in `data/online_model.json` (never pickle).
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from tradingagent.learning.features import FEATURE_NAMES, to_vector
from tradingagent.learning.model import LogisticModel

_LEARNING_RATE = 0.05
_L2 = 1e-4


@dataclass(slots=True)
class OnlineModel:
    """Incremental logistic regression with feature standardization.

    Weights are updated one resolved signal at a time. The running mean/scale of each
    feature is updated with Welford's algorithm so the online model never needs to
    re-scan history.
    """

    names: tuple[str, ...] = FEATURE_NAMES
    weights: np.ndarray = field(default_factory=lambda: np.zeros(len(FEATURE_NAMES)))
    bias: float = 0.0
    mean: np.ndarray = field(default_factory=lambda: np.zeros(len(FEATURE_NAMES)))
    m2: np.ndarray = field(default_factory=lambda: np.zeros(len(FEATURE_NAMES)))
    scale: np.ndarray = field(default_factory=lambda: np.ones(len(FEATURE_NAMES)))
    count: int = 0
    version: str = "1.0.0"

    def _sigmoid(self, z: float) -> float:
        return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))

    def _standardize(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.scale

    def predict(self, features: dict[str, float]) -> float | None:
        """Probability in [0, 1], or None when the feature set is incomplete."""
        if self.count == 0:
            return None
        try:
            x = to_vector(features)
        except KeyError:
            return None
        if any(not math.isfinite(float(v)) for v in x):
            return None
        z = float(self._standardize(x) @ self.weights + self.bias)
        return self._sigmoid(z)

    def _stan_update(self, x: np.ndarray) -> None:
        """Welford online mean/variance update."""
        self.count += 1
        delta = np.asarray(x, dtype=float) - self.mean
        self.mean += delta / self.count
        delta2 = np.asarray(x, dtype=float) - self.mean
        self.m2 += delta * delta2
        if self.count > 1:
            self.scale = np.sqrt(self.m2 / (self.count - 1))
        self.scale[self.scale < 1e-9] = 1.0

    def learn_one(self, features: dict[str, float], y: float) -> None:
        """One SGD step on a resolved signal.

        `y` is 1.0 for a winning signal (r_multiple > 0), 0.0 otherwise.
        """
        x = to_vector(features)
        self._stan_update(x)
        z = self._standardize(x) @ self.weights + self.bias
        p = self._sigmoid(float(z))
        error = float(y) - p
        grad = self._standardize(x) * error - _L2 * self.weights
        self.weights += _LEARNING_RATE * grad
        self.bias += _LEARNING_RATE * error

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "online_logistic",
            "version": self.version,
            "names": list(self.names),
            "weights": self.weights.tolist(),
            "bias": float(self.bias),
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "count": self.count,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OnlineModel":
        return cls(
            names=tuple(data["names"]),
            weights=np.array(data["weights"], dtype=float),
            bias=float(data["bias"]),
            mean=np.array(data["mean"], dtype=float),
            scale=np.array(data["scale"], dtype=float),
            count=int(data.get("count", 0)),
            version=str(data.get("version", "1.0.0")),
        )


class OnlineModelStore:
    """Atomically persisted online model (one JSON file, never pickle)."""

    def __init__(self, path: Path | str) -> None:
        self._path = Path(path)

    def load(self) -> OnlineModel | None:
        try:
            return OnlineModel.from_dict(json.loads(self._path.read_text(encoding="utf-8")))
        except (FileNotFoundError, json.JSONDecodeError, KeyError, ValueError):
            return None

    def save(self, model: OnlineModel) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self._path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(model.to_dict(), handle, indent=1, sort_keys=True)
            os.replace(tmp, self._path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)


def outcome_to_label(outcome_r: float) -> float:
    """Convert an outcome's R-multiple to a 0/1 label for the online model."""
    return 1.0 if outcome_r > 0 else 0.0
