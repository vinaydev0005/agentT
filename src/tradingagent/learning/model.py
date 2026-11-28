"""Ridge-regularised logistic regression in plain numpy, persisted as JSON (never pickle)."""

from __future__ import annotations

from typing import Any

import numpy as np

from tradingagent.learning.features import FEATURE_NAMES, to_vector


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return np.asarray(1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0))))


class LogisticModel:
    def __init__(
        self,
        names: tuple[str, ...],
        mean: np.ndarray,
        scale: np.ndarray,
        weights: np.ndarray,
        bias: float,
    ) -> None:
        self.names, self.mean, self.scale = names, mean, scale
        self.weights, self.bias = weights, bias

    @classmethod
    def fit(
        cls,
        x: np.ndarray,
        y: np.ndarray,
        names: tuple[str, ...] = FEATURE_NAMES,
        l2: float = 1.0,
        max_iter: int = 60,
    ) -> LogisticModel:
        if x.ndim != 2 or x.shape[0] != len(y) or x.shape[1] != len(names):
            raise ValueError("inconsistent training data shapes")
        if len(set(y.tolist())) < 2:
            raise ValueError("training labels contain only one class")
        mean = x.mean(axis=0)
        scale = x.std(axis=0)
        scale[scale < 1e-9] = 1.0
        z = (x - mean) / scale
        design = np.hstack([z, np.ones((len(z), 1))])
        w = np.zeros(design.shape[1])
        penalty = np.eye(design.shape[1]) * l2
        penalty[-1, -1] = 0.0  # the bias is not regularised
        for _ in range(max_iter):  # Newton / IRLS
            p = _sigmoid(design @ w)
            gradient = design.T @ (p - y) + penalty @ w
            hessian = (design * (p * (1 - p))[:, None]).T @ design + penalty + 1e-8 * np.eye(len(w))
            step = np.linalg.solve(hessian, gradient)
            w = w - step
            if float(np.max(np.abs(step))) < 1e-9:
                break
        return cls(names, mean, scale, w[:-1], float(w[-1]))

    def predict_matrix(self, x: np.ndarray) -> np.ndarray:
        return _sigmoid(((x - self.mean) / self.scale) @ self.weights + self.bias)

    def predict_one(self, features: dict[str, float]) -> float:
        if self.names != FEATURE_NAMES:
            raise ValueError("model was trained with a different feature set")
        return float(self.predict_matrix(to_vector(features)[None, :])[0])

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "logistic",
            "names": list(self.names),
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "weights": self.weights.tolist(),
            "bias": self.bias,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LogisticModel:
        if data.get("kind") != "logistic":
            raise ValueError("unsupported model kind")
        return cls(
            tuple(data["names"]),
            np.array(data["mean"], dtype=float),
            np.array(data["scale"], dtype=float),
            np.array(data["weights"], dtype=float),
            float(data["bias"]),
        )
