"""Live adapters for the ML filter: the predictor and the manager that hot-reloads models."""

from __future__ import annotations

from tradingagent.domain.models import Signal
from tradingagent.learning.features import extract_features
from tradingagent.learning.model import LogisticModel
from tradingagent.learning.overrides import OverrideStore
from tradingagent.learning.registry import ModelRegistry
from tradingagent.pipeline.predictors import PredictionContext


class MetaLabelPredictor:
    """Probability that a rule-generated signal ends with positive R."""

    def __init__(
        self, model: LogisticModel, name: str, version: str, strategy: str | None = None
    ) -> None:
        self._model = model
        self.name, self.version, self.strategy = name, version, strategy

    def score(self, signal: Signal) -> float:
        raise NotImplementedError("the meta-label model needs market context")

    def score_with_context(self, signal: Signal, context: PredictionContext) -> float | None:
        if self.strategy is not None and signal.strategy != self.strategy:
            return None  # this model was trained for another strategy: abstain
        features = extract_features(signal, context.candles, context.htf, context.sessions)
        return None if features is None else self._model.predict_one(features)


class ModelManager:
    """Serves the model the overrides file points to; reloads when the pointer changes. A model
    that cannot be loaded is skipped (the agent then runs on plain rules)."""

    def __init__(self, overrides: OverrideStore, registry: ModelRegistry) -> None:
        self._overrides, self._registry = overrides, registry
        self._key: tuple[str, str] | None = None
        self._predictor: MetaLabelPredictor | None = None
        self.last_error: str | None = None

    def predictors(self) -> list[MetaLabelPredictor]:
        pointer = self._overrides.model()
        if pointer is None:
            self._key, self._predictor, self.last_error = None, None, None
            return []
        key = (pointer["name"], pointer["version"])
        if key != self._key:
            self._key = key
            try:
                model = self._registry.load(*key)
                self._predictor = MetaLabelPredictor(model, *key, strategy=pointer.get("strategy"))
                self.last_error = None
            except Exception as exc:
                self._predictor, self.last_error = None, f"{type(exc).__name__}: {exc}"
        return [self._predictor] if self._predictor is not None else []
