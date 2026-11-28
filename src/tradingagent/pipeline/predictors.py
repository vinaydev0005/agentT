"""Predictor chain: scores signals (ML filter). With no predictors it is a transparent no-op.

Predictors may implement `score(signal)` or `score_with_context(signal, context)`; returning None
from the latter means "abstain" (not enough data), and an all-abstaining chain leaves the signal
untouched, so the agent falls back to its plain rules.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

import pandas as pd

from tradingagent.domain.models import Signal


@dataclass(frozen=True, slots=True)
class PredictionContext:
    candles: pd.DataFrame
    htf: pd.DataFrame | None
    sessions: frozenset[str] | None


class PredictorChain:
    def __init__(self, predictors: Sequence[Any] | Callable[[], Sequence[Any]] = ()) -> None:
        self._source = predictors

    def _current(self) -> list[Any]:
        source = self._source
        return list(source()) if callable(source) else list(source)

    def apply(self, signal: Signal, context: PredictionContext | None = None) -> Signal:
        predictors = self._current()
        scored: list[tuple[Any, float]] = []
        for predictor in predictors:
            if hasattr(predictor, "score_with_context") and context is not None:
                value = predictor.score_with_context(signal, context)
            elif hasattr(predictor, "score_with_context"):
                continue  # needs market context that is not available here
            else:
                value = predictor.score(signal)
            if value is not None:
                scored.append((predictor, float(value)))
        if not scored:
            return signal
        versions = ",".join(f"{p.name}@{p.version}" for p, _ in scored)
        return replace(
            signal,
            confidence=sum(v for _, v in scored) / len(scored),
            model_version=versions,
        )
