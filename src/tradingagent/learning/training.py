"""Trains the signal-filter candidate and decides, with strict gates, whether it deserves to run.

Validation is purged, expanding-window walk-forward: a model is only ever scored on samples that
come AFTER everything it was trained on, with overlapping trades removed. The probability
threshold is chosen on those out-of-sample predictions, which is mildly optimistic; the shadow
period afterwards is the real test.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

import numpy as np

from tradingagent.learning.dataset import Sample
from tradingagent.learning.features import FEATURE_NAMES
from tradingagent.learning.model import LogisticModel
from tradingagent.learning.tuner import Check
from tradingagent.learning.validation import (
    auc,
    brier,
    expected_calibration_error,
    mean,
    purged_walk_forward_splits,
)


@dataclass(frozen=True, slots=True)
class TrainingSettings:
    min_samples: int = 300
    n_splits: int = 4
    l2: float = 1.0
    min_auc: float = 0.55
    max_ece: float = 0.10
    improvement_margin: float = 0.05
    min_kept_share: float = 0.3
    min_kept: int = 30
    embargo: timedelta = timedelta(hours=1)
    thresholds: tuple[float, ...] = tuple(round(0.40 + 0.025 * i, 3) for i in range(11))


@dataclass(frozen=True, slots=True)
class TrainingResult:
    model: LogisticModel | None
    passed: bool
    checks: list[Check] = field(default_factory=list)
    threshold: float | None = None
    metrics: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        head = "PASSED" if self.passed else "REJECTED"
        lines = [f"ML filter candidate {head}"]
        lines += [
            f"  [{'ok' if c.passed else 'FAIL'}] {c.name}: {c.value:.3f} "
            f"(needs {c.threshold:.3f}) {c.detail}"
            for c in self.checks
        ]
        return "\n".join(lines)


def _matrix(samples: list[Sample]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.array([[s.features[n] for n in FEATURE_NAMES] for s in samples], dtype=float)
    y = np.array([s.y for s in samples], dtype=float)
    r = np.array([s.r for s in samples], dtype=float)
    return x, y, r


def train_candidate(samples: list[Sample], settings: TrainingSettings) -> TrainingResult:
    if len(samples) < settings.min_samples:
        check = Check("enough_samples", False, float(len(samples)), float(settings.min_samples))
        return TrainingResult(None, False, [check])
    samples = sorted(samples, key=lambda s: s.time)
    x, y, r = _matrix(samples)
    splits = purged_walk_forward_splits(
        [s.time for s in samples],
        [s.label_end for s in samples],
        settings.n_splits,
        settings.embargo,
    )
    oos_p: list[float] = []
    oos_y: list[int] = []
    oos_r: list[float] = []
    base_p: list[float] = []
    for train, test in splits:
        if len(train) < 50 or len(set(y[train].tolist())) < 2:
            continue
        fold = LogisticModel.fit(x[train], y[train], l2=settings.l2)
        oos_p.extend(fold.predict_matrix(x[test]).tolist())
        oos_y.extend(int(v) for v in y[test])
        oos_r.extend(r[test].tolist())
        base_p.extend([float(y[train].mean())] * len(test))
    if len(oos_y) < settings.min_kept:
        return TrainingResult(
            None, False, [Check("oos_samples", False, float(len(oos_y)), float(settings.min_kept))]
        )

    model_auc, model_brier = auc(oos_y, oos_p), brier(oos_y, oos_p)
    base_brier = brier(oos_y, base_p)
    ece = expected_calibration_error(oos_y, oos_p)
    unfiltered = mean(oos_r)
    min_kept = max(settings.min_kept, int(settings.min_kept_share * len(oos_r)))
    best: tuple[float, float, int] | None = None  # (filtered avg R, threshold, kept)
    for thr in settings.thresholds:
        kept = [rr for rr, p in zip(oos_r, oos_p, strict=True) if p >= thr]
        if len(kept) >= min_kept and (best is None or mean(kept) > best[0]):
            best = (mean(kept), thr, len(kept))
    filtered, threshold, kept_n = best if best else (0.0, None, 0)

    checks = [
        Check("auc_out_of_sample", model_auc >= settings.min_auc, model_auc, settings.min_auc),
        Check(
            "brier_beats_base_rate",
            model_brier < base_brier,
            model_brier,
            base_brier,
            "lower is better",
        ),
        Check("calibration_error", ece <= settings.max_ece, ece, settings.max_ece),
        Check("kept_enough_signals", best is not None, float(kept_n), float(min_kept)),
        Check(
            "filter_improves_expectancy",
            best is not None and filtered >= unfiltered + settings.improvement_margin,
            filtered,
            unfiltered + settings.improvement_margin,
            f"unfiltered {unfiltered:+.3f}R",
        ),
    ]
    passed = all(c.passed for c in checks)
    model = LogisticModel.fit(x, y, l2=settings.l2)
    metrics: dict[str, Any] = {
        "samples": len(samples),
        "oos_samples": len(oos_y),
        "auc": model_auc,
        "brier": model_brier,
        "brier_base": base_brier,
        "ece": ece,
        "unfiltered_avg_r": unfiltered,
        "filtered_avg_r": filtered,
        "kept": kept_n,
        "base_rate": float(y.mean()),
        "oos_scores": [round(p, 4) for p in oos_p[-2000:]],
        "trained_from": samples[0].time.isoformat(),
        "trained_to": samples[-1].time.isoformat(),
    }
    return TrainingResult(model, passed, checks, threshold, metrics)
