"""Shadow-period review (should the model become ACTIVE?) and live health monitoring."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime

from tradingagent.domain.models import Outcome, Signal
from tradingagent.learning.tuner import Check
from tradingagent.learning.validation import brier, mean, population_stability_index


@dataclass(frozen=True, slots=True)
class Review:
    ok: bool
    checks: list[Check] = field(default_factory=list)

    def summary(self) -> str:
        parts = []
        for c in self.checks:
            note = "" if c.passed else f" (FAIL, needs {c.threshold:.3f})"
            parts.append(f"{c.name}={c.value:.3f}{note}")
        return "; ".join(parts)


def _scored(
    signals: Sequence[Signal], outcomes: Sequence[Outcome], model_ref: str, since: datetime | None
) -> list[tuple[float, float]]:
    """(score, R) for resolved signals this model scored, produced after `since`."""
    by_id = {o.signal_id: o for o in outcomes}
    return [
        (s.confidence, by_id[s.id].r_multiple)
        for s in signals
        if s.confidence is not None
        and s.model_version == model_ref
        and s.id in by_id
        and (since is None or s.timestamp > since)
    ]


def review_shadow(
    signals: Sequence[Signal],
    outcomes: Sequence[Outcome],
    *,
    model_ref: str,
    threshold: float,
    since: datetime,
    now: datetime,
    min_days: int,
    min_signals: int,
    margin: float,
    min_kept_share: float,
) -> Review:
    """Would the filter have helped on data it never saw? (shadow mode = scored, never enforced)"""
    rows = _scored(signals, outcomes, model_ref, since)
    days = (now - since).total_seconds() / 86400
    kept = [r for p, r in rows if p >= threshold]
    all_avg, kept_avg = mean([r for _, r in rows]), mean(kept)
    base = sum(1 for _, r in rows if r > 0) / len(rows) if rows else 0.0
    model_brier = brier([int(r > 0) for _, r in rows], [p for p, _ in rows]) if rows else 1.0
    base_brier = brier([int(r > 0) for _, r in rows], [base] * len(rows)) if rows else 0.0
    share = len(kept) / len(rows) if rows else 0.0
    checks = [
        Check("shadow_days", days >= min_days, days, float(min_days)),
        Check("shadow_signals", len(rows) >= min_signals, float(len(rows)), float(min_signals)),
        Check("kept_share", share >= min_kept_share, share, min_kept_share),
        Check(
            "filter_beats_unfiltered",
            bool(kept) and kept_avg >= all_avg + margin,
            kept_avg,
            all_avg + margin,
            f"unfiltered {all_avg:+.3f}R",
        ),
        Check(
            "brier_beats_base_rate",
            bool(rows) and model_brier < base_brier,
            model_brier,
            base_brier,
        ),
    ]
    return Review(all(c.passed for c in checks), checks)


def check_health(
    signals: Sequence[Signal],
    outcomes: Sequence[Outcome],
    *,
    model_ref: str,
    train_scores: Sequence[float],
    min_signals: int = 50,
    psi_limit: float = 0.25,
) -> Review:
    """Is a running model still behaving like it did in training? `ok=False` means fall back to
    the plain rules: its scores drifted, or its live probabilities no longer beat a constant."""
    rows = _scored(signals, outcomes, model_ref, None)
    if len(rows) < min_signals:
        return Review(
            True,
            [
                Check(
                    "enough_live_data",
                    False,
                    float(len(rows)),
                    float(min_signals),
                    "not enough resolved signals to judge yet",
                )
            ][:0],
        )
    scores = [p for p, _ in rows]
    psi = population_stability_index(list(train_scores), scores)
    y = [int(r > 0) for _, r in rows]
    base = sum(y) / len(y)
    live_brier, base_brier = brier(y, scores), brier(y, [base] * len(y))
    checks = [
        Check("score_drift_psi", psi <= psi_limit, psi, psi_limit),
        Check("live_brier_vs_base", live_brier <= base_brier, live_brier, base_brier),
    ]
    return Review(all(c.passed for c in checks), checks)
