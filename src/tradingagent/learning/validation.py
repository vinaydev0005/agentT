"""Statistical safeguards against fooling ourselves: multiple testing, leakage, miscalibration."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from statistics import NormalDist, pvariance

_NORMAL = NormalDist()
_EULER = 0.5772156649015329


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def std(values: Sequence[float]) -> float:
    """Sample standard deviation (n - 1)."""
    n = len(values)
    if n < 2:
        return 0.0
    m = mean(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / (n - 1))


def sharpe(rs: Sequence[float]) -> float:
    """Mean / std of per-trade R (not annualised)."""
    s = std(rs)
    return mean(rs) / s if s > 0 else 0.0


def skew_kurtosis(rs: Sequence[float]) -> tuple[float, float]:
    """Sample skewness and (non-excess) kurtosis; (0, 3) for degenerate input."""
    n = len(rs)
    if n < 4:
        return 0.0, 3.0
    m = mean(rs)
    m2 = sum((v - m) ** 2 for v in rs) / n
    if m2 == 0:
        return 0.0, 3.0
    m3 = sum((v - m) ** 3 for v in rs) / n
    m4 = sum((v - m) ** 4 for v in rs) / n
    return m3 / m2**1.5, m4 / m2**2


def normal_p_below(sample_mean: float, sample_std: float, n: int) -> float:
    """One-sided p-value of seeing a mean this low if the true mean were 0 (normal approx)."""
    if n < 2:
        return 1.0
    if sample_std == 0:
        return 0.0 if sample_mean < 0 else 1.0
    return _NORMAL.cdf(sample_mean / (sample_std / math.sqrt(n)))


def expected_max_sharpe(n_trials: int, trial_sharpe_variance: float) -> float:
    """Expected best Sharpe among `n_trials` skill-less strategies (Bailey & Lopez de Prado)."""
    if n_trials <= 1 or trial_sharpe_variance <= 0:
        return 0.0
    sd = math.sqrt(trial_sharpe_variance)
    return sd * (
        (1 - _EULER) * _NORMAL.inv_cdf(1 - 1 / n_trials)
        + _EULER * _NORMAL.inv_cdf(1 - 1 / (n_trials * math.e))
    )


def deflated_sharpe_ratio(rs: Sequence[float], trial_sharpes: Sequence[float]) -> float:
    """Probability that the selected strategy's true Sharpe is positive after accounting for the
    number of variants tried (multiple testing) and non-normal returns. 0.5 means 'no evidence'.
    An approximation, used as one gate among several; never as the only one."""
    n = len(rs)
    if n < 5:
        return 0.0
    sr = sharpe(rs)
    variance = pvariance(trial_sharpes) if len(trial_sharpes) > 1 else 0.0
    sr0 = expected_max_sharpe(max(len(trial_sharpes), 1), variance)
    skew, kurt = skew_kurtosis(rs)
    denominator = math.sqrt(max(1e-12, 1 - skew * sr + (kurt - 1) / 4 * sr**2))
    return _NORMAL.cdf((sr - sr0) * math.sqrt(n - 1) / denominator)


def parameter_neighbors(
    params: Mapping[str, float],
    bounds: Mapping[str, tuple[float, float]],
    pct: float,
    integer_params: frozenset[str] = frozenset(),
) -> list[dict[str, float]]:
    """For each tunable parameter: the set with that one parameter moved by +/- pct (clipped)."""
    neighbors: list[dict[str, float]] = []
    for name, (low, high) in bounds.items():
        for sign in (-1, 1):
            value = min(high, max(low, params[name] * (1 + sign * pct)))
            if name in integer_params:
                value = float(round(value))
            if value != params[name]:
                neighbors.append({**params, name: value})
    return neighbors


def purged_walk_forward_splits(
    times: Sequence[datetime],
    label_ends: Sequence[datetime],
    n_splits: int,
    embargo: timedelta = timedelta(0),
) -> list[tuple[list[int], list[int]]]:
    """Expanding-window, time-ordered (train, test) index splits.

    A training sample is dropped when its label (the trade's result) was still unresolved
    `embargo` before the test block starts, so overlapping trades cannot leak the future.
    """
    if n_splits < 1:
        raise ValueError("n_splits must be >= 1")
    order = sorted(range(len(times)), key=lambda i: times[i])
    blocks = [
        order[k * len(order) // (n_splits + 1) : (k + 1) * len(order) // (n_splits + 1)]
        for k in range(n_splits + 1)
    ]
    splits = []
    for k in range(1, n_splits + 1):
        test = blocks[k]
        if not test:
            continue
        test_start = min(times[i] for i in test)
        train = [i for b in blocks[:k] for i in b if label_ends[i] < test_start - embargo]
        splits.append((train, sorted(test)))
    return splits


def brier(y: Sequence[int], p: Sequence[float]) -> float:
    return mean([(pi - yi) ** 2 for yi, pi in zip(y, p, strict=True)])


def auc(y: Sequence[int], p: Sequence[float]) -> float:
    """Area under the ROC curve via the rank (Mann-Whitney) formulation; 0.5 if undefined."""
    pairs = sorted(zip(p, y, strict=True))
    n_pos = sum(y)
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    rank_sum, i = 0.0, 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        average_rank = (i + 1 + j) / 2  # ranks are 1-based; ties share the average rank
        rank_sum += average_rank * sum(label for _, label in pairs[i:j])
        i = j
    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def expected_calibration_error(y: Sequence[int], p: Sequence[float], bins: int = 5) -> float:
    """Weighted average gap between predicted probability and observed frequency per bin."""
    if not y:
        return 0.0
    total = 0.0
    for b in range(bins):
        low, high = b / bins, (b + 1) / bins
        idx = [i for i, pi in enumerate(p) if low <= pi < high or (b == bins - 1 and pi == 1.0)]
        if idx:
            gap = abs(mean([p[i] for i in idx]) - mean([float(y[i]) for i in idx]))
            total += len(idx) / len(y) * gap
    return total


def population_stability_index(
    expected: Sequence[float], actual: Sequence[float], bins: int = 10
) -> float:
    """PSI between two score samples; < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 large."""
    if not expected or not actual:
        return 0.0
    ordered = sorted(expected)
    edges = [ordered[min(len(ordered) - 1, (k * len(ordered)) // bins)] for k in range(1, bins)]

    def shares(sample: Sequence[float]) -> list[float]:
        counts = [0] * bins
        for value in sample:
            counts[sum(1 for e in edges if value >= e)] += 1
        return [max(c / len(sample), 1e-4) for c in counts]

    e, a = shares(expected), shares(actual)
    return sum((ai - ei) * math.log(ai / ei) for ei, ai in zip(e, a, strict=True))
