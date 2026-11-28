"""L2 learning: champion/challenger parameter tuning with a strict promotion gauntlet.

Random search inside BOUNDED ranges on the TRAIN window picks a challenger. It is only proposed
when it passes every gate on data it was never tuned on:

  1. it differs from the champion and has enough trades on the TEST window,
  2. positive expectancy on TEST and better than the champion by a margin,
  3. parameter stability: neighbours (+/- pct) are still profitable on TRAIN,
  4. cost stress: still profitable on TEST with doubled costs,
  5. deflated Sharpe ratio on TRAIN (corrects for the number of variants tried).

Passing creates a *proposal* for human approval. Nothing here changes the live agent.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

from tradingagent.evaluation.metrics import Metrics
from tradingagent.learning.validation import (
    deflated_sharpe_ratio,
    parameter_neighbors,
    sharpe,
)


@dataclass(frozen=True, slots=True)
class EvalResult:
    metrics: Metrics
    rs: tuple[float, ...]


# (params, window "train" | "test", cost multiplier) -> result
Evaluator = Callable[[Mapping[str, float], str, float], EvalResult]


@dataclass(frozen=True, slots=True)
class TunerSettings:
    bounds: dict[str, tuple[float, float]]
    integer_params: frozenset[str] = frozenset()
    max_trials: int = 40
    seed: int = 7
    min_trades: int = 30
    improvement_margin: float = 0.05
    stability_pct: float = 0.2
    stability_min_share: float = 0.6
    cost_multiplier: float = 2.0
    min_dsr: float = 0.9


@dataclass(frozen=True, slots=True)
class Check:
    name: str
    passed: bool
    value: float
    threshold: float
    detail: str = ""


@dataclass(frozen=True, slots=True)
class PromotionReport:
    strategy: str
    champion: dict[str, float]
    challenger: dict[str, float] | None
    trials: int
    checks: list[Check] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return (
            self.challenger is not None and bool(self.checks) and all(c.passed for c in self.checks)
        )

    def evidence(self) -> list[dict[str, Any]]:
        return [asdict(c) for c in self.checks]

    def summary(self) -> str:
        if self.challenger is None:
            return f"{self.strategy}: no candidate had enough trades ({self.trials} trials)."
        verdict = "PASSED all gates" if self.ok else "REJECTED"
        lines = [f"{self.strategy}: challenger {self.challenger} {verdict} ({self.trials} trials)"]
        lines += [
            f"  [{'ok' if c.passed else 'FAIL'}] {c.name}: {c.value:.3f} "
            f"(needs {c.threshold:.3f}) {c.detail}"
            for c in self.checks
        ]
        return "\n".join(lines)


def sample_params(
    bounds: Mapping[str, tuple[float, float]], integer_params: frozenset[str], rng: random.Random
) -> dict[str, float]:
    params: dict[str, float] = {}
    for name, (low, high) in sorted(bounds.items()):
        value = rng.uniform(low, high)
        params[name] = float(round(value)) if name in integer_params else round(value, 4)
    return params


def run_tuning(
    strategy: str,
    champion: Mapping[str, float],
    evaluator: Evaluator,
    settings: TunerSettings,
) -> PromotionReport:
    champion = dict(champion)
    cache: dict[tuple[tuple[tuple[str, float], ...], str, float], EvalResult] = {}

    def evaluate(params: Mapping[str, float], window: str, cost: float = 1.0) -> EvalResult:
        key = (tuple(sorted(params.items())), window, cost)
        if key not in cache:
            cache[key] = evaluator(params, window, cost)
        return cache[key]

    rng = random.Random(settings.seed)
    trial_results: list[tuple[dict[str, float], EvalResult]] = []
    for _ in range(settings.max_trials):
        params = sample_params(settings.bounds, settings.integer_params, rng)
        trial_results.append((params, evaluate(params, "train")))
    valid = [(p, r) for p, r in trial_results if r.metrics.trades >= settings.min_trades]
    if not valid:
        return PromotionReport(strategy, champion, None, len(trial_results))

    challenger, train = max(valid, key=lambda pr: (pr[1].metrics.avg_r, str(sorted(pr[0].items()))))
    test = evaluate(challenger, "test")
    champion_test = evaluate(champion, "test")
    checks: list[Check] = []

    checks.append(
        Check("differs_from_champion", challenger != champion, float(challenger != champion), 1.0)
    )
    checks.append(
        Check(
            "test_trades",
            test.metrics.trades >= settings.min_trades,
            float(test.metrics.trades),
            float(settings.min_trades),
        )
    )
    checks.append(
        Check("test_expectancy_positive", test.metrics.avg_r > 0, test.metrics.avg_r, 0.0)
    )
    needed = champion_test.metrics.avg_r + settings.improvement_margin
    checks.append(
        Check(
            "beats_champion_on_test",
            test.metrics.avg_r >= needed,
            test.metrics.avg_r,
            needed,
            f"champion {champion_test.metrics.avg_r:+.3f}R",
        )
    )

    neighbors = parameter_neighbors(
        challenger, settings.bounds, settings.stability_pct, settings.integer_params
    )
    if neighbors:
        good = sum(
            1
            for n in neighbors
            if (r := evaluate(n, "train")).metrics.trades >= settings.min_trades
            and r.metrics.avg_r > 0
        )
        share = good / len(neighbors)
    else:
        share = 0.0
    checks.append(
        Check(
            "parameter_stability",
            share >= settings.stability_min_share,
            share,
            settings.stability_min_share,
            f"{len(neighbors)} neighbours at +/-{settings.stability_pct:.0%}",
        )
    )

    stressed = evaluate(challenger, "test", settings.cost_multiplier)
    checks.append(
        Check(
            "survives_cost_stress",
            stressed.metrics.avg_r > 0,
            stressed.metrics.avg_r,
            0.0,
            f"costs x{settings.cost_multiplier:g}",
        )
    )

    sharpes = [sharpe(r.rs) for _, r in valid]
    dsr = deflated_sharpe_ratio(train.rs, sharpes)
    checks.append(
        Check(
            "deflated_sharpe",
            dsr >= settings.min_dsr,
            dsr,
            settings.min_dsr,
            f"{len(trial_results)} variants tried",
        )
    )
    return PromotionReport(strategy, champion, challenger, len(trial_results), checks)
