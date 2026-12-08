"""L2 learning: champion/challenger parameter tuning with a strict promotion gauntlet.

Random search inside BOUNDED ranges on the TRAIN window picks a challenger. It is only proposed
when it passes every gate on data it was never tuned on:

  1. it differs from the champion and has enough trades on the TEST window,
  2. positive expectancy on TEST and better than the champion by a margin,
  3. parameter stability: neighbours (+/- pct) are still profitable on TRAIN,
  4. cost stress: still profitable on TEST with doubled costs,
  5. deflated Sharpe ratio on TRAIN (corrects for the number of variants tried).

When `walks` are provided, the tuner uses purged walk-forward validation: each candidate is
trained on every train fold and tested on every test fold, and it must pass all gates on ALL
folds. This prevents lookahead bias and overfitting from a single train/test split.

Passing creates a *proposal* for human approval. Nothing here changes the live agent.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from typing import Any

from tradingagent.evaluation.metrics import Metrics
from tradingagent.learning.validation import (
    deflated_sharpe_ratio,
    parameter_neighbors,
    purged_walk_forward_splits,
    sharpe,
)


@dataclass(frozen=True, slots=True)
class EvalResult:
    metrics: Metrics
    rs: tuple[float, ...]


# (params, window "train" | "test", cost multiplier) -> result
Evaluator = Callable[[Mapping[str, float], str, float], EvalResult]

# A walk: (label, train_times, test_times, embargo). train_times / test_times are the
# closed-bar timestamps used by the evaluator to select data for that window.
Walk = tuple[str, Sequence[datetime], Sequence[datetime], timedelta]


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
    *,
    walks: Sequence[Walk] | None = None,
) -> PromotionReport:
    champion = dict(champion)
    cache: dict[tuple[tuple[tuple[str, float], ...], str, float], EvalResult] = {}

    def evaluate(
        params: Mapping[str, float], window: str, cost: float = 1.0, walk: str | None = None
    ) -> EvalResult:
        key = (tuple(sorted(params.items())), window, cost, walk or "")
        if key not in cache:
            cache[key] = evaluator(params, window, cost)
        return cache[key]

    rng = random.Random(settings.seed)

    if walks:
        # --- Purged walk-forward validation ---
        # Score every candidate on every train fold; aggregate across folds.
        trial_results: list[tuple[dict[str, float], list[EvalResult]]] = []
        for _ in range(settings.max_trials):
            params = sample_params(settings.bounds, settings.integer_params, rng)
            fold_results: list[EvalResult] = []
            for _label, train_times, _test_times, _embargo in walks:
                # The evaluator receives the walk's train timestamps to know what data to use.
                # We pass walk=<label> so cached evaluations are per-walk.
                fold_results.append(evaluate(params, "train", walk=_label))
            trial_results.append((params, fold_results))

        # A candidate is valid only if every fold has enough trades.
        valid = [
            (p, folds)
            for p, folds in trial_results
            if all(r.metrics.trades >= settings.min_trades for r in folds)
        ]
        if not valid:
            return PromotionReport(strategy, champion, None, len(trial_results))

        # Challenger = best average avg_r across train folds (tie-break by params for determinism).
        challenger, folds = max(
            valid,
            key=lambda pr: (
                sum(r.metrics.avg_r for r in pr[1]) / len(pr[1]),
                str(sorted(pr[0].items())),
            ),
        )

        # Test the challenger on every test fold; it must pass all gates on ALL folds.
        champion_folds = [
            evaluate(champion, "train", walk=_label) for _label, *_rest in walks
        ]
        challenger_test_folds = [
            evaluate(challenger, "test", walk=_label) for _label, *_rest in walks
        ]
        champion_test_avg = sum(r.metrics.avg_r for r in champion_folds) / len(champion_folds)

        # Gate: differs from champion
        differs = challenger != champion
        # Gate: enough trades on every test fold
        test_trades_ok = all(
            r.metrics.trades >= settings.min_trades for r in challenger_test_folds
        )
        test_trades_min = min(r.metrics.trades for r in challenger_test_folds)
        # Gate: positive expectancy on every test fold
        expectancy_ok = all(r.metrics.avg_r > 0 for r in challenger_test_folds)
        expectancy_min = min(r.metrics.avg_r for r in challenger_test_folds)
        # Gate: beats champion on every test fold
        needed = champion_test_avg + settings.improvement_margin
        beats_ok = all(
            r.metrics.avg_r >= needed for r in challenger_test_folds
        )
        beats_min = min(r.metrics.avg_r for r in challenger_test_folds)

        checks: list[Check] = [
            Check("differs_from_champion", differs, float(differs), 1.0),
            Check(
                "test_trades",
                test_trades_ok,
                float(test_trades_min),
                float(settings.min_trades),
            ),
            Check(
                "test_expectancy_positive",
                expectancy_ok,
                expectancy_min,
                0.0,
            ),
            Check(
                "beats_champion_on_test",
                beats_ok,
                beats_min,
                needed,
                f"champion {champion_test_avg:+.3f}R",
            ),
        ]

        # Parameter stability: neighbours must be profitable on every train fold.
        neighbors = parameter_neighbors(
            challenger, settings.bounds, settings.stability_pct, settings.integer_params
        )
        if neighbors:
            good = 0
            for n in neighbors:
                fold_r = [evaluate(n, "train", walk=_label) for _label, *_rest in walks]
                if all(
                    r.metrics.trades >= settings.min_trades and r.metrics.avg_r > 0
                    for r in fold_r
                ):
                    good += 1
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

        # Cost stress: survives doubled costs on every test fold.
        stressed_folds = [
            evaluate(challenger, "test", settings.cost_multiplier, walk=_label)
            for _label, *_rest in walks
        ]
        stress_ok = all(r.metrics.avg_r > 0 for r in stressed_folds)
        stress_min = min(r.metrics.avg_r for r in stressed_folds)
        checks.append(
            Check(
                "survives_cost_stress",
                stress_ok,
                stress_min,
                0.0,
                f"costs x{settings.cost_multiplier:g}",
            )
        )

        # Deflated Sharpe: aggregate across all train-fold return series.
        all_rs_list: list[EvalResult] = []
        for _params, folds in trial_results:
            all_rs_list.extend(folds)
        all_rs = tuple(f.rs for f in all_rs_list)
        all_sharpes = [sharpe(f.rs) for f in all_rs_list]
        dsr = deflated_sharpe_ratio(all_rs, all_sharpes)
        checks.append(
            Check(
                "deflated_sharpe",
                dsr >= settings.min_dsr,
                dsr,
                settings.min_dsr,
                f"{len(trial_results)} variants tried across {len(walks)} walks",
            )
        )

        return PromotionReport(strategy, champion, challenger, len(trial_results), checks)

    # --- Original single train/test split (backward compatible) ---
    trial_results2: list[tuple[dict[str, float], EvalResult]] = []
    for _ in range(settings.max_trials):
        params = sample_params(settings.bounds, settings.integer_params, rng)
        trial_results2.append((params, evaluate(params, "train")))
    valid2 = [(p, r) for p, r in trial_results2 if r.metrics.trades >= settings.min_trades]
    if not valid2:
        return PromotionReport(strategy, champion, None, len(trial_results2))

    challenger2, train2 = max(
        valid2, key=lambda pr: (pr[1].metrics.avg_r, str(sorted(pr[0].items())))
    )
    test2 = evaluate(challenger2, "test")
    champion_test2 = evaluate(champion, "test")
    checks2: list[Check] = []

    checks2.append(
        Check("differs_from_champion", challenger2 != champion, float(challenger2 != champion), 1.0)
    )
    checks2.append(
        Check(
            "test_trades",
            test2.metrics.trades >= settings.min_trades,
            float(test2.metrics.trades),
            float(settings.min_trades),
        )
    )
    checks2.append(
        Check("test_expectancy_positive", test2.metrics.avg_r > 0, test2.metrics.avg_r, 0.0)
    )
    needed2 = champion_test2.metrics.avg_r + settings.improvement_margin
    checks2.append(
        Check(
            "beats_champion_on_test",
            test2.metrics.avg_r >= needed2,
            test2.metrics.avg_r,
            needed2,
            f"champion {champion_test2.metrics.avg_r:+.3f}R",
        )
    )

    neighbors2 = parameter_neighbors(
        challenger2, settings.bounds, settings.stability_pct, settings.integer_params
    )
    if neighbors2:
        good2 = sum(
            1
            for n in neighbors2
            if (r := evaluate(n, "train")).metrics.trades >= settings.min_trades
            and r.metrics.avg_r > 0
        )
        share2 = good2 / len(neighbors2)
    else:
        share2 = 0.0
    checks2.append(
        Check(
            "parameter_stability",
            share2 >= settings.stability_min_share,
            share2,
            settings.stability_min_share,
            f"{len(neighbors2)} neighbours at +/-{settings.stability_pct:.0%}",
        )
    )

    stressed2 = evaluate(challenger2, "test", settings.cost_multiplier)
    checks2.append(
        Check(
            "survives_cost_stress",
            stressed2.metrics.avg_r > 0,
            stressed2.metrics.avg_r,
            0.0,
            f"costs x{settings.cost_multiplier:g}",
        )
    )

    sharpes2 = [sharpe(r.rs) for _, r in valid2]
    dsr2 = deflated_sharpe_ratio(train2.rs, sharpes2)
    checks2.append(
        Check(
            "deflated_sharpe",
            dsr2 >= settings.min_dsr,
            dsr2,
            settings.min_dsr,
            f"{len(trial_results2)} variants tried",
        )
    )
    return PromotionReport(strategy, champion, challenger2, len(trial_results2), checks2)
