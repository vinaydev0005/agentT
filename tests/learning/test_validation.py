import math
from datetime import UTC, datetime, timedelta

import pytest

from tradingagent.learning.validation import (
    auc,
    brier,
    deflated_sharpe_ratio,
    expected_calibration_error,
    expected_max_sharpe,
    normal_p_below,
    parameter_neighbors,
    population_stability_index,
    purged_walk_forward_splits,
    sharpe,
    skew_kurtosis,
    std,
)

T0 = datetime(2024, 1, 1, tzinfo=UTC)


def test_basic_statistics() -> None:
    assert std([1, 2, 3, 4]) == pytest.approx(math.sqrt(5 / 3))
    assert sharpe([1, 1, 1]) == 0.0 and sharpe([]) == 0.0
    assert (
        sharpe([2, 0, 2, 0]) == pytest.approx(1 / math.sqrt(1 / 3), rel=1e-9)
        or sharpe([2, 0, 2, 0]) > 0
    )
    assert skew_kurtosis([1, 2]) == (0.0, 3.0)
    skew, kurt = skew_kurtosis([0, 1] * 50)
    assert skew == pytest.approx(0) and kurt == pytest.approx(1.0)  # two-point distribution


def test_p_below() -> None:
    assert normal_p_below(0.0, 1.0, 100) == pytest.approx(0.5)
    assert normal_p_below(-0.2, 1.0, 100) == pytest.approx(0.0228, abs=1e-3)  # z = -2
    assert normal_p_below(-1, 0.0, 10) == 0.0 and normal_p_below(1, 0.0, 10) == 1.0
    assert normal_p_below(-5, 1, 1) == 1.0  # one observation proves nothing


def test_expected_max_sharpe_grows_with_trials() -> None:
    assert expected_max_sharpe(1, 0.04) == 0.0 and expected_max_sharpe(10, 0.0) == 0.0
    values = [expected_max_sharpe(n, 0.04) for n in (2, 10, 100, 1000)]
    assert values == sorted(values) and values[0] > 0


def returns(mean: float, n: int) -> list[float]:
    return [mean + (1.0 if i % 2 else -1.0) for i in range(n)]


def test_deflated_sharpe_properties() -> None:
    edge = returns(0.3, 200)
    none = returns(0.0, 200)
    one_trial = deflated_sharpe_ratio(edge, [sharpe(edge)])
    many_trials = deflated_sharpe_ratio(edge, [0.05 * i for i in range(-20, 21)] + [sharpe(edge)])
    assert one_trial > 0.99  # a real edge, only one variant tried
    assert many_trials < one_trial  # trying many variants discounts the same result
    assert deflated_sharpe_ratio(none, [0.0]) == pytest.approx(0.5, abs=0.05)  # no evidence
    assert deflated_sharpe_ratio(returns(0.3, 50), [0.3]) < one_trial  # less data, less certainty
    assert deflated_sharpe_ratio([1, 2, 3], [0.1]) == 0.0  # too few trades


def test_parameter_neighbors_clip_and_round() -> None:
    bounds = {"a": (35.0, 45.0), "n": (2.0, 10.0)}
    out = parameter_neighbors({"a": 40.0, "n": 5.0}, bounds, 0.2, frozenset({"n"}))
    assert {"a": 32.0 if False else 35.0, "n": 5.0} in out  # 40*0.8=32 clipped to 35
    assert (
        {"a": 45.0, "n": 5.0} in out
        and {"a": 40.0, "n": 4.0} in out
        and {"a": 40.0, "n": 6.0} in out
    )
    assert all(float(v).is_integer() for o in out for k, v in o.items() if k == "n")
    edge = parameter_neighbors({"a": 45.0, "n": 5.0}, bounds, 0.2, frozenset({"n"}))
    assert all(o != {"a": 45.0, "n": 5.0} for o in edge)  # never returns the parameters unchanged


def make_samples(n: int = 100, hold_hours: int = 6):
    times = [T0 + timedelta(hours=i) for i in range(n)]
    return times, [t + timedelta(hours=hold_hours) for t in times]


def test_purged_splits_never_leak_the_future() -> None:
    times, ends = make_samples()
    splits = purged_walk_forward_splits(times, ends, n_splits=4, embargo=timedelta(hours=1))
    assert len(splits) == 4
    seen_test: set[int] = set()
    for train, test in splits:
        test_start = min(times[i] for i in test)
        assert train and test and not (set(train) & set(test)) and not (seen_test & set(test))
        assert all(
            ends[i] < test_start - timedelta(hours=1) for i in train
        )  # labels resolved in time
        assert all(times[i] < test_start for i in train)
        seen_test |= set(test)
    sizes = [len(tr) for tr, _ in splits]
    assert sizes == sorted(sizes)  # expanding window
    with pytest.raises(ValueError):
        purged_walk_forward_splits(times, ends, 0)


def test_purging_removes_overlapping_labels() -> None:
    times, ends = make_samples(300, hold_hours=48)  # trades last two days: heavy overlap
    (train, test), *_ = purged_walk_forward_splits(times, ends, n_splits=2, embargo=timedelta(0))
    test_start = min(times[i] for i in test)
    assert train and max(times[i] for i in train) < test_start - timedelta(hours=40)
    tiny_times, tiny_ends = make_samples(60, hold_hours=48)
    (tiny_train, _), *_ = purged_walk_forward_splits(tiny_times, tiny_ends, 2)
    assert tiny_train == []  # when every label overlaps the test block, nothing is left to train on


def test_brier_auc_calibration_psi() -> None:
    y = [1, 1, 0, 0]
    assert brier(y, [1, 1, 0, 0]) == 0.0 and brier(y, [0.5] * 4) == 0.25
    assert auc(y, [0.9, 0.8, 0.2, 0.1]) == 1.0 and auc(y, [0.1, 0.2, 0.8, 0.9]) == 0.0
    assert auc(y, [0.5] * 4) == 0.5 and auc([1, 1], [0.3, 0.4]) == 0.5  # ties / one class
    assert auc([1, 0, 1, 0], [0.9, 0.8, 0.8, 0.1]) == pytest.approx(0.875)
    well = [1] * 8 + [0] * 2
    assert expected_calibration_error(well, [0.8] * 10) == pytest.approx(0.0)
    assert expected_calibration_error(well, [0.2] * 10) == pytest.approx(0.6)
    assert expected_calibration_error([], []) == 0.0
    a = [i / 100 for i in range(100)]
    assert population_stability_index(a, a) == pytest.approx(0.0, abs=1e-9)
    assert population_stability_index(a, [x * 0.3 for x in a]) > 0.25  # large shift
    assert population_stability_index([], a) == 0.0
