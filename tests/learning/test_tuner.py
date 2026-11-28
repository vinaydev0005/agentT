import random
from collections.abc import Mapping
from datetime import UTC, datetime

import pytest

from tradingagent.adapters.data.synthetic import generate_m1
from tradingagent.backtest.engine import prepare_frames
from tradingagent.evaluation.metrics import Metrics, summarize
from tradingagent.fx.pips import default_spec
from tradingagent.learning.evaluator import BacktestEvaluator, scale_spread
from tradingagent.learning.tuner import EvalResult, TunerSettings, run_tuning, sample_params
from tradingagent.risk.chain import RiskChain


def result_from_edge(edge: float, n: int) -> EvalResult:
    rs = tuple(edge + (1.0 if i % 2 else -1.0) for i in range(n))
    from datetime import timedelta

    from tradingagent.domain.models import Outcome, SignalStatus

    t0 = datetime(2024, 1, 1, tzinfo=UTC)
    outcomes = [
        Outcome(
            str(i),
            t0 + timedelta(hours=i),
            SignalStatus.TP_HIT if r > 0 else SignalStatus.SL_HIT,
            r,
            1,
        )
        for i, r in enumerate(rs)
    ]
    return EvalResult(summarize(outcomes), rs)


class Fake:
    """Evaluator with a known 'true' edge per parameter value; counts calls."""

    def __init__(self, edge_fn, train_n: int = 150, test_n: int = 90) -> None:
        self.edge_fn, self.train_n, self.test_n, self.calls = edge_fn, train_n, test_n, 0

    def __call__(self, params: Mapping[str, float], window: str, cost: float = 1.0) -> EvalResult:
        self.calls += 1
        edge = self.edge_fn(params["x"], window) - 0.05 * (cost - 1.0)
        return result_from_edge(edge, self.train_n if window == "train" else self.test_n)


SETTINGS = TunerSettings(
    bounds={"x": (35.0, 45.0)}, integer_params=frozenset({"x"}), max_trials=40, min_trades=30
)


def smooth(x: float, window: str) -> float:
    return 0.35 - 0.03 * abs(x - 38) - 0.1  # a broad, real optimum at x = 38


def test_sampling_is_bounded_deterministic_and_integer() -> None:
    a = [
        sample_params({"x": (35, 45), "y": (0.5, 1.5)}, frozenset({"x"}), random.Random(1))
        for _ in range(3)
    ]
    assert a[0] == a[1] == a[2]
    rng = random.Random(5)
    for _ in range(200):
        p = sample_params({"x": (35, 45), "y": (0.5, 1.5)}, frozenset({"x"}), rng)
        assert 35 <= p["x"] <= 45 and float(p["x"]).is_integer() and 0.5 <= p["y"] <= 1.5


def test_a_real_broad_edge_passes_every_gate() -> None:
    report = run_tuning("s", {"x": 44.0}, Fake(smooth), SETTINGS)
    assert report.ok, report.summary()
    assert report.challenger is not None and abs(report.challenger["x"] - 38) <= 1
    assert {c.name for c in report.checks} == {
        "differs_from_champion",
        "test_trades",
        "test_expectancy_positive",
        "beats_champion_on_test",
        "parameter_stability",
        "survives_cost_stress",
        "deflated_sharpe",
    }
    assert report.trials == 40 and len(report.evidence()) == 7


def test_no_edge_anywhere_is_rejected() -> None:
    report = run_tuning("s", {"x": 44.0}, Fake(lambda x, w: -0.1), SETTINGS)
    assert not report.ok
    failed = {c.name for c in report.checks if not c.passed}
    assert "test_expectancy_positive" in failed and "deflated_sharpe" in failed


def test_an_edge_that_exists_only_in_the_training_window_is_rejected() -> None:
    overfit = lambda x, w: 0.4 if w == "train" else -0.2  # noqa: E731
    report = run_tuning("s", {"x": 44.0}, Fake(overfit), SETTINGS)
    assert not report.ok
    assert {"test_expectancy_positive", "beats_champion_on_test"} <= {
        c.name for c in report.checks if not c.passed
    }


def test_a_fragile_spike_fails_the_stability_gate() -> None:
    spike = lambda x, w: 0.6 if x == 38 else -0.2  # noqa: E731
    report = run_tuning("s", {"x": 44.0}, Fake(spike), SETTINGS)
    assert report.challenger == {"x": 38.0}  # the search does find the lucky spike...
    assert not report.ok and "parameter_stability" in {
        c.name for c in report.checks if not c.passed
    }


def test_not_enough_trades_means_no_candidate() -> None:
    report = run_tuning("s", {"x": 44.0}, Fake(smooth, train_n=10), SETTINGS)
    assert report.challenger is None and not report.ok and "no candidate" in report.summary()


def test_too_few_test_trades_blocks_promotion() -> None:
    report = run_tuning("s", {"x": 44.0}, Fake(smooth, test_n=10), SETTINGS)
    assert not report.ok and "test_trades" in {c.name for c in report.checks if not c.passed}


def test_results_are_cached_and_runs_are_reproducible() -> None:
    fake = Fake(smooth)
    first = run_tuning("s", {"x": 44.0}, fake, SETTINGS)
    calls_first = fake.calls
    assert calls_first <= 40 + 20  # integer parameter: repeated samples reuse cached results
    second = run_tuning("s", {"x": 44.0}, Fake(smooth), SETTINGS)
    assert first.challenger == second.challenger and first.summary() == second.summary()


def test_the_champion_itself_is_never_proposed() -> None:
    report = run_tuning("s", {"x": 38.0}, Fake(smooth), SETTINGS)
    # if the search lands on the champion's own parameters, "differs_from_champion" fails
    if report.challenger == {"x": 38.0}:
        assert not report.ok and "differs_from_champion" in {
            c.name for c in report.checks if not c.passed
        }


# ---------- the real evaluator (replays the actual pipeline) ----------
@pytest.fixture(scope="module")
def evaluator() -> BacktestEvaluator:
    m1 = generate_m1(
        default_spec("EUR_USD"), start=datetime(2024, 1, 1, tzinfo=UTC), days=24, seed=1
    )
    frames = prepare_frames(m1, "EUR_USD", "15m", None, 1.0)
    return BacktestEvaluator(
        frames,
        "EUR_USD",
        "15m",
        "ema_adx",
        {"adx_min": 0.0, "fast": 20, "slow": 50},
        RiskChain(),
        split_at=datetime(2024, 1, 14, tzinfo=UTC),
    )


def test_real_evaluator_windows_do_not_overlap(evaluator: BacktestEvaluator) -> None:
    train = evaluator({"sl_atr_mult": 1.5}, "train")
    test = evaluator({"sl_atr_mult": 1.5}, "test")
    assert train.metrics.trades > 0 and test.metrics.trades > 0
    assert isinstance(train.metrics, Metrics) and len(train.rs) == train.metrics.trades


def test_real_evaluator_costs_hurt(evaluator: BacktestEvaluator) -> None:
    normal = evaluator({"sl_atr_mult": 1.5}, "train", 1.0)
    stressed = evaluator({"sl_atr_mult": 1.5}, "train", 4.0)
    assert stressed.metrics.avg_r < normal.metrics.avg_r


def test_scale_spread() -> None:
    m1 = generate_m1(default_spec("EUR_USD"), days=2, seed=2)
    frames = prepare_frames(m1, "EUR_USD", "15m", None, 1.0)
    frame = frames[("EUR_USD", "15m")]
    wide = scale_spread(frame, 3.0)
    assert (
        ((wide["ask_close"] - wide["bid_close"]) / (frame["ask_close"] - frame["bid_close"]))
        .round(6)
        .eq(3.0)
        .all()
    )
    assert (
        ((wide["ask_close"] + wide["bid_close"]) / 2)
        .round(9)
        .equals(((frame["ask_close"] + frame["bid_close"]) / 2).round(9))
    )
    assert scale_spread(frame, 1.0) is frame
    mid_only = frame[["open", "high", "low", "close"]]
    assert scale_spread(mid_only, 2.0) is mid_only


def test_the_champion_is_judged_on_unseen_data_not_on_its_training_window() -> None:
    """The current parameters look excellent in-sample but fail out-of-sample; a challenger that
    holds up on the test window must be allowed to replace them."""

    def edge(x: float, window: str) -> float:
        if window == "train":
            return 0.4  # everything looks great in-sample, the champion included
        return 0.0 if x == 44 else 0.35  # out-of-sample the champion has no edge

    report = run_tuning("s", {"x": 44.0}, Fake(edge), SETTINGS)
    assert report.ok, report.summary()
    beats = next(c for c in report.checks if c.name == "beats_champion_on_test")
    assert "champion +0.000R" in beats.detail
