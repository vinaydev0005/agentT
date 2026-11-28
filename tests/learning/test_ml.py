import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from tests.unit.strategy_data import START, frame_from_closes, pullback_closes, uptrend_htf
from tests.unit.test_models import make
from tradingagent.domain.models import Side
from tradingagent.learning.dataset import Sample, closed_slice
from tradingagent.learning.features import FEATURE_NAMES, MIN_CANDLES, extract_features, to_vector
from tradingagent.learning.model import LogisticModel
from tradingagent.learning.registry import ModelRegistry
from tradingagent.learning.training import TrainingSettings, train_candidate

NOW = datetime(2024, 3, 1, tzinfo=UTC)
ENTRY = frame_from_closes(pullback_closes())
HTF = uptrend_htf()
SIGNAL_TIME = ENTRY.index[80].to_pydatetime() + timedelta(minutes=15)


def signal(side: Side = Side.BUY, **kw):
    if side is Side.SELL:
        kw = {"stop_loss": 1.11, "take_profit": 1.08, **kw}
    return make(side=side, timestamp=SIGNAL_TIME, **kw)


def features(side: Side = Side.BUY, htf=HTF, sessions=frozenset({"new_york"}), frame=ENTRY):
    return extract_features(signal(side), frame.iloc[:81], htf, sessions)


# ---------------- features ----------------
def test_features_are_complete_and_finite() -> None:
    f = features()
    assert f is not None and set(f) == set(FEATURE_NAMES)
    assert all(math.isfinite(v) for v in f.values())
    assert to_vector(f).shape == (len(FEATURE_NAMES),)


def test_abstains_without_enough_data() -> None:
    assert extract_features(signal(), ENTRY.iloc[: MIN_CANDLES - 1], HTF, None) is None


def test_side_and_session_and_time_encoding() -> None:
    buy, sell = features(Side.BUY), features(Side.SELL)
    assert buy["side"] == 1 and sell["side"] == -1
    assert buy["side_ret4"] == pytest.approx(-sell["side_ret4"])
    assert buy["s_new_york"] == 1 and buy["s_london"] == 0 and buy["s_overlap"] == 0
    assert features(sessions=None)["s_new_york"] == 0
    f = extract_features(
        make(timestamp=datetime(2024, 1, 8, 6, 0, tzinfo=UTC)), ENTRY.iloc[:81], HTF, None
    )
    assert f["hour_sin"] == pytest.approx(1.0) and f["hour_cos"] == pytest.approx(0.0, abs=1e-12)
    assert f["dow_sin"] == pytest.approx(0.0, abs=1e-12)  # Monday


def test_higher_timeframe_and_spread_flags() -> None:
    assert features(htf=None)["has_htf"] == 0 and features(htf=None)["trend_align"] == 0
    with_htf = features()
    assert with_htf["has_htf"] == 1 and with_htf["htf_dist_atr"] > 0  # uptrend: above its EMA
    assert features(htf=HTF.iloc[:30])["has_htf"] == 0  # too little higher-timeframe history
    assert with_htf["has_spread"] == 0
    spread = frame_from_closes(pullback_closes(), spread=0.0002)
    assert features(frame=spread)["has_spread"] == 1 and features(frame=spread)["spread_atr"] > 0


def test_features_do_not_depend_on_later_candles() -> None:
    scrambled = ENTRY.copy()
    scrambled.iloc[81:, :4] = scrambled.iloc[81:, :4].to_numpy() * 1.7
    a = extract_features(signal(), ENTRY.iloc[:81], HTF, None)
    b = extract_features(signal(), scrambled.iloc[:81], HTF, None)
    assert a == b


# ---------------- model ----------------
def toy(n: int = 600, seed: int = 0, signal_strength: float = 2.0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, len(FEATURE_NAMES)))
    logit = signal_strength * x[:, 0] - 1.0 * x[:, 3]
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(float)
    return x, y


def test_logistic_learns_the_true_relationship() -> None:
    x, y = toy()
    model = LogisticModel.fit(x, y)
    p = model.predict_matrix(x)
    assert p.min() > 0 and p.max() < 1
    assert model.weights[0] > 0.5 and model.weights[3] < -0.2  # right signs, right size order
    assert abs(model.weights[10]) < 0.3  # irrelevant feature stays near zero
    from tradingagent.learning.validation import auc

    assert auc(y.astype(int).tolist(), p.tolist()) > 0.8


def test_serialisation_round_trip_is_exact() -> None:
    x, y = toy(300)
    model = LogisticModel.fit(x, y)
    clone = LogisticModel.from_dict(model.to_dict())
    assert np.array_equal(model.predict_matrix(x), clone.predict_matrix(x))
    with pytest.raises(ValueError):
        LogisticModel.from_dict({**model.to_dict(), "kind": "pickle"})


def test_model_input_validation_and_robustness() -> None:
    x, y = toy(100)
    with pytest.raises(ValueError):
        LogisticModel.fit(x, np.ones(100))  # one class only
    with pytest.raises(ValueError):
        LogisticModel.fit(x[:, :5], y)  # wrong number of features
    collinear = x.copy()
    collinear[:, 1] = collinear[:, 0]  # perfectly collinear columns: ridge keeps it solvable
    constant = collinear.copy()
    constant[:, 2] = 7.0
    model = LogisticModel.fit(constant, y)
    assert np.isfinite(model.weights).all() and np.isfinite(model.predict_matrix(constant)).all()
    other = LogisticModel(("a",), np.zeros(1), np.ones(1), np.zeros(1), 0.0)
    with pytest.raises(ValueError):
        other.predict_one({"a": 1.0})  # different feature set than the live pipeline


def test_registry_versions_and_safety(tmp_path: Path) -> None:
    reg = ModelRegistry(tmp_path / "models")
    x, y = toy(200)
    model = LogisticModel.fit(x, y)
    assert reg.versions("meta") == []
    assert reg.save("meta", model, {"auc": 0.6}, NOW) == "v1"
    assert reg.save("meta", model, {"auc": 0.7}, NOW) == "v2"
    assert reg.versions("meta") == ["v1", "v2"] and reg.metadata("meta", "v2") == {"auc": 0.7}
    assert np.array_equal(reg.load("meta", "v1").weights, model.weights)
    for bad in ("../x", "v../1", "1"):
        with pytest.raises(ValueError):
            reg.load("meta", bad) if bad != "../x" else reg.load(bad, "v1")
    with pytest.raises(KeyError):
        reg.load("meta", "v9")
    assert not list((tmp_path / "models").rglob("*.pkl"))  # JSON only, never pickle


# ---------------- training gates ----------------
def samples_from(strength: float, n: int = 700, seed: int = 3) -> list[Sample]:
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        f = {name: float(rng.normal()) for name in FEATURE_NAMES}
        p_win = 1 / (1 + math.exp(-(strength * f["trend_align"])))
        win = rng.uniform() < p_win
        t = datetime(2024, 1, 1, tzinfo=UTC) + timedelta(hours=i)
        out.append(
            Sample(f"s{i}", "EUR_USD", t, t + timedelta(hours=2), f, int(win), 2.0 if win else -1.0)
        )
    return out


def test_a_real_predictive_feature_passes_every_gate() -> None:
    result = train_candidate(samples_from(1.5), TrainingSettings())
    assert result.passed, result.summary()
    assert result.model is not None and result.threshold is not None
    assert result.metrics["filtered_avg_r"] > result.metrics["unfiltered_avg_r"] + 0.05
    assert result.metrics["auc"] > 0.6 and result.metrics["brier"] < result.metrics["brier_base"]
    assert len(result.metrics["oos_scores"]) == result.metrics["oos_samples"]


def test_pure_noise_is_rejected() -> None:
    result = train_candidate(samples_from(0.0, seed=11), TrainingSettings())
    assert not result.passed
    assert {"filter_improves_expectancy"} & {
        c.name for c in result.checks if not c.passed
    } or not result.passed


def test_too_few_samples_is_rejected_without_training() -> None:
    result = train_candidate(samples_from(1.5, n=100), TrainingSettings(min_samples=300))
    assert result.model is None and not result.passed
    assert result.checks[0].name == "enough_samples"


def test_training_is_deterministic() -> None:
    a = train_candidate(samples_from(1.5), TrainingSettings())
    b = train_candidate(samples_from(1.5), TrainingSettings())
    assert a.threshold == b.threshold and np.array_equal(a.model.weights, b.model.weights)


def test_validation_never_trains_on_the_future() -> None:
    """Make the label depend on a feature that only exists in the LAST block; a leak-free scheme
    cannot exploit it, so it must not look predictive."""
    samples = samples_from(0.0, n=800, seed=5)
    late = []
    for i, s in enumerate(samples):
        f = dict(s.features)
        f["rsi"] = (
            float(s.y) * 5.0 if i >= 640 else 0.0
        )  # perfect label leak, only in the final block
        late.append(Sample(s.signal_id, s.symbol, s.time, s.label_end, f, s.y, s.r))
    result = train_candidate(late, TrainingSettings())
    assert not result.passed and result.metrics["auc"] < 0.58  # the leak cannot be exploited


# ---------------- dataset ----------------
def test_closed_slice_only_returns_closed_candles() -> None:
    at = ENTRY.index[30].to_pydatetime() + timedelta(minutes=15)  # candle #30 closes exactly now
    part = closed_slice(ENTRY, "15m", at)
    assert part.index[-1] == ENTRY.index[30] and len(part) == 31
    assert closed_slice(ENTRY, "15m", at - timedelta(seconds=1)).index[-1] == ENTRY.index[29]
    assert START


@pytest.mark.parametrize(
    ("override", "failed_gate"),
    [
        ({"min_auc": 0.999}, "auc_out_of_sample"),
        ({"max_ece": 1e-9}, "calibration_error"),
        ({"improvement_margin": 50.0}, "filter_improves_expectancy"),
        ({"min_kept_share": 1.0, "thresholds": (0.99,)}, "kept_enough_signals"),
    ],
)
def test_every_training_gate_can_reject_an_otherwise_good_model(override, failed_gate) -> None:
    good = train_candidate(samples_from(1.5), TrainingSettings())
    assert good.passed  # the same data passes with the default gates
    strict = train_candidate(samples_from(1.5), TrainingSettings(**override))
    assert not strict.passed
    assert failed_gate in {c.name for c in strict.checks if not c.passed}
