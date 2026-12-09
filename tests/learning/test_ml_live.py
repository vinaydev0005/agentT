"""The ML filter inside the live pipeline: parity with training, shadow vs active, safe fallback."""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from tests.conftest import Env
from tradingagent.adapters.clock import FakeClock
from tradingagent.adapters.data.replay_provider import ReplayProvider
from tradingagent.adapters.data.synthetic import generate_m1
from tradingagent.adapters.notify.console import RecordingNotifier
from tradingagent.adapters.storage.memory_store import InMemoryStore
from tradingagent.backtest.engine import prepare_frames
from tradingagent.backtest.runner import run_replay
from tradingagent.domain.events import ComponentError, SignalRejected
from tradingagent.fx.calendar import FxCalendar
from tradingagent.fx.pips import default_spec
from tradingagent.guards.kill_switch import KillSwitch
from tradingagent.learning.dataset import build_samples
from tradingagent.learning.features import extract_features
from tradingagent.learning.model import LogisticModel
from tradingagent.learning.overrides import OverrideStore
from tradingagent.learning.predictor import ModelManager
from tradingagent.learning.registry import ModelRegistry
from tradingagent.pipeline.orchestrator import ActiveStrategy, Deps
from tradingagent.pipeline.predictors import PredictionContext, PredictorChain
from tradingagent.risk.chain import RiskChain
from tradingagent.selftest.golden import GOLDEN_SYMBOL, GOLDEN_TIMEFRAME
from tradingagent.strategies.ema_adx import EmaAdx

NOW = datetime(2024, 3, 1, tzinfo=UTC)


class Scorer:
    """Scores by entry-price parity: deterministic, roughly half high / half low."""

    name, version = "fake", "v1"

    def __init__(self, low: float = 0.1, high: float = 0.9) -> None:
        self.low, self.high, self.calls = low, high, 0

    def score(self, signal):
        raise NotImplementedError

    def score_with_context(self, signal, ctx: PredictionContext):
        self.calls += 1
        return self.high if int(round(signal.entry * 1e5)) % 2 == 0 else self.low


def stored_confidences(env: Env) -> list[float | None]:
    return [s.confidence for s in env.store.all_signals()]


def run(env: Env) -> None:
    run_replay(env.deps, env.clock, env.provider, GOLDEN_SYMBOL, GOLDEN_TIMEFRAME)


def test_shadow_model_scores_but_never_vetoes(env: Env, tmp_path: Path) -> None:
    overrides = OverrideStore(tmp_path / "o.json")
    overrides.set_model("fake", "v1", "shadow", 0.5)
    env.deps.overrides, env.deps.predictors = overrides, PredictorChain([Scorer()])
    run(env)
    confs = stored_confidences(env)
    assert confs and None not in confs and {0.1, 0.9} == set(confs)  # low scores were NOT vetoed
    assert all(s.model_version == "fake@v1" for s in env.store.all_signals())
    assert not any(
        isinstance(e, SignalRejected) and e.rule == "ml_filter" for e in env.store.events
    )


def test_active_model_vetoes_low_scores(env: Env, tmp_path: Path) -> None:
    overrides = OverrideStore(tmp_path / "o.json")
    overrides.set_model("fake", "v1", "active", 0.5)
    env.deps.overrides, env.deps.predictors = overrides, PredictorChain([Scorer()])
    run(env)
    confs = stored_confidences(env)
    assert confs and min(confs) >= 0.5  # only high scorers survive
    vetoes = [
        e for e in env.store.events if isinstance(e, SignalRejected) and e.rule == "ml_filter"
    ]
    assert vetoes and "scored 0.10 < 0.50" in vetoes[0].reason


def test_model_that_abstains_or_is_absent_falls_back_to_plain_rules(
    env: Env, tmp_path: Path
) -> None:
    baseline = Env(env.candles)
    run(baseline)
    overrides = OverrideStore(tmp_path / "o.json")
    overrides.set_model("fake", "v1", "active", 0.99)  # a model is "active" but produces no score

    class Abstainer(Scorer):
        def score_with_context(self, signal, ctx):
            return None

    env.deps.overrides, env.deps.predictors = overrides, PredictorChain([Abstainer()])
    run(env)
    assert len(env.store.all_signals()) == len(baseline.store.all_signals())
    env2 = Env(env.candles)
    env2.deps.overrides = overrides  # active pointer but no predictor loaded at all
    run(env2)
    assert len(env2.store.all_signals()) == len(baseline.store.all_signals())


def test_a_crashing_model_never_stops_the_agent(env: Env, tmp_path: Path) -> None:
    class Boom(Scorer):
        def score_with_context(self, signal, ctx):
            raise RuntimeError("model exploded")

    overrides = OverrideStore(tmp_path / "o.json")
    overrides.set_model("fake", "v1", "active", 0.5)
    env.deps.overrides, env.deps.predictors = overrides, PredictorChain([Boom()])
    run(env)
    assert env.store.all_signals()  # plain rules carried on
    assert any(
        isinstance(e, ComponentError) and e.component == "predictor" for e in env.store.events
    )


def test_chain_without_context_skips_context_models() -> None:
    from tests.unit.test_models import make

    assert PredictorChain([Scorer()]).apply(make()).confidence is None


# ---------------- model manager (hot reload) ----------------
def toy_model(bias: float) -> LogisticModel:
    import numpy as np

    from tradingagent.learning.features import FEATURE_NAMES

    n = len(FEATURE_NAMES)
    return LogisticModel(FEATURE_NAMES, np.zeros(n), np.ones(n), np.zeros(n), bias)


def test_manager_follows_the_pointer_and_survives_bad_files(tmp_path: Path) -> None:
    registry = ModelRegistry(tmp_path / "m")
    overrides = OverrideStore(tmp_path / "o.json")
    registry.save("meta", toy_model(0.0), {}, NOW)
    registry.save("meta", toy_model(2.0), {}, NOW)
    manager = ModelManager(overrides, registry)
    assert manager.predictors() == []
    overrides.set_model("meta", "v1", "shadow", 0.5)
    (p1,) = manager.predictors()
    assert (p1.name, p1.version) == ("meta", "v1")
    overrides.set_model("meta", "v2", "shadow", 0.5)
    assert manager.predictors()[0].version == "v2"  # hot reload on pointer change
    overrides.set_model("meta", "v9", "shadow", 0.5)  # points at a missing file
    assert manager.predictors() == [] and "KeyError" in (manager.last_error or "")
    overrides.clear_model()
    assert manager.predictors() == [] and manager.last_error is None


# ---------------- training/serving parity ----------------
class HtfEmaAdx(EmaAdx):
    higher_timeframe = "1h"  # forces the live pipeline to fetch higher-timeframe candles too


def test_live_features_equal_training_features() -> None:
    """The decisive anti-skew test: features captured inside the live pipeline are identical to the
    ones the dataset builder computes for the same signals."""
    spec = default_spec("EUR_USD")
    m1 = generate_m1(spec, start=datetime(2024, 1, 1, tzinfo=UTC), days=16, seed=4)
    frames = prepare_frames(m1, "EUR_USD", "15m", "1h", 1.0)
    strategy = HtfEmaAdx(adx_min=0)
    captured: dict[str, dict[str, float] | None] = {}

    class Spy:
        name, version = "spy", "v0"

        def score(self, signal):
            raise NotImplementedError

        def score_with_context(self, signal, ctx: PredictionContext):
            captured[signal.id] = extract_features(signal, ctx.candles, ctx.htf, ctx.sessions)
            return 0.5

    entry = frames[("EUR_USD", "15m")]
    clock = FakeClock(entry.index[0].to_pydatetime())
    provider = ReplayProvider(frames, clock)
    deps = Deps(
        data=provider,
        clock=clock,
        store=InMemoryStore(),
        notify=RecordingNotifier(),
        strategies=[ActiveStrategy(strategy, mode="shadow")],
        risk=RiskChain(),
        kill_switch=KillSwitch(clock=clock),
        calendar=FxCalendar(),
        predictors=PredictorChain([Spy()]),
        account_equity=100000.0,  # High equity for tests to avoid position sizing limits
        account_currency="USD",
        risk_per_trade_pct=0.5,
    )
    run_replay(deps, clock, provider, "EUR_USD", "15m")
    samples = build_samples(frames, "EUR_USD", "15m", "1h", HtfEmaAdx(adx_min=0), RiskChain())
    assert len(samples) > 5
    htf_used = 0
    for sample in samples:
        live = captured[sample.signal_id]
        assert live is not None
        assert live == pytest.approx(sample.features)
        htf_used += int(sample.features["has_htf"])
    assert htf_used > 0  # the comparison really covered higher-timeframe features
