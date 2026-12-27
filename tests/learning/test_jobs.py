from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from tests.learning.test_ml import samples_from
from tests.learning.test_tuner import result_from_edge
from tests.unit.strategy_data import frame_from_closes, pullback_closes, uptrend_htf
from tests.unit.test_models import make
from tradingagent.adapters.clock import FakeClock
from tradingagent.adapters.data.history import save_candles
from tradingagent.adapters.data.synthetic import generate_m1
from tradingagent.adapters.notify.console import RecordingNotifier
from tradingagent.adapters.storage.candle_archive import CandleArchive
from tradingagent.adapters.storage.memory_store import InMemoryStore
from tradingagent.config.loader import load_config
from tradingagent.domain.errors import ConfigError
from tradingagent.domain.models import Outcome, SignalStatus
from tradingagent.fx.pips import default_spec
from tradingagent.learning.config import (
    HistorySource,
    LearningConfig,
    MlConfig,
    TunerConfig,
    load_learning_config,
)
from tradingagent.learning.jobs import LearningContext, load_frames, run_learning_cycle
from tradingagent.learning.model import LogisticModel
from tradingagent.learning.model_review import check_health, review_shadow
from tradingagent.learning.overrides import OverrideStore
from tradingagent.learning.proposals import PENDING, ProposalStore, approve
from tradingagent.learning.registry import ModelRegistry

REAL_CONFIG = Path(__file__).resolve().parents[2] / "config"
NOW = datetime(2024, 4, 1, 12, 0, tzinfo=UTC)
T0 = datetime(2024, 1, 1, tzinfo=UTC)
STRATEGY = "trend_pullback"


def alternating(mean: float, n: int) -> list[float]:
    return [mean + (1.0 if i % 2 else -1.0) for i in range(n)]


def add_trades(
    store: InMemoryStore,
    rs: list[float],
    *,
    strategy=STRATEGY,
    symbol="EUR_USD",
    start: datetime = T0,
    scores: list[float] | None = None,
    model_version=None,
) -> None:
    for i, r in enumerate(rs):
        t = start + timedelta(hours=i)
        extra = {}
        if scores is not None:
            extra = {"confidence": scores[i], "model_version": model_version}
        sig = make(timestamp=t, strategy=strategy, symbol=symbol, **extra)
        store.save_signal(sig)
        result = SignalStatus.TP_HIT if r > 0 else SignalStatus.SL_HIT
        store.save_outcome(Outcome(sig.id, t + timedelta(minutes=30), result, r, 2))


def make_ctx(tmp_path: Path, *, learning: LearningConfig | None = None, **hooks) -> LearningContext:
    config = load_config(REAL_CONFIG)
    config.strategies[STRATEGY].enabled = True
    config.strategies[STRATEGY].mode = "live"
    return LearningContext(
        config=config,
        learning=learning or LearningConfig(),
        store=InMemoryStore(),
        overrides=OverrideStore(tmp_path / "o.json"),
        proposals=ProposalStore(tmp_path / "p"),
        registry=ModelRegistry(tmp_path / "m"),
        notifier=RecordingNotifier(),
        now=NOW,
        config_dir=REAL_CONFIG,
        log_path=tmp_path / "learning_log.jsonl",
        **hooks,
    )


def lines(report) -> str:
    return "\n".join(report.lines)


# ---------------------------------------------------------------- skip_daily (weekly L2/L3 phase)


def test_skip_daily_runs_tuning_and_ml_only(tmp_path: Path) -> None:
    """skip_daily=True omits the L1 steps; tuning and ML still run (or report not-ready)."""
    ctx = make_ctx(tmp_path, learning=LearningConfig(tuner=TUNER))
    report = run_learning_cycle(ctx, skip_daily=True, skip_ml=True)
    text = lines(report)
    assert "Analytics:" not in text  # no L1 step in the weekly phase
    assert "Tuning trend_pullback: no history yet" in text  # tuning step still ran

    # The daily path (default flags) still produces an Analytics line.
    daily_report = run_learning_cycle(
        make_ctx(tmp_path, learning=LearningConfig(tuner=TUNER)), skip_ml=True
    )
    assert any(line.startswith("Analytics:") for line in daily_report.lines)


def test_default_flags_unchanged(tmp_path: Path) -> None:
    """With all flags at their defaults the cycle still runs the full L1 stack."""
    ctx = make_ctx(tmp_path, learning=LearningConfig(tuner=TUNER))
    report = run_learning_cycle(ctx)  # skip_daily/skip_tuning/skip_ml all False
    assert any(line.startswith("Analytics:") for line in report.lines)
    assert "Tuning trend_pullback: no history yet" in lines(report)


# ---------------------------------------------------------------- analytics
def test_cycle_demotes_a_significantly_losing_strategy(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    add_trades(ctx.store, alternating(-0.5, 130))
    report = run_learning_cycle(ctx, skip_tuning=True, skip_ml=True)
    assert STRATEGY in ctx.overrides.demoted() and "DEMOTE" in lines(report)
    assert "Learning report" in ctx.notifier.admin_messages[0] and ctx.log_path.read_text()


def test_cycle_leaves_a_healthy_strategy_alone(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    add_trades(ctx.store, alternating(0.3, 130))
    report = run_learning_cycle(ctx, skip_tuning=True, skip_ml=True)
    assert ctx.overrides.demoted() == {} and "no action needed" in lines(report)


def test_advice_only_mode_changes_nothing(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path, learning=LearningConfig(auto_apply_restrictions=False))
    add_trades(ctx.store, alternating(-0.5, 130))
    report = run_learning_cycle(ctx, skip_tuning=True, skip_ml=True)
    assert ctx.overrides.demoted() == {} and "advice only" in lines(report)


# ---------------------------------------------------------------- tuning
def frames_loader(symbol, entry_tf, htf):
    frames = {(symbol, entry_tf): frame_from_closes(pullback_closes())}
    if htf:
        frames[(symbol, htf)] = uptrend_htf()
    return frames


def fake_evaluator_factory(edge_fn, n=150):
    def factory(frames, name, params, split):
        def evaluate(p, window, cost=1.0):
            edge = edge_fn(p["rsi_pullback_level"], window) - 0.05 * (cost - 1.0)
            return result_from_edge(edge, n if window == "train" else 90)

        return evaluate

    return factory


TUNER = TunerConfig(bounds={"trend_pullback": {"rsi_pullback_level": (35.0, 45.0)}}, max_trials=30)


def broad_edge(x: float, window: str) -> float:
    return 0.5 - 0.02 * abs(x - 36) - 0.1  # a broad real optimum near 36; default 40 is weaker


def test_tuning_creates_a_proposal_that_needs_approval(tmp_path: Path) -> None:
    ctx = make_ctx(
        tmp_path,
        learning=LearningConfig(tuner=TUNER),
        frames_loader=frames_loader,
        evaluator_factory=fake_evaluator_factory(broad_edge),
    )
    report = run_learning_cycle(ctx, skip_ml=True)
    (proposal,) = ctx.proposals.items(PENDING)
    assert (
        proposal.kind == "params" and proposal.strategy == STRATEGY and "PROPOSAL" in lines(report)
    )
    assert ctx.overrides.get_params(STRATEGY) == {}  # nothing changed without approval
    assert len(proposal.evidence) == 7 and all(e["passed"] for e in proposal.evidence)
    again = run_learning_cycle(ctx, skip_ml=True)  # a waiting proposal blocks duplicates
    assert len(ctx.proposals.items(PENDING)) == 1 and "already waiting" in lines(again)
    approve(proposal.id, ctx.proposals, ctx.overrides)
    tuned = ctx.overrides.get_params(STRATEGY)["rsi_pullback_level"]
    assert 35 <= tuned <= 45 and abs(tuned - 36) < 2


def test_tuning_without_an_edge_proposes_nothing(tmp_path: Path) -> None:
    ctx = make_ctx(
        tmp_path,
        learning=LearningConfig(tuner=TUNER),
        frames_loader=frames_loader,
        evaluator_factory=fake_evaluator_factory(lambda x, w: -0.1),
    )
    report = run_learning_cycle(ctx, skip_ml=True)
    assert ctx.proposals.items() == [] and "no change" in lines(report)


def test_tuning_waits_for_history(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path, learning=LearningConfig(tuner=TUNER), frames_loader=lambda *a: None)
    assert "no history yet" in lines(run_learning_cycle(ctx, skip_ml=True))


# ---------------------------------------------------------------- ML training
def test_ml_candidate_that_passes_starts_in_shadow_only(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path, samples_loader=lambda sym, name: samples_from(1.5))
    report = run_learning_cycle(ctx, skip_tuning=True)
    pointer = ctx.overrides.model()
    assert pointer and pointer["mode"] == "shadow" and pointer["strategy"] == STRATEGY
    assert pointer["name"] == "meta_trend_pullback" and "SHADOW" in lines(report)
    assert ctx.registry.versions("meta_trend_pullback") == ["v1"]
    # a second candidate never replaces a running model on its own
    run_learning_cycle(ctx, skip_tuning=True)
    assert ctx.overrides.model()["version"] == "v1" and ctx.registry.versions(
        "meta_trend_pullback"
    ) == ["v1", "v2"]


def test_ml_candidate_that_fails_is_registered_but_not_used(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path, samples_loader=lambda sym, name: samples_from(0.0, seed=11))
    report = run_learning_cycle(ctx, skip_tuning=True)
    assert ctx.overrides.model() is None and "REJECTED" in lines(report)


def test_ml_pools_samples_across_all_forex_symbols(tmp_path: Path) -> None:
    """ML must pool training samples across ALL forex symbols, not just tune_symbol,
    so a single thin archive can no longer starve ML of the >=300-sample gate."""
    calls: list[str] = []

    def loader(sym: str, name: str) -> list:
        calls.append(sym)
        return samples_from(1.5, n=80)

    ctx = make_ctx(
        tmp_path,
        learning=LearningConfig(tune_symbol="EUR_USD"),
        samples_loader=loader,
    )
    report = run_learning_cycle(ctx, skip_tuning=True)
    text = lines(report)
    # every forex symbol got sampled (pooling), not only EUR_USD
    assert set(calls) == set(ctx.config.symbols.forex.symbols)
    # pooled count = 80 * 17 = 1360 >= 300 -> training ran, not "enough_samples"
    assert "enough_samples" not in text
    assert ctx.registry.versions("meta_trend_pullback") == ["v1"]


def test_ml_waits_for_enough_data(tmp_path: Path) -> None:
    """With tune_symbol set but pooling every symbol, too few total samples still gates out."""

    def loader(sym: str, name: str) -> list:
        return samples_from(1.5, n=5)  # 5 x 17 x 3 = 255 < 300 pooled samples

    ctx = make_ctx(
        tmp_path,
        learning=LearningConfig(tune_symbol="EUR_USD"),
        samples_loader=loader,
    )
    assert "enough_samples" in lines(run_learning_cycle(ctx, skip_tuning=True))
    assert ctx.registry.versions("meta_trend_pullback") == []
    empty = make_ctx(tmp_path / "e", samples_loader=lambda sym, name: [])
    assert "no training data" in lines(run_learning_cycle(empty, skip_tuning=True))


def test_ml_can_be_disabled(tmp_path: Path) -> None:
    ctx = make_ctx(
        tmp_path,
        learning=LearningConfig(ml=MlConfig(enabled=False)),
        samples_loader=lambda sym, name: samples_from(1.5),
    )
    run_learning_cycle(ctx, skip_tuning=True)
    assert ctx.overrides.model() is None


# ---------------------------------------------------------------- shadow review and health
REF = "meta_trend_pullback@v1"


def shadow_ctx(tmp_path: Path, since_days_ago: int, good_filter: bool = True) -> LearningContext:
    ctx = make_ctx(tmp_path)
    since = NOW - timedelta(days=since_days_ago)
    ctx.overrides.set_model("meta_trend_pullback", "v1", "shadow", 0.5, at=since, strategy=STRATEGY)
    # high scores win often, low scores lose: the filter would have helped
    rs, scores = [], []
    for i in range(160):
        high = i % 2 == 0
        scores.append(0.8 if high else 0.2)
        rs.append((2.0 if i % 5 else -1.0) if high else (-1.0 if i % 5 else 2.0))
    if not good_filter:
        scores = scores[::-1]
    add_trades(ctx.store, rs, start=since + timedelta(hours=1), scores=scores, model_version=REF)
    return ctx


def test_a_shadow_model_that_proved_itself_becomes_a_proposal(tmp_path: Path) -> None:
    ctx = shadow_ctx(tmp_path, since_days_ago=40)
    registry_model = LogisticModel.from_dict(
        {"kind": "logistic", "names": [], "mean": [], "scale": [], "weights": [], "bias": 0.0}
    )
    ctx.registry.save("meta_trend_pullback", registry_model, {"oos_scores": [0.8, 0.2] * 50}, NOW)
    report = run_learning_cycle(ctx, skip_tuning=True, skip_ml=True)
    (proposal,) = ctx.proposals.items(PENDING)
    assert proposal.kind == "model_activation" and proposal.payload["version"] == "v1"
    assert ctx.overrides.model()["mode"] == "shadow"  # still shadow until approved
    approve(proposal.id, ctx.proposals, ctx.overrides)
    assert ctx.overrides.model()["mode"] == "active" and "PROPOSAL" in lines(report)


def test_a_young_or_useless_shadow_model_is_not_proposed(tmp_path: Path) -> None:
    young = shadow_ctx(tmp_path / "a", since_days_ago=5)
    assert "not ready" in lines(run_learning_cycle(young, skip_tuning=True, skip_ml=True))
    useless = shadow_ctx(tmp_path / "b", since_days_ago=40, good_filter=False)
    run_learning_cycle(useless, skip_tuning=True, skip_ml=True)
    assert useless.proposals.items() == []


def tiny_model() -> LogisticModel:
    return LogisticModel.from_dict(
        {"kind": "logistic", "names": [], "mean": [], "scale": [], "weights": [], "bias": 0.0}
    )


def test_a_drifted_model_is_switched_off_automatically(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    ctx.overrides.set_model("meta_trend_pullback", "v1", "active", 0.5, at=T0, strategy=STRATEGY)
    ctx.registry.save(
        "meta_trend_pullback", tiny_model(), {"oos_scores": [i / 100 for i in range(100)]}, NOW
    )
    add_trades(ctx.store, alternating(0.3, 80), scores=[0.99] * 80, model_version=REF)  # shifted
    report = run_learning_cycle(ctx, skip_tuning=True, skip_ml=True)
    assert ctx.overrides.model() is None and "SWITCHED OFF" in lines(report)


def test_a_stable_model_stays_on(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    ctx.overrides.set_model("meta_trend_pullback", "v1", "active", 0.5, at=T0, strategy=STRATEGY)
    train = [(i % 100) / 100 for i in range(200)]
    ctx.registry.save("meta_trend_pullback", tiny_model(), {"oos_scores": train}, NOW)
    rs = [(2.0 if (i % 100) >= 40 else -1.0) for i in range(200)]  # higher score -> more wins
    add_trades(ctx.store, rs, scores=train, model_version=REF)
    report = run_learning_cycle(ctx, skip_tuning=True, skip_ml=True)
    assert ctx.overrides.model() is not None and "healthy" in lines(report)


# ---------------------------------------------------------------- robustness / plumbing
def test_one_failing_step_does_not_block_the_others(tmp_path: Path) -> None:
    def boom(*a):
        raise RuntimeError("evaluator crashed")

    ctx = make_ctx(
        tmp_path,
        learning=LearningConfig(tuner=TUNER),
        frames_loader=frames_loader,
        evaluator_factory=boom,
    )
    add_trades(ctx.store, alternating(-0.5, 130))
    report = run_learning_cycle(ctx, skip_ml=True)
    assert "Step 'tuning' failed" in lines(report) and STRATEGY in ctx.overrides.demoted()


def test_old_proposals_expire(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    old = ctx.proposals.create(
        "params", STRATEGY, {"params": {}}, [], "old", NOW - timedelta(days=30)
    )
    report = run_learning_cycle(ctx, skip_tuning=True, skip_ml=True)
    assert old.id in lines(report) and ctx.proposals.items(PENDING) == []


def test_a_broken_notifier_does_not_break_the_cycle(tmp_path: Path) -> None:
    class Broken(RecordingNotifier):
        def send_admin(self, message: str) -> None:
            raise OSError("telegram down")

    ctx = make_ctx(tmp_path)
    ctx.notifier = Broken()
    assert run_learning_cycle(ctx, skip_tuning=True, skip_ml=True).lines


def test_frames_come_from_the_archive_then_from_history(tmp_path: Path) -> None:
    spec = default_spec("EUR_USD")
    from tradingagent.adapters.data.history import add_synthetic_spread, resample_ohlc

    m1 = generate_m1(spec, start=datetime(2024, 1, 1, tzinfo=UTC), days=6, seed=2)
    learning = LearningConfig(min_archive_days=2)
    ctx = make_ctx(tmp_path, learning=learning)
    assert load_frames(ctx, "EUR_USD", "15m", "1h") is None  # nothing available yet
    csv = tmp_path / "eurusd.csv"
    save_candles(m1, csv)
    ctx.learning = LearningConfig(
        min_archive_days=2, history={"EUR_USD": HistorySource(path=str(csv))}
    )
    frames = load_frames(ctx, "EUR_USD", "15m", "1h")
    assert frames is not None and "bid_close" in frames[("EUR_USD", "15m")].columns
    archive = CandleArchive(tmp_path / "arch")
    entry = add_synthetic_spread(resample_ohlc(m1, "15m"), spec, 1.0)
    archive.add("EUR_USD", "15m", entry)
    archive.add("EUR_USD", "1h", add_synthetic_spread(resample_ohlc(m1, "1h"), spec, 1.0))
    ctx.archive = archive
    from_archive = load_frames(ctx, "EUR_USD", "15m", "1h")
    assert from_archive is not None and len(from_archive[("EUR_USD", "15m")]) == len(entry)
    ctx.learning = LearningConfig(min_archive_days=30)  # archive too short -> falls back
    assert load_frames(ctx, "EUR_USD", "15m", "1h") is None


def test_learning_config_loading(tmp_path: Path) -> None:
    assert load_learning_config(tmp_path).min_trades_per_segment == 100  # defaults without a file
    (tmp_path / "learning.yaml").write_text(
        "min_trades_per_segment: 150\ntuner:\n  bounds:\n    trend_pullback:\n"
        "      rsi_pullback_level: [36, 44]\n"
    )
    cfg = load_learning_config(tmp_path)
    assert cfg.min_trades_per_segment == 150
    assert cfg.tuner.bounds["trend_pullback"]["rsi_pullback_level"] == (36.0, 44.0)
    for bad in ("mystery: 1\n", "alpha: 5\n", "tuner: [1]\n", "min_trades_per_segment: 5\n"):
        (tmp_path / "learning.yaml").write_text(bad)
        with pytest.raises(ConfigError):
            load_learning_config(tmp_path)
    assert FakeClock  # imported for symmetry with other test modules


def test_the_shipped_learning_yaml_is_valid() -> None:
    cfg = load_learning_config(REAL_CONFIG)
    assert cfg.enabled and "trend_pullback" in cfg.tuner.bounds


# ---------------------------------------------------------------- reviews (pure functions)
def test_review_shadow_requires_every_gate() -> None:
    store = InMemoryStore()
    add_trades(
        store,
        [2.0 if i % 2 == 0 else -1.0 for i in range(120)],
        scores=[0.8 if i % 2 == 0 else 0.2 for i in range(120)],
        model_version=REF,
        start=T0 + timedelta(days=1),
    )
    args = dict(
        model_ref=REF,
        threshold=0.5,
        since=T0,
        now=T0 + timedelta(days=40),
        min_days=28,
        min_signals=100,
        margin=0.05,
        min_kept_share=0.3,
    )
    ok = review_shadow(store.all_signals(), store.get_outcomes(), **args)
    assert ok.ok and ok.summary()
    assert not review_shadow(
        store.all_signals(), store.get_outcomes(), **{**args, "min_days": 60}
    ).ok
    assert not review_shadow(
        store.all_signals(), store.get_outcomes(), **{**args, "min_signals": 500}
    ).ok
    assert not review_shadow(
        store.all_signals(), store.get_outcomes(), **{**args, "model_ref": "other@v1"}
    ).ok
    assert not review_shadow([], [], **args).ok


def test_check_health_waits_for_enough_data() -> None:
    store = InMemoryStore()
    add_trades(store, alternating(0.3, 10), scores=[0.9] * 10, model_version=REF)
    assert check_health(
        store.all_signals(), store.get_outcomes(), model_ref=REF, train_scores=[0.1] * 50
    ).ok


# ---------------------------------------------------------------- real (non-faked) paths
def real_frames(symbol: str, entry_tf: str, htf: str | None, days: int = 14):
    from tradingagent.backtest.engine import prepare_frames

    m1 = generate_m1(
        default_spec(symbol), start=datetime(2024, 1, 1, tzinfo=UTC), days=days, seed=1
    )
    return prepare_frames(m1, symbol, entry_tf, htf, 1.0)


def ema_adx_ctx(tmp_path: Path, **learning_kwargs) -> LearningContext:
    config = load_config(REAL_CONFIG)
    config.strategies["ema_adx"] = config.strategies[STRATEGY].model_copy(
        update={"enabled": True, "mode": "live", "params": {"adx_min": 0.0}, "sessions": []}
    )
    config.strategies[STRATEGY].enabled = False
    learning = LearningConfig(
        tune_symbol="EUR_USD",
        tuner=TunerConfig(
            bounds={"ema_adx": {"sl_atr_mult": (1.2, 2.0)}}, max_trials=5, min_trades=10
        ),
        **learning_kwargs,
    )
    ctx = make_ctx(
        tmp_path, learning=learning, frames_loader=lambda s, tf, h: real_frames(s, tf, h)
    )
    ctx.config = config
    return ctx


def test_the_real_tuning_path_runs_a_backtest_per_trial(tmp_path: Path) -> None:
    ctx = ema_adx_ctx(tmp_path)
    report = run_learning_cycle(ctx, skip_ml=True)
    text = lines(report)
    assert "Tuning ema_adx" in text or "PROPOSAL" in text  # decided from real replays
    assert "failed" not in text


def test_the_real_ml_path_builds_samples_from_a_backtest(tmp_path: Path) -> None:
    ctx = ema_adx_ctx(tmp_path, ml=MlConfig(strategy="ema_adx", min_samples=100))
    report = run_learning_cycle(ctx, skip_tuning=True)
    text = lines(report)
    assert "failed" not in text
    assert "ML filter" in text  # too few real samples on 14 days: reported, nothing deployed
    assert ctx.overrides.model() is None


# ---------------------------------------------------------------- live predictor
def test_meta_label_predictor_scores_in_context_and_abstains_for_other_strategies() -> None:
    import numpy as np

    from tests.unit.strategy_data import START, uptrend_htf
    from tradingagent.learning.features import FEATURE_NAMES
    from tradingagent.learning.predictor import MetaLabelPredictor
    from tradingagent.pipeline.predictors import PredictionContext

    n = len(FEATURE_NAMES)
    model = LogisticModel(FEATURE_NAMES, np.zeros(n), np.ones(n), np.zeros(n), 0.0)  # always 0.5
    entry = frame_from_closes(pullback_closes()).iloc[:81]
    sig = make(timestamp=START + timedelta(minutes=15 * 81), strategy=STRATEGY)
    ctx = PredictionContext(entry, uptrend_htf(), frozenset({"new_york"}))
    predictor = MetaLabelPredictor(model, "meta", "v1", strategy=STRATEGY)
    assert predictor.score_with_context(sig, ctx) == pytest.approx(0.5)
    other = make(timestamp=sig.timestamp, strategy="ema_adx")
    assert predictor.score_with_context(other, ctx) is None  # trained for another strategy
    assert predictor.score_with_context(sig, PredictionContext(entry.iloc[:10], None, None)) is None
    with pytest.raises(NotImplementedError):
        predictor.score(sig)


def calibrated_live_signals(n: int = 300):
    """Scores spread over 0.5-1.0 whose outcomes match them (well calibrated, so Brier is fine)."""
    store = InMemoryStore()
    scores = [0.5 + 0.5 * ((i * 37 % 100) / 100) for i in range(n)]
    rs = [2.0 if ((i * 53 % 100) / 100) < s else -1.0 for i, s in enumerate(scores)]
    add_trades(store, rs, scores=scores, model_version=REF)
    return store, scores


def test_score_drift_alone_switches_a_model_off() -> None:
    store, scores = calibrated_live_signals()
    drifted = check_health(
        store.all_signals(),
        store.get_outcomes(),
        model_ref=REF,
        train_scores=[0.5 * ((i * 11 % 100) / 100) for i in range(200)],  # trained on low scores
    )
    failed = {c.name for c in drifted.checks if not c.passed}
    assert not drifted.ok and failed == {"score_drift_psi"}  # calibration itself is still fine
    stable = check_health(
        store.all_signals(), store.get_outcomes(), model_ref=REF, train_scores=scores
    )
    assert stable.ok


def test_lost_skill_alone_switches_a_model_off() -> None:
    store = InMemoryStore()
    scores = [0.5 + 0.5 * ((i * 37 % 100) / 100) for i in range(300)]
    rs = [2.0 if ((i * 53 % 100) / 100) >= s else -1.0 for i, s in enumerate(scores)]  # inverted
    add_trades(store, rs, scores=scores, model_version=REF)
    review = check_health(
        store.all_signals(), store.get_outcomes(), model_ref=REF, train_scores=scores
    )
    assert not review.ok and {c.name for c in review.checks if not c.passed} == {
        "live_brier_vs_base"
    }
