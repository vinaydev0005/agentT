"""The daily L1 learning cycle runs unattended once per FX trading day in the worker.

The daily trigger fires from the `run_once` code path (worker), reads `learning_log.jsonl` as
its marker store, and runs `run_learning_cycle(skip_tuning=True, skip_ml=True)` — analytics,
health and shadow review only, never tuning and never ML. A failing cycle never aborts the
worker.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from tradingagent.adapters.clock import FakeClock
from tradingagent.adapters.notify.console import RecordingNotifier
from tradingagent.adapters.storage.candle_archive import CandleArchive
from tradingagent.adapters.storage.memory_store import InMemoryStore
from tradingagent.config.loader import load_config
from tradingagent.domain.models import Side, Signal
from tradingagent.engine.learning_schedule import (
    LearningSchedule,
    run_due_learning_cycle,
)
from tradingagent.engine.scheduler import CandleScheduler, run_once
from tradingagent.guards.kill_switch import KillSwitch
from tradingagent.learning.config import LearningConfig
from tradingagent.learning.jobs import LearningContext, load_frames, run_learning_cycle
from tradingagent.learning.overrides import OverrideStore
from tradingagent.learning.proposals import PENDING, ProposalStore
from tradingagent.learning.registry import ModelRegistry
from tradingagent.pipeline.orchestrator import ActiveStrategy, Deps
from tradingagent.risk.chain import RiskChain
from tradingagent.strategies import create_strategy

REAL_CONFIG = Path(__file__).resolve().parents[2] / "config"

# 21:45 UTC is 16:45 New York: still the trading day of 18 Nov (it rolls at 17:00).
BAR = datetime(2024, 11, 18, 21, 45, tzinfo=UTC)
# 12:00 UTC on 19 Nov is 07:00 New York: still a DIFFERENT trading day (Nov 19).
NEXT_DAY = datetime(2024, 11, 19, 12, 0, tzinfo=UTC)


def make_signal(at: datetime, *, mode: str = "shadow") -> Signal:
    return Signal(
        timestamp=at,
        symbol="EUR_USD",
        market="forex",
        timeframe="15m",
        strategy="trend_pullback",
        strategy_version="1.0.0",
        side=Side.BUY,
        entry=1.0935,
        stop_loss=1.0928,
        take_profit=1.0949,
        reason="test",
        mode=mode,
    )


class NoData:
    """The schedule reads stores/logs, never the market."""

    def get_candles(self, *args: object, **kwargs: object) -> None:
        raise AssertionError("the learning schedule must not fetch candles")


def build_deps(tmp_path: Path, clock: FakeClock) -> Deps:
    """A full `Deps` with data dir, stores, proposals, registry under `tmp_path`."""
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    overrides = OverrideStore(data_dir / "overrides.json")
    proposals = ProposalStore(data_dir / "proposals")
    registry = ModelRegistry(data_dir / "models")
    archive = CandleArchive(data_dir / "candles")
    return Deps(
        data=NoData(),
        clock=clock,
        store=InMemoryStore(),
        notify=RecordingNotifier(),
        strategies=[ActiveStrategy(create_strategy("dummy_bullish"), mode="shadow")],
        risk=RiskChain(),
        kill_switch=KillSwitch(),
        calendar=None,
        overrides=overrides,
        archive=archive,
        digest_state=None,
        config=load_config(REAL_CONFIG),
        config_dir=REAL_CONFIG,
        data_dir=data_dir,
        proposals=proposals,
        registry=registry,
    )


def build_ctx(tmp_path: Path, clock: FakeClock) -> LearningContext:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    return LearningContext(
        config=load_config(REAL_CONFIG),
        learning=LearningConfig(),
        store=InMemoryStore(),
        overrides=OverrideStore(data_dir / "overrides.json"),
        proposals=ProposalStore(data_dir / "proposals"),
        registry=ModelRegistry(data_dir / "models"),
        notifier=RecordingNotifier(),
        now=clock.now(),
        config_dir=REAL_CONFIG,
        archive=CandleArchive(data_dir / "candles"),
        log_path=data_dir / "learning_log.jsonl",
    )


def log_entries(tmp_path: Path) -> list:
    path = tmp_path / "data" / "learning_log.jsonl"
    if not path.is_file():
        return []
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def scheduler() -> CandleScheduler:
    return CandleScheduler(["EUR_USD"], ["15m"])


# ---------------------------------------------------------------- schedule decision


def test_schedule_runs_once_per_fx_trading_day(tmp_path: Path) -> None:
    """Two calls on the same FX trading day run once; a second call skips."""
    ctx = build_ctx(tmp_path, FakeClock(BAR))
    run_learning_cycle(ctx, skip_tuning=True, skip_ml=True)

    schedule = LearningSchedule(tmp_path / "data" / "learning_log.jsonl")
    assert schedule.should_run_daily(BAR) is False  # already ran today


def test_schedule_runs_on_next_trading_day(tmp_path: Path) -> None:
    """BAR (Nov 18 trading day) and NEXT_DAY (Nov 19 trading day) are two runs."""
    schedule = LearningSchedule(tmp_path / "data" / "learning_log.jsonl")
    assert schedule.should_run_daily(BAR) is True  # nothing has run yet

    ctx = build_ctx(tmp_path, FakeClock(BAR))
    run_learning_cycle(ctx, skip_tuning=True, skip_ml=True)

    schedule2 = LearningSchedule(tmp_path / "data" / "learning_log.jsonl")
    assert schedule2.should_run_daily(BAR) is False  # same day: skip
    assert schedule2.should_run_daily(NEXT_DAY) is True  # next trading day: run


# ---------------------------------------------------------------- full trigger via run_once


def test_daily_trigger_runs_once_per_day(tmp_path: Path) -> None:
    """run_once runs the learning cycle once per FX trading day; a second pass skips."""
    clock = FakeClock(BAR)
    deps = build_deps(tmp_path, clock)
    run_once(deps, scheduler(), clock.now())
    assert len(log_entries(tmp_path)) == 1

    # Same trading day, second pass: must not run again.
    run_once(deps, scheduler(), clock.now())
    assert len(log_entries(tmp_path)) == 1


def test_daily_trigger_runs_on_next_trading_day(tmp_path: Path) -> None:
    clock = FakeClock(BAR)
    deps = build_deps(tmp_path, clock)
    run_once(deps, scheduler(), clock.now())
    assert len(log_entries(tmp_path)) == 1

    clock.set(NEXT_DAY)
    deps2 = build_deps(tmp_path, clock)
    run_once(deps2, scheduler(), clock.now())
    assert len(log_entries(tmp_path)) == 2  # one per trading day


# ---------------------------------------------------------------- restart / handover


def test_restarted_process_does_not_repeat_the_day(tmp_path: Path) -> None:
    """A new Deps (new process) reading the same log skips today's cycle."""
    clock = FakeClock(BAR)
    deps = build_deps(tmp_path, clock)
    run_once(deps, scheduler(), clock.now())
    assert len(log_entries(tmp_path)) == 1

    # Same trading day, brand-new Deps ("restarted process") on the same data dir.
    restarted = build_deps(tmp_path, clock)
    run_once(restarted, scheduler(), clock.now())
    assert len(log_entries(tmp_path)) == 1


# ---------------------------------------------------------------- L1 only


def test_cycle_is_l1_only_no_tuning_no_ml(tmp_path: Path) -> None:
    """run_due_learning_cycle runs analytics/health/shadow only: no tuning, no ML."""
    clock = FakeClock(BAR)
    deps = build_deps(tmp_path, clock)
    run_due_learning_cycle(deps, clock.now())

    assert deps.proposals.items(PENDING) == []  # no params, no model_activation proposal
    registry_dir = tmp_path / "data" / "models"
    assert not any(registry_dir.rglob("*.json"))


# ---------------------------------------------------------------- failure safety


def test_failing_learning_cycle_does_not_raise(tmp_path: Path, monkeypatch) -> None:
    """A failing learning cycle is logged and never aborts the worker."""
    clock = FakeClock(BAR)
    deps = build_deps(tmp_path, clock)

    def boom(*args, **kwargs):
        raise RuntimeError("learning blew up")

    monkeypatch.setattr(
        "tradingagent.engine.learning_schedule.run_learning_cycle", boom, raising=True
    )

    # must not raise, even though the underlying cycle fails
    run_due_learning_cycle(deps, clock.now())


# seeded archive keeps mid-only OHLC, learning frames carry a spread


def test_seeded_archive_keeps_mid_only_and_learning_frames_carry_spread(tmp_path: Path) -> None:
    from tradingagent.adapters.data.synthetic import generate_m1
    from tradingagent.fx.pips import default_spec

    spec = default_spec("EUR_USD")
    m1 = generate_m1(spec, start=datetime(2024, 3, 1, tzinfo=UTC), days=60, seed=1)
    archive = CandleArchive(tmp_path / "candles")
    count = archive.seed("EUR_USD", m1, spec, 1.0, tmp_path / "EUR_USD_basis.json")
    assert count == len(m1)

    loaded = archive.load("EUR_USD", "15m")
    assert len(loaded) > 0
    # Seeded history stays mid-only: no invented bid/ask columns in the archive.
    assert not any(c.startswith(("bid_", "ask_")) for c in loaded.columns)
    assert "synthetic_spread" not in loaded.columns

    # The learning layer applies the modelled spread itself, so bid_close appears in frames.
    cfg = load_config(REAL_CONFIG)
    cfg.strategies["trend_pullback"].enabled = True
    learning = LearningConfig(min_archive_days=1)
    ctx = LearningContext(
        config=cfg,
        learning=learning,
        store=InMemoryStore(),
        overrides=OverrideStore(tmp_path / "o.json"),
        proposals=ProposalStore(tmp_path / "p"),
        registry=ModelRegistry(tmp_path / "m"),
        notifier=RecordingNotifier(),
        now=BAR,
        config_dir=REAL_CONFIG,
        archive=archive,
        log_path=tmp_path / "learning_log.jsonl",
    )
    entry_frames = load_frames(ctx, "EUR_USD", "15m", None)
    assert entry_frames is not None
    entry = entry_frames[("EUR_USD", "15m")]
    assert "bid_close" in entry.columns and "ask_close" in entry.columns
