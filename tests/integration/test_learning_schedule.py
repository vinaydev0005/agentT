"""The daily L1 learning cycle runs unattended once per FX trading day in the worker.

The daily trigger fires from the `run_once` code path (worker), reads `learning_log.jsonl` as
its marker store, claims today's marker *before* running `run_learning_cycle` so a mid-cycle
handover cannot double-run it, and runs only L1 steps (analytics, health, shadow review) —
never tuning and never ML. A failing cycle never aborts the worker.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from tradingagent.adapters.clock import FakeClock
from tradingagent.adapters.notify.console import RecordingNotifier
from tradingagent.adapters.storage.candle_archive import CandleArchive
from tradingagent.adapters.storage.memory_store import InMemoryStore
from tradingagent.config.loader import load_config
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
# 12:00 UTC on 19 Nov is 07:00 New York: a DIFFERENT trading day (Nov 19).
NEXT_DAY = datetime(2024, 11, 19, 12, 0, tzinfo=UTC)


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


def log_entries(tmp_path: Path) -> list:
    path = tmp_path / "data" / "learning_log.jsonl"
    if not path.is_file():
        return []
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def marker_for(now: datetime) -> str:
    from tradingagent.fx.calendar import fx_trading_day

    return f"L1-{fx_trading_day(now).isoformat()}"


def scheduler() -> CandleScheduler:
    return CandleScheduler(["EUR_USD"], ["15m"])


# ---------------------------------------------------------------- full trigger via run_once


def test_daily_trigger_runs_once_per_day(tmp_path: Path) -> None:
    """run_once claims today's marker then runs once per FX trading day; a second pass skips.

    A successful day writes two log lines: the `started` claim and the `done` completion.
    """
    clock = FakeClock(BAR)
    deps = build_deps(tmp_path, clock)
    run_once(deps, scheduler(), clock.now())
    count_before = len(log_entries(tmp_path))
    assert count_before == 2  # claim + completion

    # Same trading day, second pass: marker already claimed -> skip, no new lines.
    run_once(deps, scheduler(), clock.now())
    assert len(log_entries(tmp_path)) == count_before


def test_daily_trigger_runs_on_next_trading_day(tmp_path: Path) -> None:
    clock = FakeClock(BAR)
    deps = build_deps(tmp_path, clock)
    run_once(deps, scheduler(), clock.now())
    count_before = len(log_entries(tmp_path))
    assert count_before == 2

    clock.set(NEXT_DAY)
    deps2 = build_deps(tmp_path, clock)
    run_once(deps2, scheduler(), clock.now())
    assert len(log_entries(tmp_path)) == count_before + 2  # claim + completion for new day


# ---------------------------------------------------------------- handover (claim before run)


def test_mid_cycle_handover_skips_the_day(tmp_path: Path) -> None:
    """A process that wrote the claim but never completed the cycle blocks a rerun.

    Simulate a killed worker: write only the claim line (`phase: started`) with today's
    marker id, then a brand-new process must NOT run the cycle again (the day is skipped).
    """
    clock = FakeClock(BAR)
    deps = build_deps(tmp_path, clock)
    schedule = LearningSchedule(deps.data_dir / "learning_log.jsonl")
    marker_id = schedule.daily_marker_id(clock.now())
    # Killed mid-cycle: claim written, completion never written.
    schedule.claim(marker_id, clock.now())
    assert len(log_entries(tmp_path)) == 1

    # New process sees the marker and skips.
    run_once(deps, scheduler(), clock.now())
    assert len(log_entries(tmp_path)) == 1  # no completion entry added


def test_failed_cycle_releases_claim_and_retries_next_pass(tmp_path: Path, monkeypatch) -> None:
    """A failed attempt releases its claim so the next pass retries the day.

    The cycle raises on the first pass (claim released with phase: failed), then succeeds on
    the second pass. The log must show started → failed → started → done for the marker.
    """
    clock = FakeClock(BAR)
    deps = build_deps(tmp_path, clock)
    schedule = LearningSchedule(deps.data_dir / "learning_log.jsonl")
    marker_id = schedule.daily_marker_id(clock.now())

    calls = {"n": 0}
    real_cycle = run_learning_cycle

    def maybe_boom(ctx, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("transient failure")
        return real_cycle(ctx, **kwargs)

    monkeypatch.setattr(
        "tradingagent.engine.learning_schedule.run_learning_cycle",
        maybe_boom,
        raising=True,
    )

    run_once(deps, scheduler(), clock.now())  # fails → claim released with phase: failed
    run_once(deps, scheduler(), clock.now())  # retries → cycle completes

    entries = [json.loads(line) for line in log_entries(tmp_path)]
    mine = [e for e in entries if e.get("run_id") == marker_id]
    assert calls["n"] == 2  # cycle ran twice: once failed, once succeeded
    phases = [e.get("phase") for e in mine]
    assert phases == ["started", "failed", "started", None]
    # The successful pass wrote a completion line (no phase field) as the last entry.
    assert "phase" not in mine[-1]


def test_completed_day_stays_claimed(tmp_path: Path, monkeypatch) -> None:
    """A day that already completed stays claimed even if a later pass raises before claiming.

    Run once to completion (claim + done). Then make run_learning_cycle raise and run again:
    since `claimed()` decides from the last entry (a completion, no phase -> done), the pass
    never writes `started`, never releases, and does not flip the completed day back to open.
    """
    clock = FakeClock(BAR)
    deps = build_deps(tmp_path, clock)
    schedule = LearningSchedule(deps.data_dir / "learning_log.jsonl")
    marker_id = schedule.daily_marker_id(clock.now())

    run_once(deps, scheduler(), clock.now())
    assert len(log_entries(tmp_path)) == 2  # started + done

    calls = {"n": 0}

    def boom(ctx):
        calls["n"] += 1
        raise RuntimeError("boom")

    monkeypatch.setattr(
        "tradingagent.engine.learning_schedule.run_learning_cycle",
        boom,
        raising=True,
    )

    run_once(deps, scheduler(), clock.now())  # skipped (day already claimed): does not release
    assert calls["n"] == 0  # run_learning_cycle never reached

    entries = [json.loads(line) for line in log_entries(tmp_path)]
    mine = [e for e in entries if e.get("run_id") == marker_id]
    phases = [e.get("phase") for e in mine]
    assert phases == ["started", None]  # claim + original completion; nothing new added


def test_restarted_process_does_not_repeat_the_day(tmp_path: Path) -> None:
    """A new Deps (new process) reading the same log skips today's cycle."""
    clock = FakeClock(BAR)
    deps = build_deps(tmp_path, clock)
    run_once(deps, scheduler(), clock.now())
    assert len(log_entries(tmp_path)) == 2

    # Same trading day, brand-new Deps ("restarted process") on the same data dir.
    restarted = build_deps(tmp_path, clock)
    run_once(restarted, scheduler(), clock.now())
    assert len(log_entries(tmp_path)) == 2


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


# ---------------------------------------------------------------- seeded archive: mid-only OHLC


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
