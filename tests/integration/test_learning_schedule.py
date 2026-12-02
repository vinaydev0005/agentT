"""The daily L1 learning cycle runs unattended once per FX trading day in the worker.

The daily trigger fires from the `run_once` code path (worker), reads `learning_log.jsonl` as
its marker store, claims today's marker *before* running `run_learning_cycle` so a mid-cycle
handover cannot double-run it, and runs only L1 steps (analytics, health, shadow review) —
never tuning and never ML. A failing cycle never aborts the worker.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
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
from tradingagent.engine.scheduler import CandleScheduler, run_loop, run_once, run_shutdown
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


def entries_for(tmp_path: Path, marker_id: str) -> list:
    return [
        json.loads(line)
        for line in log_entries(tmp_path)
        if json.loads(line).get("run_id") == marker_id
    ]


def scheduler() -> CandleScheduler:
    return CandleScheduler(["EUR_USD"], ["15m"])


def run_pass(deps: Deps, scheduler: CandleScheduler) -> None:
    """One worker pass: trade (run_once), then run the shutdown phase."""
    run_once(deps, scheduler, deps.clock.now())
    run_shutdown(deps, deps.clock.now())


# ---------------------------------------------------------------- full trigger via run_pass


def test_daily_trigger_runs_once_per_day(tmp_path: Path) -> None:
    """run_once claims today's marker then runs once per FX trading day; a second pass skips.

    A successful day writes two log lines: the `started` claim and the `done` completion.
    (The weekly phase also writes to the log, so we count per-marker entries.)
    """
    clock = FakeClock(BAR)
    deps = build_deps(tmp_path, clock)
    marker_id = marker_for(clock.now())
    run_pass(deps, scheduler())
    assert len(entries_for(tmp_path, marker_id)) == 2  # claim + completion

    # Same trading day, second pass: marker already claimed -> skip, no new daily lines.
    run_pass(deps, scheduler())
    assert len(entries_for(tmp_path, marker_id)) == 2


def test_daily_trigger_runs_on_next_trading_day(tmp_path: Path) -> None:
    clock = FakeClock(BAR)
    deps = build_deps(tmp_path, clock)
    run_pass(deps, scheduler())
    assert len(entries_for(tmp_path, marker_for(clock.now()))) == 2  # claim + completion

    clock.set(NEXT_DAY)
    deps2 = build_deps(tmp_path, clock)
    run_pass(deps2, scheduler())
    assert len(entries_for(tmp_path, marker_for(clock.now()))) == 2  # new day's claim + completion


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
    assert len(entries_for(tmp_path, marker_id)) == 1

    # New process sees the marker and skips (the weekly phase writes to a different marker).
    run_pass(deps, scheduler())
    assert len(entries_for(tmp_path, marker_id)) == 1  # no daily completion entry added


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
        # Only the daily phase (this marker) is flaky; the weekly phase runs normally.
        if ctx.run_id == marker_id:
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("transient failure")
        return real_cycle(ctx, **kwargs)

    monkeypatch.setattr(
        "tradingagent.engine.learning_schedule.run_learning_cycle",
        maybe_boom,
        raising=True,
    )

    run_pass(deps, scheduler())  # fails → claim released with phase: failed
    run_pass(deps, scheduler())  # retries → cycle completes

    entries = [json.loads(line) for line in log_entries(tmp_path)]
    mine = [e for e in entries if e.get("run_id") == marker_id]
    assert calls["n"] == 2  # daily cycle ran twice: once failed, once succeeded
    phases = [e.get("phase") for e in mine]
    assert phases == ["started", "failed", "started", None]
    # The successful pass wrote a completion line (no phase field) as the last entry.
    assert "phase" not in mine[-1]


def test_completed_day_stays_claimed(tmp_path: Path, monkeypatch) -> None:
    """A completed day stays claimed even if a later pass raises before re-running.

    Run once to completion (claim + done). Then make run_learning_cycle raise and run again:
    since `claimed()` decides from the last entry (a completion, no phase -> done), neither the
    daily nor the weekly phase is re-entered, the claim is not released, and nothing new is
    added. Since Task 4.2 the weekly phase runs in the same pass, so run_learning_cycle *is*
    reached each pass in general — calls["n"] == 0 here means both markers were already claimed
    (the daily by the completed day, the weekly by the first pass), not that the cycle body is
    unreachable.
    """
    clock = FakeClock(BAR)
    deps = build_deps(tmp_path, clock)
    schedule = LearningSchedule(deps.data_dir / "learning_log.jsonl")
    marker_id = schedule.daily_marker_id(clock.now())

    run_pass(deps, scheduler())
    assert len(entries_for(tmp_path, marker_id)) == 2  # started + done

    calls = {"n": 0}

    def boom(ctx):
        calls["n"] += 1
        raise RuntimeError("boom")

    monkeypatch.setattr(
        "tradingagent.engine.learning_schedule.run_learning_cycle",
        boom,
        raising=True,
    )

    run_pass(deps, scheduler())  # both phases already claimed: no re-run, no release
    assert calls["n"] == 0  # run_learning_cycle body not invoked: daily and weekly already claimed

    entries = [json.loads(line) for line in log_entries(tmp_path)]
    mine = [e for e in entries if e.get("run_id") == marker_id]
    phases = [e.get("phase") for e in mine]
    assert phases == ["started", None]  # claim + original completion; nothing new added


def test_restarted_process_does_not_repeat_the_day(tmp_path: Path) -> None:
    """A new Deps (new process) reading the same log skips today's cycle.

    Counts per-daily-marker because the weekly phase also appends to the shared log.
    """
    clock = FakeClock(BAR)
    deps = build_deps(tmp_path, clock)
    marker_id = marker_for(clock.now())
    run_pass(deps, scheduler())
    assert len(entries_for(tmp_path, marker_id)) == 2  # claim + completion

    # Same trading day, brand-new Deps ("restarted process") on the same data dir.
    restarted = build_deps(tmp_path, clock)
    run_pass(restarted, scheduler())
    assert len(entries_for(tmp_path, marker_id)) == 2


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


# ---------------------------------------------------------------- weekly L2/L3 cycle (Saturday UTC)


def test_weekly_cycle_runs_once_per_iso_week(tmp_path: Path) -> None:
    """The weekly cycle runs once per ISO week (Saturday 04:00 UTC slot)."""
    W48_SAT = datetime(2026, 11, 28, 5, 0, tzinfo=UTC)
    W49_SAT = datetime(2026, 12, 5, 5, 0, tzinfo=UTC)
    W48 = "L2-2026-W48"
    W49 = "L2-2026-W49"

    clock = FakeClock(W48_SAT)
    deps = build_deps(tmp_path, clock)
    run_pass(deps, scheduler())
    weekly = weekly_lines(tmp_path, W48)
    assert any("phase" not in e for e in weekly)  # a completion line exists for W48

    # Same ISO week, second pass: already claimed -> no new weekly line.
    run_pass(deps, scheduler())
    assert len(weekly_lines(tmp_path, W48)) == len(weekly)

    # New ISO week: a fresh weekly cycle runs for W49.
    clock.set(W49_SAT)
    deps2 = build_deps(tmp_path, clock)
    run_pass(deps2, scheduler())
    assert any("phase" not in e for e in weekly_lines(tmp_path, W49))


def test_weekly_cycle_catches_up_a_missed_saturday(tmp_path: Path) -> None:
    """A worker that never ran on Saturday still runs the week's cycle on its next pass."""
    MON48 = datetime(2026, 11, 30, 12, 0, tzinfo=UTC)  # caught up to the W48 slot
    MON49 = datetime(2026, 12, 7, 12, 0, tzinfo=UTC)  # the W49 slot
    W48 = "L2-2026-W48"
    W49 = "L2-2026-W49"

    clock = FakeClock(MON48)
    deps = build_deps(tmp_path, clock)
    run_pass(deps, scheduler())
    assert any("phase" not in e for e in weekly_lines(tmp_path, W48))

    # Same Monday again: claimed -> no second weekly cycle for the same week.
    run_pass(deps, scheduler())
    assert len(weekly_lines(tmp_path, W48)) == 2  # claim + completion only

    clock.set(MON49)
    deps2 = build_deps(tmp_path, clock)
    run_pass(deps2, scheduler())
    assert any("phase" not in e for e in weekly_lines(tmp_path, W49))


def test_weekly_phase_skips_the_daily_steps(tmp_path: Path) -> None:
    """The weekly completion line has no L1 (Analytics:) entry; the daily one does."""
    clock = FakeClock(datetime(2026, 11, 28, 5, 0, tzinfo=UTC))
    deps = build_deps(tmp_path, clock)
    run_pass(deps, scheduler())

    entries = weekly_entries(tmp_path)
    weekly_done = [e for e in entries if e.get("run_id") == "L2-2026-W48" and "phase" not in e]
    assert weekly_done, "expected a weekly completion line"
    weekly_lines = weekly_done[0].get("lines", [])
    assert not any(line.startswith("Analytics:") for line in weekly_lines)

    daily_done = [e for e in entries if e.get("run_id", "").startswith("L1-") and "phase" not in e]
    assert daily_done, "expected a daily completion line"
    assert any(line.startswith("Analytics:") for line in daily_done[0].get("lines", []))


def test_weekly_cycle_does_not_disturb_the_daily_marker(tmp_path: Path) -> None:
    """Running the weekly cycle leaves the day's daily marker and lines unchanged."""
    now = datetime(2026, 11, 28, 5, 0, tzinfo=UTC)
    clock = FakeClock(now)
    deps = build_deps(tmp_path, clock)
    schedule = LearningSchedule(deps.data_dir / "learning_log.jsonl")
    daily_marker = schedule.daily_marker_id(now)

    run_pass(deps, scheduler())
    before = len(log_entries(tmp_path))
    daily_before = entries_for(tmp_path, daily_marker)

    run_pass(deps, scheduler())
    daily_after = entries_for(tmp_path, daily_marker)
    assert daily_before == daily_after  # daily marker untouched by the weekly phase
    assert len(log_entries(tmp_path)) == before  # second pass adds nothing


def test_failed_weekly_cycle_releases_claim_and_retries(tmp_path: Path, monkeypatch) -> None:
    """A failed weekly cycle releases its claim; the next pass retries it."""
    clock = FakeClock(datetime(2026, 11, 28, 5, 0, tzinfo=UTC))
    deps = build_deps(tmp_path, clock)
    schedule = LearningSchedule(deps.data_dir / "learning_log.jsonl")
    marker_id = schedule.weekly_marker_id(clock.now())
    assert marker_id == "L2-2026-W48"

    calls = {"n": 0}
    real_cycle = run_learning_cycle

    def maybe_boom(ctx, **kwargs):
        # Only the weekly phase (this marker) is flaky; the daily phase runs normally.
        if ctx.run_id == marker_id:
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("transient failure")
        return real_cycle(ctx, **kwargs)

    monkeypatch.setattr(
        "tradingagent.engine.learning_schedule.run_learning_cycle",
        maybe_boom,
        raising=True,
    )

    run_pass(deps, scheduler())  # fails -> claim released with phase: failed
    run_pass(deps, scheduler())  # retries -> cycle completes

    entries = [json.loads(line) for line in log_entries(tmp_path)]
    mine = [e for e in entries if e.get("run_id") == marker_id]
    assert calls["n"] == 2  # cycle ran twice: once failed, once succeeded
    phases = [e.get("phase") for e in mine]
    assert phases == ["started", "failed", "started", None]
    assert "phase" not in mine[-1]  # the successful pass wrote a completion line


def test_weekly_cycle_not_due_before_the_slot_hour(tmp_path: Path) -> None:
    """Before the Saturday 04:00 UTC slot, the week-48 cycle must not run."""
    clock = FakeClock(datetime(2026, 11, 28, 3, 0, tzinfo=UTC))
    deps = build_deps(tmp_path, clock)
    schedule = LearningSchedule(deps.data_dir / "learning_log.jsonl")
    assert schedule.weekly_marker_id(clock.now()) == "L2-2026-W47"

    run_pass(deps, scheduler())
    entries = [json.loads(line) for line in log_entries(tmp_path)]
    assert not any(e.get("run_id") == "L2-2026-W48" for e in entries)


# ---------------------------------------------------------------- shutdown phase (spec §8.2 / §4.2)


def test_run_once_does_not_run_learning(tmp_path: Path) -> None:
    """Spec §8.2 regression guard: run_once trades only — no learning log, no digest."""
    clock = FakeClock(BAR)
    deps = build_deps(tmp_path, clock)
    run_once(deps, scheduler(), clock.now())
    assert log_entries(tmp_path) == []  # no learning log lines
    assert not any(m.startswith("Shadow summary") for m in deps.notify.admin_messages)  # no digest


def test_shutdown_runs_the_learning_cycle(tmp_path: Path) -> None:
    """run_shutdown alone runs the daily cycle: the log gets the claim + completion lines."""
    clock = FakeClock(BAR)
    deps = build_deps(tmp_path, clock)
    marker_id = marker_for(clock.now())
    run_shutdown(deps, clock.now())
    assert len(entries_for(tmp_path, marker_id)) == 2  # claim + completion


def test_run_loop_stops_at_the_deadline(tmp_path: Path, monkeypatch) -> None:
    """run_loop stops when max_minutes passes and still runs the shutdown phase."""
    clock = FakeClock(BAR)
    deps = build_deps(tmp_path, clock)
    sched = scheduler()
    passes = {"n": 0}

    def counting_run_once(deps_, sched_, now: datetime) -> list:
        passes["n"] += 1
        return run_once(deps_, sched_, now)

    monkeypatch.setattr("tradingagent.engine.scheduler.run_once", counting_run_once, raising=True)

    # max_minutes=0: the deadline has already passed, so no trading pass runs.
    run_loop(deps, sched, clock=clock, sleep=lambda s: None, max_minutes=0, poll_seconds=1e9)
    assert passes["n"] == 0
    marker_id = marker_for(clock.now())
    assert len(entries_for(tmp_path, marker_id)) == 2  # shutdown ran: daily claim + completion

    # A small deadline with a clock that jumps past it: the loop stops and the shutdown ran.
    clock.set(NEXT_DAY)  # a fresh daily marker
    deps2 = build_deps(tmp_path, clock)
    runs = {"n": 0}

    def counting_run_once_2(deps_, sched_, now: datetime) -> list:
        runs["n"] += 1
        return run_once(deps_, sched_, now)

    monkeypatch.setattr("tradingagent.engine.scheduler.run_once", counting_run_once_2, raising=True)
    run_loop(
        deps2,
        scheduler(),
        clock=clock,
        sleep=lambda s: clock.advance(timedelta(minutes=5)),
        max_minutes=1,
        poll_seconds=1e9,
    )
    assert runs["n"] == 1  # one pass before the deadline passes
    assert len(entries_for(tmp_path, marker_for(clock.now()))) == 2  # shutdown claimed this day


def test_run_loop_runs_the_shutdown_when_the_loop_ends(tmp_path: Path) -> None:
    """run_loop with max_iterations=1 ends with the shutdown phase executed."""
    clock = FakeClock(BAR)
    deps = build_deps(tmp_path, clock)
    marker_id = marker_for(clock.now())
    run_loop(
        deps,
        scheduler(),
        clock=clock,
        sleep=lambda s: None,
        max_iterations=1,
        poll_seconds=1e9,
    )
    assert len(entries_for(tmp_path, marker_id)) == 2  # shutdown ran: claim + completion


def test_run_loop_shutdown_does_not_hide_a_pipeline_error(tmp_path: Path, monkeypatch) -> None:
    """A run_once that raises is caught by the guard; shutdown still runs."""
    clock = FakeClock(BAR)
    deps = build_deps(tmp_path, clock)
    sched = scheduler()
    calls = {"n": 0}

    def flaky_run_once(deps_, sched_, now: datetime) -> list:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("pipeline boom")
        return run_once(deps_, sched_, now)

    monkeypatch.setattr("tradingagent.engine.scheduler.run_once", flaky_run_once, raising=True)
    run_loop(deps, sched, clock=clock, sleep=lambda s: None, max_iterations=3, poll_seconds=1e9)
    assert calls["n"] == 3  # the guard swallowed the error; the loop kept running
    marker_id = marker_for(clock.now())
    assert len(entries_for(tmp_path, marker_id)) == 2  # shutdown still ran: claim + completion


# ---------------------------------------------------------------- helpers


def weekly_lines(tmp_path: Path, marker_id: str) -> list:
    return [e for e in weekly_entries(tmp_path) if e.get("run_id") == marker_id]


def weekly_entries(tmp_path: Path) -> list:
    return [json.loads(line) for line in log_entries(tmp_path)]


# ---------------------------------------------------------------- seeded archive: mid-only OHLC


def test_seeded_archive_keeps_mid_only_and_learning_frames_carry_spread(tmp_path: Path) -> None:
    from tradingagent.adapters.data.history import resample_ohlc
    from tradingagent.adapters.data.synthetic import generate_m1
    from tradingagent.fx.pips import default_spec

    spec = default_spec("EUR_USD")
    m1 = generate_m1(spec, start=datetime(2024, 3, 1, tzinfo=UTC), days=60, seed=1)
    m15 = resample_ohlc(m1, "15m")
    archive = CandleArchive(tmp_path / "candles")
    count = archive.seed("EUR_USD", "15m", m15)
    assert count == len(m15)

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
