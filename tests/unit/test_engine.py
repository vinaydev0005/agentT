from datetime import UTC, datetime, timedelta

import pytest

from tradingagent.adapters.clock import FakeClock
from tradingagent.adapters.heartbeat import Heartbeat
from tradingagent.engine.scheduler import (
    CandleScheduler,
    floor_to_boundary,
    next_boundary,
    run_loop,
)


def t(h: int, m: int, s: int = 0) -> datetime:
    return datetime(2024, 1, 2, h, m, s, tzinfo=UTC)


def test_boundaries() -> None:
    assert floor_to_boundary(t(12, 7, 30), "15m") == t(12, 0)
    assert floor_to_boundary(t(12, 15), "15m") == t(12, 15)
    assert floor_to_boundary(t(12, 59, 59), "1h") == t(12, 0)
    assert next_boundary(t(12, 7), "15m") == t(12, 15)
    assert next_boundary(t(12, 15), "15m") == t(12, 30)
    with pytest.raises(ValueError):
        floor_to_boundary(t(12, 0), "7m")  # does not divide a day
    with pytest.raises(ValueError):
        floor_to_boundary(datetime(2024, 1, 2, 12, 0), "15m")  # naive


def test_due_respects_the_delay_and_never_repeats() -> None:
    sched = CandleScheduler(["EUR_USD"], ["15m"], delay_seconds=5)
    assert [e.at for e in sched.due(t(12, 14, 59))] == [t(12, 0)]
    first = sched.due(t(12, 15, 4))[0]  # 4s after the boundary: not due yet
    assert first.at == t(12, 0)
    sched.mark_done(first)
    assert sched.due(t(12, 15, 4)) == []
    fresh = sched.due(t(12, 15, 5))
    assert [e.at for e in fresh] == [t(12, 15)]
    sched.mark_done(fresh[0])
    assert sched.due(t(12, 20)) == []


def test_after_downtime_only_the_latest_candle_is_processed() -> None:
    sched = CandleScheduler(["EUR_USD"], ["15m"], delay_seconds=5)
    sched.mark_done(sched.due(t(12, 0, 10))[0])
    events = sched.due(t(14, 0, 10))  # two hours later
    assert [e.at for e in events] == [t(14, 0)]


def test_multiple_pairs_and_wait_time() -> None:
    sched = CandleScheduler(["EUR_USD", "USD_JPY"], ["15m"], delay_seconds=5)
    assert len(sched.due(t(12, 0, 10))) == 2
    assert sched.seconds_until_next(t(12, 7, 0)) == pytest.approx(8 * 60 + 5)
    assert sched.seconds_until_next(t(12, 15, 30)) == pytest.approx(14 * 60 + 35)
    with pytest.raises(ValueError):
        CandleScheduler(["X"], ["15m"], delay_seconds=-1)


def test_heartbeat_never_raises() -> None:
    assert Heartbeat(None).ping() is False
    assert Heartbeat("http://x", get=lambda u, h: (200, "ok")).ping() is True
    assert Heartbeat("http://x", get=lambda u, h: (500, "no")).ping() is False

    def boom(url: str, headers) -> tuple[int, str]:
        raise OSError("down")

    assert Heartbeat("http://x", get=boom)() is False


def test_run_loop_processes_pings_and_survives_errors(monkeypatch) -> None:
    clock = FakeClock(t(12, 0, 10))
    sleeps: list[float] = []
    pings: list[int] = []

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock.advance(timedelta(seconds=seconds))

    processed: list[datetime] = []

    def fake_run_once(deps, scheduler, now):
        for event in scheduler.due(now):
            processed.append(event.at)
            scheduler.mark_done(event)
        if len(processed) == 2:
            raise RuntimeError("unexpected")  # must not stop the loop

    monkeypatch.setattr("tradingagent.engine.scheduler.run_once", fake_run_once)
    monkeypatch.setattr("tradingagent.engine.scheduler.run_shutdown", lambda *a, **k: None)
    sched = CandleScheduler(["EUR_USD"], ["15m"], delay_seconds=5)
    run_loop(
        None,
        sched,
        clock=clock,
        sleep=sleep,
        heartbeat=lambda: pings.append(1),
        max_iterations=4,
        poll_seconds=1e9,
        heartbeat_interval=0,
    )  # type: ignore[arg-type]
    assert processed == [t(12, 0), t(12, 15), t(12, 30), t(12, 45)]
    assert len(pings) == 4 and all(s > 0 for s in sleeps)


def test_run_loop_refreshes_every_pass_and_sleeps_in_short_slices(monkeypatch) -> None:
    monkeypatch.setattr("tradingagent.engine.scheduler.run_once", lambda deps, sched, now: [])
    monkeypatch.setattr("tradingagent.engine.scheduler.run_shutdown", lambda *a, **k: None)
    clock = FakeClock(t(12, 0, 10))
    sleeps: list[float] = []
    refreshed: list[int] = []
    beats: list[int] = []

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock.advance(timedelta(seconds=seconds))

    def refresh() -> None:
        refreshed.append(1)
        if len(refreshed) == 2:
            raise RuntimeError("refresh bug")  # must not stop the loop

    sched = CandleScheduler(["EUR_USD"], ["15m"], delay_seconds=5)
    run_loop(
        None,  # type: ignore[arg-type]
        sched,
        clock=clock,
        sleep=sleep,
        heartbeat=lambda: beats.append(1),
        refresh=refresh,
        max_iterations=7,
        poll_seconds=10,
        heartbeat_interval=30,
    )
    assert len(refreshed) == 7 and all(0 < s <= 10 for s in sleeps)
    assert len(beats) == 3  # first pass, then once per 30 s of fake time (passes 1, 4 and 7)
