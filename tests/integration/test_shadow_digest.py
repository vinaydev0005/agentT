"""The daily shadow digest: the heartbeat that proves the shadow strategies are working."""

from datetime import UTC, datetime
from pathlib import Path

from tradingagent.adapters.clock import FakeClock
from tradingagent.adapters.notify.console import RecordingNotifier
from tradingagent.adapters.storage.digest_state import DigestState
from tradingagent.adapters.storage.memory_store import InMemoryStore
from tradingagent.domain.models import Outcome, Side, Signal, SignalStatus
from tradingagent.engine.digest import check_daily_digest, shadow_signals_of
from tradingagent.guards.kill_switch import KillSwitch
from tradingagent.pipeline.orchestrator import Deps
from tradingagent.risk.chain import RiskChain

# 21:45 UTC is 16:45 in New York: still the trading day of 18 Nov (it rolls at 17:00).
BAR = datetime(2024, 11, 18, 21, 45, tzinfo=UTC)
EARLIER = datetime(2024, 11, 18, 21, 30, tzinfo=UTC)
NEXT_DAY = datetime(2024, 11, 19, 12, 0, tzinfo=UTC)


class NoData:
    """The digest reads the store, never the market."""

    def get_candles(self, *args: object, **kwargs: object) -> None:
        raise AssertionError("the digest must not fetch candles")


def signal(at: datetime, *, mode: str = "shadow", strategy: str = "trend_pullback") -> Signal:
    return Signal(
        timestamp=at,
        symbol="EUR_USD",
        market="forex",
        timeframe="15m",
        strategy=strategy,
        strategy_version="1.0.0",
        side=Side.BUY,
        entry=1.0935,
        stop_loss=1.0928,
        take_profit=1.0949,
        reason="test",
        mode=mode,
    )


def make_deps(tmp_path: Path, clock: FakeClock) -> tuple[Deps, RecordingNotifier, InMemoryStore]:
    store, notifier = InMemoryStore(), RecordingNotifier()
    deps = Deps(
        data=NoData(),  # type: ignore[arg-type]
        clock=clock,
        store=store,
        notify=notifier,
        strategies=[],
        risk=RiskChain(),
        kill_switch=KillSwitch(),
        digest_state=DigestState(tmp_path / "digest_state.json"),
    )
    return deps, notifier, store


def test_the_digest_summarises_the_shadow_signals_of_the_day(tmp_path: Path) -> None:
    deps, notifier, store = make_deps(tmp_path, FakeClock(BAR))
    win, loss = signal(BAR), signal(EARLIER)
    store.save_signal(win)
    store.save_signal(loss)
    store.save_outcome(
        Outcome(win.id, NEXT_DAY, SignalStatus.TP_HIT, 1.5, 3),
    )
    store.save_outcome(
        Outcome(loss.id, NEXT_DAY, SignalStatus.SL_HIT, -1.0, 2),
    )

    clock: FakeClock = deps.clock  # type: ignore[assignment]
    clock.set(NEXT_DAY)
    assert check_daily_digest(deps) is True
    assert notifier.admin_messages == [
        "Shadow summary (18 Nov) — 2 signals, win 50%, avg +0.25R, total +0.5R\n"
        "trend_pullback 2 signals +0.5R\n"
        "/live on trend_pullback   to start receiving actionable alerts."
    ]


def test_a_signal_that_was_alerted_is_not_part_of_the_shadow_digest(tmp_path: Path) -> None:
    deps, notifier, store = make_deps(tmp_path, FakeClock(BAR))
    store.save_signal(signal(BAR, mode="live"))
    assert shadow_signals_of(deps, datetime(2024, 11, 18).date()) == []

    deps.clock.set(NEXT_DAY)  # type: ignore[attr-defined]
    assert check_daily_digest(deps) is False
    assert notifier.admin_messages == []


def test_the_digest_goes_out_once_when_the_trading_day_turns(tmp_path: Path) -> None:
    deps, notifier, store = make_deps(tmp_path, FakeClock(BAR))
    store.save_signal(signal(BAR))
    store.save_outcome(Outcome(signal(BAR).id, NEXT_DAY, SignalStatus.TP_HIT, 1.5, 3))

    assert check_daily_digest(deps) is False  # the first run only starts the day
    deps.clock.set(NEXT_DAY)  # type: ignore[attr-defined]
    assert check_daily_digest(deps) is True
    assert len(notifier.admin_messages) == 1
    assert check_daily_digest(deps) is False  # not twice
    assert len(notifier.admin_messages) == 1


def test_the_state_survives_the_worker_restarting(tmp_path: Path) -> None:
    deps, notifier, store = make_deps(tmp_path, FakeClock(BAR))
    store.save_signal(signal(BAR))
    deps.clock.set(NEXT_DAY)  # type: ignore[attr-defined]
    check_daily_digest(deps)

    # A new process: the state is read from the file next to the database.
    restarted, notifier2, _ = make_deps(tmp_path, FakeClock(NEXT_DAY))
    assert restarted.digest_state is not None
    assert restarted.digest_state.last_day == datetime(2024, 11, 18).date()
    assert check_daily_digest(restarted) is False
    assert notifier2.admin_messages == []
    assert len(notifier.admin_messages) == 1


def test_a_day_the_worker_missed_is_digested_when_it_comes_back(tmp_path: Path) -> None:
    deps, notifier, store = make_deps(tmp_path, FakeClock(BAR))
    store.save_signal(signal(BAR))
    check_daily_digest(deps)  # the worker runs on 18 Nov
    deps.clock.set(datetime(2024, 11, 21, 12, 0, tzinfo=UTC))  # type: ignore[attr-defined]
    assert check_daily_digest(deps) is True
    # One message per missed trading day: Nov 18 (held a signal), Nov 19 and Nov 20
    # (zero-signal heartbeats) — a deliberate, spec-driven change to this test.
    assert len(notifier.admin_messages) == 3
    assert notifier.admin_messages[0].startswith("Shadow summary (18 Nov)")
    assert notifier.admin_messages[1].startswith("Shadow summary (19 Nov)")
    assert notifier.admin_messages[2].startswith("Shadow summary (20 Nov)")
