"""Pipeline behaviour with the FX calendar, higher-timeframe data and outcome tracking."""

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from tests.conftest import Env
from tests.unit.strategy_data import (
    START,
    crossing_index,
    frame_from_closes,
    pullback_closes,
    uptrend_htf,
)
from tradingagent.adapters.clock import FakeClock
from tradingagent.adapters.data.replay_provider import ReplayProvider
from tradingagent.adapters.notify.console import RecordingNotifier
from tradingagent.adapters.storage.memory_store import InMemoryStore
from tradingagent.backtest.runner import run_replay
from tradingagent.domain.events import (
    CandleClosed,
    ComponentError,
    DataRejected,
    OutcomeResolved,
    SignalSuppressed,
)
from tradingagent.fx.calendar import FxCalendar
from tradingagent.guards.kill_switch import KillSwitch
from tradingagent.pipeline.orchestrator import ActiveStrategy, Deps, on_candle_closed
from tradingagent.risk.chain import RiskChain
from tradingagent.selftest.golden import GOLDEN_SYMBOL, GOLDEN_TIMEFRAME
from tradingagent.strategies.trend_pullback import TrendPullback

CLOSES = pullback_closes()
CROSS = crossing_index(CLOSES)
SYMBOL = "EUR_USD"


class CountingProvider:
    def __init__(self, inner: ReplayProvider) -> None:
        self.inner, self.calls = inner, 0

    def get_candles(self, *args, **kwargs):
        self.calls += 1
        return self.inner.get_candles(*args, **kwargs)


def pullback_deps(
    sessions: tuple[str, ...] = (), with_htf: bool = True
) -> tuple[Deps, FakeClock, RecordingNotifier, InMemoryStore, CountingProvider]:
    entry = frame_from_closes(CLOSES)
    frames = {(SYMBOL, "15m"): entry}
    if with_htf:
        frames[(SYMBOL, "1h")] = uptrend_htf()
    clock = FakeClock(entry.index[0].to_pydatetime())
    provider = CountingProvider(ReplayProvider(frames, clock))
    store, notifier = InMemoryStore(), RecordingNotifier()
    deps = Deps(
        data=provider,
        clock=clock,
        store=store,
        notify=notifier,
        strategies=[ActiveStrategy(TrendPullback(sessions=sessions), mode="live")],
        risk=RiskChain(),
        kill_switch=KillSwitch(),
        calendar=FxCalendar(),
        account_equity=100000.0,  # High equity for tests to avoid position sizing limits
        account_currency="USD",
        risk_per_trade_pct=0.5,
    )
    return deps, clock, notifier, store, provider


def crossing_event(clock: FakeClock) -> CandleClosed:
    at = START + pd.Timedelta(minutes=15 * (CROSS + 1))
    clock.set(at)
    return CandleClosed(at=at, symbol=SYMBOL, timeframe="15m")


def test_trend_pullback_signal_through_the_full_pipeline() -> None:
    deps, clock, notifier, store, _ = pullback_deps()
    signals = on_candle_closed(crossing_event(clock), deps)
    assert len(signals) == 1 and signals[0].side.value == "BUY"
    assert store.all_signals() == signals and "EUR_USD BUY" in notifier.messages[0][1]


def test_no_signal_without_higher_timeframe_data_and_admin_is_told() -> None:
    deps, clock, notifier, store, _ = pullback_deps(with_htf=False)
    assert on_candle_closed(crossing_event(clock), deps) == []
    assert any(isinstance(e, ComponentError) for e in store.events)
    assert notifier.admin_messages and not notifier.messages


def test_session_rule_uses_the_calendar() -> None:
    # the crossing happens in the New York session (afternoon UTC) on a Monday
    deps, clock, *_ = pullback_deps(sessions=("tokyo",))
    assert on_candle_closed(crossing_event(clock), deps) == []
    deps2, clock2, *_ = pullback_deps(sessions=("new_york",))
    assert len(on_candle_closed(crossing_event(clock2), deps2)) == 1


@pytest.mark.parametrize(
    ("at", "processed"),
    [
        (datetime(2024, 1, 6, 12, 0, tzinfo=UTC), False),  # Saturday
        (datetime(2024, 1, 7, 22, 0, tzinfo=UTC), False),  # candle 21:45-22:00 ends AT the open
        (datetime(2024, 1, 8, 1, 15, tzinfo=UTC), True),  # first candle after the new week open
        (datetime(2024, 1, 5, 22, 0, tzinfo=UTC), True),  # last candle of the week (ends 17:00 NY)
        (datetime(2024, 1, 5, 22, 15, tzinfo=UTC), False),  # first candle after the close
    ],
)
def test_weekend_candles_are_skipped_without_touching_the_data_provider(
    at: datetime, processed: bool, env: Env
) -> None:
    wrapped = CountingProvider(env.provider)
    env.deps.data = wrapped
    env.deps.calendar = FxCalendar()
    env.clock.set(at)
    on_candle_closed(
        CandleClosed(at=at, symbol=GOLDEN_SYMBOL, timeframe=GOLDEN_TIMEFRAME), env.deps
    )
    suppressed = [e for e in env.store.events if isinstance(e, SignalSuppressed)]
    if processed:
        assert wrapped.calls > 0 and not any(e.reason == "market closed" for e in suppressed)
    else:
        assert wrapped.calls == 0 and suppressed[-1].reason == "market closed"


def test_open_signals_are_still_resolved_while_the_kill_switch_is_engaged(env: Env) -> None:
    closes = env.provider.close_times(GOLDEN_SYMBOL, GOLDEN_TIMEFRAME)
    run_replay(env.deps, env.clock, env.provider, GOLDEN_SYMBOL, GOLDEN_TIMEFRAME, end=closes[25])
    open_before = len(env.store.get_open_signals())
    assert open_before > 0
    env.kill_switch.engage("pause")
    stored_before = len(env.store.all_signals())
    run_replay(env.deps, env.clock, env.provider, GOLDEN_SYMBOL, GOLDEN_TIMEFRAME, start=closes[26])
    assert len(env.store.all_signals()) == stored_before  # no new signals while paused
    assert len(env.store.get_open_signals()) < open_before  # but open ones still close
    assert any(isinstance(e, OutcomeResolved) for e in env.store.events)


def test_outcomes_are_correct_end_to_end(env: Env) -> None:
    run_replay(env.deps, env.clock, env.provider, GOLDEN_SYMBOL, GOLDEN_TIMEFRAME)
    by_id = {s.id: s for s in env.store.all_signals()}
    for outcome in env.store.get_outcomes():
        signal = by_id[outcome.signal_id]
        after = env.candles[env.candles.index >= pd.Timestamp(signal.timestamp)]
        window = after.iloc[: outcome.bars]
        hit_sl = (window["low"] <= signal.stop_loss).any()
        hit_tp = (window["high"] >= signal.take_profit).any()
        if outcome.result.value == "SL_HIT":
            assert hit_sl and outcome.r_multiple == pytest.approx(-1.0)
        elif outcome.result.value == "TP_HIT":
            assert hit_tp and not hit_sl and outcome.r_multiple == pytest.approx(2.0)


def test_weekend_gap_frame_is_accepted_and_can_still_produce_a_signal() -> None:
    # Regression test for the deployment blocker: a frame spanning a weekend gap must pass the
    # data gate (no DataRejected) and the pipeline can still emit a signal.
    step = pd.Timedelta(minutes=15)
    friday = pd.date_range("2024-01-05 19:00", "2024-01-05 21:45", freq=step, tz="UTC")
    closes = pullback_closes()
    monday = pd.date_range("2024-01-08 01:00", periods=len(closes), freq=step, tz="UTC")
    index = friday.append(monday)
    all_closes = [1.10] * len(friday) + list(closes)
    open_ = np.concatenate([[all_closes[0]], all_closes[:-1]])
    high = np.maximum(open_, all_closes) + 0.0002
    low = np.minimum(open_, all_closes) - 0.0002
    frame = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": all_closes}, index=index
    )
    frames = {(SYMBOL, "15m"): frame, (SYMBOL, "1h"): uptrend_htf()}
    clock = FakeClock(datetime(2024, 1, 8, 21, 30, tzinfo=UTC))
    provider = ReplayProvider(frames, clock)
    store, notifier = InMemoryStore(), RecordingNotifier()
    deps = Deps(
        data=provider,
        clock=clock,
        store=store,
        notify=notifier,
        strategies=[ActiveStrategy(TrendPullback(), mode="live")],
        risk=RiskChain(),
        kill_switch=KillSwitch(),
        calendar=FxCalendar(),
        account_equity=100000.0,
        account_currency="USD",
        risk_per_trade_pct=0.5,
    )
    at = datetime(2024, 1, 8, 21, 30, tzinfo=UTC)
    signals = on_candle_closed(CandleClosed(at=at, symbol=SYMBOL, timeframe="15m"), deps)
    rejected = [e for e in store.events if isinstance(e, DataRejected)]
    assert rejected == [], f"weekend gap wrongly rejected: {[e.problems for e in rejected]}"
    assert len(signals) == 1 and signals[0].side.value == "BUY"
