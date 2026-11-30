from collections.abc import Sequence
from dataclasses import replace
from datetime import timedelta

import pandas as pd

from tests.conftest import Env
from tradingagent.backtest.runner import run_replay
from tradingagent.domain.events import (
    CandleClosed,
    ComponentError,
    DataRejected,
    OutcomeResolved,
    SignalApproved,
    SignalRejected,
    SignalSuppressed,
)
from tradingagent.domain.models import Signal, StrategyContext
from tradingagent.pipeline.orchestrator import ActiveStrategy, on_candle_closed
from tradingagent.risk.chain import RiskChain
from tradingagent.risk.rules import MaxOpenSignals, MinRiskReward
from tradingagent.selftest.golden import (
    GOLDEN_SYMBOL,
    GOLDEN_TIMEFRAME,
    expected_dummy_signal_times,
)
from tradingagent.strategies import create_strategy


def replay(env: Env) -> list[Signal]:
    result = run_replay(env.deps, env.clock, env.provider, GOLDEN_SYMBOL, GOLDEN_TIMEFRAME)
    return list(result.signals)


def events_of(env: Env, kind: type) -> list:
    return [e for e in env.store.events if isinstance(e, kind)]


def test_full_replay_matches_independent_expectation(env: Env) -> None:
    signals = replay(env)
    assert [s.timestamp for s in signals] == expected_dummy_signal_times(
        env.candles, GOLDEN_TIMEFRAME
    )
    assert len(signals) == len(env.store.all_signals())
    # one alert per signal plus one per resolved signal
    assert len(env.notifier.messages) == len(signals) + len(env.store.get_outcomes())
    assert len(events_of(env, CandleClosed)) == len(env.candles)


def test_signal_entry_is_the_closed_candle_close(env: Env) -> None:
    for signal in replay(env):
        candle_open = signal.timestamp - timedelta(minutes=15)
        assert signal.entry == env.candles.loc[candle_open, "close"]


def test_shadow_mode_stores_but_never_notifies(candles: pd.DataFrame) -> None:
    env = Env(candles, mode="shadow")
    signals = replay(env)
    assert signals and not env.notifier.messages
    assert all(not e.delivered for e in events_of(env, SignalApproved))


def test_reprocessing_a_candle_is_idempotent(env: Env) -> None:
    # stop exactly on a candle that produced a signal, then process that same candle again
    signal_time = expected_dummy_signal_times(env.candles, GOLDEN_TIMEFRAME)[-1]
    first = run_replay(
        env.deps, env.clock, env.provider, GOLDEN_SYMBOL, GOLDEN_TIMEFRAME, end=signal_time
    )
    assert first.signals[-1].timestamp == signal_time
    stored_before = len(env.store.all_signals())
    messages_before = len(env.notifier.messages)
    again = CandleClosed(at=signal_time, symbol=GOLDEN_SYMBOL, timeframe=GOLDEN_TIMEFRAME)
    assert on_candle_closed(again, env.deps) == []
    assert len(env.store.all_signals()) == stored_before
    assert len(env.notifier.messages) == messages_before  # and no duplicate alert


def test_risk_rejections_are_logged_and_nothing_is_stored(env: Env) -> None:
    env.deps.risk = RiskChain([MinRiskReward(3.0)])  # dummy strategy gives R:R 2.0
    assert replay(env) == []
    rejected = events_of(env, SignalRejected)
    assert rejected and all(e.rule == "min_risk_reward" for e in rejected)
    assert not env.store.all_signals() and not env.notifier.messages


def test_max_open_signals_caps_the_book(env: Env) -> None:
    env.deps.risk = RiskChain([MaxOpenSignals(2)])
    peak = 0

    def watch(event: object) -> None:
        nonlocal peak
        if isinstance(event, SignalApproved):
            peak = max(peak, len(env.store.get_open_signals()))

    env.deps.bus.subscribe(watch)
    replay(env)
    assert peak == 2  # never more than 2 open at once, and the cap was reached
    assert any(e.rule == "max_open_signals" for e in events_of(env, SignalRejected))
    assert events_of(env, OutcomeResolved)  # closed signals free up room


def test_kill_switch_blocks_everything(env: Env) -> None:
    env.kill_switch.engage("manual pause")
    assert replay(env) == []
    suppressed = events_of(env, SignalSuppressed)
    assert len(suppressed) == len(env.candles) and "kill switch" in suppressed[0].reason


def test_stale_data_is_rejected_with_admin_alert(env: Env) -> None:
    env.deps.max_gap_bars = 2  # the shipped tolerance
    last_close = env.provider.close_times(GOLDEN_SYMBOL, GOLDEN_TIMEFRAME)[-1]
    at = last_close + timedelta(minutes=45)  # three bars behind: stale
    env.clock.set(at)
    event = CandleClosed(at=at, symbol=GOLDEN_SYMBOL, timeframe=GOLDEN_TIMEFRAME)
    assert on_candle_closed(event, env.deps) == []
    rejected = events_of(env, DataRejected)
    assert rejected and "stale" in rejected[0].problems[0]
    assert env.notifier.admin_messages


def test_gap_in_data_is_rejected_when_enabled(candles: pd.DataFrame) -> None:
    gappy = candles.drop(candles.index[20:30])
    env = Env(gappy)
    env.deps.max_gap_bars = 3
    run_replay(env.deps, env.clock, env.provider, GOLDEN_SYMBOL, GOLDEN_TIMEFRAME)
    assert any("gap" in e.problems[0] for e in events_of(env, DataRejected))


class _BlockAll:
    name = "block_all"

    def blocked(self, event: CandleClosed, candles: pd.DataFrame) -> str | None:
        return "test blackout"


def test_market_filter_suppresses_signals(env: Env) -> None:
    from tradingagent.filters.chain import FilterChain

    env.deps.filters = FilterChain([_BlockAll()])
    assert replay(env) == []
    assert "block_all: test blackout" in events_of(env, SignalSuppressed)[0].reason


class _Exploding:
    name = "exploding"
    version = "0"
    warmup_bars = 1

    def generate(self, candles: pd.DataFrame, ctx: StrategyContext) -> Sequence[Signal]:
        raise RuntimeError("strategy bug")


def test_failing_strategy_does_not_stop_the_others(env: Env) -> None:
    env.deps.strategies.insert(0, ActiveStrategy(_Exploding(), mode="live"))
    signals = replay(env)
    assert signals  # the healthy strategy still produced signals
    errors = events_of(env, ComponentError)
    assert errors and errors[0].component == "exploding"
    assert env.notifier.admin_messages


def test_two_strategies_on_the_same_candle_get_distinct_ids(env: Env) -> None:
    class Twin:
        name = "twin"
        version = "1"
        warmup_bars = 2

        def generate(self, candles: pd.DataFrame, ctx: StrategyContext) -> Sequence[Signal]:
            base = create_strategy("dummy_bullish").generate(candles, ctx)
            return [replace(sig, strategy="twin") for sig in base]

    env.deps.strategies.append(ActiveStrategy(Twin(), mode="live"))
    replay(env)
    ids = [sig.id for sig in env.store.all_signals()]
    assert len(ids) == len(set(ids))
    assert {sig.strategy for sig in env.store.all_signals()} == {"dummy_bullish", "twin"}
