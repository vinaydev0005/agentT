"""Failure injection: outages and bad data must degrade safely, never crash the run loop."""

import numpy as np
import pandas as pd
import pytest

from tests.conftest import Env
from tradingagent.backtest.runner import run_replay
from tradingagent.domain.events import ComponentError, DataRejected, SignalApproved
from tradingagent.domain.models import Signal
from tradingagent.selftest.golden import GOLDEN_SYMBOL, GOLDEN_TIMEFRAME


def run(env: Env):
    return run_replay(env.deps, env.clock, env.provider, GOLDEN_SYMBOL, GOLDEN_TIMEFRAME)


def kinds(env: Env, kind: type) -> list:
    return [e for e in env.store.events if isinstance(e, kind)]


class _DownProvider:
    def get_candles(self, *args: object, **kwargs: object) -> pd.DataFrame:
        raise ConnectionError("exchange unreachable")


def test_provider_outage_is_contained(env: Env) -> None:
    env.deps.data = _DownProvider()  # type: ignore[assignment]
    result = run(env)
    assert result.signals == () and result.candles_processed == len(env.candles)
    errors = kinds(env, ComponentError)
    assert errors and errors[0].component == "data_provider"
    assert env.notifier.admin_messages


class _BrokenNotifier:
    def send(self, message: str, level: str = "info") -> None:
        raise TimeoutError("telegram down")

    def send_admin(self, message: str) -> None:
        raise TimeoutError("telegram down")


def test_notifier_outage_keeps_signals_stored(env: Env) -> None:
    env.deps.notify = _BrokenNotifier()  # type: ignore[assignment]
    result = run(env)
    assert result.signals and len(env.store.all_signals()) == len(result.signals)
    assert all(not e.delivered for e in kinds(env, SignalApproved))
    assert any(e.component == "notifier" for e in kinds(env, ComponentError))


def test_admin_notifier_failure_does_not_crash(env: Env) -> None:
    env.deps.notify = _BrokenNotifier()  # type: ignore[assignment]
    env.deps.data = _DownProvider()  # type: ignore[assignment]
    assert run(env).signals == ()


class _BrokenExecution:
    def route(self, signal: Signal) -> None:
        raise RuntimeError("broker rejected order")


def test_execution_failure_is_contained(env: Env) -> None:
    env.deps.execution = _BrokenExecution()
    assert run(env).signals
    assert any(e.component == "execution" for e in kinds(env, ComponentError))


def test_corrupted_candles_never_reach_the_strategy(candles: pd.DataFrame) -> None:
    corrupted = candles.copy()
    corrupted.iloc[10, corrupted.columns.get_loc("close")] = np.nan
    env = Env(corrupted)
    run(env)
    assert kinds(env, DataRejected)
    # no signal may be built from the window that contains the corrupted candle
    bad_open = corrupted.index[10]
    assert all(s.timestamp - pd.Timedelta(minutes=15) != bad_open for s in env.store.all_signals())


@pytest.mark.parametrize("n_bad", [1, 5])
def test_subscriber_failures_do_not_stop_trading(env: Env, n_bad: int) -> None:
    def bad(_: object) -> None:
        raise RuntimeError("dashboard crashed")

    for _ in range(n_bad):
        env.deps.bus.subscribe(bad)
    assert run(env).signals
    assert len(env.deps.bus.subscriber_errors) >= n_bad
