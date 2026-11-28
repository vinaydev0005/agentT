from __future__ import annotations

import pandas as pd
import pytest

from tradingagent.adapters.clock import FakeClock
from tradingagent.adapters.data.replay_provider import ReplayProvider
from tradingagent.adapters.notify.console import RecordingNotifier
from tradingagent.adapters.storage.memory_store import InMemoryStore
from tradingagent.guards.kill_switch import KillSwitch
from tradingagent.pipeline.orchestrator import ActiveStrategy, Deps
from tradingagent.risk.chain import RiskChain
from tradingagent.risk.rules import MinRiskReward
from tradingagent.selftest.golden import GOLDEN_SYMBOL, GOLDEN_TIMEFRAME, golden_candles
from tradingagent.strategies import create_strategy


@pytest.fixture
def candles() -> pd.DataFrame:
    return golden_candles()


class Env:
    """Bundle of wired-up objects for pipeline tests."""

    def __init__(self, candles: pd.DataFrame, mode: str = "live") -> None:
        self.candles = candles
        self.clock = FakeClock(candles.index[0].to_pydatetime())
        self.provider = ReplayProvider({(GOLDEN_SYMBOL, GOLDEN_TIMEFRAME): candles}, self.clock)
        self.store = InMemoryStore()
        self.notifier = RecordingNotifier()
        self.kill_switch = KillSwitch()
        self.deps = Deps(
            data=self.provider,
            clock=self.clock,
            store=self.store,
            notify=self.notifier,
            strategies=[ActiveStrategy(create_strategy("dummy_bullish"), mode=mode)],  # type: ignore[arg-type]
            risk=RiskChain([MinRiskReward(1.5)]),
            kill_switch=self.kill_switch,
        )


@pytest.fixture
def env(candles: pd.DataFrame) -> Env:
    return Env(candles)
