from __future__ import annotations

import os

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

CREDENTIAL_ENV = (
    "OANDA_API_KEY",
    "TWELVEDATA_API_KEY",
    "TELEGRAM_BOT_TOKEN",
    "TELEGRAM_CHAT_ID",
    "TELEGRAM_ADMIN_CHAT_ID",
    "ACCOUNT_EQUITY",
    "HEALTHCHECK_URL",
)


@pytest.fixture(autouse=True)
def isolated_environment():
    """Run every test with a clean slate for credentials.

    The shell that runs the suite may hold real keys; a test that expects "no API key"
    must not see them, and a test must not leave keys behind for the next one.
    """
    saved = {key: os.environ.get(key) for key in CREDENTIAL_ENV}
    for key in CREDENTIAL_ENV:
        os.environ.pop(key, None)
    try:
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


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
        self.kill_switch = KillSwitch(clock=self.clock)
        self.deps = Deps(
            data=self.provider,
            clock=self.clock,
            store=self.store,
            notify=self.notifier,
            strategies=[ActiveStrategy(create_strategy("dummy_bullish"), mode=mode)],  # type: ignore[arg-type]
            risk=RiskChain([MinRiskReward(1.5)]),
            kill_switch=self.kill_switch,
            account_equity=100000.0,  # High equity for golden test to avoid position sizing limits
            account_currency="USD",
            risk_per_trade_pct=0.5,
        )


@pytest.fixture
def env(candles: pd.DataFrame) -> Env:
    return Env(candles)
