"""Unit tests for the orchestrator pipeline: stale-data gate tolerance."""

import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from tradingagent.adapters.clock import FakeClock
from tradingagent.adapters.data.replay_provider import ReplayProvider
from tradingagent.adapters.notify.console import RecordingNotifier
from tradingagent.adapters.storage.memory_store import InMemoryStore
from tradingagent.domain.events import CandleClosed
from tradingagent.guards.kill_switch import KillSwitch
from tradingagent.learning.overrides import OverrideStore
from tradingagent.pipeline.orchestrator import ActiveStrategy, Deps, on_candle_closed
from tradingagent.risk.chain import RiskChain
from tradingagent.risk.rules import MinRiskReward
from tradingagent.strategies import create_strategy
from tradingagent.utils.timeutils import timeframe_to_timedelta

SYMBOL = "EUR_USD"
TIMEFRAME = "15m"


def _bullish_candles() -> pd.DataFrame:
    """Three 15m candles where the LAST is bullish so DummyBullish emits a signal."""
    index = pd.date_range("2024-01-02 08:00", periods=3, freq="15min", tz="UTC")
    return pd.DataFrame(
        {
            "open": [1.1000, 1.0990, 1.1010],
            "high": [1.1010, 1.1020, 1.1060],
            "low": [1.0990, 1.0980, 1.1000],
            "close": [1.0990, 1.1010, 1.1050],
        },
        index=index,
    )


def _make_env(candles: pd.DataFrame, max_gap_bars: int | None = 2) -> Deps:
    # "Now" after the last candle closes so all data is available and closed.
    now = (
        candles.index[-1].to_pydatetime() + timeframe_to_timedelta(TIMEFRAME) + timedelta(minutes=5)
    )
    clock = FakeClock(now)
    provider = ReplayProvider({(SYMBOL, TIMEFRAME): candles}, clock)
    store = InMemoryStore()
    notifier = RecordingNotifier()
    return Deps(
        data=provider,
        clock=clock,
        store=store,
        notify=notifier,
        strategies=[ActiveStrategy(create_strategy("dummy_bullish"), mode="live")],
        risk=RiskChain([MinRiskReward(1.5)]),
        kill_switch=KillSwitch(),
        max_gap_bars=max_gap_bars,
        account_equity=100000.0,  # High equity for tests to avoid position sizing limits
        account_currency="USD",
        risk_per_trade_pct=0.5,
    )


def test_stale_data_within_tolerance_proceeds() -> None:
    """Candles exactly max_gap_bars behind should proceed (lag == max_gap_bars, not >)."""
    candles = _bullish_candles()
    last_close = candles.index[-1].to_pydatetime() + timeframe_to_timedelta(TIMEFRAME)
    # Event exactly `max_gap_bars` (2) bars after the latest closed candle: lag == 2, not > 2.
    event_at = last_close + 2 * timeframe_to_timedelta(TIMEFRAME)
    deps = _make_env(candles, max_gap_bars=2)
    event = CandleClosed(at=event_at, symbol=SYMBOL, timeframe=TIMEFRAME)
    signals = on_candle_closed(event, deps)
    assert len(signals) == 1
    assert signals[0].timestamp == last_close


def test_stale_data_beyond_tolerance_rejected() -> None:
    """Candles beyond max_gap_bars are rejected (fail-closed): no signals emitted."""
    candles = _bullish_candles()
    last_close = candles.index[-1].to_pydatetime() + timeframe_to_timedelta(TIMEFRAME)
    # Event 3 bars after the latest closed candle: lag 3 > max_gap_bars=2.
    event_at = last_close + 3 * timeframe_to_timedelta(TIMEFRAME)
    deps = _make_env(candles, max_gap_bars=2)
    event = CandleClosed(at=event_at, symbol=SYMBOL, timeframe=TIMEFRAME)
    signals = on_candle_closed(event, deps)
    # Fail-closed: stale data rejected, no signals processed
    assert signals == []


def test_provider_failure_returns_empty() -> None:
    """Provider failure (candles None) returns no signals but does not crash."""
    clock = FakeClock(datetime(2024, 1, 2, 9, 0, tzinfo=UTC))
    provider = ReplayProvider({}, clock)
    store = InMemoryStore()
    notifier = RecordingNotifier()
    deps = Deps(
        data=provider,
        clock=clock,
        store=store,
        notify=notifier,
        strategies=[ActiveStrategy(create_strategy("dummy_bullish"), mode="live")],
        risk=RiskChain([MinRiskReward(1.5)]),
        kill_switch=KillSwitch(),
        max_gap_bars=None,
        account_equity=100000.0,  # High equity for tests to avoid position sizing limits
        account_currency="USD",
        risk_per_trade_pct=0.5,
    )
    event_at = datetime(2024, 1, 2, 9, 0, tzinfo=UTC)
    event = CandleClosed(at=event_at, symbol=SYMBOL, timeframe=TIMEFRAME)
    signals = on_candle_closed(event, deps)
    assert signals == []


def test_max_bar_lag_bars_default_is_two() -> None:
    from tradingagent.config.schemas import MarketConfig

    market = MarketConfig()
    assert market.max_bar_lag_bars == 2


def test_a_small_account_is_sized_to_the_broker_minimum_and_reports_the_real_risk() -> None:
    """A $100 account cannot afford the 0.5% budget on a 0.0060 stop: the broker's 1,000-unit
    minimum applies, and the stored signal carries the risk it really has."""
    candles = _bullish_candles()
    deps = _make_env(candles)
    deps.account_equity = 100.0
    deps.risk_per_trade_pct = 0.5
    last_close = candles.index[-1].to_pydatetime() + timeframe_to_timedelta(TIMEFRAME)
    event = CandleClosed(at=last_close, symbol=SYMBOL, timeframe=TIMEFRAME)

    (signal,) = on_candle_closed(event, deps)

    assert signal.risk_distance == pytest.approx(0.0060)  # one candle range
    assert signal.units == 1000  # the broker's 0.01-lot minimum
    # the money the stop really costs: 1,000 units x 0.0060 = $6.00 of a $100 account
    assert signal.risk_pct == pytest.approx(6.0)
    assert signal.risk_pct > deps.risk_per_trade_pct  # truth, not the requested budget
    assert deps.store.all_signals()[0].units == 1000
    assert deps.store.all_signals()[0].risk_pct == pytest.approx(6.0)


def test_learning_demotion_beats_a_live_override() -> None:
    """A strategy in mode=live that the learning layer demoted produces no live alert.

    The demotion (learning layer channel) wins over the explicit live override:
    the signal is stored with mode shadow and never notified.
    """
    candles = _bullish_candles()
    now = (
        candles.index[-1].to_pydatetime() + timeframe_to_timedelta(TIMEFRAME) + timedelta(minutes=5)
    )
    clock = FakeClock(now)
    provider = ReplayProvider({(SYMBOL, TIMEFRAME): candles}, clock)
    store = InMemoryStore()
    notifier = RecordingNotifier()
    overrides = OverrideStore(Path(tempfile.mkdtemp()) / "overrides.json")
    overrides.demote("dummy_bullish", "bad performance", now)
    deps = Deps(
        data=provider,
        clock=clock,
        store=store,
        notify=notifier,
        strategies=[ActiveStrategy(create_strategy("dummy_bullish"), mode="live")],
        risk=RiskChain([MinRiskReward(1.5)]),
        kill_switch=KillSwitch(),
        overrides=overrides,
        max_gap_bars=2,
        account_equity=100000.0,
        account_currency="USD",
        risk_per_trade_pct=0.5,
    )
    event_at = candles.index[-1].to_pydatetime() + timeframe_to_timedelta(TIMEFRAME)
    event = CandleClosed(at=event_at, symbol=SYMBOL, timeframe=TIMEFRAME)
    signals = on_candle_closed(event, deps)
    # A signal is still generated and stored, but as shadow (never live, never alerted).
    assert len(signals) == 1 and signals[0].mode == "shadow"
    stored = deps.store.all_signals()
    assert stored and stored[0].mode == "shadow"
    assert notifier.messages == []
