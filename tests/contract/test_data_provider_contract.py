"""Contract every DataProvider adapter must satisfy. New adapters (OANDA, MT5, ccxt) are added
to the `providers` fixture and must pass the same suite."""

from datetime import timedelta

import pandas as pd
import pytest

from tests.unit.live_fakes import twelvedata_get, yahoo_get
from tests.unit.test_adapters_http import fake_get
from tradingagent.adapters.clock import FakeClock
from tradingagent.adapters.data.oanda_provider import OandaProvider
from tradingagent.adapters.data.replay_provider import ReplayProvider
from tradingagent.adapters.data.twelvedata_provider import TwelveDataProvider
from tradingagent.adapters.data.yahoo_provider import YahooProvider
from tradingagent.ports import DataProvider
from tradingagent.utils.timeutils import timeframe_to_timedelta


@pytest.fixture(params=["replay", "oanda", "twelvedata", "yahoo"])
def provider_and_clock(request: pytest.FixtureRequest, candles: pd.DataFrame):
    clock = FakeClock(candles.index[20].to_pydatetime() + timedelta(minutes=7))
    if request.param == "replay":
        return ReplayProvider({("EUR_USD", "15m"): candles}, clock), clock
    if request.param == "twelvedata":
        return TwelveDataProvider("key", clock, get=twelvedata_get(candles, clock)), clock
    if request.param == "yahoo":
        return YahooProvider(clock, get=yahoo_get(candles, clock)), clock
    return OandaProvider("key", clock, get=fake_get([], clock)), clock


def test_implements_port(provider_and_clock) -> None:
    provider, _ = provider_and_clock
    assert isinstance(provider, DataProvider)


def test_returns_only_closed_candles(provider_and_clock) -> None:
    provider, clock = provider_and_clock
    out = provider.get_candles("EUR_USD", "15m", 500)
    assert not out.empty
    assert (out.index + timeframe_to_timedelta("15m") <= pd.Timestamp(clock.now())).all()


def test_sorted_utc_and_limit_respected(provider_and_clock) -> None:
    provider, _ = provider_and_clock
    out = provider.get_candles("EUR_USD", "15m", 5)
    assert len(out) == 5
    assert out.index.is_monotonic_increasing and out.index.tz is not None
    assert {"open", "high", "low", "close"} <= set(out.columns)


def test_returned_frame_is_a_copy(provider_and_clock) -> None:
    provider, _ = provider_and_clock
    first = provider.get_candles("EUR_USD", "15m", 5)
    first.iloc[:, :] = 0.0
    again = provider.get_candles("EUR_USD", "15m", 5)
    assert (again["close"] > 0).all()
