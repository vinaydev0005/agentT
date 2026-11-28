import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd
import pytest

from tests.unit.live_fakes import failing_get, twelvedata_get, yahoo_get
from tradingagent.adapters.clock import FakeClock
from tradingagent.adapters.data.caching import CachingProvider
from tradingagent.adapters.data.fallback import FallbackProvider
from tradingagent.adapters.data.ratelimit import RequestBudget, budgeted_get
from tradingagent.adapters.data.replay_provider import ReplayProvider
from tradingagent.adapters.data.spread import AssumedSpreadProvider
from tradingagent.adapters.data.twelvedata_provider import (
    TwelveDataProvider,
    parse_time_series,
    to_twelvedata_symbol,
)
from tradingagent.adapters.data.yahoo_provider import (
    YahooProvider,
    parse_chart,
    range_for,
    to_yahoo_symbol,
)
from tradingagent.adapters.storage.candle_archive import CandleArchive
from tradingagent.domain.errors import DataUnavailableError
from tradingagent.fx.calendar import FxCalendar

KEY = "SECRET-TD-KEY"
T0 = datetime(2024, 1, 2, 8, 0, tzinfo=UTC)


@pytest.fixture
def clock(candles: pd.DataFrame) -> FakeClock:
    return FakeClock(candles.index[20].to_pydatetime() + timedelta(minutes=7))  # candle 20 forming


# ---------------------------------------------------------------- Twelve Data
def test_twelvedata_request_shape_and_secret_handling(candles, clock) -> None:
    requests: list = []
    provider = TwelveDataProvider(KEY, clock, get=twelvedata_get(candles, clock, requests))
    provider.get_candles("EUR_USD", "15m", 10)
    url, headers = requests[0]
    query = parse_qs(urlparse(url).query)
    assert urlparse(url).path == "/time_series" and urlparse(url).netloc == "api.twelvedata.com"
    assert query["symbol"] == ["EUR/USD"] and query["interval"] == ["15min"]
    assert query["outputsize"] == ["11"] and query["timezone"] == ["UTC"]
    assert KEY not in url and headers["Authorization"] == f"apikey {KEY}"


def test_twelvedata_returns_sorted_closed_candles_only(candles, clock) -> None:
    out = TwelveDataProvider(KEY, clock, get=twelvedata_get(candles, clock)).get_candles(
        "EUR_USD", "15m", 500
    )
    assert out.index.is_monotonic_increasing and out.index[-1] == candles.index[19]  # #20 forming
    assert out["close"].iloc[-1] == pytest.approx(candles["close"].iloc[19], abs=1e-5)
    assert (
        len(
            TwelveDataProvider(KEY, clock, get=twelvedata_get(candles, clock)).get_candles(
                "EUR_USD", "15m", 5
            )
        )
        == 5
    )


def test_twelvedata_end_parameter(candles, clock) -> None:
    requests: list = []
    provider = TwelveDataProvider(KEY, clock, get=twelvedata_get(candles, clock, requests))
    end = candles.index[9].to_pydatetime() + timedelta(minutes=15)
    out = provider.get_candles("EUR_USD", "15m", 500, end=end)
    assert "end_date=" in requests[0][0] and out.index[-1] <= pd.Timestamp(end)


def test_twelvedata_symbol_and_timeframes() -> None:
    assert to_twelvedata_symbol("XAU_USD") == "XAU/USD"
    with pytest.raises(DataUnavailableError):
        TwelveDataProvider(KEY, FakeClock(T0), get=failing_get(200)).get_candles("EUR_USD", "7m", 5)
    with pytest.raises(ValueError):
        TwelveDataProvider("", FakeClock(T0))


@pytest.mark.parametrize(
    ("status", "body", "expected"),
    [
        (
            200,
            '{"code": 429, "message": "You have run out of API credits", "status": "error"}',
            "429",
        ),
        (200, '{"code": 401, "message": "apikey is invalid", "status": "error"}', "401"),
        (500, "Internal Server Error", "HTTP 500"),
    ],
)
def test_twelvedata_errors_are_clear_and_never_leak_the_key(status, body, expected) -> None:
    provider = TwelveDataProvider(KEY, FakeClock(T0), get=failing_get(status, body))
    with pytest.raises(DataUnavailableError, match=expected) as info:
        provider.get_candles("EUR_USD", "15m", 5)
    assert KEY not in str(info.value)


def test_twelvedata_network_failure_does_not_leak_headers() -> None:
    def boom(url, headers):
        raise ConnectionError(f"failed {headers}")

    with pytest.raises(DataUnavailableError) as info:
        TwelveDataProvider(KEY, FakeClock(T0), get=boom).get_candles("EUR_USD", "15m", 5)
    assert KEY not in str(info.value)


def test_twelvedata_parser_edge_cases() -> None:
    assert parse_time_series('{"values": [], "status": "ok"}').empty
    one = parse_time_series(
        '{"values": [{"datetime": "2024-01-02 08:00:00", "open": "1.1", "high": "1.2",'
        ' "low": "1.0", "close": "1.15"}], "status": "ok"}'
    )
    assert one["volume"].iloc[0] == 0.0 and one.index[0] == pd.Timestamp(
        "2024-01-02 08:00", tz="UTC"
    )
    for bad in ("not json", "{}", '{"values": [{"datetime": "x"}]}', '{"values": 5}', "[]"):
        with pytest.raises(DataUnavailableError):
            parse_time_series(bad)


# ---------------------------------------------------------------- Yahoo
def test_yahoo_request_shape(candles, clock) -> None:
    requests: list = []
    YahooProvider(clock, get=yahoo_get(candles, clock, requests)).get_candles("EUR_USD", "15m", 500)
    url, headers = requests[0]
    query = parse_qs(urlparse(url).query)
    assert urlparse(url).path == "/v8/finance/chart/EURUSD=X"
    assert query["interval"] == ["15m"] and query["range"] == ["1mo"]
    assert "Mozilla" in headers["User-Agent"]
    requests.clear()
    YahooProvider(clock, get=yahoo_get(candles, clock, requests)).get_candles("EUR_USD", "1h", 500)
    query = parse_qs(urlparse(requests[0][0]).query)
    assert query["interval"] == ["60m"] and query["range"] == ["3mo"]


def test_yahoo_symbols_and_ranges() -> None:
    assert to_yahoo_symbol("EUR_USD") == "EURUSD=X" and to_yahoo_symbol("XAU_USD") == "XAUUSD=X"
    assert to_yahoo_symbol("USD_JPY", {"USD_JPY": "JPY=X"}) == "JPY=X"
    assert range_for("15m", 500) == "1mo" and range_for("15m", 50) == "5d"
    assert (
        range_for("1m", 200) == "5d" and range_for("1m", 5000) == "5d"
    )  # capped by Yahoo's 7 days
    assert range_for("1h", 5000) == "1y"


def test_yahoo_returns_closed_candles_and_drops_null_holes(candles, clock) -> None:
    out = YahooProvider(clock, get=yahoo_get(candles, clock, null_rows=(5,))).get_candles(
        "EUR_USD", "15m", 500
    )
    assert out.index[-1] == candles.index[19]  # the forming candle is excluded
    assert candles.index[5] not in out.index and len(out) == 19  # null row dropped, not invented
    assert out["close"].isna().sum() == 0


@pytest.mark.parametrize(
    ("status", "body", "expected"),
    [
        (429, "Too Many Requests", "HTTP 429"),
        (
            200,
            '{"chart": {"result": null, "error": {"code": "Not Found", "description": "x"}}}',
            "Not Found",
        ),
        (200, '{"chart": {"result": [], "error": null}}', "no result"),
    ],
)
def test_yahoo_errors(status, body, expected) -> None:
    with pytest.raises(DataUnavailableError, match=expected):
        YahooProvider(FakeClock(T0), get=failing_get(status, body)).get_candles("EUR_USD", "15m", 5)


def test_yahoo_parser_and_unsupported_timeframe() -> None:
    for bad in ("nope", "{}", '{"chart": {"result": [{}], "error": null}}'):
        with pytest.raises(DataUnavailableError):
            parse_chart(bad)
    with pytest.raises(DataUnavailableError):
        YahooProvider(FakeClock(T0), get=failing_get(200)).get_candles("EUR_USD", "4h", 5)
    empty = parse_chart(
        '{"chart": {"result": [{"timestamp": [], "indicators": {"quote": [{}]}}], "error": null}}'
    )
    assert empty.empty


# ---------------------------------------------------------------- request budget
def make_budget(per_minute=3, per_day=None, **kw):
    clock = FakeClock(T0)
    sleeps: list[float] = []

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock.advance(timedelta(seconds=seconds))

    return RequestBudget(per_minute, per_day, clock, sleep=sleep, **kw), clock, sleeps


def test_budget_paces_requests_to_the_per_minute_limit() -> None:
    budget, clock, sleeps = make_budget(3)
    for _ in range(3):
        budget.acquire()
    assert sleeps == []
    budget.acquire()  # the 4th inside one minute must wait for the window to free up
    assert len(sleeps) == 1 and 59 < sleeps[0] <= 61
    assert (clock.now() - T0).total_seconds() >= 60


def test_budget_daily_cap_resets_each_utc_day_and_survives_restarts(tmp_path: Path) -> None:
    state = tmp_path / "budget.json"
    budget, clock, _ = make_budget(100, 5, state_path=state)
    for _ in range(5):
        budget.acquire()
    with pytest.raises(DataUnavailableError, match="daily request budget"):
        budget.acquire()
    again = RequestBudget(100, 5, clock, state_path=state)  # a restarted process
    with pytest.raises(DataUnavailableError, match="daily request budget"):
        again.acquire()
    clock.set(T0 + timedelta(days=1))
    again.acquire()  # new UTC day
    assert again.used_today == 1


def test_budget_validation_and_wait_limit() -> None:
    clock = FakeClock(T0)
    for args in ((0, None), (1, 0)):
        with pytest.raises(ValueError):
            RequestBudget(*args, clock)
    impatient = RequestBudget(1, None, clock, sleep=lambda s: None, max_wait=5)
    impatient.acquire()
    with pytest.raises(DataUnavailableError, match="too long"):
        impatient.acquire()


def test_budgeted_get_counts_every_request() -> None:
    budget, _, _ = make_budget(100, 2)
    get = budgeted_get(lambda url, headers: (200, "ok"), budget)
    assert get("u", {}) == (200, "ok") and get("u", {}) == (200, "ok")
    with pytest.raises(DataUnavailableError):
        get("u", {})


# ---------------------------------------------------------------- cache
class Counting:
    def __init__(self, inner) -> None:
        self.inner, self.calls = inner, 0

    def get_candles(self, *args, **kwargs):
        self.calls += 1
        return self.inner.get_candles(*args, **kwargs)


def test_cache_serves_repeat_requests_until_a_new_candle_can_have_closed(candles) -> None:
    clock = FakeClock(candles.index[20].to_pydatetime() + timedelta(minutes=16))  # candle 20 closed
    inner = Counting(ReplayProvider({("EUR_USD", "15m"): candles}, clock))
    cache = CachingProvider(inner, clock)
    first = cache.get_candles("EUR_USD", "15m", 100)
    clock.advance(
        timedelta(minutes=10)
    )  # candle 21 closes 20 minutes after candle 20 closed... not yet
    second = cache.get_candles("EUR_USD", "15m", 100)
    assert inner.calls == 1 and cache.hits == 1 and first.equals(second)
    clock.advance(timedelta(minutes=10))  # now candle 21 has closed
    third = cache.get_candles("EUR_USD", "15m", 100)
    assert inner.calls == 2 and third.index[-1] == candles.index[21]


def test_cache_respects_limits_ends_and_returns_copies(candles) -> None:
    clock = FakeClock(candles.index[30].to_pydatetime() + timedelta(minutes=16))
    inner = Counting(ReplayProvider({("EUR_USD", "15m"): candles}, clock))
    cache = CachingProvider(inner, clock)
    small = cache.get_candles("EUR_USD", "15m", 5)
    assert len(small) == 5
    big = cache.get_candles("EUR_USD", "15m", 20)  # needs more than was cached: refetch
    assert inner.calls == 2 and len(big) == 20
    assert len(cache.get_candles("EUR_USD", "15m", 5)) == 5 and inner.calls == 2  # smaller: served
    cache.get_candles("EUR_USD", "15m", 5, end=clock.now())
    assert inner.calls == 3  # explicit end bypasses the cache
    mine = cache.get_candles("EUR_USD", "15m", 5)
    mine.iloc[:, :] = 0.0
    assert (cache.get_candles("EUR_USD", "15m", 5)["close"] > 0).all()


def test_cache_does_not_keep_empty_answers(candles) -> None:
    clock = FakeClock(T0)
    inner = Counting(ReplayProvider({("EUR_USD", "15m"): candles}, clock))
    cache = CachingProvider(inner, clock)  # clock before any candle has closed: empty frame
    assert cache.get_candles("EUR_USD", "15m", 5).empty
    cache.get_candles("EUR_USD", "15m", 5)
    assert inner.calls == 2


# ---------------------------------------------------------------- fallback
class Broken:
    def get_candles(self, *args, **kwargs):
        raise DataUnavailableError("down")


def provider_at(candles, clock, upto: int):
    return ReplayProvider({("EUR_USD", "15m"): candles.iloc[: upto + 1]}, clock)


def test_fallback_uses_the_next_source_when_one_fails_or_is_stale(candles) -> None:
    clock = FakeClock(candles.index[30].to_pydatetime() + timedelta(minutes=15, seconds=5))
    good = provider_at(candles, clock, 30)
    stale = provider_at(candles, clock, 27)  # three candles behind
    chain = FallbackProvider([("primary", Broken()), ("backup", good)], clock)
    assert chain.get_candles("EUR_USD", "15m", 10).index[-1] == candles.index[30]
    assert chain.last_source == "backup" and "primary: down" in chain.last_errors[0]
    chain = FallbackProvider([("slow", stale), ("backup", good)], clock)
    assert chain.get_candles("EUR_USD", "15m", 10).index[-1] == candles.index[30]
    assert chain.last_source == "backup" and "stale" in chain.last_errors[0]
    first = FallbackProvider([("fresh", good), ("slow", stale)], clock)
    first.get_candles("EUR_USD", "15m", 10)
    assert first.last_source == "fresh" and first.last_errors == []


def test_fallback_when_everything_is_stale_or_down(candles) -> None:
    clock = FakeClock(candles.index[30].to_pydatetime() + timedelta(minutes=15, seconds=5))
    a, b = provider_at(candles, clock, 25), provider_at(candles, clock, 27)
    chain = FallbackProvider([("a", a), ("b", b)], clock)
    assert chain.get_candles("EUR_USD", "15m", 10).index[-1] == candles.index[27]  # the freshest
    assert chain.last_source == "b"
    with pytest.raises(DataUnavailableError, match="all data sources failed"):
        FallbackProvider([("a", Broken()), ("b", Broken())], clock).get_candles("EUR_USD", "15m", 5)
    with pytest.raises(ValueError):
        FallbackProvider([], clock)


def test_fallback_does_not_demand_fresh_data_while_the_market_is_closed(candles) -> None:
    saturday = FakeClock(datetime(2024, 1, 6, 12, 0, tzinfo=UTC))
    old = ReplayProvider({("EUR_USD", "15m"): candles}, saturday)
    chain = FallbackProvider([("a", old), ("b", Broken())], saturday, FxCalendar())
    chain.get_candles("EUR_USD", "15m", 5)
    assert chain.last_source == "a" and chain.last_errors == []  # no stale complaint, b untouched


# ---------------------------------------------------------------- assumed spread
def test_assumed_spread_adds_bid_ask_and_marks_them(candles, clock) -> None:
    inner = ReplayProvider({("EUR_USD", "15m"): candles, ("USD_JPY", "15m"): candles}, clock)
    out = AssumedSpreadProvider(inner, 2.0).get_candles("EUR_USD", "15m", 10)
    assert (out["ask_close"] - out["bid_close"]).round(8).eq(0.0002).all()
    assert out["synthetic_spread"].eq(1.0).all()
    jpy = AssumedSpreadProvider(inner, 2.0).get_candles("USD_JPY", "15m", 10)
    assert (
        (jpy["ask_close"] - jpy["bid_close"]).round(8).eq(0.02).all()
    )  # pip size follows the pair
    with pytest.raises(ValueError):
        AssumedSpreadProvider(inner, -1)
    real = candles.assign(bid_close=candles.close - 0.0001, ask_close=candles.close + 0.0001)
    keep = AssumedSpreadProvider(ReplayProvider({("EUR_USD", "15m"): real}, clock), 5.0)
    assert (
        "synthetic_spread" not in keep.get_candles("EUR_USD", "15m", 10).columns
    )  # real quotes win
    assert (
        AssumedSpreadProvider(ReplayProvider({("EUR_USD", "15m"): candles}, FakeClock(T0)), 1.0)
        .get_candles("EUR_USD", "15m", 5)
        .empty
    )


def test_the_archive_never_stores_invented_quotes(tmp_path: Path, candles, clock) -> None:
    inner = ReplayProvider({("EUR_USD", "15m"): candles}, clock)
    frame = AssumedSpreadProvider(inner, 1.0).get_candles("EUR_USD", "15m", 10)
    archive = CandleArchive(tmp_path)
    archive.add("EUR_USD", "15m", frame)
    stored = archive.load("EUR_USD", "15m")
    assert list(stored.columns) == list(candles.columns) and len(stored) == len(frame)
    real = candles.assign(bid_close=candles.close - 0.0001, ask_close=candles.close + 0.0001)
    archive.add("EUR_USD", "1h", real)
    assert "bid_close" in archive.load("EUR_USD", "1h").columns  # real quotes ARE kept
    assert json  # (imported for the fakes' symmetry)
