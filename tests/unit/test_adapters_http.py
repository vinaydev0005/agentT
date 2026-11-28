import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd
import pytest

from tradingagent.adapters.clock import FakeClock
from tradingagent.adapters.data.oanda_provider import OandaProvider, parse_candles
from tradingagent.adapters.notify.telegram import NotifierError, TelegramNotifier
from tradingagent.domain.errors import DataUnavailableError
from tradingagent.ports import DataProvider, Notifier

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "oanda_eur_usd_m15.json"
SECRET = "SECRET-KEY-123"


def fake_get(requests: list, clock: FakeClock | None = None):
    """Behaves like OANDA: the last `count` candles (optionally ending at `to`). With a clock it
    only knows candles that have started by then, like the real API (forming one included)."""
    doc = json.loads(FIXTURE.read_text())

    def get(url: str, headers) -> tuple[int, str]:
        requests.append((url, dict(headers)))
        query = parse_qs(urlparse(url).query)
        candles = doc["candles"]
        if clock is not None:
            candles = [c for c in candles if pd.Timestamp(c["time"]) <= pd.Timestamp(clock.now())]
        if "to" in query:
            candles = [c for c in candles if c["time"] <= query["to"][0]]
        count = int(query["count"][0])
        return 200, json.dumps({**doc, "candles": candles[-count:]})

    return get


def provider(clock: FakeClock, requests: list | None = None) -> OandaProvider:
    return OandaProvider(SECRET, clock, get=fake_get(requests if requests is not None else []))


def clock_after_all() -> FakeClock:
    return FakeClock(datetime(2024, 1, 3, 0, 0, tzinfo=UTC))


def test_parse_recorded_response() -> None:
    frame = parse_candles(FIXTURE.read_text())
    assert len(frame) == 39  # the 40th candle is flagged incomplete and dropped
    assert {"open", "high", "low", "close", "bid_close", "ask_close", "volume"} <= set(
        frame.columns
    )
    assert (frame["ask_close"] > frame["bid_close"]).all()
    assert frame.index.tz is not None and frame.index.is_monotonic_increasing
    assert frame["close"].iloc[0] == pytest.approx(1.10)


def test_oanda_provider_satisfies_the_data_provider_port() -> None:
    assert isinstance(provider(clock_after_all()), DataProvider)


def test_request_shape_and_auth_header() -> None:
    requests: list = []
    provider(clock_after_all(), requests).get_candles("EUR_USD", "15m", 10)
    url, headers = requests[0]
    query = parse_qs(urlparse(url).query)
    assert urlparse(url).path == "/v3/instruments/EUR_USD/candles"
    assert (
        query["granularity"] == ["M15"] and query["price"] == ["MBA"] and query["count"] == ["11"]
    )
    assert headers["Authorization"] == f"Bearer {SECRET}"
    assert "api-fxpractice" in url


def test_returns_only_closed_candles_even_if_api_misreports() -> None:
    frame_all = parse_candles(FIXTURE.read_text())
    clock = FakeClock(frame_all.index[9].to_pydatetime() + timedelta(minutes=20))
    out = provider(clock).get_candles("EUR_USD", "15m", 500)
    assert out.index[-1] == frame_all.index[9]  # candle #10 closed 5 minutes ago, #11 is forming


def test_end_parameter_and_limit() -> None:
    frame_all = parse_candles(FIXTURE.read_text())
    end = frame_all.index[14].to_pydatetime()
    out = provider(clock_after_all()).get_candles("EUR_USD", "15m", 5, end=end)
    assert len(out) == 5 and out.index[-1] <= pd.Timestamp(end)


@pytest.mark.parametrize("status", [401, 429, 500])
def test_http_errors_become_data_unavailable_without_leaking_the_key(status: int) -> None:
    p = OandaProvider(SECRET, clock_after_all(), get=lambda url, headers: (status, "boom"))
    with pytest.raises(DataUnavailableError) as info:
        p.get_candles("EUR_USD", "15m", 5)
    assert SECRET not in str(info.value) and str(status) in str(info.value)


def test_network_exception_and_malformed_payload() -> None:
    def broken(url: str, headers) -> tuple[int, str]:
        raise ConnectionError(f"failed with {SECRET}")

    with pytest.raises(DataUnavailableError) as info:
        OandaProvider(SECRET, clock_after_all(), get=broken).get_candles("EUR_USD", "15m", 5)
    assert SECRET not in str(info.value)
    for bad in ("not json", "{}", '{"candles": [{"complete": true}]}'):
        with pytest.raises(DataUnavailableError):
            parse_candles(bad)


def test_unsupported_timeframe_and_bad_config() -> None:
    with pytest.raises(DataUnavailableError):
        provider(clock_after_all()).get_candles("EUR_USD", "7m", 5)
    with pytest.raises(ValueError):
        OandaProvider(SECRET, clock_after_all(), environment="nope")
    with pytest.raises(ValueError):
        OandaProvider("", clock_after_all())


def test_empty_response_gives_empty_frame() -> None:
    p = OandaProvider(SECRET, clock_after_all(), get=lambda u, h: (200, '{"candles": []}'))
    assert p.get_candles("EUR_USD", "15m", 5).empty


# ---------------- Telegram ----------------
def test_telegram_sends_to_the_right_chat_and_marks_admin() -> None:
    sent: list = []
    bot = TelegramNotifier(
        "TOKEN", "111", "222", post=lambda u, p: sent.append((u, p)) or (200, "ok")
    )
    assert isinstance(bot, Notifier)
    bot.send("hello")
    bot.send_admin("disk full")
    assert sent[0][1]["chat_id"] == "111" and sent[0][1]["text"] == "hello"
    assert sent[1][1]["chat_id"] == "222" and sent[1][1]["text"].startswith("[ADMIN]")
    assert sent[0][0].endswith("/botTOKEN/sendMessage")


def test_telegram_admin_defaults_to_main_chat_and_chunks_long_text() -> None:
    sent: list = []
    bot = TelegramNotifier("T", "111", post=lambda u, p: sent.append(p) or (200, "ok"))
    bot.send_admin("x")
    assert sent[0]["chat_id"] == "111"
    sent.clear()
    bot.send("a" * 9000)
    assert [len(p["text"]) for p in sent] == [4000, 4000, 1000]


def test_telegram_errors_never_leak_the_token() -> None:
    def down(url: str, payload) -> tuple[int, str]:
        raise TimeoutError(url)  # the URL contains the token

    with pytest.raises(NotifierError) as info:
        TelegramNotifier("TOKEN-XYZ", "1", post=down).send("hi")
    assert "TOKEN-XYZ" not in str(info.value)
    with pytest.raises(NotifierError, match="HTTP 403"):
        TelegramNotifier("T", "1", post=lambda u, p: (403, "forbidden")).send("hi")
    with pytest.raises(ValueError):
        TelegramNotifier("", "1")
