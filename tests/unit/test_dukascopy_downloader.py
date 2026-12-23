"""Unit tests for the Dukascopy downloader (no network).

The fetch is driven through monkeypatched ``urlopen`` / ``_fetch_hour`` so no
test touches the network. Failed hours leave a visible gap in the archive --
they are counted as failed, never mistaken for an empty hour.
"""

from __future__ import annotations

import http.client
import lzma
import struct
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

import pandas as pd
import pytest

from tradingagent.adapters.data.dukascopy_downloader import (
    _BI5_MAX_MS_OF_DAY,
    REQUEST_PAUSE_SECONDS,
    DownloadResult,
    HourResult,
    _covered_hours,
    _empty_frame,
    _fetch_bi5,
    _fetch_hour,
    _is_closed_hour,
    _parse_bi5,
    _price_divisor,
    _ticks_to_m1,
    _write_atomic,
    download_dukascopy_m1,
)

SYMBOL = "EURUSD"

FIXED_START = datetime(2024, 1, 1, 0, 0, tzinfo=UTC)
FIXED_END = datetime(2024, 1, 2, 0, 0, tzinfo=UTC)

# Fake .bi5 bytes: tests stub _fetch_hour rather than parse real bytes.
BYTES = b"some-bi5-bytes"


# ---------------------------------------------------------------------------
# fakes for urllib.request.urlopen
# ---------------------------------------------------------------------------


class _FakeHTTPError(HTTPError):
    def __init__(self, code: int) -> None:
        self.code = code
        super().__init__("http://example.com/", code, "boom", None, None)


def _install_urlopen(monkeypatch: pytest.MonkeyPatch, responses: list) -> None:
    """Replace urlopen so each call returns the next response or raises it."""
    responses = list(responses)

    class _Resp:
        def __init__(self, data: bytes) -> None:
            self._data = data

        def read(self) -> bytes:
            return self._data

        def __enter__(self):
            return self

        def __exit__(self, *a) -> None:
            return None

    def fake_open(url, timeout=30):
        if not responses:
            raise _FakeHTTPError(404)
        item = responses.pop(0)
        responses.append(item)  # keep returning the same response so a stubbed
        # failure repeats for every attempt (the test controls the list length).
        if isinstance(item, Exception):
            raise item
        return _Resp(item)

    monkeypatch.setattr("tradingagent.adapters.data.dukascopy_downloader.urlopen", fake_open)


# ---------------------------------------------------------------------------
# symbol validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        "../etc",
        "EUR/USD",
        "EUR USD",
        "EURUSD?x=1",
        "EURUSD#frag",
        "EUR\nUSD",
        "",
        "EURUSD/../../x",
        "EURUSD ",
    ],
)
def test_download_rejects_a_symbol_that_is_not_a_url_segment(
    bad: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The symbol is a path segment in TICK_URL.

    A separator, a traversal sequence, a query string or a control character would
    change the path that is requested; a control character makes `urlopen` raise a
    ValueError, which is neither an OSError nor an HTTPException and so escapes every
    retry handler. The symbol is rejected before a request is built."""
    requested: list[str] = []

    def fake_open(url, timeout=30):  # pragma: no cover - must never run
        requested.append(url)
        raise AssertionError("no request may be made for an invalid symbol")

    # Installed so that a regression fails here, at once, instead of reaching the
    # network and burning the retry backoff on a real request.
    monkeypatch.setattr("tradingagent.adapters.data.dukascopy_downloader.urlopen", fake_open)

    with pytest.raises(ValueError, match="invalid Dukascopy symbol"):
        download_dukascopy_m1(
            bad,
            FIXED_START,
            FIXED_END,
            dest=None,
            pause_seconds=0.0,
        )
    assert requested == []


def test_download_accepts_a_well_formed_symbol(monkeypatch: pytest.MonkeyPatch) -> None:
    """The guard must not reject a real symbol: the download still runs."""
    monkeypatch.setattr(
        "tradingagent.adapters.data.dukascopy_downloader._fetch_hour",
        lambda symbol, dt, **kwargs: HourResult(data=None, failed=False),
    )
    result = download_dukascopy_m1(
        SYMBOL,
        FIXED_START,
        FIXED_END,
        dest=None,
        pause_seconds=0.0,
    )
    assert result.hours_failed == 0


# ---------------------------------------------------------------------------
# _fetch_hour / _fetch_bi5 behaviour
# ---------------------------------------------------------------------------


def test_fetch_hour_retries_429_then_200(monkeypatch: pytest.MonkeyPatch) -> None:
    """A 429 on the first attempt and a 200 on the second: downloaded, one retry, no exception."""
    sleeps: list[float] = []
    monkeypatch.setattr("time.sleep", lambda s: sleeps.append(s))

    _install_urlopen(monkeypatch, [_FakeHTTPError(429), BYTES])

    result = _fetch_hour(SYMBOL, FIXED_START)

    assert result.data == BYTES
    assert result.failed is False
    assert sleeps == [2.0]  # backoff wait before attempt 2


def test_fetch_hour_always_429_is_failed_not_raised(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """429 on every attempt -> counted as failed, no exception escapes."""
    sleeps: list[float] = []
    monkeypatch.setattr("time.sleep", lambda s: sleeps.append(s))

    _install_urlopen(monkeypatch, [_FakeHTTPError(429)] * 4)

    result = _fetch_hour(SYMBOL, FIXED_START)

    assert result.data is None
    assert result.failed is True
    assert sleeps == [2.0, 4.0, 8.0]


def test_fetch_hour_urlerror_is_failed_not_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A URLError/timeout on every attempt -> counted as failed, not "no data"."""
    from urllib.error import URLError

    sleeps: list[float] = []
    monkeypatch.setattr("time.sleep", lambda s: sleeps.append(s))

    _install_urlopen(monkeypatch, [URLError("timeout")] * 5)

    result = _fetch_hour(SYMBOL, FIXED_START)

    assert result.data is None
    assert result.failed is True


def test_fetch_hour_timeout_error_is_transient(monkeypatch: pytest.MonkeyPatch) -> None:
    """TimeoutError is a transient connection failure: retried then failed, never raised."""
    sleeps: list[float] = []
    monkeypatch.setattr("time.sleep", lambda s: sleeps.append(s))
    _install_urlopen(monkeypatch, [TimeoutError("timed out")] * 4)

    result = _fetch_hour(SYMBOL, FIXED_START)

    assert result.data is None
    assert result.failed is True
    assert sleeps == [2.0, 4.0, 8.0]


def test_fetch_hour_socket_timeout_is_transient(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """socket.timeout (an OSError) is retried then counted as failed."""
    sleeps: list[float] = []
    monkeypatch.setattr("time.sleep", lambda s: sleeps.append(s))
    _install_urlopen(monkeypatch, [TimeoutError("timed out")] * 5)

    result = _fetch_hour(SYMBOL, FIXED_START)

    assert result.data is None
    assert result.failed is True


def test_fetch_hour_http_exception_is_transient(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """http.client.HTTPException (e.g. IncompleteRead) is retried then failed."""
    sleeps: list[float] = []
    monkeypatch.setattr("time.sleep", lambda s: sleeps.append(s))
    _install_urlopen(monkeypatch, [http.client.IncompleteRead(b"partial")] * 5)

    result = _fetch_hour(SYMBOL, FIXED_START)

    assert result.data is None
    assert result.failed is True


def test_fetch_hour_403_is_failed_without_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Any non-404/non-transient status (e.g. 403) -> failed hour, no retry, no escape."""
    sleeps: list[float] = []
    monkeypatch.setattr("time.sleep", lambda s: sleeps.append(s))
    _install_urlopen(monkeypatch, [_FakeHTTPError(403)])

    result = _fetch_hour(SYMBOL, FIXED_START)

    assert result.data is None
    assert result.failed is True
    assert sleeps == []  # not retried


def test_fetch_hour_404_is_empty_not_failed_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 404 -> the hour is empty, not failed, and not retried."""
    sleeps: list[float] = []
    monkeypatch.setattr("time.sleep", lambda s: sleeps.append(s))

    _install_urlopen(monkeypatch, [_FakeHTTPError(404)])

    result = _fetch_hour(SYMBOL, FIXED_START)

    assert result.data is None
    assert result.failed is False
    assert sleeps == []  # not retried


def test_backoff_sequence_is_2_4_8(monkeypatch: pytest.MonkeyPatch) -> None:
    """The backoff sequence is exactly 2, 4, 8 with the 3-retry fail-fast policy."""
    sleeps: list[float] = []
    monkeypatch.setattr("time.sleep", lambda s: sleeps.append(s))

    _install_urlopen(monkeypatch, [_FakeHTTPError(429)] * 4)

    _fetch_hour(SYMBOL, FIXED_START)

    assert sleeps == [2.0, 4.0, 8.0]


# ---------------------------------------------------------------------------
# _fetch_bi5 keeps its bytes | None seam
# ---------------------------------------------------------------------------


def test_fetch_bi5_returns_bytes_on_success(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("time.sleep", lambda s: None)
    with patch(
        "tradingagent.adapters.data.dukascopy_downloader._fetch_hour",
        return_value=HourResult(data=BYTES, failed=False),
    ):
        assert _fetch_bi5(SYMBOL, FIXED_START) == BYTES


def test_fetch_bi5_returns_none_on_404(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("time.sleep", lambda s: None)
    with patch(
        "tradingagent.adapters.data.dukascopy_downloader._fetch_hour",
        return_value=HourResult(data=None, failed=False),
    ):
        assert _fetch_bi5(SYMBOL, FIXED_START) is None


def test_fetch_bi5_returns_none_on_failed_hour(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("time.sleep", lambda s: None)
    with patch(
        "tradingagent.adapters.data.dukascopy_downloader._fetch_hour",
        return_value=HourResult(data=None, failed=True),
    ):
        assert _fetch_bi5(SYMBOL, FIXED_START) is None


# ---------------------------------------------------------------------------
# weekend skipping predicate
# ---------------------------------------------------------------------------


def test_is_closed_hour_skips_saturday() -> None:
    sat = datetime(2024, 1, 6, 10, 0, tzinfo=UTC)
    assert _is_closed_hour(sat) is True


def test_is_closed_hour_skips_sunday_before_21_utc() -> None:
    sun_early = datetime(2024, 1, 7, 10, 0, tzinfo=UTC)
    assert _is_closed_hour(sun_early) is True


def test_is_closed_hour_requests_sunday_after_21_utc() -> None:
    sun_late = datetime(2024, 1, 7, 22, 0, tzinfo=UTC)
    assert _is_closed_hour(sun_late) is False


def test_is_closed_hour_weekday_requested() -> None:
    tue = datetime(2024, 1, 2, 10, 0, tzinfo=UTC)
    assert _is_closed_hour(tue) is False


# ---------------------------------------------------------------------------
# full download: pacing, resume, deadline, partial vs empty
# ---------------------------------------------------------------------------


def _stub_download(
    monkeypatch: pytest.MonkeyPatch,
    outcomes: dict[datetime, HourResult],
    requested: list[datetime] | None = None,
) -> None:
    """Monkeypatch _fetch_hour, _parse_bi5 and _ticks_to_m1 so a download
    produces a one-row M1 frame for every successful hour (no real network).

    If `requested` is given, every fetch appends its hour to it.
    """

    def fake_fetch(
        symbol: str, dt: datetime, deadline: datetime | None = None, **kwargs: object
    ) -> HourResult:
        if requested is not None:
            requested.append(dt)
        return outcomes.get(dt, HourResult(data=BYTES, failed=False))

    monkeypatch.setattr("tradingagent.adapters.data.dukascopy_downloader._fetch_hour", fake_fetch)
    monkeypatch.setattr(
        "tradingagent.adapters.data.dukascopy_downloader._parse_bi5",
        lambda data, symbol: [(0, 1.0, 1.0, 0.1, 0.1)],
    )

    def fake_ticks_to_m1(ticks, base_dt: datetime) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "bid_open": [1.0],
                "bid_high": [1.0],
                "bid_low": [1.0],
                "bid_close": [1.0],
                "ask_open": [1.0],
                "ask_high": [1.0],
                "ask_low": [1.0],
                "ask_close": [1.0],
                "volume": [1.0],
            },
            index=pd.DatetimeIndex([base_dt], tz="UTC"),
        )

    monkeypatch.setattr(
        "tradingagent.adapters.data.dukascopy_downloader._ticks_to_m1", fake_ticks_to_m1
    )


def test_download_fetches_each_hour_once_with_pause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each hour requested once, pause applied after each request except the last."""
    sleeps: list[float] = []
    monkeypatch.setattr("time.sleep", lambda s: sleeps.append(s))
    _stub_download(monkeypatch, {})

    result = download_dukascopy_m1(
        SYMBOL,
        FIXED_START,
        FIXED_END,
        pause_seconds=REQUEST_PAUSE_SECONDS,
    )

    assert result.hours_fetched == 24
    assert result.hours_empty == 0
    assert result.hours_failed == 0
    assert result.complete is True
    # Pause after each of the first 23 requests, not after the 24th.
    assert len(sleeps) == 23
    assert all(s == REQUEST_PAUSE_SECONDS for s in sleeps)


def test_download_continuation_after_failed_hour(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """429 on every attempt for one hour -> counted as failed, download continues."""
    sleeps: list[float] = []
    monkeypatch.setattr("time.sleep", lambda s: sleeps.append(s))
    fail_hour = FIXED_START + timedelta(hours=5)
    outcomes = {fail_hour: HourResult(data=None, failed=True)}
    _stub_download(monkeypatch, outcomes)

    result = download_dukascopy_m1(
        SYMBOL,
        FIXED_START,
        FIXED_END,
        pause_seconds=0.0,
    )

    assert result.hours_failed == 1
    assert result.hours_fetched == 23
    assert result.complete is True  # full range walked; one failed hour leaves a gap
    # The failed hour leaves a visible gap: no bar for that hour.
    assert fail_hour not in result.frame.index


def test_download_urlerror_not_mistaken_for_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A URLError that survives every retry is a failed hour, not "no data"."""
    monkeypatch.setattr("time.sleep", lambda s: None)
    fail_hour = FIXED_START + timedelta(hours=3)
    outcomes = {fail_hour: HourResult(data=None, failed=True)}
    _stub_download(monkeypatch, outcomes)

    result = download_dukascopy_m1(
        SYMBOL,
        FIXED_START,
        FIXED_END,
        pause_seconds=0.0,
    )

    assert result.hours_failed == 1
    assert result.hours_empty == 0


def test_download_404_hour_is_empty_not_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A 404 hour is counted as empty, not failed, and not retried."""
    monkeypatch.setattr("time.sleep", lambda s: None)
    empty_hour = FIXED_START + timedelta(hours=7)
    outcomes = {empty_hour: HourResult(data=None, failed=False)}
    _stub_download(monkeypatch, outcomes)

    result = download_dukascopy_m1(
        SYMBOL,
        FIXED_START,
        FIXED_END,
        pause_seconds=0.0,
    )

    assert result.hours_empty == 1
    assert result.hours_failed == 0
    assert result.complete is True


def test_download_undecodable_payload_is_failed_hour(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F1: a payload that _parse_bi5 cannot decode (LZMAError) -> failed hour,
    not an empty hour, download continues, hour never marked covered."""
    monkeypatch.setattr("time.sleep", lambda s: None)
    fail_hour = FIXED_START + timedelta(hours=3)

    def fake_fetch(symbol, dt, deadline=None, **kwargs):
        # Each hour returns distinct bytes; fail_hour's bytes are undecodable.
        data = b"corrupt" if dt == fail_hour else BYTES
        return HourResult(data=data, failed=False)

    monkeypatch.setattr("tradingagent.adapters.data.dukascopy_downloader._fetch_hour", fake_fetch)

    def fake_parse(data, symbol):
        if data == b"corrupt":
            raise lzma.LZMAError("corrupt")
        return [(0, 1.0, 1.0, 0.1, 0.1)]

    monkeypatch.setattr("tradingagent.adapters.data.dukascopy_downloader._parse_bi5", fake_parse)

    def fake_ticks_to_m1(ticks, base_dt: datetime) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "bid_open": [1.0],
                "bid_high": [1.0],
                "bid_low": [1.0],
                "bid_close": [1.0],
                "ask_open": [1.0],
                "ask_high": [1.0],
                "ask_low": [1.0],
                "ask_close": [1.0],
                "volume": [1.0],
            },
            index=pd.DatetimeIndex([base_dt], tz="UTC"),
        )

    monkeypatch.setattr(
        "tradingagent.adapters.data.dukascopy_downloader._ticks_to_m1", fake_ticks_to_m1
    )

    result = download_dukascopy_m1(
        SYMBOL,
        FIXED_START,
        FIXED_END,
        pause_seconds=0.0,
    )

    assert result.hours_failed == 1
    assert result.hours_fetched == 23
    assert result.complete is True  # full range walked; failed hour leaves a gap
    assert fail_hour not in result.frame.index


def test_download_skips_closed_hours_without_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Saturday hours and Sunday hours before 21:00 UTC are not requested at all."""
    monkeypatch.setattr("time.sleep", lambda s: None)
    requested: list[datetime] = []
    outcomes: dict[datetime, HourResult] = {}
    _stub_download(monkeypatch, outcomes, requested)

    # Sat 2024-01-06 through Mon 2024-01-08: Saturday + sun-before-21 are skipped.
    start = datetime(2024, 1, 6, 0, 0, tzinfo=UTC)
    end = datetime(2024, 1, 9, 0, 0, tzinfo=UTC)

    result = download_dukascopy_m1(SYMBOL, start, end, pause_seconds=0.0)

    sat = datetime(2024, 1, 6, tzinfo=UTC).date()
    sun = datetime(2024, 1, 7, tzinfo=UTC).date()
    assert all(dt.date() != sat for dt in requested)
    assert all(dt.hour >= 21 for dt in requested if dt.date() == sun)
    assert result.hours_empty > 0  # the skipped closed hours counted as empty


def _seed_m1_file(dest: Path) -> None:
    """Pre-seed an M1 file with hour 3 covered (5 minutes of bars)."""
    seed_index = pd.DatetimeIndex(
        [FIXED_START + timedelta(hours=3) + timedelta(minutes=m) for m in range(5)],
        tz="UTC",
    )
    seed_frame = pd.DataFrame(
        {
            "bid_open": [1.0] * 5,
            "bid_high": [1.0] * 5,
            "bid_low": [1.0] * 5,
            "bid_close": [1.0] * 5,
            "ask_open": [1.0] * 5,
            "ask_high": [1.0] * 5,
            "ask_low": [1.0] * 5,
            "ask_close": [1.0] * 5,
            "volume": [1.0] * 5,
        },
        index=seed_index,
    )
    seed_frame.index.name = "time"
    _write_atomic(dest, seed_frame)


def test_resume_only_fetchs_missing_hours(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With an existing M1 file, only the missing hours are requested."""
    monkeypatch.setattr("time.sleep", lambda s: None)
    dest = tmp_path / "EURUSD_m1.csv"
    _seed_m1_file(dest)

    requested: list[datetime] = []
    _stub_download(monkeypatch, {}, requested)

    result = download_dukascopy_m1(
        SYMBOL,
        FIXED_START,
        FIXED_END,
        dest=dest,
        pause_seconds=0.0,
    )

    # Hour 3 already covered -> not re-requested; the other 23 hours requested.
    assert FIXED_START + timedelta(hours=3) not in requested
    assert len(requested) == 23
    # Returned frame contains both the old hour-3 bars and the new bars, sorted.
    assert len(result.frame) >= 5
    assert result.hours_fetched == 23


def test_deadline_stops_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    """The deadline stops the download cleanly and returns what it has."""
    monkeypatch.setattr("time.sleep", lambda s: None)
    _stub_download(monkeypatch, {})

    result = download_dukascopy_m1(
        SYMBOL,
        FIXED_START,
        FIXED_END,
        pause_seconds=0.0,
        max_minutes=0.0,  # deadline passes immediately
    )

    assert isinstance(result, DownloadResult)
    assert result.complete is False


def test_download_all_failed_returns_empty_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All hours failed -> empty frame but no exception raised."""
    monkeypatch.setattr("time.sleep", lambda s: None)
    outcomes = {
        FIXED_START + timedelta(hours=h): HourResult(data=None, failed=True) for h in range(24)
    }
    _stub_download(monkeypatch, outcomes)

    result = download_dukascopy_m1(SYMBOL, FIXED_START, FIXED_END, pause_seconds=0.0)

    assert result.frame.equals(_empty_frame())
    assert result.hours_failed == 24
    assert result.hours_fetched == 0


def _seed_old_m1_file(dest: Path) -> None:
    """Pre-seed an M1 file whose bars are 30 days outside the requested range."""
    stale = FIXED_START + timedelta(days=30)
    seed_index = pd.DatetimeIndex([stale + timedelta(minutes=m) for m in range(5)], tz="UTC")
    seed_frame = pd.DataFrame(
        {
            "bid_open": [1.0] * 5,
            "bid_high": [1.0] * 5,
            "bid_low": [1.0] * 5,
            "bid_close": [1.0] * 5,
            "ask_open": [1.0] * 5,
            "ask_high": [1.0] * 5,
            "ask_low": [1.0] * 5,
            "ask_close": [1.0] * 5,
            "volume": [1.0] * 5,
        },
        index=seed_index,
    )
    seed_frame.index.name = "time"
    _write_atomic(dest, seed_frame)


def test_drifted_resume_artifact_is_not_trusted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A resume artifact whose data lies outside [start, end) is discarded so
    no hour is wrongly skipped -- every hour gets re-requested instead."""
    monkeypatch.setattr("time.sleep", lambda s: None)
    dest = tmp_path / "EURUSD_m1.csv"
    _seed_old_m1_file(dest)

    requested: list[datetime] = []
    _stub_download(monkeypatch, {}, requested)

    result = download_dukascopy_m1(
        SYMBOL,
        FIXED_START,
        FIXED_END,
        dest=dest,
        pause_seconds=0.0,
    )

    # All 24 hours requested (none considered covered from the stale artifact).
    assert len(requested) == 24
    assert result.hours_fetched == 24
    assert result.hours_failed == 0


def test_covered_hours_requires_at_least_one_minute() -> None:
    """An hour counts as covered when the frame holds at least one minute inside it."""
    frame = pd.DataFrame(
        {"bid_open": [1.0]},
        index=pd.DatetimeIndex([FIXED_START + timedelta(minutes=30)], tz="UTC"),
    )
    assert _covered_hours(frame) == {int(FIXED_START.timestamp() // 3600)}


# ---------------------------------------------------------------------------
# Price divisor (Finding A: per-pair divisor)
# ---------------------------------------------------------------------------


def test_price_divisor_jpy_is_1000() -> None:
    assert _price_divisor("USDJPY") == 1000
    assert _price_divisor("EURJPY") == 1000


def test_price_divisor_others_is_100000() -> None:
    assert _price_divisor("EURUSD") == 100_000
    assert _price_divisor("GBPUSD") == 100_000
    assert _price_divisor("USDSEK") == 100_000


# ---------------------------------------------------------------------------
# _parse_bi5 format verification (Finding A: >3I2f big-endian)
# ---------------------------------------------------------------------------


def _build_bi5(ticks: list[tuple[int, int, int, float, float]]) -> bytes:
    """Build an LZMA-compressed .bi5 payload from tick tuples
    (ms_of_day, ask_int, bid_int, ask_vol, bid_vol) using >3I2f."""
    import lzma

    raw = b"".join(struct.pack(">3I2f", ms, ai, bi, av, bv) for ms, ai, bi, av, bv in ticks)
    return lzma.compress(raw)


def test_parse_bi5_returns_empty_for_zero_bytes() -> None:
    """Finding E: zero bytes = no data, not a failure."""
    assert _parse_bi5(b"", "EURUSD") == []


def test_parse_bi5_converts_price_int_to_decimal() -> None:
    """Finding A: EURUSD — price = int / 100000, big-endian >3I2f."""
    # 0 ms: ask 1.11460 -> 111460, bid 1.11450 -> 111450
    # 30000 ms (minute 30): ask 1.11470 -> 111470, bid 1.11460 -> 111460
    data = _build_bi5(
        [
            (0, 111460, 111450, 1.0, 1.0),
            (30000, 111470, 111460, 2.0, 2.0),
        ]
    )
    ticks = _parse_bi5(data, "EURUSD")
    assert len(ticks) == 2
    assert ticks[0] == (0, 1.1146, 1.1145, 1.0, 1.0)
    assert ticks[1] == (30000, 1.1147, 1.1146, 2.0, 2.0)


def test_parse_bi5_jpy_price_divisor_is_1000() -> None:
    """Finding A: USDJPY — price = int / 1000."""
    data = _build_bi5([(0, 149500, 149490, 1.0, 1.0)])
    ticks = _parse_bi5(data, "USDJPY")
    assert len(ticks) == 1
    assert ticks[0] == (0, 149.5, 149.49, 1.0, 1.0)


def test_parse_bi5_rejects_ask_less_than_bid() -> None:
    """A whole hour is rejected when any tick has ask < bid."""
    data = _build_bi5([(0, 111450, 111460, 1.0, 1.0)])  # ask < bid
    assert _parse_bi5(data, "EURUSD") == []


def test_parse_bi5_rejects_non_positive_price() -> None:
    """A whole hour is rejected when any tick has price ≤ 0."""
    data = _build_bi5([(0, 0, 111450, 1.0, 1.0)])  # ask == 0 (unsigned int)
    assert _parse_bi5(data, "EURUSD") == []
    # bid < 0 can't be encoded with unsigned int format; a real int price
    # of 0 is what the feed would emit for a non-positive value.
    data = _build_bi5([(0, 111450, 0, 1.0, 1.0)])  # bid == 0
    assert _parse_bi5(data, "EURUSD") == []


def test_parse_bi5_rejects_ms_outside_hour() -> None:
    """A whole hour is rejected when any tick has ms_of_day >= 3,600,000."""
    data = _build_bi5([(_BI5_MAX_MS_OF_DAY, 111460, 111450, 1.0, 1.0)])
    assert _parse_bi5(data, "EURUSD") == []
    data = _build_bi5([(_BI5_MAX_MS_OF_DAY + 1, 111460, 111450, 1.0, 1.0)])
    assert _parse_bi5(data, "EURUSD") == []


def test_parse_bi5_lzma_error_propagates_on_corrupt_bytes() -> None:
    """Corrupt non-zero bytes raise LZMAError; the caller counts the hour as failed."""
    with pytest.raises(lzma.LZMAError):
        _parse_bi5(b"not-lzma-data", "EURUSD")


def test_parse_bi5_malformed_decompressed_returns_empty() -> None:
    """Decompressed payload not a multiple of 20 bytes → treated as no data."""
    import lzma

    assert _parse_bi5(lzma.compress(b"short"), "EURUSD") == []


def test_parse_bi5_ticks_to_m1_with_real_format() -> None:
    """End-to-end: real-format .bi5 ticks → M1 candles at correct prices."""
    ticks = _parse_bi5(
        _build_bi5([(900000, 111460, 111450, 1.0, 1.0)]),  # minute 15 of the hour
        "EURUSD",
    )
    m1 = _ticks_to_m1(ticks, FIXED_START)
    assert len(m1) == 1
    assert m1["bid_close"].iloc[0] == pytest.approx(1.1145)
    assert m1["ask_close"].iloc[0] == pytest.approx(1.1146)


# ---------------------------------------------------------------------------
# fail-fast fetch + circuit breaker + newest-first walk (Phase 2)
# ---------------------------------------------------------------------------


def test_fetch_hour_gives_up_after_three_retries_with_15s_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A dropped connection must not eat 4 minutes: 3 retries, 15s timeout.

    Worst case per failed hour is 4 x 15s connect + 2 + 4 + 8s backoff, not the
    old 6 x 30s + 62s that burned hundreds of the bootstrap's minutes.
    """
    calls: list[tuple[str, int]] = []
    sleeps: list[float] = []
    monkeypatch.setattr("time.sleep", lambda s: sleeps.append(s))

    def fake_open(url, timeout=30):
        calls.append((url, timeout))
        raise OSError("connection dropped")

    monkeypatch.setattr("tradingagent.adapters.data.dukascopy_downloader.urlopen", fake_open)

    result = _fetch_hour(SYMBOL, FIXED_START)

    assert result.data is None
    assert result.failed is True
    assert len(calls) == 4  # initial attempt + 3 retries
    assert all(timeout == 15 for _, timeout in calls)
    assert sleeps == [2.0, 4.0, 8.0]


def test_download_breaks_after_25_consecutive_failed_hours(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """25 consecutive failures => the run aborts marked blocked, not 310 dead minutes."""
    monkeypatch.setattr("time.sleep", lambda s: None)

    def fake_fetch(symbol, dt, deadline=None, **kwargs):
        return HourResult(data=None, failed=True)

    monkeypatch.setattr("tradingagent.adapters.data.dukascopy_downloader._fetch_hour", fake_fetch)

    # Monday 24h + two Tuesday hours: at least 25 fetchable hours.
    result = download_dukascopy_m1(SYMBOL, FIXED_START, datetime(2024, 1, 2, 2, 0, tzinfo=UTC))

    assert result.blocked is True
    assert result.complete is False
    assert result.hours_failed == 25  # stopped at the threshold, no open-ended grind
    assert "25 consecutive" in result.blocked_reason


def test_download_breaks_when_over_30_percent_of_last_100_hours_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failures spread one-in-three (never 25 in a row) still trip the breaker."""
    monkeypatch.setattr("time.sleep", lambda s: None)
    counter = {"n": 0}

    def fake_fetch(symbol, dt, deadline=None, **kwargs):
        counter["n"] += 1
        if counter["n"] % 3 == 0:
            return HourResult(data=None, failed=True)
        return HourResult(data=b"bi5", failed=False)

    monkeypatch.setattr("tradingagent.adapters.data.dukascopy_downloader._fetch_hour", fake_fetch)
    monkeypatch.setattr(
        "tradingagent.adapters.data.dukascopy_downloader._parse_bi5",
        lambda data, symbol: [],  # every "success" parses to an empty hour
    )

    # Monday-Friday: ~120 fetchable hours so the 100-hour window can fill.
    result = download_dukascopy_m1(SYMBOL, FIXED_START, datetime(2024, 1, 6, 0, 0, tzinfo=UTC))

    assert result.blocked is True
    assert result.complete is False
    assert result.hours_failed == 33  # 33 of the last 100 attempts failed (33%)
    assert "33%" in result.blocked_reason


def test_download_does_not_break_below_the_thresholds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Scattered single failures (8% rate, never consecutive) must complete."""
    monkeypatch.setattr("time.sleep", lambda s: None)
    counter = {"n": 0}

    def fake_fetch(symbol, dt, deadline=None, **kwargs):
        counter["n"] += 1
        if counter["n"] % 10 == 0:
            return HourResult(data=None, failed=True)
        return HourResult(data=b"bi5", failed=False)

    monkeypatch.setattr("tradingagent.adapters.data.dukascopy_downloader._fetch_hour", fake_fetch)
    monkeypatch.setattr(
        "tradingagent.adapters.data.dukascopy_downloader._parse_bi5", lambda data, symbol: []
    )

    result = download_dukascopy_m1(SYMBOL, FIXED_START, datetime(2024, 1, 6, 0, 0, tzinfo=UTC))

    assert result.blocked is False
    assert result.complete is True
    assert result.hours_failed == 12  # one in ten of ~120 open hours fails


def test_download_walks_newest_first(monkeypatch: pytest.MonkeyPatch) -> None:
    """The newest closed hour is fetched first: a cut-short run leaves its gap
    at the oldest end of the year, not right before the Yahoo 60-day tail."""
    monkeypatch.setattr("time.sleep", lambda s: None)
    requested: list[datetime] = []
    outcomes: dict[datetime, HourResult] = {}

    def fake_fetch(symbol, dt, deadline=None, **kwargs):
        requested.append(dt)
        return outcomes.get(dt, HourResult(data=b"bi5", failed=False))

    monkeypatch.setattr("tradingagent.adapters.data.dukascopy_downloader._fetch_hour", fake_fetch)
    monkeypatch.setattr(
        "tradingagent.adapters.data.dukascopy_downloader._parse_bi5",
        lambda data, symbol: [(0, 1.0, 1.0, 0.1, 0.1)],
    )

    def fake_ticks_to_m1(ticks, base_dt):
        return pd.DataFrame(
            {"bid_close": [1.0]},
            index=pd.DatetimeIndex([base_dt], tz="UTC"),
        )

    monkeypatch.setattr(
        "tradingagent.adapters.data.dukascopy_downloader._ticks_to_m1", fake_ticks_to_m1
    )

    result = download_dukascopy_m1(SYMBOL, FIXED_START, FIXED_END)

    assert requested[0] == datetime(2024, 1, 1, 23, 0, tzinfo=UTC)
    assert requested[-1] == FIXED_START
    assert requested == sorted(requested, reverse=True)
    assert result.hours_fetched == 24
