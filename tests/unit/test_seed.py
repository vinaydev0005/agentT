"""Unit tests for the archive seed module (fetch, basis offset, priority merge)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from tradingagent.adapters.data.dukascopy_downloader import DownloadResult
from tradingagent.adapters.data.seed import (
    YAHOO_SEED_DAYS,
    DownloadSummary,
    _basis_path,
    _load_staging,
    _m1_path,
    _staging_path,
    _validate_symbol,
    _write_staging,
    basis_offset,
    download_history,
    fetch_yahoo_window,
    merge_frames,
    seed_archive,
)
from tradingagent.adapters.storage.candle_archive import CandleArchive
from tradingagent.domain.errors import DataUnavailableError

SYMBOL = "EUR_USD"


def _idx(stamps) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(stamps, tz="UTC")


def _frame(ts, closes, extra=None) -> pd.DataFrame:
    data = {
        "open": [float(c) for c in closes],
        "high": [float(c) + 0.001 for c in closes],
        "low": [float(c) - 0.001 for c in closes],
        "close": [float(c) for c in closes],
    }
    if extra:
        data.update(extra)
    return pd.DataFrame(data, index=_idx(ts))


def test_merge_frames_priority_yahoo_then_dukascopy_then_archive() -> None:
    """Yahoo wins the overlap, Dukascopy wins over the archive, archive-only bars are kept."""
    existing = _frame(["2024-01-01 00:00", "2024-01-01 00:15", "2024-01-01 00:30"], [1.0, 1.0, 1.0])
    dukascopy = _frame(["2024-01-01 00:15", "2024-01-01 00:45"], [2.0, 2.0])
    yahoo = _frame(["2024-01-01 00:30", "2024-01-01 00:45"], [3.0, 3.0])
    merged = merge_frames(yahoo, dukascopy, existing, ["close"])
    expected_index = pd.DatetimeIndex(
        ["2024-01-01 00:00", "2024-01-01 00:15", "2024-01-01 00:30", "2024-01-01 00:45"],
        tz="UTC",
    )
    assert list(merged.index) == list(expected_index)
    assert merged["close"].tolist() == [1.0, 2.0, 3.0, 3.0]


def test_merge_frames_normalises_columns() -> None:
    """A source column absent from the archive schema never makes it into the file."""
    existing = _frame(["2024-01-01 00:00"], [1.0])
    yahoo = _frame(["2024-01-01 00:00"], [2.0], extra={"volume": [100.0], "bid_close": [1.9]})
    merged = merge_frames(yahoo, None, existing, ["close"])
    assert list(merged.columns) == ["close"]
    assert "volume" not in merged.columns and "bid_close" not in merged.columns


def test_merge_frames_empty_inputs() -> None:
    merged = merge_frames(None, None, None, ["close"])
    assert merged.empty and list(merged.columns) == ["close"]


def test_basis_offset_median_over_overlap() -> None:
    yahoo = _frame(["2024-01-01 00:00", "2024-01-01 00:15", "2024-01-01 00:30"], [1.0, 2.0, 3.0])
    dukascopy = _frame(
        ["2024-01-01 00:00", "2024-01-01 00:15", "2024-01-01 00:30"], [1.1, 2.1, 3.1]
    )
    assert basis_offset(yahoo, dukascopy) == pytest.approx(-0.1)


def test_basis_offset_zero_without_overlap() -> None:
    yahoo = _frame(["2024-01-01 00:00", "2024-01-01 00:15"], [1.0, 2.0])
    dukascopy = _frame(["2024-02-01 00:00"], [5.0])
    assert basis_offset(yahoo, dukascopy) == 0.0


def test_basis_offset_overlap_is_by_timestamp_not_position() -> None:
    yahoo = _frame(["2024-01-01 00:00", "2024-01-01 00:15"], [1.0, 2.0])
    dukascopy = _frame(["2024-01-01 00:15", "2024-01-01 00:30"], [2.1, 3.1])
    assert basis_offset(yahoo, dukascopy) == pytest.approx(-0.1)


def test_basis_offset_empty() -> None:
    assert basis_offset(_frame(["2024-01-01 00:00"], [1.0]), _frame([], [])) == 0.0


# ---------------- F4: symbol validation for path builders ----------------


def test_validate_symbol_accepts_well_formed() -> None:
    assert _validate_symbol("EUR_USD") == "EUR_USD"
    assert _validate_symbol("XBT_USD") == "XBT_USD"
    assert _validate_symbol("A1_B2") == "A1_B2"


@pytest.mark.parametrize(
    "bad",
    ["eur_usd", "EURUSD", "EUR USD", "EUR/USD", "EUR..USD", "EUR_USD_X", " ../etc", ""],
)
def test_validate_symbol_rejects_malformed(bad: str) -> None:
    with pytest.raises(ValueError, match="invalid symbol"):
        _validate_symbol(bad)


def test_path_builders_reject_bad_symbol(tmp_path: Path) -> None:
    """F4: every path builder validates the symbol so path traversal cannot reach
    _m1_path / _staging_path / _basis_path."""
    for builder in (_m1_path, _staging_path, _basis_path):
        with pytest.raises(ValueError, match="invalid symbol"):
            builder(tmp_path, "EUR/..//USD")
    # well-formed symbol builds a path under data/history without separators
    p = _m1_path(tmp_path, "EUR_USD")
    assert p == tmp_path / "history" / "EUR_USD_m1.csv"
    assert ".." not in str(p) and "/" not in p.name


@pytest.mark.parametrize(
    "bad",
    [
        "../etc/passwd",
        "EUR/..//USD",
        "EUR USD",
        "EUR_USD_X",
        "EUR\nUSD",
        "",
        # The shaped ones: these carry the underscore, so the pre-fix code got past
        # `default_spec` (which only checks that an underscore is present) and went
        # on to build the Yahoo and Dukascopy request URLs from them.
        "EUR_USD/../../x",
        "EUR_USD?x=1",
        "EUR_USD#frag",
        "EUR_USD ",
    ],
)
def test_download_history_rejects_a_bad_symbol_before_any_request(bad: str, tmp_path: Path) -> None:
    """The symbol is used to build the Yahoo and Dukascopy request URLs, so it must be
    rejected up front - not as a side effect of a path builder that happens to run
    after the first request has already been sent."""
    calls: list[str] = []

    def get(url: str, headers) -> tuple[int, str]:  # pragma: no cover - must never run
        calls.append("yahoo")
        raise AssertionError("no request may be made for an invalid symbol")

    def download(*args, **kwargs):  # pragma: no cover - must never run
        calls.append("dukascopy")
        raise AssertionError("no request may be made for an invalid symbol")

    with pytest.raises(ValueError, match="invalid symbol"):
        download_history(
            bad,
            days=1,
            now=datetime(2024, 1, 3, tzinfo=UTC),
            data_dir=tmp_path / "data",
            get=get,
            download=download,
        )
    assert calls == []


def _yahoo_get(frame: pd.DataFrame, requests: list):
    def get(url: str, headers) -> tuple[int, str]:
        requests.append((url, dict(headers)))
        stamps = [int(ts.timestamp()) for ts in frame.index]
        quote = {k: [float(v) for v in frame[k]] for k in ("open", "high", "low", "close")}
        quote["volume"] = [0] * len(frame)
        body = {
            "chart": {
                "result": [{"timestamp": stamps, "indicators": {"quote": [quote]}}],
                "error": None,
            }
        }
        return 200, json.dumps(body)

    return get


def test_fetch_yahoo_window_one_request_with_range_60d() -> None:
    """One request; URL carries interval=15m&range=60d; chart parsed; forming bar dropped."""
    now = datetime(2026, 12, 2, 0, 0, tzinfo=UTC)
    # The last bar opens exactly at `now` (its close is after now): it is forming and dropped.
    stamps = pd.date_range("2026-11-01", periods=3, freq="15min", tz="UTC").append(
        pd.DatetimeIndex([now], tz="UTC")
    )
    frame = pd.DataFrame(
        {
            "open": [1.0, 1.1, 1.2, 1.3],
            "high": [1.01, 1.11, 1.21, 1.31],
            "low": [0.99, 1.09, 1.19, 1.29],
            "close": [1.0, 1.1, 1.2, 1.3],
        },
        index=stamps,
    )
    requests: list = []
    out = fetch_yahoo_window(
        SYMBOL,
        "15m",
        YAHOO_SEED_DAYS,
        get=_yahoo_get(frame, requests),
        symbol_map={SYMBOL: "EURUSD=X"},
        end=now,
    )
    assert len(requests) == 1
    url = requests[0][0]
    assert "interval=15m" in url and "range=60d" in url
    assert "EURUSD=X" in url
    # Forming bar (open == now) dropped: last close must be at or before now.
    assert not out.empty
    assert (out.index[-1] + pd.Timedelta(minutes=15)) <= now
    assert len(out) == 3


def test_fetch_yahoo_window_clamps_days_to_interval_max() -> None:
    """Requesting more days than the interval allows yields one 60d request for 15m."""
    requests: list = []
    frame = _frame(["2024-01-01 00:00"], [1.0])
    fetch_yahoo_window(
        SYMBOL,
        "15m",
        days=500,
        get=_yahoo_get(frame, requests),
        end=datetime(2024, 1, 2, tzinfo=UTC),
    )
    assert len(requests) == 1
    assert "range=60d" in requests[0][0]


def test_fetch_yahoo_window_failure_raises_data_unavailable() -> None:
    def failing(url: str, headers) -> tuple[int, str]:
        raise ConnectionError("boom")

    with pytest.raises(DataUnavailableError):
        fetch_yahoo_window(SYMBOL, "15m", get=failing, end=datetime(2024, 1, 2, tzinfo=UTC))


def test_shifted_dukascopy_lands_on_yahoo_scale() -> None:
    """Merging a Dukascopy frame offset by a constant against Yahoo yields a seamless series."""
    yahoo = _frame(["2024-01-01 00:00", "2024-01-01 00:15", "2024-01-01 00:30"], [1.0, 2.0, 3.0])
    offset = 0.002
    dukascopy = _frame(
        ["2024-01-01 00:00", "2024-01-01 00:15", "2024-01-01 00:30"],
        [1.0 + offset, 2.0 + offset, 3.0 + offset],
    )
    off = basis_offset(yahoo, dukascopy)
    assert off == pytest.approx(-offset)
    # Applying the convention: Dukascopy + off lands on Yahoo's mid scale.
    shifted = dukascopy.copy()
    shifted["close"] = shifted["close"] + off
    combined = merge_frames(yahoo, shifted, None, ["close"])
    diffs = combined["close"].diff().abs().dropna()
    # No jump larger than the per-bar move (0 => perfectly seamless across sources here).
    assert (diffs <= 1.0 + 1e-9).all()


def test_download_history_staging_holds_yahoo_mid_scale_and_writes_basis(tmp_path: Path) -> None:
    """download_history stages chunked Yahoo deep history as plain columns (mid scale),
    persists the basis offset, and always writes a staging file even when Dukascopy
    is unavailable."""

    # Stubbed Dukascopy download: returns bid/ask M1 for symbol EURUSD (no underscore).
    duk = pd.DataFrame(
        {
            "bid_open": [1.0999, 1.1000],
            "bid_high": [1.1001, 1.1002],
            "bid_low": [1.0998, 1.0999],
            "bid_close": [1.1000, 1.1001],
            "ask_open": [1.1001, 1.1004],
            "ask_high": [1.1003, 1.1005],
            "ask_low": [1.1000, 1.1003],
            "ask_close": [1.1002, 1.1006],
            "volume": [100.0, 200.0],
        },
        index=pd.DatetimeIndex(["2024-01-02 00:00", "2024-01-02 00:15"], tz="UTC"),
    )
    seen_symbols: list[str] = []

    def download(
        sym: str,
        s: datetime,
        e: datetime,
        dest: Path | None = None,
        max_minutes: float | None = None,
    ) -> DownloadResult:
        seen_symbols.append(sym)
        return DownloadResult(
            frame=duk,
            hours_fetched=1,
            hours_empty=0,
            hours_failed=0,
            complete=True,
        )

    def download_histdata(sym, s, e, max_minutes=None):  # stubbed: HistData unusable -> Dukascopy
        return DownloadResult(
            frame=pd.DataFrame(),
            months_fetched=0,
            months_empty=0,
            months_failed=0,
            complete=True,
        )

    # Stubbed Yahoo fetch: mid prices overlapping the staging window (same two 15m bins).
    yahoo = pd.DataFrame(
        {
            "open": [1.1010, 1.1011],
            "high": [1.1011, 1.1012],
            "low": [1.1009, 1.1010],
            "close": [1.1010, 1.1011],
            "volume": [50.0, 50.0],
        },
        index=pd.DatetimeIndex(["2024-01-02 00:00", "2024-01-02 00:15"], tz="UTC"),
    )
    requests: list = []

    def get(url: str, headers) -> tuple[int, str]:
        requests.append((url, headers))
        stamps = [int(ts.timestamp()) for ts in yahoo.index]
        quote = {k: [float(v) for v in yahoo[k]] for k in ("open", "high", "low", "close")}
        quote["volume"] = [float(v) for v in yahoo["volume"]]
        body = {
            "chart": {
                "result": [{"timestamp": stamps, "indicators": {"quote": [quote]}}],
                "error": None,
            }
        }
        return 200, json.dumps(body)

    data_dir = tmp_path / "data"
    summary = download_history(
        SYMBOL,
        days=1,
        now=datetime(2024, 1, 3, tzinfo=UTC),
        data_dir=data_dir,
        get=get,
        download_histdata=download_histdata,
        download=download,
    )

    # Dukascopy symbol used no underscore.
    assert seen_symbols == ["EURUSD"]
    staging = data_dir / "history" / "EUR_USD_15m.csv"
    staged = _load_staging(staging)
    assert staged is not None
    # Plain columns only: Yahoo OHLC in archive shape, no bid_/ask_ prefixed columns.
    assert set(staged.columns) == {"open", "high", "low", "close", "volume"}
    # Values are Yahoo mid series (staging holds Yahoo deep history).
    assert staged["close"].tolist() == pytest.approx([1.1010, 1.1011])
    assert staged["open"].tolist() == pytest.approx([1.1010, 1.1011])
    assert "bid_close" not in staged.columns and "ask_close" not in staged.columns
    # Basis file written with the offset vs Yahoo mid (convention: amount to ADD
    # to a Dukascopy bid series to reach Yahoo's mid scale: y - d).
    basis = json.loads((data_dir / "history" / "EUR_USD_basis.json").read_text())
    assert abs(basis["offset"] - 0.001) < 1e-9  # y - d = 0.001 (mid vs bid)
    assert "computed_at" in basis
    # One Yahoo request made (one chunk spanning the requested days).
    assert len(requests) == 1
    assert "EURUSD=X" in requests[0][0]
    # Summary line states staging was written from Yahoo chunks.
    assert summary is not None and "wrote 2 15m bars" in str(summary)


def test_download_history_dukascopy_called_with_full_range_not_just_overlap(
    tmp_path: Path,
) -> None:
    """Phase 3 (§B): Dukascopy must be asked for the whole `days` span
    (start→end), not only the last YAHOO_SEED_DAYS days, so multi-month
    deep history is downloaded instead of just an overlap window."""

    duk = pd.DataFrame(
        {
            "bid_open": [1.0999],
            "bid_high": [1.1001],
            "bid_low": [1.0998],
            "bid_close": [1.1000],
            "volume": [100.0],
        },
        index=pd.DatetimeIndex(["2024-01-02 00:00"], tz="UTC"),
    )
    seen_ranges: list[tuple[datetime, datetime]] = []

    def download(
        sym: str,
        s: datetime,
        e: datetime,
        dest: Path | None = None,
        max_minutes: float | None = None,
    ) -> DownloadResult:
        seen_ranges.append((s, e))
        return DownloadResult(
            frame=duk,
            hours_fetched=1,
            hours_empty=0,
            hours_failed=0,
            complete=True,
        )

    yahoo = pd.DataFrame(
        {
            "open": [1.1010],
            "high": [1.1011],
            "low": [1.1009],
            "close": [1.1010],
            "volume": [50.0],
        },
        index=pd.DatetimeIndex(["2024-01-02 00:00"], tz="UTC"),
    )

    def get(url: str, headers) -> tuple[int, str]:
        quote = {k: [float(v) for v in yahoo[k]] for k in ("open", "high", "low", "close")}
        quote["volume"] = [50.0]
        body = {
            "chart": {
                "result": [
                    {
                        "timestamp": [int(ts.timestamp()) for ts in yahoo.index],
                        "indicators": {"quote": [quote]},
                    }
                ],
                "error": None,
            }
        }
        return 200, json.dumps(body)

    data_dir = tmp_path / "data"
    now = datetime(2024, 1, 3, tzinfo=UTC)
    expect_start = now - timedelta(days=365)

    def download_histdata(sym, s, e, max_minutes=None):  # stubbed: HistData unusable -> Dukascopy
        return DownloadResult(
            frame=pd.DataFrame(),
            months_fetched=0,
            months_empty=0,
            months_failed=0,
            complete=True,
        )

    summary = download_history(
        SYMBOL,
        days=365,
        now=now,
        data_dir=data_dir,
        get=get,
        download_histdata=download_histdata,
        download=download,
    )

    # Dukascopy saw the full 365-day window, not just the last 60 days.
    assert len(seen_ranges) == 1
    s, e = seen_ranges[0]
    assert s == expect_start
    assert e == now
    # Staging exists with day-1 coverage (Yahoo 60d tail + Dukascopy).
    staged = _load_staging(data_dir / "history" / "EUR_USD_15m.csv")
    assert staged is not None
    assert summary.complete is True


def test_download_history_uses_bid_for_offset_not_ask(tmp_path: Path) -> None:
    """The offset is computed from the renamed bid columns, so the staging file's basis matches."""

    duk = pd.DataFrame(
        {
            "bid_open": [1.0],
            "bid_high": [1.01],
            "bid_low": [0.99],
            "bid_close": [1.0],
            "ask_open": [99.0],
            "ask_high": [99.1],
            "ask_low": [98.9],
            "ask_close": [99.0],
            "volume": [100.0],
        },
        index=pd.DatetimeIndex(["2024-01-02 00:00"], tz="UTC"),
    )
    yahoo = pd.DataFrame(
        {"open": [1.05], "high": [1.06], "low": [1.04], "close": [1.05], "volume": [50.0]},
        index=pd.DatetimeIndex(["2024-01-02 00:00"], tz="UTC"),
    )

    def download(
        sym: str,
        s: datetime,
        e: datetime,
        dest: Path | None = None,
        max_minutes: float | None = None,
    ) -> DownloadResult:
        return DownloadResult(
            frame=duk,
            hours_fetched=1,
            hours_empty=0,
            hours_failed=0,
            complete=True,
        )

    def get(url: str, headers) -> tuple[int, str]:
        quote = {
            k: [float(v) for v in yahoo[k]] for k in ("open", "high", "low", "close", "volume")
        }
        return 200, json.dumps(
            {
                "chart": {
                    "result": [
                        {
                            "timestamp": [int(ts.timestamp()) for ts in yahoo.index],
                            "indicators": {"quote": [quote]},
                        }
                    ],
                    "error": None,
                }
            }
        )

    download_history(
        SYMBOL,
        days=1,
        now=datetime(2024, 1, 3, tzinfo=UTC),
        data_dir=tmp_path / "data",
        get=get,
        download=download,
    )
    basis = json.loads((tmp_path / "data" / "history" / "EUR_USD_basis.json").read_text())
    # y - d = 1.05 - 1.0 = +0.05 (convention: amount to ADD to bid to reach mid).
    assert abs(basis["offset"] - 0.05) < 1e-9


def test_download_history_dukascopy_empty_staging_still_has_yahoo(tmp_path: Path) -> None:
    """When Dukascopy returns no bars, Yahoo chunk data is still staged so seed-and-learn
    never sees 'no staging file'. Basis is 0.0 and summary says Yahoo-only."""

    yahoo = pd.DataFrame(
        {
            "open": [1.1010, 1.1011],
            "high": [1.1011, 1.1012],
            "low": [1.1009, 1.1010],
            "close": [1.1010, 1.1011],
            "volume": [50.0, 50.0],
        },
        index=pd.DatetimeIndex(["2024-01-02 00:00", "2024-01-02 00:15"], tz="UTC"),
    )

    def get(url: str, headers) -> tuple[int, str]:
        stamps = [int(ts.timestamp()) for ts in yahoo.index]
        quote = {k: [float(v) for v in yahoo[k]] for k in ("open", "high", "low", "close")}
        quote["volume"] = [float(v) for v in yahoo["volume"]]
        body = {
            "chart": {
                "result": [{"timestamp": stamps, "indicators": {"quote": [quote]}}],
                "error": None,
            }
        }
        return 200, json.dumps(body)

    def download(
        sym: str,
        s: datetime,
        e: datetime,
        dest: Path | None = None,
        max_minutes: float | None = None,
    ) -> DownloadResult:
        return DownloadResult(
            frame=pd.DataFrame(),
            hours_fetched=0,
            hours_empty=24,
            hours_failed=0,
            complete=True,
        )

    def download_histdata(sym, s, e, max_minutes=None):  # stubbed: HistData unusable -> Dukascopy
        return DownloadResult(
            frame=pd.DataFrame(),
            months_fetched=0,
            months_empty=0,
            months_failed=0,
            complete=True,
        )

    data_dir = tmp_path / "data"
    summary = download_history(
        SYMBOL,
        days=1,
        now=datetime(2024, 1, 3, tzinfo=UTC),
        data_dir=data_dir,
        get=get,
        download_histdata=download_histdata,
        download=download,
    )

    staging = data_dir / "history" / "EUR_USD_15m.csv"
    assert staging.is_file()
    staged = _load_staging(staging)
    assert staged is not None
    assert len(staged) == 2
    assert staged["close"].tolist() == pytest.approx([1.1010, 1.1011])
    basis = json.loads((data_dir / "history" / "EUR_USD_basis.json").read_text())
    assert abs(basis["offset"]) < 1e-9  # no Dukascopy data → 0.0 offset
    assert isinstance(summary, DownloadSummary)
    assert "Yahoo-only" in summary.summary


def test_download_history_scale_mismatch_yahoo_staged_anyway(tmp_path: Path) -> None:
    """Even when Dukascopy scale mismatches Yahoo, Yahoo chunk data is still staged.
    Basis offset is 0.0 and summary reports Yahoo-only path."""

    duk = pd.DataFrame(
        {
            "bid_open": [10000.0, 20000.0],
            "bid_high": [10001.0, 20001.0],
            "bid_low": [9999.0, 19999.0],
            "bid_close": [10000.0, 20000.0],
            "ask_open": [10000.1, 20000.1],
            "ask_high": [10001.1, 20001.1],
            "ask_low": [9999.1, 19999.1],
            "ask_close": [10000.1, 20000.1],
            "volume": [100.0, 200.0],
        },
        index=pd.DatetimeIndex(["2024-01-02 00:00", "2024-01-02 00:15"], tz="UTC"),
    )

    def download(
        sym: str,
        s: datetime,
        e: datetime,
        dest: Path | None = None,
        max_minutes: float | None = None,
    ) -> DownloadResult:
        return DownloadResult(
            frame=duk,
            hours_fetched=1,
            hours_empty=0,
            hours_failed=0,
            complete=False,
        )

    yahoo_level = 1.1  # normal forex price

    class _YahooGet:
        def __call__(self, url: str, headers) -> tuple[int, str]:
            stamps = [int(ts.timestamp()) for ts in duk.index]
            quote = {k: [yahoo_level] * len(duk) for k in ("open", "high", "low", "close")}
            quote["volume"] = [50.0] * len(duk)
            body = {
                "chart": {
                    "result": [{"timestamp": stamps, "indicators": {"quote": [quote]}}],
                    "error": None,
                }
            }
            return 200, json.dumps(body)

    def download_histdata(sym, s, e, max_minutes=None):  # stubbed: HistData unusable -> Dukascopy
        return DownloadResult(
            frame=pd.DataFrame(),
            months_fetched=0,
            months_empty=0,
            months_failed=0,
            complete=True,
        )

    data_dir = tmp_path / "data"
    summary = download_history(
        SYMBOL,
        days=1,
        now=datetime(2024, 1, 3, tzinfo=UTC),
        data_dir=data_dir,
        download_histdata=download_histdata,
        download=download,
        get=_YahooGet(),
    )

    staging = data_dir / "history" / "EUR_USD_15m.csv"
    assert staging.is_file()
    staged = _load_staging(staging)
    assert staged is not None
    assert len(staged) == 2
    basis = json.loads((data_dir / "history" / "EUR_USD_basis.json").read_text())
    assert abs(basis["offset"]) < 1e-9  # Dukascopy not usable → 0.0 offset
    assert isinstance(summary, DownloadSummary)
    assert "Yahoo-only" in summary.summary


def test_download_history_partial_stages_and_does_not_raise(tmp_path: Path) -> None:
    """A partial Dukascopy download never stops staging: Yahoo chunk data is still
    written to staging and the summary reports Yahoo chunks only (Dukascopy is
    best-effort, never a blocker).
    """
    duk = pd.DataFrame(
        {
            "bid_open": [1.0999, 1.1000],
            "bid_high": [1.1001, 1.1002],
            "bid_low": [1.0998, 1.0999],
            "bid_close": [1.1000, 1.1001],
            "ask_open": [1.1001, 1.1004],
            "ask_high": [1.1003, 1.1005],
            "ask_low": [1.1000, 1.1003],
            "ask_close": [1.1002, 1.1006],
            "volume": [100.0, 200.0],
        },
        index=pd.DatetimeIndex(["2024-01-02 00:00", "2024-01-02 00:15"], tz="UTC"),
    )

    def download(
        sym: str,
        s: datetime,
        e: datetime,
        dest: Path | None = None,
        max_minutes: float | None = None,
    ) -> DownloadResult:
        return DownloadResult(
            frame=duk,
            hours_fetched=1,
            hours_empty=5,
            hours_failed=3,
            complete=False,
        )

    yahoo = pd.DataFrame(
        {
            "open": [1.1010, 1.1011],
            "high": [1.1011, 1.1012],
            "low": [1.1009, 1.1010],
            "close": [1.1010, 1.1011],
            "volume": [50.0, 50.0],
        },
        index=pd.DatetimeIndex(["2024-01-02 00:00", "2024-01-02 00:15"], tz="UTC"),
    )

    def get(url: str, headers) -> tuple[int, str]:
        stamps = [int(ts.timestamp()) for ts in yahoo.index]
        quote = {k: [float(v) for v in yahoo[k]] for k in ("open", "high", "low", "close")}
        quote["volume"] = [float(v) for v in yahoo["volume"]]
        body = {
            "chart": {
                "result": [{"timestamp": stamps, "indicators": {"quote": [quote]}}],
                "error": None,
            }
        }
        return 200, json.dumps(body)

    def download_histdata(sym, s, e, max_minutes=None):  # stubbed: HistData unusable -> Dukascopy
        return DownloadResult(
            frame=pd.DataFrame(),
            months_fetched=0,
            months_empty=0,
            months_failed=0,
            complete=True,
        )

    data_dir = tmp_path / "data"
    summary = download_history(
        SYMBOL,
        days=1,
        now=datetime(2024, 1, 3, tzinfo=UTC),
        data_dir=data_dir,
        get=get,
        download_histdata=download_histdata,
        download=download,
    )

    # Does not raise; stages the Yahoo result even though Dukascopy was partial.
    staging = data_dir / "history" / "EUR_USD_15m.csv"
    assert staging.is_file()
    staged = _load_staging(staging)
    assert staged is not None
    assert len(staged) == 2
    assert staged["close"].tolist() == pytest.approx([1.1010, 1.1011])
    # Honest completeness (Finding 4): Dukascopy returned incomplete (3 failed
    # hours), so the download is NOT complete even though the Yahoo chunk
    # succeeded. A partial year was painted green by the old "chunks_ok > 0"
    # rule; the summary must also state the contiguous span and remaining days.
    assert summary is not None
    assert summary.complete is False
    assert "wrote 2 15m bars" in str(summary)
    assert "contiguous" in str(summary)
    assert "days remaining" in str(summary)

    # And the basis file is always persisted (offset 0.0 when Dukascopy unusable).
    basis = json.loads((data_dir / "history" / "EUR_USD_basis.json").read_text())
    assert "offset" in basis


def test_seed_archive_merges_yahoo_mid_scale_staging(tmp_path: Path) -> None:
    """Staging now holds Yahoo mid-scale data, so seed_archive merges it directly
    with no basis shift applied. Archive-only bars are kept; staging adds its
    only bars; overlapping bars come from staging (Yahoo wins the overlap).

    This replaces the old Finding-2 behaviour where Dukascopy bid-scale staging
    needed a persisted basis shift onto Yahoo's mid scale."""
    data_dir = tmp_path / "data"
    history = data_dir / "history"
    history.mkdir(parents=True, exist_ok=True)

    now = datetime(2025, 1, 2, 12, 0, tzinfo=UTC)
    archive_only = pd.Timestamp("2024-06-01 09:00", tz="UTC")
    overlap = pd.Timestamp("2025-01-02 09:00", tz="UTC")
    staging_only = pd.Timestamp("2025-03-01 09:00", tz="UTC")

    # Pre-write the archive: two bars spanning >1 day so it is NOT short
    # (span_days >= min_days) when min_days=1. Bar only the archive holds.
    archive = CandleArchive(tmp_path / "candles")
    archive_frame = pd.DataFrame(
        {
            "open": [1.0999, 1.0999],
            "high": [1.1001, 1.1001],
            "low": [1.0997, 1.0997],
            "close": [1.1000, 1.1000],
            "volume": [100.0, 100.0],
        },
        index=pd.DatetimeIndex(["2024-05-31 09:00", archive_only], tz="UTC"),
    )
    archive.seed(SYMBOL, "15m", archive_frame)

    # Pre-write staging: Yahoo mid-scale bars (one overlapping nothing in the
    # archive's range boundary issue — here one at `overlap` mid 1.1010 plus a
    # staging-only bar at `staging_only`). Written with the format-version header
    # so _load_staging trusts it (Finding G).
    staging_frame = pd.DataFrame(
        {
            "open": [1.1009, 1.1019],
            "high": [1.1011, 1.1021],
            "low": [1.1007, 1.1017],
            "close": [1.1010, 1.1020],
            "volume": [50.0, 50.0],
        },
        index=pd.DatetimeIndex([overlap, staging_only], tz="UTC"),
    )
    _write_staging(staging_frame, history / f"{SYMBOL}_15m.csv")

    # Stub Yahoo: must NOT be fetched since archive is long and staging exists.
    requests: list = []

    def get(url: str, headers) -> tuple[int, str]:
        requests.append((url, dict(headers)))
        raise AssertionError("Yahoo must not be fetched when archive is long and staging exists")

    seed_archive(
        [SYMBOL],
        archive,
        data_dir,
        min_days=1,
        now=now,
        get=get,
    )

    loaded = archive.load(SYMBOL, "15m")
    # Archive-only bar kept.
    assert loaded.loc[archive_only, "close"] == pytest.approx(1.1000)
    # Staging overlap bar added (Yahoo mid-scale, no basis shift applied).
    assert loaded.loc[overlap, "close"] == pytest.approx(1.1010)
    # Staging-only bar added.
    assert loaded.loc[staging_only, "close"] == pytest.approx(1.1020)
    assert len(loaded) == 4
    assert len(requests) == 0  # no Yahoo fetch needed


def test_seed_archive_staging_merges_without_basis_file(tmp_path: Path) -> None:
    """Staging already holds Yahoo mid-scale data, so seed_archive merges staging
    directly without needing a basis file at all.

    Replaces old Finding-3 behaviour (Dukascopy staging shifted onto Yahoo mid
    via a computed basis). Now no basis shift is ever applied to staging."""
    data_dir = tmp_path / "data"
    history = data_dir / "history"
    history.mkdir(parents=True, exist_ok=True)

    now = datetime(2025, 1, 2, 12, 0, tzinfo=UTC)
    staging_bar = pd.Timestamp("2025-01-02 09:00", tz="UTC")

    # Pre-write a LONG archive spanning several days (not short).
    archive = CandleArchive(tmp_path / "candles")
    long_ts = pd.date_range("2024-11-01", periods=300, freq="15min", tz="UTC")
    long_frame = pd.DataFrame(
        {
            "open": [1.1000] * 300,
            "high": [1.1005] * 300,
            "low": [1.0995] * 300,
            "close": [1.1000] * 300,
            "volume": [100.0] * 300,
        },
        index=long_ts,
    )
    archive.seed(SYMBOL, "15m", long_frame)

    # Staging bar at Yahoo mid scale (1.1010). Deliberately NO basis file.
    staging_frame = pd.DataFrame(
        {
            "open": [1.1009],
            "high": [1.1011],
            "low": [1.1007],
            "close": [1.1010],
            "volume": [50.0],
        },
        index=pd.DatetimeIndex([staging_bar], tz="UTC"),
    )
    _write_staging(staging_frame, history / f"{SYMBOL}_15m.csv")
    basis_path = history / f"{SYMBOL}_basis.json"
    assert not basis_path.is_file()  # none pre-written

    # Stub Yahoo: must NOT be fetched since archive long & staging present.
    requests: list = []

    def get(url: str, headers) -> tuple[int, str]:
        requests.append((url, dict(headers)))
        raise AssertionError("Yahoo must not be fetched when archive is long and staging exists")

    seed_archive(
        [SYMBOL],
        archive,
        data_dir,
        min_days=1,
        now=now,
        get=get,
    )

    loaded = archive.load(SYMBOL, "15m")
    # Staging bar merged as-is (Yahoo mid-scale, no basis shift): 1.1010 stays 1.1010.
    assert loaded.loc[staging_bar, "close"] == pytest.approx(1.1010)
    assert len(requests) == 0  # no Yahoo request at all


def test_seed_quality_gate_blocks_corrupt_bars(tmp_path: Path) -> None:
    """Finding quality: bars failing the data gate (non-positive prices) are
    never written to the archive; nothing is seeded for that symbol instead."""
    data_dir = tmp_path / "data"
    history = data_dir / "history"
    history.mkdir(parents=True, exist_ok=True)

    now = datetime(2025, 1, 3, 12, 0, tzinfo=UTC)

    archive = CandleArchive(tmp_path / "candles")
    bad_ts = pd.date_range("2025-01-02 00:00", periods=200, freq="15min", tz="UTC")
    bad_frame = pd.DataFrame(
        {
            "open": [1.1000] * 200,
            "high": [1.1001] * 200,
            "low": [1.0999] * 200,
            "close": [1.1000] * 200,
            "volume": [100.0] * 200,
        },
        index=bad_ts,
    )
    # Pre-corrupt three bars mid-history.
    bad_frame.iloc[100, bad_frame.columns.get_loc("close")] = 0.0
    archive.seed(SYMBOL, "15m", bad_frame)

    staging_frame = pd.DataFrame(
        {
            "open": [1.1009],
            "high": [1.1011],
            "low": [1.1007],
            "close": [1.1010],
            "volume": [50.0],
        },
        index=pd.DatetimeIndex(["2025-01-03 09:00"], tz="UTC"),
    )
    _write_staging(staging_frame, history / f"{SYMBOL}_15m.csv")

    requests: list = []

    def get(url: str, headers) -> tuple[int, str]:
        requests.append((url, dict(headers)))
        raise AssertionError("Yahoo must not be fetched when staging exists")

    out = seed_archive(
        [SYMBOL],
        archive,
        data_dir,
        min_days=1,
        now=now,
        get=get,
    )
    # Staging's valid bar was NOT merged because the merged frame contains bad bars.
    assert len(requests) == 0
    assert any("quality gate" in line for line in out)
    loaded = archive.load(SYMBOL, "15m")
    assert len(loaded) == 200  # unchanged (bad bars were never added)


def test_seed_keeps_data_between_runs_staging_persisted(tmp_path: Path) -> None:
    """Finding C: data survives between runs. Staging survives (never deleted),
    the M1 resume artifact survives (Dukascopy resumes rather than re-downloads),
    and re-seeding is idempotent (archive never shrinks)."""
    data_dir = tmp_path / "data"
    history = data_dir / "history"
    history.mkdir(parents=True, exist_ok=True)

    now = datetime(2025, 1, 3, 12, 0, tzinfo=UTC)

    archive = CandleArchive(tmp_path / "candles")
    long_ts = pd.date_range("2024-11-01", periods=300, freq="15min", tz="UTC")
    long_frame = pd.DataFrame(
        {
            "open": [1.1000] * 300,
            "high": [1.1005] * 300,
            "low": [1.0995] * 300,
            "close": [1.1000] * 300,
            "volume": [100.0] * 300,
        },
        index=long_ts,
    )
    archive.seed(SYMBOL, "15m", long_frame)
    archive_count_first = len(archive.load(SYMBOL, "15m"))

    staging_frame = pd.DataFrame(
        {
            "open": [1.1009],
            "high": [1.1011],
            "low": [1.1007],
            "close": [1.1010],
            "volume": [50.0],
        },
        index=pd.DatetimeIndex(["2025-01-03 09:00"], tz="UTC"),
    )
    _write_staging(staging_frame, history / f"{SYMBOL}_15m.csv")

    requests: list = []

    def get(url: str, headers) -> tuple[int, str]:
        requests.append((url, dict(headers)))
        raise AssertionError("Yahoo must not be fetched when archive is long and staging exists")

    # First run: merges staging.
    first = seed_archive(
        [SYMBOL],
        archive,
        data_dir,
        min_days=1,
        now=now,
        get=get,
    )
    assert len(requests) == 0
    loaded = archive.load(SYMBOL, "15m")
    assert len(loaded) == archive_count_first + 1  # staging bar added
    # Staging file still present after seeding (never deleted).
    assert (history / f"{SYMBOL}_15m.csv").is_file()

    # Second run: archive now long and staging still present -> merges again idempotently.
    second = seed_archive(
        [SYMBOL],
        archive,
        data_dir,
        min_days=1,
        now=now,
        get=get,
    )
    assert len(requests) == 0
    loaded_again = archive.load(SYMBOL, "15m")
    assert len(loaded_again) == len(loaded)  # idempotent: never grows again
    assert first[0] == second[0]  # same summary


def test_seed_archive_rebuilds_1h_from_complete_hours_only(tmp_path: Path) -> None:
    """Finding F: the 1h file is rebuilt from COMPLETE 15m hours only. An hour
    missing any of its four 15m bars is never written to the 1h file, so rebuilds
    are idempotent and never hold fake (partial) hours.

    The archive is long (>= min_days) and staging exists so Yahoo is not fetched:
    seed_archive rebuilds 1h purely from the merged 15m frame.
    """
    data_dir = tmp_path / "data"
    history = data_dir / "history"
    history.mkdir(parents=True, exist_ok=True)

    now = datetime(2025, 1, 3, 12, 0, tzinfo=UTC)
    min_days = 1

    # 15m frames spanning exactly 2 days (>= min_days) plus a trailing partial hour.
    complete_ts = pd.date_range("2025-01-01 00:00", "2025-01-02 23:45", freq="15min", tz="UTC")
    # 2 full days = 96 bars/day = 192 bars; hour 2025-01-02 23:XX complete. Then append
    # a partial hour on 2025-01-03 00:00/00:15/00:30 (missing 00:45) -> incomplete hour.
    partial_ts = pd.DatetimeIndex(
        ["2025-01-03 00:00", "2025-01-03 00:15", "2025-01-03 00:30"], tz="UTC"
    )
    all_ts = complete_ts.append(partial_ts)

    n = len(all_ts)
    archive = CandleArchive(tmp_path / "candles")
    archive_frame = pd.DataFrame(
        {
            "open": [1.1000] * n,
            "high": [1.1005] * n,
            "low": [1.0995] * n,
            "close": [1.1000] * n,
            "volume": [100.0] * n,
        },
        index=all_ts,
    )
    archive.seed(SYMBOL, "15m", archive_frame)

    # Staging exists (non-empty, versioned) so _seed_one does not return "up to date".
    staging_frame = pd.DataFrame(
        {
            "open": [1.1009],
            "high": [1.1011],
            "low": [1.1007],
            "close": [1.1010],
            "volume": [50.0],
        },
        index=pd.DatetimeIndex(["2025-01-03 09:00"], tz="UTC"),
    )
    _write_staging(staging_frame, history / f"{SYMBOL}_15m.csv")

    requests: list = []

    def get(url: str, headers) -> tuple[int, str]:
        requests.append((url, dict(headers)))
        raise AssertionError("Yahoo must not be fetched when archive is long and staging exists")

    seed_archive(
        [SYMBOL],
        archive,
        data_dir,
        min_days=min_days,
        now=now,
        get=get,
    )

    # 1h file holds only complete hours: the partial 2025-01-03 00:XX hour is absent.
    hours = archive.load(SYMBOL, "1h")
    incomplete_hour = pd.Timestamp("2025-01-03 00:00", tz="UTC")
    assert incomplete_hour not in hours.index
    # Complete hours (e.g. 2025-01-02 23:00) are present.
    assert pd.Timestamp("2025-01-02 23:00", tz="UTC") in hours.index
    assert len(requests) == 0  # no Yahoo fetch needed


def test_end_to_end_download_history_twice_resumes_and_stages(tmp_path: Path) -> None:
    """Phase 8: `download-history` twice downloads the full span on run 1,
    persists staging, and run 2 re-downloads idempotently without re-networking
    the Yahoo tail (both runs stubbed); staging survives between runs."""
    fetch_calls: list[tuple[datetime, datetime]] = []

    duk = pd.DataFrame(
        {
            "bid_open": [1.0999, 1.1000],
            "bid_high": [1.1001, 1.1002],
            "bid_low": [1.0998, 1.0999],
            "bid_close": [1.1000, 1.1001],
            "volume": [100.0, 200.0],
        },
        index=pd.DatetimeIndex(["2024-01-02 00:00", "2024-01-02 00:15"], tz="UTC"),
    )

    def download(
        sym: str,
        s: datetime,
        e: datetime,
        dest: Path | None = None,
        max_minutes: float | None = None,
    ) -> DownloadResult:
        fetch_calls.append((s, e))
        return DownloadResult(
            frame=duk,
            hours_fetched=1,
            hours_empty=0,
            hours_failed=0,
            complete=True,
        )

    yahoo = pd.DataFrame(
        {
            "open": [1.1010, 1.1011],
            "high": [1.1011, 1.1012],
            "low": [1.1009, 1.1010],
            "close": [1.1010, 1.1011],
            "volume": [50.0, 50.0],
        },
        index=pd.DatetimeIndex(["2024-01-02 00:00", "2024-01-02 00:15"], tz="UTC"),
    )

    def get(url: str, headers) -> tuple[int, str]:
        quote = {k: [float(v) for v in yahoo[k]] for k in ("open", "high", "low", "close")}
        quote["volume"] = [float(v) for v in yahoo["volume"]]
        stamps = [int(ts.timestamp()) for ts in yahoo.index]
        body = {
            "chart": {
                "result": [{"timestamp": stamps, "indicators": {"quote": [quote]}}],
                "error": None,
            }
        }
        return 200, json.dumps(body)

    data_dir = tmp_path / "data"
    now = datetime(2024, 1, 3, tzinfo=UTC)

    def download_histdata(sym, s, e, max_minutes=None):  # stubbed: HistData unusable -> Dukascopy
        return DownloadResult(
            frame=pd.DataFrame(),
            months_fetched=0,
            months_empty=0,
            months_failed=0,
            complete=True,
        )

    # Run 1: full Dukascopy span (365 days) + Yahoo 60d tail. Staging written.
    r1 = download_history(
        SYMBOL,
        days=365,
        now=now,
        data_dir=data_dir,
        get=get,
        download_histdata=download_histdata,
        download=download,
    )
    assert r1.complete is True
    staging = data_dir / "history" / "EUR_USD_15m.csv"
    assert staging.is_file()
    # Dukascopy saw the full 365-day window (one call; end == now).
    assert len(fetch_calls) == 1

    # Run 2: staging survives; re-running completes from Yahoo tail again.
    r2 = download_history(
        SYMBOL,
        days=365,
        now=now,
        data_dir=data_dir,
        get=get,
        download=download,
    )
    assert r2.complete is True
    staged = _load_staging(staging)
    assert staged is not None and len(staged) == 2  # staging survived between runs
    # Basis persisted on both runs.
    basis = json.loads((data_dir / "history" / "EUR_USD_basis.json").read_text())
    assert abs(basis["offset"] - 0.001) < 1e-9


def test_cli_download_history_incomplete_exits_nonzero_and_prints_incomplete(
    monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """§4.10: the CLI exits non-zero on an incomplete download and prints the
    "re-run to continue" line. It also forwards --max-minutes to download_history."""
    import argparse

    from tradingagent.cli import _cmd_download_history

    seen: dict = {}

    def fake_download_history(
        symbol, days, now, data_dir, get=None, symbol_map=None, max_minutes=None
    ):
        seen["max_minutes"] = max_minutes
        return DownloadSummary(
            summary=(
                "EUR_USD: wrote 100 15m bars (...); "
                "1 hours fetched, 0 empty, 3 failed - re-run to continue"
            ),
            complete=False,
        )

    monkeypatch.setattr("tradingagent.adapters.data.seed.download_history", fake_download_history)
    monkeypatch.setattr(
        "tradingagent.config.loader.load_config",
        lambda config_dir: SimpleNamespace(
            symbols=SimpleNamespace(forex=SimpleNamespace(symbol_map={}))
        ),
    )

    args = argparse.Namespace(
        symbol="EUR_USD",
        days=3,
        config_dir="config",
        db="data/agent.db",
        max_minutes=300.0,
    )
    rc = _cmd_download_history(args)
    out = capsys.readouterr().out
    assert rc == 1
    assert (
        "INCOMPLETE - no data staged; re-run the bootstrap to continue from where it stopped" in out
    )
    assert seen["max_minutes"] == 300.0


def test_cli_download_history_complete_exits_zero(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    """A complete download exits 0."""
    import argparse

    from tradingagent.cli import _cmd_download_history

    def fake_download_history(
        symbol, days, now, data_dir, get=None, symbol_map=None, max_minutes=None
    ):
        return DownloadSummary(summary="EUR_USD: wrote 100 15m bars (complete)", complete=True)

    monkeypatch.setattr("tradingagent.adapters.data.seed.download_history", fake_download_history)
    monkeypatch.setattr(
        "tradingagent.config.loader.load_config",
        lambda config_dir: SimpleNamespace(
            symbols=SimpleNamespace(forex=SimpleNamespace(symbol_map={}))
        ),
    )

    args = argparse.Namespace(
        symbol="EUR_USD",
        days=3,
        config_dir="config",
        db="data/agent.db",
        max_minutes=None,
    )
    rc = _cmd_download_history(args)
    assert rc == 0


def test_cli_download_history_incomplete_but_staged_exits_zero(
    monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """A partial download that still staged Yahoo/ Dukascopy bars must NOT fail the job.

    Regression: every symbol exited 1 when Dukascopy tripped the circuit breaker even
    though Yahoo wrote a usable staging file — deep history is best-effort and never a
    blocker. Only a total failure (nothing staged at all) should be non-zero.
    """
    import argparse

    from tradingagent.cli import _cmd_download_history

    def fake_download_history(
        symbol, days, now, data_dir, get=None, symbol_map=None, max_minutes=None
    ):
        return DownloadSummary(
            summary=(
                "EUR_USD: wrote 5521 15m bars (2026-10-05 -> 2026-12-25) to EUR_USD_15m.csv; "
                "coverage 0.3% (365 days remaining) BLOCKED (circuit breaker: 25 consecutive "
                "failed hours) Dukascopy basis offset ...; 1/1 Yahoo chunk(s) ok"
            ),
            complete=False,
            staging_written=True,
        )

    monkeypatch.setattr("tradingagent.adapters.data.seed.download_history", fake_download_history)
    monkeypatch.setattr(
        "tradingagent.config.loader.load_config",
        lambda config_dir: SimpleNamespace(
            symbols=SimpleNamespace(forex=SimpleNamespace(symbol_map={}))
        ),
    )

    args = argparse.Namespace(
        symbol="EUR_USD",
        days=365,
        config_dir="config",
        db="data/agent.db",
        max_minutes=310.0,
    )
    rc = _cmd_download_history(args)
    out = capsys.readouterr().out
    assert rc == 0
    assert "INCOMPLETE" not in out


# ---------------------------------------------------------------------------
# contiguity + honest coverage reporting (Phase 2, Findings 3/4)
# ---------------------------------------------------------------------------


def test_contiguous_days_runs_through_a_weekend_closure() -> None:
    """A gap spanning the Friday close and Sunday reopen does not break the run.

    June 2025: the FX week closes Fri 17:00 New York (21:00 UTC) and the feeds
    publish Sunday bars from ~22:00 UTC, so the missing bars between Fri 20:45
    and Sun 22:00 are all market-closed per FxCalendar.
    """
    from tradingagent.adapters.data.seed import contiguous_days

    stamps = pd.DatetimeIndex(
        [
            "2025-06-06 20:15",
            "2025-06-06 20:30",
            "2025-06-06 20:45",
            "2025-06-08 22:00",
            "2025-06-08 22:15",
        ],
        tz="UTC",
    )
    frame = pd.DataFrame({"close": [1.0] * len(stamps)}, index=stamps)
    # Unbroken span Fri 20:15 -> Sun 22:15 = 2 hours across the weekend.
    assert contiguous_days(frame) == pytest.approx(50 / 24, abs=1e-6)


def test_contiguous_days_stops_at_a_midweek_gap() -> None:
    """A midweek hole breaks the run: only the newest gap-free span counts."""
    from tradingagent.adapters.data.seed import contiguous_days

    stamps = list(pd.date_range("2025-06-03 00:00", periods=5, freq="15min", tz="UTC"))
    stamps += list(pd.date_range("2025-06-04 00:00", periods=5, freq="15min", tz="UTC"))
    frame = pd.DataFrame({"close": [1.0] * len(stamps)}, index=pd.DatetimeIndex(stamps, tz="UTC"))
    # Newest run: Tue 00:00 -> 01:00 = 1 hour = 1/24 day.
    assert contiguous_days(frame) == pytest.approx(1 / 24, abs=1e-6)


def test_contiguous_days_counts_a_full_unbroken_frame() -> None:
    from tradingagent.adapters.data.seed import contiguous_days

    stamps = pd.date_range("2025-06-03 00:00", periods=96, freq="15min", tz="UTC")
    frame = pd.DataFrame({"close": [1.0] * len(stamps)}, index=pd.DatetimeIndex(stamps, tz="UTC"))
    assert contiguous_days(frame) == pytest.approx(95 / 96, abs=1e-6)


def test_contiguous_days_empty_or_single_bar_is_zero() -> None:
    from tradingagent.adapters.data.seed import contiguous_days

    empty = pd.DataFrame({"close": []}, index=pd.DatetimeIndex([], tz="UTC"))
    assert contiguous_days(empty) == 0.0
    single = pd.DataFrame({"close": [1.0]}, index=pd.DatetimeIndex(["2025-06-03 00:00"], tz="UTC"))
    assert contiguous_days(single) == 0.0


def test_download_history_summary_counts_only_the_contiguous_span(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Coverage must be the newest contiguous run, not first-to-latest distance.

    Staging holds Wednesday's hour block plus Monday's hour block: the first-to
    -last span was 2 days, but only 1 hour is contiguous — the summary must say so.
    """
    duk = pd.DataFrame(
        {
            "bid_open": [1.0999, 1.0999],
            "bid_high": [1.1001, 1.1001],
            "bid_low": [1.0998, 1.0998],
            "bid_close": [1.1000, 1.1000],
            "ask_open": [1.1001, 1.1001],
            "ask_high": [1.1003, 1.1003],
            "ask_low": [1.1000, 1.1000],
            "ask_close": [1.1002, 1.1002],
            "volume": [100.0, 100.0],
        },
        index=pd.DatetimeIndex(
            ["2024-01-01 00:00", "2024-01-03 00:00"],
            tz="UTC",  # two isolated 15m bins
        ),
    )

    def download(sym, s, e, dest=None, max_minutes=None) -> DownloadResult:
        return DownloadResult(
            frame=duk, hours_fetched=2, hours_empty=0, hours_failed=0, complete=True
        )

    yahoo = pd.DataFrame(
        {
            "open": [1.1010],
            "high": [1.1011],
            "low": [1.1009],
            "close": [1.1010],
            "volume": [50.0],
        },
        index=pd.DatetimeIndex(["2024-01-03 00:15"], tz="UTC"),
    )

    def get(url: str, headers) -> tuple[int, str]:
        stamps = [int(ts.timestamp()) for ts in yahoo.index]
        quote = {k: [float(v) for v in yahoo[k]] for k in ("open", "high", "low", "close")}
        quote["volume"] = [float(v) for v in yahoo["volume"]]
        body = {
            "chart": {
                "result": [{"timestamp": stamps, "indicators": {"quote": [quote]}}],
                "error": None,
            }
        }
        return 200, json.dumps(body)

    summary = download_history(
        SYMBOL,
        days=365,
        now=datetime(2024, 1, 4, tzinfo=UTC),
        data_dir=tmp_path / "data",
        get=get,
        download=download,
    )
    text = str(summary)
    # The first->last span is 2 days; the newest contiguous run is one 15m bin.
    # Either way it must NOT read as anything close to 365 days covered.
    assert "contiguous 0.0/365" in text
    assert "365 days remaining" in text
    assert summary.complete is True  # Dukascopy walked the full range unblocked


def test_download_history_blocked_download_is_reported_and_incomplete(
    tmp_path: Path,
) -> None:
    """A breaker abort reaches the summary line and forces complete=False."""
    duk = pd.DataFrame(
        {
            "bid_open": [1.0999],
            "bid_high": [1.1001],
            "bid_low": [1.0998],
            "bid_close": [1.1000],
            "ask_open": [1.1001],
            "ask_high": [1.1003],
            "ask_low": [1.1000],
            "ask_close": [1.1002],
            "volume": [100.0],
        },
        index=pd.DatetimeIndex(["2024-01-02 00:00"], tz="UTC"),
    )

    def download(sym, s, e, dest=None, max_minutes=None) -> DownloadResult:
        return DownloadResult(
            frame=duk,
            hours_fetched=0,
            hours_empty=0,
            hours_failed=25,
            complete=False,
            blocked=True,
            blocked_reason="circuit breaker: 25 consecutive failed hours",
        )

    yahoo = pd.DataFrame(
        {
            "open": [1.1010],
            "high": [1.1011],
            "low": [1.1009],
            "close": [1.1010],
            "volume": [50.0],
        },
        index=pd.DatetimeIndex(["2024-01-02 00:15"], tz="UTC"),
    )

    def get(url: str, headers) -> tuple[int, str]:
        stamps = [int(ts.timestamp()) for ts in yahoo.index]
        quote = {k: [float(v) for v in yahoo[k]] for k in ("open", "high", "low", "close")}
        quote["volume"] = [float(v) for v in yahoo["volume"]]
        body = {
            "chart": {
                "result": [{"timestamp": stamps, "indicators": {"quote": [quote]}}],
                "error": None,
            }
        }
        return 200, json.dumps(body)

    summary = download_history(
        SYMBOL,
        days=365,
        now=datetime(2024, 1, 3, tzinfo=UTC),
        data_dir=tmp_path / "data",
        get=get,
        download=download,
    )
    text = str(summary)
    assert "BLOCKED" in text
    assert "25 consecutive" in text
    assert summary.complete is False
