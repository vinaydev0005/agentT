"""Unit tests for the archive seed module (fetch, basis offset, priority merge)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from tradingagent.adapters.data.dukascopy_downloader import DownloadResult
from tradingagent.adapters.data.history import save_candles
from tradingagent.adapters.data.seed import (
    YAHOO_SEED_DAYS,
    DownloadSummary,
    _basis_path,
    _m1_path,
    _staging_path,
    _validate_symbol,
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


def test_download_history_stages_bid_ohlc_and_writes_basis(tmp_path: Path) -> None:
    """download_history stages Dukascopy bid OHLC as plain columns and persists the basis offset.

    Covers the uncovered command path: Dukascopy M1 carries only bid/ask OHLC; the staging
    file must hold the **bid** series renamed to the archive's plain shape plus volume, and the
    basis offset must be computed against Yahoo's mid from that renamed frame.
    """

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
        download=download,
    )

    # Dukascopy symbol used no underscore.
    assert seen_symbols == ["EURUSD"]
    staging = data_dir / "history" / "EUR_USD_15m.csv"
    staged = pd.read_csv(staging, index_col=["time"], parse_dates=["time"])
    # Plain columns only: bid OHLC renamed, ask dropped (order is not significant).
    assert set(staged.columns) == {"open", "high", "low", "close", "volume"}
    # Values are the bid series (not the ask), unshifted.
    assert staged["close"].tolist() == pytest.approx([1.1000, 1.1001])
    assert staged["open"].tolist() == pytest.approx([1.0999, 1.1000])
    assert "bid_close" not in staged.columns and "ask_close" not in staged.columns
    # Basis file written with the offset vs Yahoo mid (convention: amount to ADD
    # to the Dukascopy bid series to reach Yahoo's mid scale: y - d).
    basis = json.loads((data_dir / "history" / "EUR_USD_basis.json").read_text())
    assert abs(basis["offset"] - 0.001) < 1e-9  # y - d = 0.001 (bid vs mid)
    assert "computed_at" in basis
    # One Yahoo request made.
    assert len(requests) == 1
    assert "EURUSD=X" in requests[0][0]
    # Summary line states which way the offset points.
    assert summary is not None and "added to the Dukascopy bid series" in str(summary)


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


def test_download_history_dukascopy_empty_falls_back_to_yahoo_only(tmp_path: Path) -> None:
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

    summary = download_history(
        SYMBOL,
        days=1,
        now=datetime(2024, 1, 3, tzinfo=UTC),
        data_dir=tmp_path / "data",
        download=download,
    )
    # Empty Dukascopy result no longer crashes; fallback to Yahoo-only seed.
    assert isinstance(summary, DownloadSummary)
    assert "Yahoo-only seed will be used" in summary.summary


def test_download_history_scale_mismatch_falls_back_to_yahoo_only(tmp_path: Path) -> None:
    """Dukascook scale mismatch with Yahoo mid no longer crashes —
    the pipeline falls back to Yahoo-only seed for that symbol."""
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

    data_dir = tmp_path / "data"
    summary = download_history(
        SYMBOL,
        days=1,
        now=datetime(2024, 1, 3, tzinfo=UTC),
        data_dir=data_dir,
        download=download,
        get=_YahooGet(),
    )
    # Scale mismatch skips Dukascook staging; Yahoo-only seed proceeds.
    assert isinstance(summary, DownloadSummary)
    assert "Yahoo-only seed will be used" in summary.summary


def test_download_history_partial_stages_and_does_not_raise(tmp_path: Path) -> None:
    """A partial download (some hours failed) stages what it got and does not raise;
    the summary line reports the failure and the re-run hint.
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

    data_dir = tmp_path / "data"
    summary = download_history(
        SYMBOL,
        days=1,
        now=datetime(2024, 1, 3, tzinfo=UTC),
        data_dir=data_dir,
        get=get,
        download=download,
    )

    # Does not raise; stages the partial result.
    staging = data_dir / "history" / "EUR_USD_15m.csv"
    assert staging.is_file()
    staged = pd.read_csv(staging, index_col=["time"], parse_dates=["time"])
    assert len(staged) == 2
    # Summary reports the truth: fetched, empty, failed, and the re-run hint.
    assert "3 failed" in str(summary)
    assert "re-run to continue" in str(summary)


def test_seed_archive_uses_persisted_basis_for_dukascopy_only_bar(tmp_path: Path) -> None:
    """Finding 2: seed_archive honours a pre-written basis file for Dukascopy-only bars.

    Pre-write `data/history/EUR_USD_15m.csv` (Dukascopy staging) with a bar outside
    Yahoo's window plus an overlapping bar; pre-write `data/history/EUR_USD_basis.json`.
    Stub Yahoo to return the overlapping bar at mid.
    Assert the Dukascopy-only bar shifts onto Yahoo's mid scale and Yahoo wins the overlap.
    """
    from tradingagent.adapters.data.seed import _basis_path, save_basis

    data_dir = tmp_path / "data"
    history = data_dir / "history"
    history.mkdir(parents=True, exist_ok=True)

    now = datetime(2025, 1, 2, 12, 0, tzinfo=UTC)
    overlap = pd.Timestamp("2025-01-02 09:00", tz="UTC")
    only_bar = pd.Timestamp("2024-06-01 09:00", tz="UTC")

    # Pre-write the staging file: Dukascopy bid bars below Yahoo's mid scale.
    staging_frame = pd.DataFrame(
        {
            "open": [1.0999, 1.0999],
            "high": [1.1001, 1.1001],
            "low": [1.0997, 1.0997],
            "close": [1.1000, 1.1000],
            "volume": [100.0, 100.0],
        },
        index=pd.DatetimeIndex([only_bar, overlap], tz="UTC"),
    )
    save_candles(staging_frame, history / f"{SYMBOL}_15m.csv")
    # Pre-write the basis file (convention: amount to ADD to bid to reach mid).
    save_basis(_basis_path(data_dir, SYMBOL), 0.001, now)

    # Stub Yahoo: returns only the overlapping bar at mid (1.1010), not forming.
    yahoo = pd.DataFrame(
        {
            "open": [1.1009],
            "high": [1.1011],
            "low": [1.1007],
            "close": [1.1010],
            "volume": [50.0],
        },
        index=pd.DatetimeIndex([overlap], tz="UTC"),
    )
    requests: list = []

    def get(url: str, headers) -> tuple[int, str]:
        requests.append((url, dict(headers)))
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

    archive = CandleArchive(tmp_path / "candles")
    seed_archive(
        [SYMBOL],
        archive,
        data_dir,
        min_days=45,
        now=now,
        get=get,
    )

    loaded = archive.load(SYMBOL, "15m")
    # Dukascopy-only bar shifted by the persisted +0.001: 1.1009 -> 1.1010 (on mid scale).
    assert loaded.loc[only_bar, "close"] == pytest.approx(1.1010)
    # Overlapping bar: Yahoo wins the overlap -> 1.1010.
    assert loaded.loc[overlap, "close"] == pytest.approx(1.1010)
    assert len(loaded) == 2
    assert len(requests) == 1  # exactly one Yahoo request.


def test_seed_archive_fetchs_yahoo_when_staging_without_basis(tmp_path: Path) -> None:
    """Finding 3: long archive + staging file + NO basis file -> still shifts onto Yahoo's mid.

    The seeder takes the "not short" branch (archive already long enough), so no Yahoo
    frame is fetched initially. With a staging file but no basis file, `_seed_one` fetches
    Yahoo once to compute and persist the offset, then shifts the Dukascopy-only bars onto
    Yahoo's mid scale. The basis file is written afterwards.
    """
    data_dir = tmp_path / "data"
    history = data_dir / "history"
    history.mkdir(parents=True, exist_ok=True)

    now = datetime(2025, 1, 2, 12, 0, tzinfo=UTC)
    only_bar = pd.Timestamp("2024-03-01 09:00", tz="UTC")

    # Pre-write a LONG archive spanning several days (satisfies min_days=1 -> not short,
    # so no Yahoo frame is fetched in the initial branch).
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

    # Dukascopy staging bar far outside any Yahoo fetch; mid is 1.1010 elsewhere.
    staging_frame = pd.DataFrame(
        {
            "open": [1.0999],
            "high": [1.1001],
            "low": [1.0997],
            "close": [1.1000],
            "volume": [100.0],
        },
        index=pd.DatetimeIndex([only_bar], tz="UTC"),
    )
    save_candles(staging_frame, history / f"{SYMBOL}_15m.csv")
    # Deliberately NO basis file written yet.

    # Stub Yahoo: one bar overlapping the staging bar at mid 1.1010, so the offset is +0.001.
    overlap = pd.Timestamp("2024-03-01 09:00", tz="UTC")
    yahoo = pd.DataFrame(
        {
            "open": [1.1009],
            "high": [1.1011],
            "low": [1.1007],
            "close": [1.1010],
            "volume": [50.0],
        },
        index=pd.DatetimeIndex([overlap], tz="UTC"),
    )
    requests: list = []

    def get(url: str, headers) -> tuple[int, str]:
        requests.append((url, dict(headers)))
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

    seed_archive(
        [SYMBOL],
        archive,
        data_dir,
        min_days=1,
        now=now,
        get=get,
    )

    loaded = archive.load(SYMBOL, "15m")
    # Dukascopy-only bar shifted onto Yahoo's mid scale: 1.1000 + 0.001 = 1.1010.
    assert loaded.loc[only_bar, "close"] == pytest.approx(1.1010)
    # Basis file written afterwards by the recovery path.
    basis_path = history / f"{SYMBOL}_basis.json"
    assert basis_path.is_file()
    assert abs(json.loads(basis_path.read_text())["offset"] - 0.001) < 1e-6
    assert len(requests) == 1  # exactly one Yahoo request on the recovery path.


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
    assert "INCOMPLETE - re-run the bootstrap to continue from where it stopped" in out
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
