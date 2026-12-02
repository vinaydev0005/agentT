"""Unit tests for the archive seed module (fetch, basis offset, priority merge)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest

from tradingagent.adapters.data.seed import (
    YAHOO_SEED_DAYS,
    basis_offset,
    download_history,
    fetch_yahoo_window,
    merge_frames,
)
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
    existing = _frame(
        ["2024-01-01 00:00", "2024-01-01 00:15", "2024-01-01 00:30"], [1.0, 1.0, 1.0]
    )
    dukascopy = _frame(
        ["2024-01-01 00:15", "2024-01-01 00:45"], [2.0, 2.0]
    )
    yahoo = _frame(
        ["2024-01-01 00:30", "2024-01-01 00:45"], [3.0, 3.0]
    )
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
    yahoo = _frame(
        ["2024-01-01 00:00"], [2.0], extra={"volume": [100.0], "bid_close": [1.9]}
    )
    merged = merge_frames(yahoo, None, existing, ["close"])
    assert list(merged.columns) == ["close"]
    assert "volume" not in merged.columns and "bid_close" not in merged.columns


def test_merge_frames_empty_inputs() -> None:
    merged = merge_frames(None, None, None, ["close"])
    assert merged.empty and list(merged.columns) == ["close"]


def test_basis_offset_median_over_overlap() -> None:
    yahoo = _frame(
        ["2024-01-01 00:00", "2024-01-01 00:15", "2024-01-01 00:30"], [1.0, 2.0, 3.0]
    )
    dukascopy = _frame(
        ["2024-01-01 00:00", "2024-01-01 00:15", "2024-01-01 00:30"], [1.1, 2.1, 3.1]
    )
    assert basis_offset(yahoo, dukascopy) == pytest.approx(0.1)


def test_basis_offset_zero_without_overlap() -> None:
    yahoo = _frame(["2024-01-01 00:00", "2024-01-01 00:15"], [1.0, 2.0])
    dukascopy = _frame(["2024-02-01 00:00"], [5.0])
    assert basis_offset(yahoo, dukascopy) == 0.0


def test_basis_offset_overlap_is_by_timestamp_not_position() -> None:
    yahoo = _frame(["2024-01-01 00:00", "2024-01-01 00:15"], [1.0, 2.0])
    dukascopy = _frame(["2024-01-01 00:15", "2024-01-01 00:30"], [2.1, 3.1])
    assert basis_offset(yahoo, dukascopy) == pytest.approx(0.1)


def test_basis_offset_empty() -> None:
    assert basis_offset(_frame(["2024-01-01 00:00"], [1.0]), _frame([], [])) == 0.0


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
        SYMBOL, "15m", YAHOO_SEED_DAYS, get=_yahoo_get(frame, requests),
        symbol_map={SYMBOL: "EURUSD=X"}, end=now,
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
    yahoo = _frame(
        ["2024-01-01 00:00", "2024-01-01 00:15", "2024-01-01 00:30"], [1.0, 2.0, 3.0]
    )
    offset = 0.002
    dukascopy = _frame(
        ["2024-01-01 00:00", "2024-01-01 00:15", "2024-01-01 00:30"],
        [1.0 + offset, 2.0 + offset, 3.0 + offset],
    )
    off = basis_offset(yahoo, dukascopy)
    assert off == pytest.approx(offset)
    # After shifting Dukascopy by -offset the seam has no jump: close is continuous.
    shifted = dukascopy.copy()
    shifted["close"] = shifted["close"] - off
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

    def download(sym: str, s: datetime, e: datetime) -> pd.DataFrame:
        seen_symbols.append(sym)
        return duk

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
        SYMBOL, days=1, now=datetime(2024, 1, 3, tzinfo=UTC),
        data_dir=data_dir, get=get, download=download,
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
    # Basis file written with the offset vs Yahoo mid.
    basis = json.loads((data_dir / "history" / "EUR_USD_basis.json").read_text())
    assert abs(basis["offset"] - (-0.001)) < 1e-9  # d - y = -0.001 (bid vs mid)
    assert "computed_at" in basis
    # One Yahoo request made.
    assert len(requests) == 1
    assert "EURUSD=X" in requests[0][0]
    assert summary is not None and "basis offset" in summary


def test_download_history_uses_bid_for_offset_not_ask(tmp_path: Path) -> None:
    """The offset is computed from the renamed bid columns, so the staging file's basis matches."""

    duk = pd.DataFrame(
        {
            "bid_open": [1.0], "bid_high": [1.01], "bid_low": [0.99], "bid_close": [1.0],
            "ask_open": [99.0], "ask_high": [99.1], "ask_low": [98.9], "ask_close": [99.0],
            "volume": [100.0],
        },
        index=pd.DatetimeIndex(["2024-01-02 00:00"], tz="UTC"),
    )
    yahoo = pd.DataFrame(
        {"open": [1.05], "high": [1.06], "low": [1.04], "close": [1.05], "volume": [50.0]},
        index=pd.DatetimeIndex(["2024-01-02 00:00"], tz="UTC"),
    )

    def download(sym: str, s: datetime, e: datetime) -> pd.DataFrame:
        return duk

    def get(url: str, headers) -> tuple[int, str]:
        quote = {
            k: [float(v) for v in yahoo[k]]
            for k in ("open", "high", "low", "close", "volume")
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
        SYMBOL, days=1, now=datetime(2024, 1, 3, tzinfo=UTC),
        data_dir=tmp_path / "data", get=get, download=download,
    )
    basis = json.loads((tmp_path / "data" / "history" / "EUR_USD_basis.json").read_text())
    # bid close 1.0 vs yahoo close 1.05 => offset -0.05; ask (99.0) NOT used.
    assert abs(basis["offset"] - (-0.05)) < 1e-9


def test_download_history_raises_when_dukascopy_empty(tmp_path: Path) -> None:
    def download(sym: str, s: datetime, e: datetime) -> pd.DataFrame:
        return pd.DataFrame()

    with pytest.raises(DataUnavailableError):
        download_history(
            SYMBOL, days=1, now=datetime(2024, 1, 3, tzinfo=UTC),
            data_dir=tmp_path / "data", download=download,
        )
