"""Integration tests for the merge-style CandleArchive.seed() and the 1h file it rebuilds."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from tradingagent.adapters.data.history import resample_ohlc
from tradingagent.adapters.storage.candle_archive import CandleArchive

SYMBOL = "EUR_USD"


def _frame15(ts) -> pd.DataFrame:
    n = len(ts)
    return pd.DataFrame(
        {
            "open": [1.10 + i * 0.0001 for i in range(n)],
            "high": [1.1005 + i * 0.0001 for i in range(n)],
            "low": [1.0995 + i * 0.0001 for i in range(n)],
            "close": [1.10 + i * 0.0001 for i in range(n)],
            "volume": [100.0] * n,
        },
        index=pd.DatetimeIndex(ts, tz="UTC"),
    )


def test_seed_is_byte_identical_on_second_call(tmp_path: Path) -> None:
    """Seeding the same frame twice leaves the archive file unchanged (idempotent)."""
    archive = CandleArchive(tmp_path / "candles")
    ts = pd.date_range("2024-01-02 08:00", periods=24, freq="15min", tz="UTC")
    frame = _frame15(ts)

    first = archive.seed(SYMBOL, "15m", frame)
    second = archive.seed(SYMBOL, "15m", frame)
    assert first == second == len(frame)

    path = archive.path(SYMBOL, "15m")
    before = path.read_bytes()
    archive.seed(SYMBOL, "15m", frame)
    assert path.read_bytes() == before


def test_seed_keeps_bars_the_sources_do_not_cover(tmp_path: Path) -> None:
    """The archive never shrinks: bars only the archive holds are kept on re-seed."""
    archive = CandleArchive(tmp_path / "candles")
    old_ts = pd.DatetimeIndex(["2024-01-01 00:00", "2024-01-01 00:15"], tz="UTC")
    archive.seed(SYMBOL, "15m", _frame15(old_ts))

    # Newer frame that does not cover the oldest bar.
    new_ts = pd.DatetimeIndex(["2024-01-01 00:15", "2024-01-01 00:30"], tz="UTC")
    archive.seed(SYMBOL, "15m", _frame15(new_ts))

    loaded = archive.load(SYMBOL, "15m")
    assert pd.Timestamp("2024-01-01 00:00", tz="UTC") in loaded.index
    assert len(loaded) == 3  # 00:00 kept, plus the two from the new frame


def test_seed_never_stores_invented_quotes(tmp_path: Path) -> None:
    """The seeded 15m file has exactly the archive columns: no bid_*, ask_*, synthetic_spread."""
    archive = CandleArchive(tmp_path / "candles")
    ts = pd.date_range("2024-01-02 08:00", periods=12, freq="15min", tz="UTC")
    invented = _frame15(ts).copy()
    invented["bid_close"] = invented["close"] - 0.0005
    invented["ask_close"] = invented["close"] + 0.0005
    invented["synthetic_spread"] = True

    archive.seed(SYMBOL, "15m", invented)
    loaded = archive.load(SYMBOL, "15m")
    assert list(loaded.columns) == ["open", "high", "low", "close", "volume"]
    assert not any(c.startswith(("bid_", "ask_")) for c in loaded.columns)
    assert "synthetic_spread" not in loaded.columns


def test_one_hour_file_is_the_resampling_of_the_fifteen(tmp_path: Path) -> None:
    """The 1h file equals the resampling of the merged 15m file (same bars, same OHLC)."""
    archive = CandleArchive(tmp_path / "candles")
    ts = pd.date_range("2024-01-02 08:00", periods=48, freq="15min", tz="UTC")
    frame = _frame15(ts)
    archive.seed(SYMBOL, "15m", frame)

    written = archive.maintain_higher_timeframe(SYMBOL, frame, "1h", "15m")
    expected_hours = len(frame) // 4
    assert written == expected_hours  # 12 complete hours

    loaded_15 = archive.load(SYMBOL, "15m")
    loaded_1h = archive.load(SYMBOL, "1h")
    expected = resample_ohlc(loaded_15, "1h")
    # Only complete bins are written; with continuous data all bins are complete.
    assert len(loaded_1h) == len(expected)
    pd.testing.assert_frame_equal(
        loaded_1h.sort_index(),
        expected.sort_index(),
        check_exact=False,
        rtol=1e-6,
        atol=1e-9,
        check_freq=False,
    )


def test_seed_invalidates_last_cache(tmp_path: Path) -> None:
    """After seed(), add() believes the file ends at the new timestamp, not the old one."""
    archive = CandleArchive(tmp_path / "candles")
    ts1 = pd.DatetimeIndex(["2024-01-01 00:00", "2024-01-01 00:15"], tz="UTC")
    archive.seed(SYMBOL, "15m", _frame15(ts1))

    newer = pd.DatetimeIndex(["2024-01-01 00:30", "2024-01-01 00:45"], tz="UTC")
    added = archive.add(SYMBOL, "15m", _frame15(newer))
    assert added == 2
    loaded = archive.load(SYMBOL, "15m")
    assert len(loaded) == 4
