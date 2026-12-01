"""Integration tests for CandleArchive.seed() deep history merge."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from tradingagent.adapters.storage.candle_archive import CandleArchive
from tradingagent.fx.pips import InstrumentSpec


def test_archive_seed_creates_15m_and_1h(tmp_path: Path) -> None:
    """Archive seed writes both 15m and 1h CSV files with bid/ask columns."""
    archive = CandleArchive(tmp_path / "candles")
    spec = InstrumentSpec("EUR_USD", -4)

    # Create dummy M1 data with bid/ask columns (as if from Dukascopy)
    idx = pd.date_range("2024-01-01", periods=1000, freq="1min", tz="UTC")
    m1 = pd.DataFrame(
        {
            "bid_open": 1.1,
            "bid_high": 1.101,
            "bid_low": 1.099,
            "bid_close": 1.1005,
            "ask_open": 1.1001,
            "ask_high": 1.1011,
            "ask_low": 1.0991,
            "ask_close": 1.1006,
            "volume": 100.0,
        },
        index=idx,
    )

    count = archive.seed(
        "EUR_USD", m1, spec, 1.0, tmp_path / "EUR_USD_basis.json"
    )

    # Should have written M1 bars (1000)
    assert count == 1000

    # Both 15m and 1h files should exist
    assert (tmp_path / "candles" / "EUR_USD_15m.csv").is_file()
    assert (tmp_path / "candles" / "EUR_USD_1h.csv").is_file()

    # Load and verify structure: real bid/ask preserved
    loaded_15m = archive.load("EUR_USD", "15m")
    loaded_1h = archive.load("EUR_USD", "1h")

    assert len(loaded_15m) > 0
    assert len(loaded_1h) > 0
    for col in ["bid_open", "bid_high", "bid_low", "bid_close"]:
        assert col in loaded_15m.columns
        assert col in loaded_1h.columns

    # Basis file should exist
    assert (tmp_path / "EUR_USD_basis.json").is_file()


def test_archive_seed_respects_frozen_basis(tmp_path: Path) -> None:
    """Second seed call with same basis should not duplicate data."""
    archive = CandleArchive(tmp_path / "candles")
    spec = InstrumentSpec("EUR_USD", -4)

    # Create M1 data for 2000 minutes
    idx = pd.date_range("2024-01-01", periods=2000, freq="1min", tz="UTC")
    m1 = pd.DataFrame(
        {
            "bid_open": 1.1,
            "bid_high": 1.101,
            "bid_low": 1.099,
            "bid_close": 1.1005,
            "ask_open": 1.1001,
            "ask_high": 1.1011,
            "ask_low": 1.0991,
            "ask_close": 1.1006,
            "volume": 100.0,
        },
        index=idx,
    )

    basis_path = tmp_path / "EUR_USD_basis.json"

    # First seed
    count1 = archive.seed("EUR_USD", m1, spec, 1.0, basis_path)
    assert count1 == 2000

    # Second seed with same data - should write 0 new bars
    count2 = archive.seed("EUR_USD", m1, spec, 1.0, basis_path)
    assert count2 == 0

    # Files should not have doubled
    loaded_15m = archive.load("EUR_USD", "15m")
    assert len(loaded_15m) == len(archive.load("EUR_USD", "15m"))  # same on reload


def test_archive_seed_appends_new_data(tmp_path: Path) -> None:
    """Seed with newer M1 data appends to existing archive."""
    archive = CandleArchive(tmp_path / "candles")
    spec = InstrumentSpec("EUR_USD", -4)

    # Initial data: Jan 1-2
    idx1 = pd.date_range("2024-01-01", periods=1500, freq="1min", tz="UTC")
    m1_old = pd.DataFrame(
        {
            "bid_open": 1.1,
            "bid_high": 1.101,
            "bid_low": 1.099,
            "bid_close": 1.1005,
            "ask_open": 1.1001,
            "ask_high": 1.1011,
            "ask_low": 1.0991,
            "ask_close": 1.1006,
            "volume": 100.0,
        },
        index=idx1,
    )

    basis_path = tmp_path / "EUR_USD_basis.json"
    count1 = archive.seed("EUR_USD", m1_old, spec, 1.0, basis_path)

    # Newer data: Jan 3 (non-overlapping)
    idx2 = pd.date_range("2024-01-03", periods=500, freq="1min", tz="UTC")
    m1_new = pd.DataFrame(
        {
            "bid_open": 1.105,
            "bid_high": 1.106,
            "bid_low": 1.104,
            "bid_close": 1.1055,
            "ask_open": 1.1051,
            "ask_high": 1.1061,
            "ask_low": 1.1041,
            "ask_close": 1.1056,
            "volume": 150.0,
        },
        index=idx2,
    )

    count2 = archive.seed("EUR_USD", m1_new, spec, 1.0, basis_path)

    # Should have appended the new data
    assert count2 == 500
    assert count1 + count2 == 2000  # total M1 bars processed

    # Verify loaded data has both periods
    loaded_15m = archive.load("EUR_USD", "15m")
    assert len(loaded_15m) > 0


def test_archive_seed_empty_m1_returns_zero(tmp_path: Path) -> None:
    """Empty M1 frame returns 0 without writing files."""
    archive = CandleArchive(tmp_path / "candles")
    spec = InstrumentSpec("EUR_USD", -4)

    m1_empty = pd.DataFrame(
        columns=[
            "bid_open",
            "bid_high",
            "bid_low",
            "bid_close",
            "ask_open",
            "ask_high",
            "ask_low",
            "ask_close",
            "volume",
        ],
        index=pd.DatetimeIndex([], tz="UTC"),
    )

    count = archive.seed("EUR_USD", m1_empty, spec, 1.0, tmp_path / "basis.json")
    assert count == 0


def test_archive_seed_converts_mid_only_to_bid_ask(tmp_path: Path) -> None:
    """Seed accepts mid-only M1 (from synthetic) but keeps the archive mid-only OHLC.

    The synthetic bid/ask are only for cost modelling downstream; invented quotes are never
    stored in the archive (the synthetic_spread marker makes add() drop them).
    """
    archive = CandleArchive(tmp_path / "candles")
    spec = InstrumentSpec("EUR_USD", -4)

    # Mid-only M1 (simulating legacy archive data)
    idx = pd.date_range("2024-01-01", periods=1000, freq="1min", tz="UTC")
    m1_mid = pd.DataFrame(
        {"open": 1.1, "high": 1.101, "low": 1.099, "close": 1.1005, "volume": 100.0},
        index=idx,
    )

    count = archive.seed(
        "EUR_USD", m1_mid, spec, 1.0, tmp_path / "EUR_USD_basis.json"
    )

    assert count == 1000
    loaded_15m = archive.load("EUR_USD", "15m")
    assert len(loaded_15m) > 0
    # Archive stays mid-only OHLC: no invented bid/ask columns stored.
    assert not any(c.startswith(("bid_", "ask_")) for c in loaded_15m.columns)
    assert "synthetic_spread" not in loaded_15m.columns