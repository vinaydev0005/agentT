"""Download and parse Dukascopy tick data (.bi5 format) and aggregate to M1 candles."""

from __future__ import annotations

import lzma
import struct
from datetime import datetime, timedelta
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import numpy as np
import pandas as pd

# Dukascopy tick feed URL pattern:
# https://datafeed.dukascopy.com/datafeed/{SYMBOL}/{YYYY}/{MM-1}/{DD}/{HH}h_ticks.bi5
# Month is 0-based in URL (0=Jan, 11=Dec)
TICK_URL = "https://datafeed.dukascopy.com/datafeed/{symbol}/{year}/{month:02d}/{day:02d}/{hour:02d}h_ticks.bi5"


def _fetch_bi5(symbol: str, dt: datetime) -> bytes | None:
    """Download one hour of .bi5 data. Returns None on 404/503."""
    url = TICK_URL.format(
        symbol=symbol,
        year=dt.year,
        month=dt.month - 1,  # Dukascopy uses 0-based months
        day=dt.day,
        hour=dt.hour,
    )
    try:
        with urlopen(url, timeout=30) as resp:
            data: bytes = resp.read()
            return data
    except HTTPError as e:
        if e.code in (404, 503):
            return None
        raise
    except URLError:
        return None


def _parse_bi5(data: bytes) -> list[tuple[int, float, float, float, float]]:
    """Parse .bi5 LZMA-compressed tick records.

    Each record: 20 bytes = >3I2f (little-endian)
    - ms_of_day (uint32)
    - ask_price (float32, * 1e5)
    - bid_price (float32, * 1e5)
    - ask_volume (float32)
    - bid_volume (float32)
    """
    decompressed = lzma.decompress(data)
    record_size = 20
    n_records = len(decompressed) // record_size
    ticks = []
    for i in range(n_records):
        chunk = decompressed[i * record_size : (i + 1) * record_size]
        ms_of_day, ask_raw, bid_raw, ask_vol, bid_vol = struct.unpack("<3I2f", chunk)
        ask = ask_raw / 100000.0
        bid = bid_raw / 100000.0
        ticks.append((ms_of_day, ask, bid, ask_vol, bid_vol))
    return ticks


def _ticks_to_m1(
    ticks: list[tuple[int, float, float, float, float]], base_dt: datetime
) -> pd.DataFrame:
    """Convert tick records to M1 candles with bid/ask OHLC.

    Returns DataFrame with columns: bid_open, bid_high, bid_low, bid_close,
    ask_open, ask_high, ask_low, ask_close, volume
    Index: UTC timestamps (minute frequency)
    """
    if not ticks:
        return pd.DataFrame(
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

    # Group ticks by minute (ms_of_day // 60000)
    minutes: dict[int, list[tuple[float, float, float, float]]] = {}
    for ms, ask, bid, ask_vol, bid_vol in ticks:
        minute = ms // 60000
        minutes.setdefault(minute, []).append((ask, bid, ask_vol, bid_vol))

    # Build candle data
    rows = []
    for minute in sorted(minutes.keys()):
        minute_ticks = minutes[minute]
        asks = [t[0] for t in minute_ticks]
        bids = [t[1] for t in minute_ticks]
        ask_vols = [t[2] for t in minute_ticks]
        bid_vols = [t[3] for t in minute_ticks]

        ts = base_dt + timedelta(minutes=minute)
        rows.append(
            {
                "time": ts,
                "bid_open": bids[0],
                "bid_high": max(bids),
                "bid_low": min(bids),
                "bid_close": bids[-1],
                "ask_open": asks[0],
                "ask_high": max(asks),
                "ask_low": min(asks),
                "ask_close": asks[-1],
                "volume": float(np.sum(ask_vols) + np.sum(bid_vols)),
            }
        )

    df = pd.DataFrame(rows)
    # the tick timestamps already carry UTC, so localize (not convert) must not be attempted
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.set_index("time")
    return df


def download_dukascopy_m1(
    symbol: str, start: datetime, end: datetime, dest: Path | None = None
) -> pd.DataFrame:
    """Download Dukascopy tick data for date range and aggregate to M1 OHLC.

    Args:
        symbol: Dukascopy symbol (e.g., "EURUSD", "GBPUSD" - no underscore)
        start: Start datetime (UTC, inclusive)
        end: End datetime (UTC, exclusive)
        dest: Optional path to save M1 CSV

    Returns:
        DataFrame with M1 bid/ask OHLC candles (UTC index)
    """
    if start.tzinfo is None or end.tzinfo is None:
        raise ValueError("start and end must be timezone-aware (UTC)")
    if start >= end:
        raise ValueError("start must be before end")

    all_frames: list[pd.DataFrame] = []
    current = start.replace(minute=0, second=0, microsecond=0)

    while current < end:
        data = _fetch_bi5(symbol, current)
        if data is not None:
            ticks = _parse_bi5(data)
            m1 = _ticks_to_m1(ticks, current)
            if not m1.empty:
                all_frames.append(m1)
        current += timedelta(hours=1)

    if not all_frames:
        return pd.DataFrame(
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

    result = pd.concat(all_frames).sort_index()
    result = result[~result.index.duplicated(keep="last")]

    if dest is not None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(dest, index_label="time")

    return result


def aggregate_ticks_to_m1(
    ticks: list[tuple[int, float, float, float, float]], base_dt: datetime
) -> pd.DataFrame:
    """Public wrapper for _ticks_to_m1 (for testing)."""
    return _ticks_to_m1(ticks, base_dt)
