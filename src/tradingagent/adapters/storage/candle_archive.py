"""Appends every validated closed candle to CSV files, so the agent builds its own dataset
(with real bid/ask when the data source provides it) for the learning jobs. Fully automatic."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from tradingagent.adapters.data.history import resample_ohlc
from tradingagent.utils.timeutils import timeframe_to_timedelta


class CandleArchive:
    def __init__(self, directory: Path | str) -> None:
        self._dir = Path(directory)
        self._last: dict[tuple[str, str], pd.Timestamp | None] = {}

    def path(self, symbol: str, timeframe: str) -> Path:
        return self._dir / f"{symbol}_{timeframe}.csv"

    def load(self, symbol: str, timeframe: str) -> pd.DataFrame:
        path = self.path(symbol, timeframe)
        if not path.is_file():
            return pd.DataFrame(
                columns=["open", "high", "low", "close"], index=pd.DatetimeIndex([], tz="UTC")
            )
        frame = pd.read_csv(path)
        # Tolerate mixed timestamp formats (space vs 'T' separator, e.g. a row repaired
        # manually from Twelve Data alongside rows written by the provider). Normalize
        # 'T' -> space so a single parser handles every archived row.
        times = frame.pop("time").astype(str).str.replace("T", " ", regex=False)
        return frame.set_index(pd.DatetimeIndex(pd.to_datetime(times, utc=True)))

    def _last_time(self, symbol: str, timeframe: str) -> pd.Timestamp | None:
        key = (symbol, timeframe)
        if key not in self._last:
            existing = self.load(symbol, timeframe)
            self._last[key] = existing.index.max() if len(existing) else None
        return self._last[key]

    def add(self, symbol: str, timeframe: str, candles: pd.DataFrame) -> int:
        """Append candles newer than the last archived one. Returns how many rows were written.

        Invented quotes (`bid_*`, `ask_*`, `synthetic_spread`) are dropped only when the frame
        carries the `synthetic_spread` marker (output of AssumedSpreadProvider). Real broker
        bid/ask columns (no such marker) are preserved unchanged.
        """
        if candles.empty:
            return 0
        if "synthetic_spread" in candles.columns:
            invented = [
                c
                for c in candles.columns
                if c.startswith(("bid_", "ask_")) or c == "synthetic_spread"
            ]
            candles = candles.drop(columns=invented)
        last = self._last_time(symbol, timeframe)
        fresh = candles[candles.index > last] if last is not None else candles
        if fresh.empty:
            return 0
        path = self.path(symbol, timeframe)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_file():
            header = list(pd.read_csv(path, nrows=0).columns)[1:]  # first column is `time`
            fresh = fresh.reindex(columns=header)
            fresh.to_csv(path, mode="a", header=False, index_label="time")
        else:
            fresh.to_csv(path, index_label="time")
        self._last[(symbol, timeframe)] = fresh.index.max()
        return len(fresh)

    def seed(self, symbol: str, timeframe: str, frame: pd.DataFrame) -> int:
        """Merge a frame into the archive: concatenate, de-duplicate by timestamp, sort, rewrite.

        Idempotent: seeding the same frame twice leaves the file unchanged. Returns the number
        of rows in the merged file.

        The archive never stores invented quotes: `bid_*`, `ask_*` and `synthetic_spread`
        columns are stripped from the incoming frame before the rewrite.
        """
        if frame.empty:
            return int(len(self.load(symbol, timeframe)))
        incoming = frame.copy()
        invented = [
            c for c in incoming.columns if c.startswith(("bid_", "ask_")) or c == "synthetic_spread"
        ]
        if invented:
            incoming = incoming.drop(columns=invented)
        existing = self.load(symbol, timeframe)
        columns = list(existing.columns) if len(existing) else list(incoming.columns)
        incoming = incoming.reindex(columns=columns)
        combined = pd.concat([existing, incoming]) if len(existing) else incoming
        combined = combined[~combined.index.duplicated(keep="last")]
        combined = combined.sort_index()
        combined.index.name = "time"
        path = self.path(symbol, timeframe)
        path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_csv(path, index_label="time")
        self._last[(symbol, timeframe)] = combined.index.max() if len(combined) else None
        return len(combined)

    def maintain_higher_timeframe(
        self,
        symbol: str,
        frame: pd.DataFrame,
        timeframe: str = "1h",
        from_timeframe: str = "15m",
    ) -> int:
        """Resample the 15m tail to 1h and append the CLOSED hours to the 1h file.

        Only complete hours are written: an hour needs all four of its 15m bars, so the
        forming hour is never archived and a partially covered hour is never written. Returns
        the number of hours written.
        """
        delta = timeframe_to_timedelta(timeframe)
        step = timeframe_to_timedelta(from_timeframe)
        if delta <= step:
            return 0
        expected = int(delta.total_seconds() // step.total_seconds())
        counts = frame.resample(delta, label="left", closed="left").size()
        complete = counts[counts == expected].index if len(counts) else counts.index
        if len(complete) == 0:
            return 0
        hours = resample_ohlc(frame, timeframe)
        if hours.empty:
            return 0
        hours = hours.loc[hours.index.isin(complete)]
        if hours.empty:
            return 0
        written = self.add(symbol, timeframe, hours)
        return written
