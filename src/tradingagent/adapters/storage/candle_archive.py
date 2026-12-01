"""Appends every validated closed candle to CSV files, so the agent builds its own dataset
(with real bid/ask when the data source provides it) for the learning jobs. Fully automatic."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from tradingagent.adapters.data.history import add_synthetic_spread, resample_ohlc
from tradingagent.fx.pips import InstrumentSpec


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
        return frame.set_index(pd.DatetimeIndex(pd.to_datetime(frame.pop("time"), utc=True)))

    def _last_time(self, symbol: str, timeframe: str) -> pd.Timestamp | None:
        key = (symbol, timeframe)
        if key not in self._last:
            existing = self.load(symbol, timeframe)
            self._last[key] = existing.index.max() if len(existing) else None
        return self._last[key]

    def add(self, symbol: str, timeframe: str, candles: pd.DataFrame) -> int:
        """Append candles newer than the last archived one. Returns how many rows were written."""
        if candles.empty:
            return 0
        if "synthetic_spread" in candles.columns:
            # assumed spreads are not market data: never store invented quotes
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

    def seed(
        self,
        symbol: str,
        m1_frame: pd.DataFrame,
        spec: InstrumentSpec,
        spread_pips: float,
        basis_path: Path | str,
    ) -> int:
        """Merge deep M1 history into archive. Writes 15m + 1h. Frozen basis prevents rewrites.

        Returns number of new M1 bars appended.
        """
        if m1_frame.empty:
            return 0

        basis_path = Path(basis_path)
        basis = {"m1_last": None}
        if basis_path.is_file():
            basis = json.loads(basis_path.read_text())

        # Append only M1 newer than frozen basis
        if basis["m1_last"] is not None:
            m1_new = m1_frame[m1_frame.index > pd.Timestamp(basis["m1_last"], tz="UTC")]
        else:
            m1_new = m1_frame

        if m1_new.empty:
            return 0

        # Resample to 15m and 1h with synthetic spread. Tag invented quotes with the
        # synthetic_spread marker so CandleArchive.add drops them: seeded history stays
        # mid-only OHLC in the archive, and the learning layer applies the modelled spread
        # itself. Real bid/ask (when the source supplied them) are preserved unchanged.
        for tf in ("15m", "1h"):
            resampled = resample_ohlc(m1_new, tf)
            has_real_quotes = any(
                c.startswith("bid_") for c in resampled.columns
            ) or any(c.startswith("ask_") for c in resampled.columns)
            with_spread = add_synthetic_spread(resampled, spec, spread_pips)
            if not has_real_quotes:
                with_spread["synthetic_spread"] = True
            self.add(symbol, tf, with_spread)

        # Update frozen basis
        basis["m1_last"] = m1_new.index[-1].isoformat()
        basis_path.parent.mkdir(parents=True, exist_ok=True)
        basis_path.write_text(json.dumps(basis))

        return len(m1_new)
