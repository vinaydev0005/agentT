"""Load historical candles from files, resample them, and cache them.

Parsers are written to the documented formats of the free sources but have only been verified
against synthetic samples; check them on a real download before trusting a backtest:
  * HistData.com M1 (ASCII): `20240102 170000;1.10435;1.10441;1.10430;1.10438;0`, fixed EST (UTC-5)
  * Dukascopy CSV export:    `Gmt time,Open,High,Low,Close,Volume` with `02.01.2024 08:00:00.000`
  * generic CSV:             `time,open,high,low,close[,volume]` with ISO timestamps (UTC)
"""

from __future__ import annotations

from datetime import timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from tradingagent.fx.pips import InstrumentSpec
from tradingagent.utils.timeutils import timeframe_to_timedelta

_OHLC = ["open", "high", "low", "close"]
_EST = timezone(timedelta(hours=-5))


def _finish(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    frame.index.name = "time"
    return frame.dropna(subset=_OHLC)


def parse_histdata_m1(path: Path | str) -> pd.DataFrame:
    raw = pd.read_csv(
        path, sep=";", header=None, names=["time", *_OHLC, "volume"], dtype={"time": str}
    )
    stamps = pd.to_datetime(raw["time"], format="%Y%m%d %H%M%S").dt.tz_localize(_EST)
    frame = raw.drop(columns="time").set_index(stamps.dt.tz_convert("UTC"))
    return _finish(frame)


def parse_dukascopy_csv(path: Path | str) -> pd.DataFrame:
    raw = pd.read_csv(path)
    raw.columns = [str(c).strip().lower() for c in raw.columns]
    stamp_col = raw.columns[0]
    stamps = pd.to_datetime(raw[stamp_col], format="%d.%m.%Y %H:%M:%S.%f", utc=True)
    keep = [c for c in [*_OHLC, "volume"] if c in raw.columns]
    return _finish(raw[keep].set_index(stamps))


def parse_generic_csv(path: Path | str) -> pd.DataFrame:
    raw = pd.read_csv(path)
    raw.columns = [str(c).strip().lower() for c in raw.columns]
    stamp_col = raw.columns[0]
    stamps = pd.to_datetime(raw[stamp_col], utc=True)
    keep = [c for c in [*_OHLC, "volume"] if c in raw.columns]
    return _finish(raw[keep].set_index(stamps))


PARSERS = {
    "histdata": parse_histdata_m1,
    "dukascopy": parse_dukascopy_csv,
    "generic": parse_generic_csv,
}


def load_history(path: Path | str, fmt: str = "generic") -> pd.DataFrame:
    try:
        parser = PARSERS[fmt]
    except KeyError as exc:
        raise ValueError(f"unknown format {fmt!r}; choose from {sorted(PARSERS)}") from exc
    return parser(path)


def _agg_rules(columns: list[str]) -> dict[str, str]:
    rules: dict[str, str] = {}
    for col in columns:
        field = col.split("_")[-1]
        rules[col] = {"open": "first", "high": "max", "low": "min", "close": "last"}.get(
            field, "sum"
        )
    return rules


def resample_ohlc(frame: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Aggregate fine candles into `timeframe` candles labelled by their OPEN time.

    Bins with no source candles are dropped, so market closures leave gaps (never fake candles).
    Works for mid columns (open..close) and prefixed ones (bid_open, ask_close, ...).
    """
    delta = pd.Timedelta(timeframe_to_timedelta(timeframe))
    grouped = frame.resample(delta, label="left", closed="left")
    out = grouped.agg(_agg_rules(list(frame.columns)))
    # Drop bins where any close column is NaN (works for mid 'close' or 'bid_close'/'ask_close')
    close_cols = [c for c in out.columns if c.endswith("_close") or c == "close"]
    if close_cols:
        out = out.dropna(subset=close_cols)
    return out


def add_synthetic_spread(
    frame: pd.DataFrame, spec: InstrumentSpec, spread_pips: float
) -> pd.DataFrame:
    """Add bid/ask columns around the mid price using a CONSTANT spread.

    This is an assumption (free history has a single price). Real spreads widen at rollover and on
    news, so treat results as optimistic until validated on broker bid/ask data.

    If frame already has bid/ask columns, returns it unchanged.
    """
    if spread_pips < 0:
        raise ValueError("spread_pips must be >= 0")

    # Already has bid/ask columns (e.g., from Dukascopy or previous synthesis): skip
    if any(c.startswith("bid_") for c in frame.columns) and any(
        c.startswith("ask_") for c in frame.columns
    ):
        return frame

    half = spread_pips * spec.pip_size / 2
    out = frame.copy()
    for col in _OHLC:
        out[f"bid_{col}"] = frame[col] - half
        out[f"ask_{col}"] = frame[col] + half
    return out


def save_candles(frame: pd.DataFrame, path: Path | str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index_label="time")


def load_candles(path: Path | str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame = frame.set_index(pd.to_datetime(frame.pop("time"), utc=True))
    return frame


def ohlc_is_consistent(frame: pd.DataFrame) -> bool:
    return bool(
        (frame["high"] >= frame[["open", "close"]].max(axis=1)).all()
        and (frame["low"] <= frame[["open", "close"]].min(axis=1)).all()
        and not np.isnan(frame[_OHLC].to_numpy()).any()
    )
