"""Deterministic synthetic M1 forex data for demos and tests (NOT real market data).

A regime-switching random walk (up-trend / down-trend / range) that only prints candles while the
FX market is open, so weekends appear as real gaps.
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd

from tradingagent.fx.calendar import FxCalendar
from tradingagent.fx.pips import InstrumentSpec


def generate_m1(
    spec: InstrumentSpec,
    start: datetime = datetime(2024, 1, 1, tzinfo=UTC),
    days: int = 30,
    seed: int = 1,
    base_price: float = 1.10,
    vol_pips: float = 0.6,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    index = pd.date_range(start, periods=days * 24 * 60, freq="min", tz="UTC")
    index = index[FxCalendar().open_mask(index)]
    n = len(index)
    pip = spec.pip_size

    # regimes of 6-48 hours: drift in pips per minute
    drift = np.zeros(n)
    pos = 0
    while pos < n:
        length = int(rng.integers(6 * 60, 48 * 60))
        drift[pos : pos + length] = rng.choice([-0.06, 0.0, 0.06])
        pos += length

    moves = (drift + rng.normal(0.0, vol_pips, n)) * pip
    close = np.round(base_price + np.cumsum(moves), 5)
    open_ = np.concatenate([[base_price], close[:-1]])
    wick = np.abs(rng.normal(0.0, 0.3 * vol_pips, (n, 2))) * pip
    high = np.round(np.maximum(open_, close) + wick[:, 0], 5)
    low = np.round(np.minimum(open_, close) - wick[:, 1], 5)
    frame = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close}, index=index)
    frame["volume"] = rng.integers(10, 200, n)
    frame.index.name = "time"
    return frame
