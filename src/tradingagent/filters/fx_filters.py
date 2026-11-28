"""Forex market filters: rollover, holidays, wide spreads, scheduled news."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

from tradingagent.domain.events import CandleClosed
from tradingagent.fx.calendar import FxCalendar
from tradingagent.fx.pips import default_spec, price_to_pips


class RolloverFilter:
    name = "rollover"

    def __init__(self, calendar: FxCalendar) -> None:
        self._calendar = calendar

    def blocked(self, event: CandleClosed, candles: pd.DataFrame) -> str | None:
        if self._calendar.in_rollover_window(event.at):
            return "daily rollover window (spreads widen)"
        return None


class HolidayFilter:
    name = "holiday"

    def __init__(self, calendar: FxCalendar) -> None:
        self._calendar = calendar

    def blocked(self, event: CandleClosed, candles: pd.DataFrame) -> str | None:
        return "holiday blackout" if self._calendar.is_holiday(event.at) else None


class SpreadFilter:
    """Blocks when the latest bid/ask spread is wider than `max_spread_pips`."""

    name = "spread"

    def __init__(self, max_spread_pips: float) -> None:
        if max_spread_pips <= 0:
            raise ValueError("max_spread_pips must be positive")
        self.max_spread_pips = max_spread_pips

    def blocked(self, event: CandleClosed, candles: pd.DataFrame) -> str | None:
        if "bid_close" not in candles.columns or "ask_close" not in candles.columns:
            return None  # no bid/ask data (e.g. mid-only history): nothing to check
        last = candles.iloc[-1]
        spread = price_to_pips(
            default_spec(event.symbol), float(last["ask_close"] - last["bid_close"])
        )
        if spread > self.max_spread_pips:
            return f"spread {spread:.1f} pips > {self.max_spread_pips:.1f}"
        return None


@dataclass(frozen=True, slots=True)
class NewsWindow:
    start: datetime
    end: datetime
    currency: str
    event: str


def _utc(value: object) -> datetime:
    stamp = pd.Timestamp(str(value))
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    return stamp.tz_convert("UTC").to_pydatetime()


def load_news_blackouts(path: Path | str) -> list[NewsWindow]:
    """CSV columns: start_utc,end_utc,currency,event (maintained by hand to start with)."""
    file = Path(path)
    if not file.is_file():
        return []
    frame = pd.read_csv(file)
    return [
        NewsWindow(
            start=_utc(row.start_utc),
            end=_utc(row.end_utc),
            currency=str(row.currency).upper(),
            event=str(row.event),
        )
        for row in frame.itertuples(index=False)
    ]


class NewsFilter:
    name = "news"

    def __init__(self, windows: list[NewsWindow]) -> None:
        self._windows = windows

    def blocked(self, event: CandleClosed, candles: pd.DataFrame) -> str | None:
        parts = set(event.symbol.split("_"))
        for window in self._windows:
            if window.currency in parts and window.start <= event.at <= window.end:
                return f"{window.currency} {window.event}"
        return None
