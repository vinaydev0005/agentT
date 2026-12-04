"""Forex market calendar: weekly open/close, daily rollover, sessions and holidays.

Everything is computed from real time zones (America/New_York, Europe/London, Asia/Tokyo), never
from hardcoded UTC hours, so daylight-saving changes are handled correctly.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from tradingagent.utils.timeutils import ensure_utc, gaps_seconds, timeframe_to_timedelta

NEW_YORK = ZoneInfo("America/New_York")
_ROLLOVER = time(17, 0)  # 17:00 New York is the FX "day" boundary and the weekly close
# The FX market itself opens at 17:00 New York, but the free feeds this agent uses publish their
# first bar of the week at 19:00 New York — 20:00 New York in the two weeks around a daylight-saving
# change — so the agent waits until 20:00 New York, the only moment every supported feed is
# guaranteed to have published. The Friday close and the 17:00 New York rollover (the FX day
# boundary) do not change.
_WEEK_OPEN = time(20, 0)  # New York: when the FX week opens for our data sources

# name -> (time zone, local start, local end)
SESSIONS: dict[str, tuple[ZoneInfo, time, time]] = {
    "tokyo": (ZoneInfo("Asia/Tokyo"), time(9, 0), time(18, 0)),
    "london": (ZoneInfo("Europe/London"), time(8, 0), time(17, 0)),
    "new_york": (NEW_YORK, time(8, 0), time(17, 0)),
}
OVERLAP = "london_ny_overlap"


class FxCalendar:
    def __init__(
        self,
        holidays: Iterable[tuple[int, int]] = ((12, 25), (1, 1)),
        rollover_before_minutes: int = 15,
        rollover_after_minutes: int = 30,
        week_open_local: time = _WEEK_OPEN,
    ) -> None:
        self._holidays = frozenset(holidays)
        self._before = timedelta(minutes=rollover_before_minutes)
        self._after = timedelta(minutes=rollover_after_minutes)
        self._week_open = week_open_local

    def is_market_open(self, at: datetime) -> bool:
        """Open from Sunday 20:00 to Friday 17:00 New York time (per our data sources)."""
        ny = ensure_utc(at).astimezone(NEW_YORK)
        weekday, local = ny.weekday(), ny.time()
        if weekday == 5:  # Saturday
            return False
        if weekday == 6:  # Sunday
            return local >= self._week_open
        if weekday == 4:  # Friday
            return local < _ROLLOVER
        return True

    def open_mask(self, index: pd.DatetimeIndex) -> np.ndarray:
        """Vectorized `is_market_open` for a UTC DatetimeIndex (used for bulk data)."""
        ny = index.tz_convert(NEW_YORK)
        weekday = np.asarray(ny.day_of_week)
        seconds = np.asarray(ny.hour) * 3600 + np.asarray(ny.minute) * 60 + np.asarray(ny.second)
        # Compare local New York time-of-day against the configured week-open cutoff (not a
        # UTC-seconds value), so the Sunday cutoff is right across DST weeks.
        week_open_cutoff = (
            self._week_open.hour * 3600 + self._week_open.minute * 60 + self._week_open.second
        )
        rollover_cutoff = _ROLLOVER.hour * 3600
        return np.where(
            weekday == 5,
            False,
            np.where(
                weekday == 6,
                seconds >= week_open_cutoff,
                np.where(weekday == 4, seconds < rollover_cutoff, True),
            ),
        )

    def is_holiday(self, at: datetime) -> bool:
        ny = ensure_utc(at).astimezone(NEW_YORK)
        return (ny.month, ny.day) in self._holidays

    def in_rollover_window(self, at: datetime) -> bool:
        """True from `before` minutes ahead of 17:00 New York until `after` minutes past it."""
        moment = ensure_utc(at)
        ny_date = moment.astimezone(NEW_YORK).date()
        for offset in (-1, 0, 1):
            day = ny_date + timedelta(days=offset)
            rollover = datetime.combine(day, _ROLLOVER, tzinfo=NEW_YORK)
            if rollover - self._before <= moment <= rollover + self._after:
                return True
        return False

    def active_sessions(self, at: datetime) -> frozenset[str]:
        if not self.is_market_open(at):
            return frozenset()
        moment = ensure_utc(at)
        active: set[str] = set()
        for name, (zone, start, end) in SESSIONS.items():
            local = moment.astimezone(zone)
            if local.weekday() < 5 and start <= local.time() < end:
                active.add(name)
        if {"london", "new_york"} <= active:
            active.add(OVERLAP)
        return frozenset(active)

    def unexpected_gaps(self, index: pd.DatetimeIndex, timeframe: str) -> list[pd.Timestamp]:
        """Gaps between consecutive candles that the market calendar does NOT explain."""
        step = timeframe_to_timedelta(timeframe)
        big = np.flatnonzero(gaps_seconds(index) > step.total_seconds())  # only real gaps
        bad: list[pd.Timestamp] = []
        for pos in big.tolist():
            previous, current = index[int(pos)], index[int(pos) + 1]
            missing = pd.date_range(previous + step, current - step, freq=step)
            if self.open_mask(missing).any():
                bad.append(current)
        return bad


def fx_trading_day(at: datetime) -> date:
    """FX trading day: it rolls over at 17:00 New York (so 17:00 belongs to the NEXT day)."""
    return (ensure_utc(at).astimezone(NEW_YORK) + timedelta(hours=7)).date()
