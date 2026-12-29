"""Gap policy: classify every missing bar as weekly closure, holiday closure,
micro-gap (tolerated), or macro-gap (ends the contiguous run).

Used by both history tooling (`contiguous_days`, `_expected_bar_coverage`) and
the live validator (`unexpected_gaps`) so a single source of truth decides which
gaps are real data problems and which are normal market closures.

Micro-gap rules:
  * 15m timeframe: at most 2 consecutive missing bars outside closures.
  * 1h timeframe: at most 1 consecutive missing bar outside closures.
  * Price must be continuous across it: close before and open after differ by
    less than 3x the pair's typical 15m range.
  * Counted and listed, never fill, never end the run.

Macro-gap: anything not explained by closure nor within micro-gap tolerance.
Ends the contiguous run and is reported.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

import pandas as pd

from tradingagent.fx.calendar import FxCalendar
from tradingagent.utils.timeutils import gaps_seconds, timeframe_to_timedelta

MICRO_GAP_MAX_15M = 2
MICRO_GAP_MAX_1H = 1
_PRICE_CONTINUITY_MULTIPLE = 3.0


@dataclass
class GapClassification:
    """One classified gap in a candle stream."""

    start: pd.Timestamp
    end: pd.Timestamp
    bars: int
    kind: str
    price_continuous: bool = True
    first_missing: pd.Timestamp | None = None
    last_missing: pd.Timestamp | None = None


_MICRO_LIMITS: dict[str, int] = {"15m": 2, "1h": 1}


class GapPolicy:
    """Classifies missing bars across the whole index."""

    def __init__(
        self,
        calendar: FxCalendar,
        timeframe: str = "15m",
        price_level: pd.Series | None = None,
    ) -> None:
        self.calendar = calendar
        self.timeframe = timeframe
        self.price_level = price_level

    def classify(self, index: pd.DatetimeIndex) -> list[GapClassification]:
        """Classify every gap between consecutive candles in `index`."""
        step = timeframe_to_timedelta(self.timeframe)
        big = self._gap_positions(index, step)
        gaps: list[GapClassification] = []
        for pos in big:
            previous = index[pos]
            current = index[pos + 1]
            missing = pd.date_range(previous + step, current - step, freq=step, tz="UTC")
            if missing.empty:
                continue
            kinds = self._classify_missing(missing)
            gaps.extend(self._emit_gaps(previous, current, missing, kinds, step))
        return gaps

    def _gap_positions(self, index: pd.DatetimeIndex, step: timedelta) -> list[int]:
        secs = gaps_seconds(index)
        step_s = step.total_seconds()
        return [i for i, s in enumerate(secs) if s > step_s]

    def _classify_missing(self, missing: pd.DatetimeIndex) -> list[str]:
        kinds: list[str] = []
        for ts in missing:
            moment = ts.to_pydatetime()
            if self.calendar.is_holiday(moment):
                kinds.append("holiday")
            elif not self.calendar.is_market_open(moment):
                kinds.append("weekly")
            else:
                kinds.append("micro-candidate")
        return kinds

    def _emit_gaps(
        self,
        previous: pd.Timestamp,
        current: pd.Timestamp,
        missing: pd.DatetimeIndex,
        kinds: list[str],
        step: timedelta,
    ) -> list[GapClassification]:
        out: list[GapClassification] = []
        i = 0
        n = len(missing)
        while i < n:
            kind = kinds[i]
            if kind in ("weekly", "holiday"):
                j = i
                while j < n and kinds[j] == kind:
                    j += 1
                out.append(
                    GapClassification(
                        start=missing[i],
                        end=missing[j - 1],
                        bars=j - i,
                        kind=kind,
                        price_continuous=True,
                        first_missing=missing[i],
                        last_missing=missing[j - 1],
                    )
                )
                i = j
            else:
                j = i
                while j < n and kinds[j] == "micro-candidate":
                    j += 1
                run = missing[i:j]
                continuous = self._price_continuous(previous, current, step)
                if len(run) <= _MICRO_LIMITS.get(self.timeframe, 2) and continuous:
                    out.append(
                        GapClassification(
                            start=run[0],
                            end=run[-1],
                            bars=len(run),
                            kind="micro",
                            price_continuous=True,
                            first_missing=run[0],
                            last_missing=run[-1],
                        )
                    )
                else:
                    out.append(
                        GapClassification(
                            start=run[0],
                            end=run[-1],
                            bars=len(run),
                            kind="macro",
                            price_continuous=continuous,
                            first_missing=run[0],
                            last_missing=run[-1],
                        )
                    )
                i = j
        return out

    def _price_continuous(
        self, previous: pd.Timestamp, current: pd.Timestamp, step: timedelta
    ) -> bool:
        if self.price_level is None or self.price_level.empty:
            return True
        try:
            close_before = float(self.price_level.reindex([previous]).iloc[0])
        except (KeyError, IndexError):
            return True
        if pd.isna(close_before):
            return True
        try:
            close_after = float(self.price_level.reindex([current]).iloc[0])
        except (KeyError, IndexError):
            return True
        if pd.isna(close_after):
            return True
        typical = float(self.price_level.diff().abs().median())
        if typical <= 0:
            typical = abs(close_before) * 0.0003
        threshold = _PRICE_CONTINUITY_MULTIPLE * typical
        return abs(close_after - close_before) < threshold

    def macro_gaps(self, index: pd.DatetimeIndex) -> list[GapClassification]:
        """Only the macro-gaps (those that end a contiguous run)."""
        return [g for g in self.classify(index) if g.kind == "macro"]

    def micro_gaps(self, index: pd.DatetimeIndex) -> list[GapClassification]:
        """Only the tolerated micro-gaps."""
        return [g for g in self.classify(index) if g.kind == "micro"]

    def closure_gaps(self, index: pd.DatetimeIndex) -> list[GapClassification]:
        """Only weekly / holiday closures (expected, never data problems)."""
        return [g for g in self.classify(index) if g.kind in ("weekly", "holiday")]


def unexpected_gaps(
    index: pd.DatetimeIndex,
    timeframe: str,
    calendar: FxCalendar,
    price_level: pd.Series | None = None,
) -> list[pd.Timestamp]:
    """Gaps between consecutive candles that the calendar does NOT explain.

    Returns the `current` timestamp (the bar landing after each macro-gap).
    Weekly closures, holidays, and tolerated micro-gaps are excluded.
    """
    policy = GapPolicy(calendar=calendar, timeframe=timeframe, price_level=price_level)
    return [g.end for g in policy.macro_gaps(index)]


__all__ = [
    "GapClassification",
    "GapPolicy",
    "MICRO_GAP_MAX_15M",
    "MICRO_GAP_MAX_1H",
    "unexpected_gaps",
]
