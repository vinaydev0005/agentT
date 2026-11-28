"""Rolling evaluation windows. Used to check that results hold across time, not just overall."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

from tradingagent.backtest.engine import BacktestReport


@dataclass(frozen=True, slots=True)
class Window:
    train_start: datetime
    train_end: datetime
    test_start: datetime
    test_end: datetime


def walk_forward_windows(
    start: datetime, end: datetime, train_days: int, test_days: int, step_days: int | None = None
) -> list[Window]:
    """Consecutive (train, test) windows; the test window always comes strictly after training."""
    if train_days < 1 or test_days < 1:
        raise ValueError("train_days and test_days must be >= 1")
    step = timedelta(days=step_days or test_days)
    train, test = timedelta(days=train_days), timedelta(days=test_days)
    windows: list[Window] = []
    cursor = start
    while cursor + train + test <= end:
        windows.append(Window(cursor, cursor + train, cursor + train, cursor + train + test))
        cursor += step
    return windows


def consistency(reports: list[BacktestReport]) -> float:
    """Share of test windows (with trades) whose expectancy is positive."""
    traded = [r for r in reports if r.metrics.trades > 0]
    if not traded:
        return 0.0
    return sum(1 for r in traded if r.metrics.avg_r > 0) / len(traded)
