from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest

from tradingagent.domain.events import CandleClosed
from tradingagent.filters.fx_filters import (
    HolidayFilter,
    NewsFilter,
    RolloverFilter,
    SpreadFilter,
    load_news_blackouts,
)
from tradingagent.fx.calendar import FxCalendar

CAL = FxCalendar()
EMPTY = pd.DataFrame()


def event(at: datetime, symbol: str = "EUR_USD") -> CandleClosed:
    return CandleClosed(at=at, symbol=symbol, timeframe="15m")


def test_rollover_and_holiday_filters() -> None:
    roll = RolloverFilter(CAL)
    assert roll.blocked(event(datetime(2024, 1, 2, 22, 0, tzinfo=UTC)), EMPTY)
    assert roll.blocked(event(datetime(2024, 1, 2, 15, 0, tzinfo=UTC)), EMPTY) is None
    holiday = HolidayFilter(CAL)
    assert (
        holiday.blocked(event(datetime(2024, 12, 25, 12, 0, tzinfo=UTC)), EMPTY)
        == "holiday blackout"
    )
    assert holiday.blocked(event(datetime(2024, 12, 26, 12, 0, tzinfo=UTC)), EMPTY) is None


def with_spread(pips: float, symbol_pip: float = 0.0001) -> pd.DataFrame:
    index = pd.date_range("2024-01-02", periods=2, freq="15min", tz="UTC")
    df = pd.DataFrame({"close": [1.1, 1.1]}, index=index)
    df["bid_close"] = 1.1 - pips * symbol_pip / 2
    df["ask_close"] = 1.1 + pips * symbol_pip / 2
    return df


def test_spread_filter() -> None:
    flt = SpreadFilter(2.0)
    at = datetime(2024, 1, 2, 10, 0, tzinfo=UTC)
    assert flt.blocked(event(at), with_spread(1.0)) is None
    assert "3.0 pips" in (flt.blocked(event(at), with_spread(3.0)) or "")
    assert flt.blocked(event(at), EMPTY.assign(close=[1.0])) is None  # no bid/ask: nothing to check
    jpy = with_spread(3.0, symbol_pip=0.01)
    assert flt.blocked(event(at, "USD_JPY"), jpy) is not None  # pip size follows the instrument
    with pytest.raises(ValueError):
        SpreadFilter(0)


def test_news_filter_and_csv_loader(tmp_path: Path) -> None:
    csv = tmp_path / "news.csv"
    csv.write_text(
        "start_utc,end_utc,currency,event\n"
        "2024-01-05 13:15:00,2024-01-05 13:45:00,usd,NFP\n"
        "2024-01-10T09:00:00+00:00,2024-01-10T10:00:00+00:00,GBP,CPI\n"
    )
    windows = load_news_blackouts(csv)
    assert [w.currency for w in windows] == ["USD", "GBP"]
    flt = NewsFilter(windows)
    assert flt.blocked(event(datetime(2024, 1, 5, 13, 30, tzinfo=UTC)), EMPTY) == "USD NFP"
    assert flt.blocked(event(datetime(2024, 1, 5, 13, 30, tzinfo=UTC), "EUR_GBP"), EMPTY) is None
    assert (
        flt.blocked(event(datetime(2024, 1, 10, 9, 30, tzinfo=UTC), "EUR_GBP"), EMPTY) == "GBP CPI"
    )
    assert flt.blocked(event(datetime(2024, 1, 5, 14, 0, tzinfo=UTC)), EMPTY) is None
    assert load_news_blackouts(tmp_path / "missing.csv") == []
