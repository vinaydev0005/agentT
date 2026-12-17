"""Yahoo Finance chart endpoint: NO account and NO key (unofficial, best effort).

GET https://query1.finance.yahoo.com/v8/finance/chart/EURUSD=X?interval=15m&range=1mo
Yahoo publishes no official API; this endpoint backs its website and may change, throttle or block
without notice. Use it to start for free, and keep another source as a fallback. Prices are mid
quotes (no bid/ask). Personal use only: check Yahoo's terms for anything beyond that.
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from urllib.parse import quote, urlencode

import pandas as pd

from tradingagent.adapters.http import HttpGet, default_get
from tradingagent.domain.errors import DataUnavailableError
from tradingagent.ports import Clock
from tradingagent.utils.timeutils import close_times_of, ensure_utc, timeframe_to_timedelta

BASE_URL = "https://query1.finance.yahoo.com/v8/finance/chart"
INTERVALS = {"1m": "1m", "5m": "5m", "15m": "15m", "30m": "30m", "1h": "60m", "1d": "1d"}
# interval -> maximum history Yahoo serves, in days
_MAX_DAYS = {"1m": 7, "5m": 60, "15m": 60, "30m": 60, "60m": 730, "1d": 36500}
_RANGES = [("1d", 1), ("5d", 5), ("1mo", 30), ("3mo", 90), ("6mo", 180), ("1y", 365), ("2y", 730)]
HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; tradingagent/1.0; personal research)",
    "Accept": "application/json",
}


def chart_url(symbol: str, interval: str, range_name: str) -> str:
    """The Yahoo chart URL for a symbol/interval/range (e.g. EURUSD=X, 15m, 60d)."""
    params = {"interval": interval, "range": range_name, "includePrePost": "false"}
    ticker = quote(symbol, safe="=")
    return f"{BASE_URL}/{ticker}?{urlencode(params)}"


def chart_url_range(symbol: str, interval: str, period1: int, period2: int) -> str:
    """The Yahoo chart URL for an arbitrary start/end window (Unix seconds).

    Yahoo's chart endpoint accepts `period1`/`period2` instead of `range`, letting us
    page through history in 60-day chunks to reach deep history (e.g. 365 days) that a
    single `range=1mo` request cannot serve for the 15m interval.
    """
    params = {
        "interval": interval,
        "period1": str(period1),
        "period2": str(period2),
        "includePrePost": "false",
    }
    ticker = quote(symbol, safe="=")
    return f"{BASE_URL}/{ticker}?{urlencode(params)}"


def to_yahoo_symbol(symbol: str, overrides: dict[str, str] | None = None) -> str:
    """EUR_USD -> EURUSD=X (override per symbol if Yahoo uses another ticker)."""
    if overrides and symbol in overrides:
        return overrides[symbol]
    return symbol.replace("_", "") + "=X"


def range_for(timeframe: str, limit: int) -> str:
    """Smallest Yahoo `range` that covers `limit` candles (with room for weekends/gaps)."""
    interval = INTERVALS[timeframe]
    seconds = timeframe_to_timedelta(timeframe).total_seconds()
    needed = limit * seconds / 86400 * 1.5 + 2
    cap = _MAX_DAYS[interval]
    for name, days in _RANGES:
        if days >= needed and days <= max(cap, 1):
            return name
    return max((r for r in _RANGES if r[1] <= cap), key=lambda r: r[1])[0]


def parse_chart(payload: str) -> pd.DataFrame:
    try:
        chart = json.loads(payload)["chart"]
        if chart.get("error"):
            code = (
                chart["error"].get("code") if isinstance(chart["error"], dict) else chart["error"]
            )
            raise DataUnavailableError(f"Yahoo error: {str(code)[:80]}")
        result = chart.get("result") or []
        if not result:
            raise DataUnavailableError("Yahoo returned no result")
        first = result[0]
        stamps = first.get("timestamp") or []
        quote_block = first["indicators"]["quote"][0]
        rows = []
        for i, stamp in enumerate(stamps):
            values = [quote_block[k][i] for k in ("open", "high", "low", "close")]
            if any(v is None or (isinstance(v, float) and math.isnan(v)) for v in values):
                continue  # Yahoo leaves holes as null: drop them, the data gate reports real gaps
            volume = quote_block.get("volume", [0] * len(stamps))[i] or 0
            rows.append(
                (pd.Timestamp(int(stamp), unit="s", tz="UTC"), *map(float, values), float(volume))
            )
    except DataUnavailableError:
        raise
    except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise DataUnavailableError(f"unexpected Yahoo response: {type(exc).__name__}") from exc
    if not rows:
        return pd.DataFrame(
            columns=["open", "high", "low", "close"], index=pd.DatetimeIndex([], tz="UTC")
        )
    frame = pd.DataFrame(rows, columns=["time", "open", "high", "low", "close", "volume"])
    frame = frame.set_index("time").sort_index()
    frame.index = pd.DatetimeIndex(frame.index).tz_convert("UTC")
    return frame[~frame.index.duplicated(keep="last")]


class YahooProvider:
    def __init__(
        self,
        clock: Clock,
        get: HttpGet = default_get,
        symbol_map: dict[str, str] | None = None,
    ) -> None:
        self._clock, self._get, self._map = clock, get, symbol_map or {}

    def get_candles(
        self,
        symbol: str,
        timeframe: str,
        limit: int,
        end: datetime | None = None,
        price: str = "M",
    ) -> pd.DataFrame:
        if timeframe not in INTERVALS:
            raise DataUnavailableError(f"unsupported timeframe {timeframe!r}")
        params = {
            "interval": INTERVALS[timeframe],
            "range": range_for(timeframe, limit),
            "includePrePost": "false",
        }
        ticker = to_yahoo_symbol(symbol, self._map)
        try:
            status, body = self._get(
                chart_url(ticker, INTERVALS[timeframe], params["range"]),
                HEADERS,
            )
        except Exception as exc:
            raise DataUnavailableError(f"Yahoo request failed: {type(exc).__name__}") from None
        if status != 200 and not body.lstrip().startswith("{"):
            raise DataUnavailableError(f"Yahoo returned HTTP {status}")
        frame = parse_chart(body)
        if frame.empty:
            return frame
        horizon = self._clock.now() if end is None else min(self._clock.now(), ensure_utc(end))
        closed = close_times_of(frame.index, timeframe) <= pd.Timestamp(horizon)
        return frame.loc[closed].tail(limit).copy()
