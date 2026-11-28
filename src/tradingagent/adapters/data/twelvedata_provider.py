"""Twelve Data REST candles (official API; free plan: 8 requests/min, 800/day, forex included).

Docs: https://twelvedata.com/docs  (GET /time_series). Mid prices only (no bid/ask). The API key
is sent in the Authorization header, never in the URL. Verified against the documented response
shape (`meta` + `values[{datetime, open, high, low, close, volume}]`); confirm with
`tradingagent datacheck --provider twelvedata` once you have a key.
"""

from __future__ import annotations

import json
from datetime import datetime
from urllib.parse import urlencode

import pandas as pd

from tradingagent.adapters.http import HttpGet, default_get
from tradingagent.domain.errors import DataUnavailableError
from tradingagent.ports import Clock
from tradingagent.utils.timeutils import close_times_of, ensure_utc

BASE_URL = "https://api.twelvedata.com"
INTERVALS = {
    "1m": "1min",
    "5m": "5min",
    "15m": "15min",
    "30m": "30min",
    "1h": "1h",
    "4h": "4h",
    "1d": "1day",
}
_MAX_OUTPUT = 5000


def to_twelvedata_symbol(symbol: str) -> str:
    """EUR_USD -> EUR/USD"""
    return symbol.replace("_", "/")


def parse_time_series(payload: str) -> pd.DataFrame:
    try:
        data = json.loads(payload)
        if data.get("status") == "error" or ("code" in data and "values" not in data):
            raise DataUnavailableError(
                f"Twelve Data error {data.get('code')}: {str(data.get('message'))[:120]}"
            )
        rows = [
            {
                "time": pd.Timestamp(v["datetime"], tz="UTC"),
                "open": float(v["open"]),
                "high": float(v["high"]),
                "low": float(v["low"]),
                "close": float(v["close"]),
                "volume": float(v.get("volume") or 0.0),
            }
            for v in data["values"]
        ]
    except DataUnavailableError:
        raise
    except (KeyError, TypeError, ValueError, json.JSONDecodeError, AttributeError) as exc:
        raise DataUnavailableError(
            f"unexpected Twelve Data response: {type(exc).__name__}"
        ) from exc
    if not rows:
        return pd.DataFrame(
            columns=["open", "high", "low", "close"], index=pd.DatetimeIndex([], tz="UTC")
        )
    frame = pd.DataFrame(rows).set_index("time").sort_index()
    frame.index = pd.DatetimeIndex(frame.index).tz_convert("UTC")
    return frame[~frame.index.duplicated(keep="last")]


class TwelveDataProvider:
    def __init__(self, api_key: str, clock: Clock, get: HttpGet = default_get) -> None:
        if not api_key:
            raise ValueError("api_key is required")
        self._headers = {"Authorization": f"apikey {api_key}", "Accept": "application/json"}
        self._clock, self._get = clock, get

    def get_candles(
        self,
        symbol: str,
        timeframe: str,
        limit: int,
        end: datetime | None = None,
        price: str = "M",
    ) -> pd.DataFrame:
        try:
            interval = INTERVALS[timeframe]
        except KeyError as exc:
            raise DataUnavailableError(f"unsupported timeframe {timeframe!r}") from exc
        params = {
            "symbol": to_twelvedata_symbol(symbol),
            "interval": interval,
            "outputsize": min(limit + 1, _MAX_OUTPUT),  # +1: the newest candle may still be forming
            "timezone": "UTC",
        }
        if end is not None:
            params["end_date"] = ensure_utc(end).strftime("%Y-%m-%d %H:%M:%S")
        try:
            status, body = self._get(f"{BASE_URL}/time_series?{urlencode(params)}", self._headers)
        except Exception as exc:  # never leak headers (they hold the key)
            raise DataUnavailableError(
                f"Twelve Data request failed: {type(exc).__name__}"
            ) from None
        if status != 200 and not body.lstrip().startswith("{"):
            raise DataUnavailableError(f"Twelve Data returned HTTP {status}")
        frame = parse_time_series(body)
        if frame.empty:
            return frame
        closed = close_times_of(frame.index, timeframe) <= pd.Timestamp(self._clock.now())
        return frame.loc[closed].tail(limit).copy()
