"""OANDA v20 REST candles (practice or live). Read-only: it never places orders.

Written against OANDA's documented response format and verified only against a recorded sample
(tests/fixtures/oanda_eur_usd_m15.json); confirm with `scripts/record_oanda_fixture.py` once you
have a practice account.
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

BASE_URLS = {
    "practice": "https://api-fxpractice.oanda.com",
    "live": "https://api-fxtrade.oanda.com",
}
GRANULARITY = {
    "1m": "M1",
    "5m": "M5",
    "15m": "M15",
    "30m": "M30",
    "1h": "H1",
    "4h": "H4",
    "1d": "D",
}
_MAX_COUNT = 5000


def parse_candles(payload: str) -> pd.DataFrame:
    """OANDA JSON -> DataFrame with mid (open..close), bid_*/ask_* columns and volume.

    Candles flagged `complete: false` (still forming) are dropped.
    """
    try:
        data = json.loads(payload)
        rows = []
        for candle in data["candles"]:
            if not candle.get("complete", False):
                continue
            row: dict[str, float | pd.Timestamp] = {"time": pd.Timestamp(candle["time"])}
            for key, prefix in (("mid", ""), ("bid", "bid_"), ("ask", "ask_")):
                for short, name in (("o", "open"), ("h", "high"), ("l", "low"), ("c", "close")):
                    row[f"{prefix}{name}"] = float(candle[key][short])
            row["volume"] = float(candle.get("volume", 0))
            rows.append(row)
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise DataUnavailableError(f"unexpected OANDA response: {type(exc).__name__}") from exc
    if not rows:
        return pd.DataFrame(
            columns=["open", "high", "low", "close"], index=pd.DatetimeIndex([], tz="UTC")
        )
    frame = pd.DataFrame(rows).set_index("time")
    frame.index = pd.DatetimeIndex(frame.index).tz_convert("UTC")
    return frame.sort_index()


class OandaProvider:
    def __init__(
        self,
        api_key: str,
        clock: Clock,
        environment: str = "practice",
        get: HttpGet = default_get,
    ) -> None:
        if environment not in BASE_URLS:
            raise ValueError(f"environment must be one of {sorted(BASE_URLS)}")
        if not api_key:
            raise ValueError("api_key is required")
        self._base = BASE_URLS[environment]
        self._headers = {
            "Authorization": f"Bearer {api_key}",
            "Accept-Datetime-Format": "RFC3339",
        }
        self._clock = clock
        self._get = get

    def get_candles(
        self,
        symbol: str,
        timeframe: str,
        limit: int,
        end: datetime | None = None,
        price: str = "M",
    ) -> pd.DataFrame:
        """Closed candles only. Mid, bid and ask are always returned (`price` is accepted for
        port compatibility)."""
        try:
            granularity = GRANULARITY[timeframe]
        except KeyError as exc:
            raise DataUnavailableError(f"unsupported timeframe {timeframe!r}") from exc
        params = {"granularity": granularity, "price": "MBA", "count": min(limit + 1, _MAX_COUNT)}
        if end is not None:
            params["to"] = ensure_utc(end).strftime("%Y-%m-%dT%H:%M:%S.000000000Z")
        url = f"{self._base}/v3/instruments/{symbol}/candles?{urlencode(params)}"
        try:
            status, body = self._get(url, self._headers)
        except Exception as exc:  # network errors: never leak headers (they hold the key)
            raise DataUnavailableError(f"OANDA request failed: {type(exc).__name__}") from None
        if status != 200:
            raise DataUnavailableError(f"OANDA returned HTTP {status}")
        frame = parse_candles(body)
        if frame.empty:
            return frame
        # defence in depth: never return a candle that has not closed at the clock's time
        closed = close_times_of(frame.index, timeframe) <= pd.Timestamp(self._clock.now())
        return frame.loc[closed].tail(limit).copy()
