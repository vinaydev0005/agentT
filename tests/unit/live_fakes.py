"""Fake HTTP servers that answer in the documented format of each real-time data API."""

from __future__ import annotations

import json
from collections.abc import Callable
from urllib.parse import parse_qs, urlparse

import pandas as pd

from tradingagent.adapters.clock import FakeClock


def twelvedata_get(frame: pd.DataFrame, clock: FakeClock, requests: list | None = None):
    """Like Twelve Data /time_series: newest first, strings, includes the forming candle."""

    def get(url: str, headers) -> tuple[int, str]:
        if requests is not None:
            requests.append((url, dict(headers)))
        query = parse_qs(urlparse(url).query)
        visible = frame[frame.index <= pd.Timestamp(clock.now())]
        if "end_date" in query:
            visible = visible[visible.index <= pd.Timestamp(query["end_date"][0], tz="UTC")]
        visible = visible.tail(int(query["outputsize"][0]))
        values = [
            {
                "datetime": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "open": f"{r.open:.5f}",
                "high": f"{r.high:.5f}",
                "low": f"{r.low:.5f}",
                "close": f"{r.close:.5f}",
            }
            for ts, r in visible.iloc[::-1].iterrows()
        ]
        meta = {
            "symbol": query["symbol"][0],
            "interval": query["interval"][0],
            "currency_base": "x",
        }
        return 200, json.dumps({"meta": meta, "values": values, "status": "ok"})

    return get


def yahoo_get(
    frame: pd.DataFrame,
    clock: FakeClock,
    requests: list | None = None,
    null_rows: tuple[int, ...] = (),
):
    """Like Yahoo's chart endpoint: epoch seconds, parallel arrays, nulls for holes."""

    def get(url: str, headers) -> tuple[int, str]:
        if requests is not None:
            requests.append((url, dict(headers)))
        visible = frame[frame.index <= pd.Timestamp(clock.now())]
        stamps = [int(ts.timestamp()) for ts in visible.index]
        quote = {k: [float(v) for v in visible[k]] for k in ("open", "high", "low", "close")}
        quote["volume"] = [0] * len(visible)
        for i in null_rows:
            if i < len(visible):
                for k in ("open", "high", "low", "close"):
                    quote[k][i] = None  # type: ignore[call-overload]
        body = {
            "chart": {
                "result": [
                    {
                        "meta": {"symbol": "EURUSD=X"},
                        "timestamp": stamps,
                        "indicators": {"quote": [quote]},
                    }
                ],
                "error": None,
            }
        }
        return 200, json.dumps(body)

    return get


def failing_get(status: int, body: str = "boom") -> Callable:
    return lambda url, headers: (status, body)
