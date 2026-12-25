"""Phase 0 probe: measure what candidate deep-history sources actually return.

The choice between Dukascopy, HistData and Twelve Data must rest on observed
responses from the CI network, not on documented promises ("loud failure beats a
quiet wrong answer"). This module sends small, cheap probes and classifies every
response; it never writes candles, never touches the archive and never
satisfies a download -- it only produces text a human reads.

Dukascopy is probed with the production ``_fetch_hour`` (the exact code whose
behaviour decides Phase 3), over 60 sample hours spread across 12 months per
symbol: 3 open-market weekday samples and 2 closed-market samples per month, so
the measurement covers open AND closed hours rather than flattering the feed.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta

import pandas as pd

from tradingagent.adapters.data.dukascopy_downloader import (
    REQUEST_PAUSE_SECONDS,
    _fetch_hour,
    _parse_bi5,
)
from tradingagent.adapters.http import HttpGet, default_get
from tradingagent.fx.calendar import FxCalendar

# The share of open probed hours that must return ticks for Dukascopy to be
# chosen as the deep-history source in Phase 3 (owner's criterion).
DUKASCOPY_QUALITY_THRESHOLD = 0.95

# One small representative set (liquid major, JPY pair, JPY cross, Nordic
# exotic) -- price scales differ enough that a feed problem shows up here.
PROBE_FX_SYMBOLS = ("EUR_USD", "USD_JPY", "NZD_JPY", "USD_SEK")

HISTDATA_CATALOG_URL = (
    "https://www.histdata.com/download-free-forex-data/ascii-1-minute-bar-based-data/"
)

TWELVE_DATA_URL = "https://api.twelvedata.com/time_series"

# Twelve Data symbols look like EUR/USD. Validating before interpolating into
# the URL keeps a crafted symbol (extra query params, a host...) out of the
# request we build — an SSRF/parameter-injection defense.
_TWELVE_DATA_SYMBOL_RE = re.compile(r"^[A-Z]{3}/[A-Z]{3}$")


@dataclass(frozen=True)
class DukascopyProbe:
    """Per-symbol outcome of the 60-hour Dukascopy sweep."""

    symbol: str
    fetched: int
    empty: int
    closed: int
    failed: int
    corrupt: int
    median_bytes: int

    @property
    def open_hours(self) -> int:
        return self.fetched + self.empty + self.failed + self.corrupt

    @property
    def success_share(self) -> float:
        if self.open_hours == 0:
            return 0.0
        return self.fetched / self.open_hours


@dataclass(frozen=True)
class HistDataProbe:
    """Outcome of the HistData catalog probe (reachability evidence only)."""

    reachable: bool
    catalog_status: int
    pair_links_found: int
    detail: str


@dataclass(frozen=True)
class TwelveDataProbe:
    """Outcome of the Twelve Data probe (skipped when no key is configured)."""

    skipped: bool
    status: str
    detail: str


@dataclass(frozen=True)
class YahooProbe:
    """Outcome of the Yahoo probes: the trailing window and a deep window."""

    recent_bars: int
    recent_ok: bool
    deep_bars: int
    deep_ok: bool
    deep_detail: str


def sample_hours(now: datetime) -> list[datetime]:
    """60 UTC hours: 5 per month for the 12 months before `now`.

    Per month: three weekday samples (10th-or-next-Monday, 08:00/13:00/16:00
    UTC) and two guaranteed closed-market samples (first Saturday 12:00, the
    following Sunday 10:00 UTC -- both deep inside the weekend closure in any
    DST phase, so the calendar classifies them as closed).
    """
    month_start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    hours: list[datetime] = []
    for _ in range(12):
        first = month_start
        saturday = first + timedelta(days=(5 - first.weekday()) % 7)
        hours.append(saturday.replace(hour=12))  # closed: Saturday
        hours.append((saturday + timedelta(days=1)).replace(hour=10))  # closed: Sunday
        weekday_day = first.replace(day=10)
        while weekday_day.weekday() >= 5:
            weekday_day += timedelta(days=1)
        for hour in (8, 13, 16):
            hours.append(weekday_day.replace(hour=hour))
        month_start = (first - timedelta(days=1)).replace(day=1)
    return hours


def probe_dukascopy(
    symbols: list[str],
    now: datetime,
    fetch: Callable[[str, datetime], object] = _fetch_hour,
    calendar: FxCalendar | None = None,
    pause_seconds: float = REQUEST_PAUSE_SECONDS,
    max_seconds: float | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> list[DukascopyProbe]:
    """Fetch each sample hour with the production fetcher and classify it.

    Closed-market samples are classified from the FX calendar without network
    calls (closed hours have nothing to serve; the downloader skips them for
    the same reason). Open samples: bytes that parse into ticks count as
    fetched; an empty answer counts as empty; a fetch failure counts as
    failed; bytes that will not decompress count as corrupt.
    """
    cal = calendar if calendar is not None else FxCalendar()
    results: list[DukascopyProbe] = []
    # Each symbol gets an equal slice of the global budget so an unhealthy feed
    # on one symbol (EURUSD burning retries) never starves the tail symbols
    # (NZDJPY / USDSEK saw 4 and 0 attempts respectively in a past run). With
    # max_seconds bounding the whole probe, each symbol may spend up to
    # max_seconds / len(symbols) and total wall-clock never exceeds max_seconds.
    symbol_budget = max_seconds / len(symbols) if (max_seconds is not None and symbols) else None
    probe_deadline = clock() + max_seconds if max_seconds is not None else None
    for symbol in symbols:
        started = clock()
        fetched = empty = closed = failed = corrupt = 0
        sizes: list[int] = []
        for dt in sample_hours(now):
            if cal.is_holiday(dt):
                closed += 1
                continue
            if not cal.is_market_open(dt):
                closed += 1
                continue
            if probe_deadline is not None and clock() >= probe_deadline:
                break  # global budget exhausted: stop before another symbol
            if symbol_budget is not None and clock() - started >= symbol_budget:
                break  # this symbol's fair slice is up
            result = fetch(symbol, dt)
            data = getattr(result, "data", None)
            if getattr(result, "failed", False):
                failed += 1
            elif data is None:
                empty += 1
            else:
                try:
                    _parse_bi5(data, symbol)
                except Exception:  # any undecodable payload is its own bucket
                    corrupt += 1
                    continue
                fetched += 1
                sizes.append(len(data))
            if pause_seconds > 0:
                sleep(pause_seconds)
        sizes.sort()
        median = sizes[len(sizes) // 2] if sizes else 0
        results.append(
            DukascopyProbe(
                symbol=symbol,
                fetched=fetched,
                empty=empty,
                closed=closed,
                failed=failed,
                corrupt=corrupt,
                median_bytes=median,
            )
        )
    return results


def probe_histdata(get: HttpGet = default_get, pair: str = "EURUSD") -> HistDataProbe:
    """HistData serves ASCII monthly files behind a token-gated download page.

    For Phase 0 only the reachability of the catalog page and evidence that the
    pair's monthly links exist are recorded -- a decision needs to know whether
    the host answers from the CI network at all, and how much download friction
    exists (link count) before Phase 3 would invest in the token flow.
    """
    try:
        status, body = get(HISTDATA_CATALOG_URL, {"User-Agent": "Mozilla/5.0 research"})
    except Exception as exc:  # any network failure is itself the measurement
        return HistDataProbe(False, 0, 0, f"request failed: {type(exc).__name__}")
    links = body.count(pair)
    if status != 200:
        return HistDataProbe(False, status, links, f"HTTP {status}")
    return HistDataProbe(True, 200, links, f"HTTP 200, {links} links mentioning {pair}")


def probe_twelvedata(
    get: HttpGet = default_get,
    api_key: str | None = None,
    symbol: str = "EUR/USD",
    now: datetime | None = None,
) -> TwelveDataProbe:
    """Ask Twelve Data for one deep 15m window (free plan, real key only)."""
    key = api_key or os.environ.get("TWELVEDATA_API_KEY", "")
    if not key:
        return TwelveDataProbe(True, "skipped", "TWELVEDATA_API_KEY not set")
    if not _TWELVE_DATA_SYMBOL_RE.fullmatch(symbol):
        return TwelveDataProbe(False, "error", f"invalid symbol {symbol!r}")
    end = now or datetime.now()
    start = end - timedelta(days=400)
    url = (
        f"{TWELVE_DATA_URL}?symbol={symbol}&interval=15min&outputsize=10"
        f"&start_date={start.strftime('%Y-%m-%d %H:%M')}&end_date={end.strftime('%Y-%m-%d %H:%M')}"
        f"&timezone=UTC"
    )
    # Same convention as twelvedata_provider: the key goes in the Authorization
    # header, never in the URL, so no error detail can ever echo it.
    headers = {"Authorization": f"apikey {key}", "Accept": "application/json"}
    try:
        status, body = get(url, headers)
    except Exception as exc:
        # type name only: never the exception args, they could quote the URL
        return TwelveDataProbe(False, "error", f"request failed: {type(exc).__name__}")
        return TwelveDataProbe(False, "error", f"request failed: {type(exc).__name__}")
    if status == 200 and body.lstrip().startswith("{"):
        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            return TwelveDataProbe(False, "error", f"unparseable JSON (HTTP {status})")
        if payload.get("status") == "ok":
            n = len(payload.get("values", []))
            return TwelveDataProbe(False, "ok", f"HTTP 200, {n} bars in the deep window")
        return TwelveDataProbe(False, "error", f"API message: {payload.get('message', '<none>')}")
    try:
        payload = json.loads(body)
        message = payload.get("message", "")
    except json.JSONDecodeError:
        message = ""
    return TwelveDataProbe(False, "error", f"HTTP {status} {message}".strip())


def probe_yahoo(
    symbol: str = "EUR_USD",
    fetch: Callable[..., pd.DataFrame] | None = None,
    now: datetime | None = None,
) -> YahooProbe:
    """Yahoo: confirm the trailing 60d path still works and try a deep window.

    The deep window is the honest test of "can Yahoo be the deep source": it
    asks for a 310-bar-day period1/period2 window that Yahoo is known to
    refuse. Both go through the production ``fetch_yahoo_window``.
    """
    if fetch is None:
        from tradingagent.adapters.data.seed import fetch_yahoo_window

        fetch = fetch_yahoo_window
    end = now or datetime.now()
    recent: pd.DataFrame | None = None
    recent_ok = False
    deep_bars = 0
    deep_ok = False
    deep_detail = ""
    try:
        recent = fetch(symbol, timeframe="15m", days=60, end=end)
        recent_ok = recent is not None and not recent.empty
    except Exception as exc:
        deep_detail = f"recent request failed: {type(exc).__name__}: {exc}"
    recent_bars = 0 if recent is None else len(recent)
    try:
        deep = fetch(
            symbol,
            timeframe="15m",
            days=310,
            end=end,
            start=end - timedelta(days=400),
        )
        deep_bars = len(deep)
        deep_ok = deep is not None and not deep.empty
        if not deep_ok:
            deep_detail = "deep window returned an empty frame"
    except Exception as exc:
        deep_detail = f"{type(exc).__name__}: {exc}"
    return YahooProbe(
        recent_bars=recent_bars,
        recent_ok=recent_ok,
        deep_bars=deep_bars,
        deep_ok=deep_ok,
        deep_detail=deep_detail,
    )


def build_report(
    duka: list[DukascopyProbe],
    histdata: HistDataProbe,
    twelvedata: TwelveDataProbe,
    yahoo: YahooProbe,
) -> str:
    """Render the probe table shown in the workflow log and saved as artifact."""
    lines: list[str] = ["=== Deep-history source probe ==="]
    lines.append("Dukascopy .bi5 (60 sample hours x 12 months, per symbol)")
    best = 0.0
    for probe in duka:
        share = probe.success_share * 100
        best = max(best, share)
        lines.append(
            f"  {probe.symbol}: fetched {probe.fetched}/{probe.open_hours} open hours "
            f"({share:.1f}%), empty {probe.empty}, failed {probe.failed}, "
            f"closed {probe.closed} (calendar), corrupt {probe.corrupt}, "
            f"median payload {probe.median_bytes} bytes"
        )
    lines.append(
        f"  verdict: best symbol at {best:.1f}% of open hours returning ticks; "
        f"{DUKASCOPY_QUALITY_THRESHOLD * 100:.0f}% required to choose Dukascopy (open hours only)"
    )
    lines.append("HistData ASCII (catalog page reachability)")
    lines.append(f"  reachable: {'yes' if histdata.reachable else 'no'}, {histdata.detail}")
    lines.append("Twelve Data (15min deep window, free plan)")
    lines.append(f"  {'skipped - ' if twelvedata.skipped else ''}{twelvedata.detail}")
    lines.append("Yahoo (trailing window + deep window)")
    lines.append(
        f"  trailing 60d: {yahoo.recent_bars} bars ({'ok' if yahoo.recent_ok else 'FAILED'})"
    )
    detail = f"; {yahoo.deep_detail}" if yahoo.deep_detail else ""
    lines.append(
        f"  deep 310d window: {yahoo.deep_bars} bars "
        f"({'ok' if yahoo.deep_ok else 'refused'}{detail})"
    )
    return "\n".join(lines)
