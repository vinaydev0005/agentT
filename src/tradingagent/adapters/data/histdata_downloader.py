"""Download HistData free forex M1 ASCII quotes and aggregate to M1 candles.

HistData serves monthly ZIP archives via a form POST to ``/get.php``:

1. GET the pair/month page → scrape the hidden ``tk`` token plus the fixed
   form fields (date, datemonth, platform=ASCII, timeframe=M1, fxpair).
2. POST those fields to ``/get.php`` → ``Content-Disposition`` attachment
   ``HISTDATA_COM_ASCII_{SYMBOL}_M1{YYYYMM}.zip`` containing
   ``DAT_ASCII_{SYMBOL}_M1_{YYYYMM}.csv``.
3. The CSV is semicolon-separated, fixed EST (UTC-5), one row per minute::

       YYYYmmdd HHMMSS;open;high;low;close;volume

HistData quotes a single price series (mid). Both bid_* and ask_* columns are
synthesised around it with the configured spread so the frame matches the
interface ``download_history`` expects (bid_*/ask_* OHLC -> 15m resample).

HistData is the deep-history source for Phase 3. From this network the
catalog page returns HTTP 200 and the /get.php POST returns the zip, so it
is a viable live deep-history source; Dukascopy remains the fallback when
HistData is unavailable for a month.
"""

from __future__ import annotations

import io
import os
import re
import zipfile
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

from tradingagent.domain.errors import DataUnavailableError
from tradingagent.fx.pips import default_spec

_EST = timezone(timedelta(hours=-5))

# HistData month-download page URL pattern.
PAGE_URL = (
    "https://www.histdata.com/download-free-forex-historical-data/"
    "?/ascii/1-minute-bar-quotes/{symbol_lower}/{year}/{month}"
)

# Form POST target. Returns the ZIP as an attachment.
POST_URL = "https://www.histdata.com/get.php"

# HistData symbol for URLs / fxpair field: uppercase pair WITHOUT underscore
# (e.g. "EURUSD", "USDJPY").
_SYMBOL_RE = re.compile(r"^[A-Z0-9]+$")


def _base_quote_symbol(symbol: str) -> str:
    """Reconstruct ``BASE_QUOTE`` from a HistData symbol (no underscore).

    HistData symbols arrive as ``BASEQUOTE`` (e.g. ``EURUSD``). Paper-trade
    forex pairs are 3-letter base + 3-letter quote, so split at position 3.
    If an underscore is already present the symbol is returned unchanged.
    """
    if "_" in symbol:
        return symbol
    if len(symbol) >= 6:
        return f"{symbol[:3]}_{symbol[3:]}"
    return symbol


# Retry/backoff settings mirroring the Dukascopy downloader.
_TRANSIENT_HTTP_CODES = (429, 500, 502, 503, 504)
_REQUEST_TIMEOUT_SECONDS = 30
_MAX_RETRIES = 3
_BACKOFF_SECONDS = 2.0

# Circuit breaker thresholds (Finding 2): stop cleanly on an unhealthy feed.
_BREAKER_CONSECUTIVE = 25
_BREAKER_WINDOW = 100
_BREAKER_MAX_FAILURE_RATE = 0.30


def _validate_histdata_symbol(symbol: str) -> str:
    """Validate the HistData symbol (uppercase alnum pair, no underscore)."""
    if not isinstance(symbol, str) or not _SYMBOL_RE.fullmatch(symbol):
        raise ValueError(f"invalid HistData symbol {symbol!r}: expected [A-Z0-9]+")
    return symbol


@dataclass(frozen=True)
class DownloadResult:
    """Outcome of a full :func:`download_histdata_m1` run.

    Carries both ``hours_*`` (Dukascopy-oriented) and ``months_*``
    (HistData-oriented) counters so results are interchangeable between
    the two deep-history sources regardless of which one supplied them.
    Callers read whichever counter set matches their source.
    """

    frame: pd.DataFrame
    hours_fetched: int = 0
    hours_empty: int = 0
    hours_failed: int = 0
    months_fetched: int = 0
    months_empty: int = 0
    months_failed: int = 0
    complete: bool = False
    blocked: bool = False
    blocked_reason: str = ""


def _month_pages(start: datetime, end: datetime) -> Iterator[tuple[int, int]]:
    """Yield (year, month) for every calendar month overlapping [start, end)."""
    d = start.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    while d < end:
        yield d.year, d.month
        # advance to the first day of the next month
        d = d.replace(year=d.year + 1, month=1) if d.month == 12 else d.replace(month=d.month + 1)


def _scrape_form_fields(html: str) -> dict[str, str]:
    """Extract the hidden form fields from the HistData download page."""
    m = re.search(r'<form id="file_down"[^>]*>.*?</form>', html, re.DOTALL)
    if not m:
        raise DataUnavailableError("file_down form not found on HistData page")
    form = m.group(0)
    fields: dict[str, str] = {}
    for inp in re.findall(r"<input[^>]*>", form):
        name = re.search(r'name="([^"]+)"', inp)
        value = re.search(r'value="([^"]*)"', inp)
        if name:
            fields[name.group(1)] = value.group(1) if value else ""
    required = {"tk", "date", "datemonth", "platform", "timeframe", "fxpair"}
    missing = required - set(fields)
    if missing:
        raise DataUnavailableError(f"HistData form missing fields: {sorted(missing)}")
    return fields


def _fetch_page(symbol: str, year: int, month: int) -> str:
    """GET the HistData page for a month and return its HTML."""
    req = Request(
        PAGE_URL.format(symbol_lower=symbol.lower(), year=year, month=month),
        headers={"User-Agent": "Mozilla/5.0"},
    )
    last_err: Exception | None = None
    for attempt in range(1, _MAX_RETRIES + 2):
        try:
            with urlopen(req, timeout=_REQUEST_TIMEOUT_SECONDS) as resp:
                if resp.status != 200:
                    raise DataUnavailableError(f"HistData page returned HTTP {resp.status}")
                body: bytes = resp.read()
                return body.decode("utf-8", errors="replace")
        except HTTPError as e:
            if e.code == 404:
                return ""  # no page for this month
            if e.code not in _TRANSIENT_HTTP_CODES:
                raise DataUnavailableError(f"HistData page returned HTTP {e.code}") from e
            last_err = e
        except Exception as exc:  # transient network error
            last_err = exc
        if attempt <= _MAX_RETRIES:
            import time as _time

            wait = min(_BACKOFF_SECONDS * 2 ** (attempt - 1), 60.0)
            _time.sleep(wait)
    raise DataUnavailableError(
        f"HistData page fetch failed after retries: {type(last_err).__name__}: {last_err}"
    )


def _post_download(fields: dict[str, str]) -> bytes:
    """POST the form fields to /get.php and return the zip bytes."""
    data = urlencode(fields).encode()
    req = Request(
        POST_URL,
        data=data,
        headers={
            "User-Agent": "Mozilla/5.0",
            "Referer": PAGE_URL,
            "Content-Type": "application/x-www-form-urlencoded",
        },
    )
    last_err: Exception | None = None
    for attempt in range(1, _MAX_RETRIES + 2):
        try:
            with urlopen(req, timeout=_REQUEST_TIMEOUT_SECONDS) as resp:
                if resp.status != 200:
                    raise DataUnavailableError(f"HistData download returned HTTP {resp.status}")
                body: bytes = resp.read()
                return body
        except HTTPError as e:
            if e.code in _TRANSIENT_HTTP_CODES:
                last_err = e
            else:
                raise DataUnavailableError(f"HistData download returned HTTP {e.code}") from e
        except Exception as exc:
            last_err = exc
        if attempt <= _MAX_RETRIES:
            import time as _time

            wait = min(_BACKOFF_SECONDS * 2 ** (attempt - 1), 60.0)
            _time.sleep(wait)
    raise DataUnavailableError(
        f"HistData download failed after retries: {type(last_err).__name__}: {last_err}"
    )


def _parse_histdata_csv(content: bytes, symbol: str) -> pd.DataFrame:
    """Parse a HistData ASCII M1 CSV into an M1 frame with bid/ask columns.

    Expected content (semicolon sep, EST timezone)::

        YYYYmmdd HHMMSS;open;high;low;close;volume
    """
    text = content.decode("utf-8", errors="replace")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return pd.DataFrame()

    # Skip a header row if present (some exports include column names).
    first = lines[0]
    if re.match(r"^[A-Za-z]", first):
        lines = lines[1:]
    if not lines:
        return pd.DataFrame()

    import csv as _csv

    reader = _csv.reader(io.StringIO("\n".join(lines)), delimiter=";")
    rows = []
    spec = default_spec(_base_quote_symbol(symbol))
    for parts in reader:
        if len(parts) < 5:
            continue
        try:
            stamp = pd.to_datetime(parts[0], format="%Y%m%d %H%M%S").tz_localize(_EST)
            o = float(parts[1])
            h = float(parts[2])
            low = float(parts[3])
            c = float(parts[4])
        except (ValueError, IndexError):
            continue
        if o <= 0 or h <= 0 or low <= 0 or c <= 0:
            continue
        volume = float(parts[5]) if len(parts) > 5 and parts[5] else 0.0
        rows.append((stamp, o, h, low, c, volume))

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows, columns=["time", "open", "high", "low", "close", "volume"])
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.set_index("time").sort_index()
    df = df[~df.index.duplicated(keep="last")]

    # HistData serves a single price series (mid). Synthesise bid/ask around it
    # with half the configured spread so downstream resampling/merge matches
    # the Dukascopy interface. Mid columns are also exposed so staging merges
    # uniformly with the Dukascopy path.
    spread_pips = 1.0
    half = spread_pips * spec.pip_size / 2
    df["open"] = df["open"].astype(float)  # mid open
    df["high"] = df["high"].astype(float)  # mid high
    df["low"] = df["low"].astype(float)  # mid low
    df["close"] = df["close"].astype(float)  # mid close
    df["bid_open"] = df["open"] - half
    df["bid_high"] = df["high"] - half
    df["bid_low"] = df["low"] - half
    df["bid_close"] = df["close"] - half
    df["ask_open"] = df["open"] + half
    df["ask_high"] = df["high"] + half
    df["ask_low"] = df["low"] + half
    df["ask_close"] = df["close"] + half
    df["volume"] = df["volume"].astype(float)
    return df[
        [
            "open",
            "high",
            "low",
            "close",
            "volume",
            "bid_open",
            "bid_high",
            "bid_low",
            "bid_close",
            "ask_open",
            "ask_high",
            "ask_low",
            "ask_close",
        ]
    ]


def download_histdata_m1(
    symbol: str,
    start: datetime,
    end: datetime,
    dest: object | None = None,
    pause_seconds: float = 1.0,
    max_minutes: float | None = None,
) -> DownloadResult:
    """Download HistData M1 history for ``[start, end)`` and aggregate to M1.

    Mirrors the :func:`download_dukascopy_m1` interface so it can be passed as
    the ``download=`` callable to :func:`download_history`.

    Args:
        symbol: HistData symbol ("EURUSD", "USDJPY" - no underscore).
        start: Start datetime (UTC, inclusive).
        end: End datetime (UTC, exclusive).
        dest: unused (kept for interface compatibility; HistData is fetched per
            month and held in memory).
        pause_seconds: pause between month requests.
        max_minutes: stop cleanly after this many minutes and return what has
            been downloaded.

    Returns:
        A :class:`DownloadResult` with the merged M1 frame.
    """
    if start.tzinfo is None or end.tzinfo is None:
        raise ValueError("start and end must be timezone-aware (UTC)")
    if start >= end:
        raise ValueError("start must be before end")
    _validate_histdata_symbol(symbol)

    deadline = datetime.now(UTC) + timedelta(minutes=max_minutes) if max_minutes else None

    all_frames: list[pd.DataFrame] = []
    months_fetched = 0
    months_empty = 0
    months_failed = 0
    consecutive_failures = 0
    recent_results: deque[int] = deque(maxlen=_BREAKER_WINDOW)
    blocked = False
    blocked_reason = ""

    def time_left_seconds() -> float:
        if deadline is None:
            return float("inf")
        return max(0.0, (deadline - datetime.now(UTC)).total_seconds())

    for year, month in _month_pages(start, end):
        if deadline is not None and time_left_seconds() <= 0:
            break

        try:
            html = _fetch_page(symbol, year, month)
        except DataUnavailableError as exc:
            months_failed += 1
            consecutive_failures += 1
            recent_results.append(1)
            print(f"    {symbol}: {year}-{month:02d} page unavailable ({exc})")
            if consecutive_failures >= _BREAKER_CONSECUTIVE:
                blocked = True
                blocked_reason = (
                    f"circuit breaker: {consecutive_failures} consecutive failed months"
                )
                break
            continue

        if not html:
            months_empty += 1
            consecutive_failures = 0
            recent_results.append(0)
            continue

        try:
            fields = _scrape_form_fields(html)
            fields["date"] = str(year)
            fields["datemonth"] = f"{year}{month:02d}"
            fields["fxpair"] = symbol
            zip_bytes = _post_download(fields)
            if not zip_bytes:
                months_empty += 1
                consecutive_failures = 0
                recent_results.append(0)
                continue
            month_frame = pd.DataFrame()
            with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
                for name in zf.namelist():
                    # Zip Slip guard: reject entries with path separators or
                    # parent-path segments before reading any content.
                    base = os.path.basename(name)
                    if base != name or ".." in name.split("/"):
                        continue
                    if not base.lower().endswith(".csv"):
                        continue
                    content = zf.read(name)
                    month_frame = _parse_histdata_csv(content, symbol)
                    if not month_frame.empty:
                        break
            if month_frame.empty:
                months_empty += 1
                consecutive_failures = 0
                recent_results.append(0)
                continue
            # Keep only bars inside [start, end).
            month_frame = month_frame.loc[(month_frame.index >= start) & (month_frame.index < end)]
            if not month_frame.empty:
                all_frames.append(month_frame)
                months_fetched += 1
                consecutive_failures = 0
                recent_results.append(0)
            else:
                months_empty += 1
                consecutive_failures = 0
                recent_results.append(0)
        except DataUnavailableError as exc:
            months_failed += 1
            consecutive_failures += 1
            recent_results.append(1)
            print(f"    {symbol}: {year}-{month:02d} download failed ({exc})")
            if consecutive_failures >= _BREAKER_CONSECUTIVE:
                blocked = True
                blocked_reason = (
                    f"circuit breaker: {consecutive_failures} consecutive failed months"
                )
                break

        if (
            len(recent_results) >= _BREAKER_WINDOW
            and sum(recent_results) / len(recent_results) > _BREAKER_MAX_FAILURE_RATE
        ):
            rate_pct = round(100 * sum(recent_results) / len(recent_results))
            blocked = True
            blocked_reason = (
                f"circuit breaker: {rate_pct}% of the last {len(recent_results)} months failed"
            )
            break

        if deadline is not None and pause_seconds > 0:
            pause = min(pause_seconds, time_left_seconds())
            if pause > 0:
                import time as _time

                _time.sleep(pause)

    if not all_frames:
        result_frame = pd.DataFrame(
            columns=[
                "bid_open",
                "bid_high",
                "bid_low",
                "bid_close",
                "ask_open",
                "ask_high",
                "ask_low",
                "ask_close",
                "volume",
            ],
            index=pd.DatetimeIndex([], tz="UTC"),
        )
    else:
        result_frame = pd.concat(all_frames).sort_index()
        result_frame = result_frame[~result_frame.index.duplicated(keep="last")]
        result_frame.index.name = "time"

    complete = (deadline is None or time_left_seconds() > 0) and not blocked

    return DownloadResult(
        frame=result_frame,
        months_fetched=months_fetched,
        months_empty=months_empty,
        months_failed=months_failed,
        complete=complete,
        blocked=blocked,
        blocked_reason=blocked_reason,
    )
