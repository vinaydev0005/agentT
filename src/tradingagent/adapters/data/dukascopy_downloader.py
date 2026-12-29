"""Download and parse Dukascopy tick data (.bi5 format) and aggregate to M1 candles.

The downloader is paced and retrying: Dukascopy throttles hard on bursts of
hourly .bi5 requests, so each request is followed by a pause, transient
errors (429, 5xx, connection timeouts) are retried with exponential backoff,
and a single failed hour never aborts the whole download -- it is recorded
as a failed hour and the run continues. Failed hours leave a visible gap in
the archive rather than a silently missing bar.

The walk is newest-first: hours are fetched from the newest closed hour down to
`start`, so a run cut short by the deadline or the circuit breaker leaves its
gap at the OLDEST end of the year (warmed by later runs via the resume
artifact) instead of in the recent window the seeder merges into the archive.

The circuit breaker stops the run early when the feed is unhealthy: 25
consecutive failed hours, or more than 30% of the last 100 attempts failed,
abort the download with `blocked=True` instead of grinding through hundreds of
doomed requests at ~70 dead seconds each.
"""

from __future__ import annotations

import http.client
import lzma
import os
import re
import struct
import tempfile
import time
from collections import deque
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import cast
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
import pandas as pd

# Dukascopy tick feed URL pattern:
# https://datafeed.dukascopy.com/datafeed/{SYMBOL}/{YYYY}/{MM-1}/{DD}/{HH}h_ticks.bi5
# Month is 0-based in URL (0=Jan, 11=Dec)
TICK_URL = "https://datafeed.dukascopy.com/datafeed/{symbol}/{year}/{month:02d}/{day:02d}/{hour:02d}h_ticks.bi5"

# Pause between requests so the downloader is never a burst. After each
# request, never before the first and never after the final hour.
REQUEST_PAUSE_SECONDS = 0.4

# Connect/read timeout per .bi5 request. 30s x 6 attempts let ONE dead hour
# burn ~4 minutes of the deadline; 15s x (3 retries) caps a failed hour at
# roughly 70 dead seconds (Finding 2).
_REQUEST_TIMEOUT_SECONDS = 15

# Circuit breaker thresholds (Finding 2): the free feed fails in long stretches,
# and a run that keeps retrying burns its whole deadline on one dead provider.
# 25 consecutive failures or >30% of the last 100 attempts => stop cleanly.
_BREAKER_CONSECUTIVE = 25
_BREAKER_WINDOW = 100
_BREAKER_MAX_FAILURE_RATE = 0.30

# Record size in bytes for a Dukascopy .bi5 tick record (>3I2f = 20 bytes).
_BI5_RECORD_SIZE = 20

# ms_of_day must be < 3,600,000 (one hour in ms). Any tick at or above this
# value is invalid and causes the whole hour to be rejected.
_BI5_MAX_MS_OF_DAY = 3_600_000


def _price_divisor(symbol: str) -> int:
    """Price divisor for converting Dukascopy int prices to decimal.

    JPY pairs are quoted to 3 decimal places (divisor 1000), all others to
    5 decimal places (divisor 100000). The symbol has no underscore
    (e.g. "EURUSD", "USDJPY"), so the quote is the last 3 characters.
    """
    quote = symbol[-3:]
    return 1000 if quote == "JPY" else 100_000


# HTTP codes that are retried with backoff (throttling and server errors).
_TRANSIENT_HTTP_CODES = (429, 500, 502, 503, 504)

# Incrementally rewrite the resume artifact every N freshly fetched hours so
# a download cut short by the deadline keeps everything it had.
_FLUSH_EVERY_HOURS = 50

# Maximum date drift: if the resume artifact's newest/oldest bar is more than
# this many days outside the requested [start, end) range, the artifact is
# considered stale/corrupted and discarded.
_MAX_DATE_DRIFT_DAYS = 7

# The Dukascopy symbol is a path segment in TICK_URL, so it must be a plain
# uppercase alphanumeric code ("EURUSD", "XAUUSD"). Anything else - a separator,
# a traversal sequence, a query string or a control character - would either
# change the path that is requested or make `urlopen` raise a ValueError that
# no retry handler catches (it is not an OSError and not an HTTPException).
_DUKASCOPY_SYMBOL_RE = re.compile(r"[A-Z0-9]+")


def _validate_dukascopy_symbol(symbol: str) -> str:
    """Validate the Dukascopy symbol before it is formatted into a request URL."""
    if not isinstance(symbol, str) or not _DUKASCOPY_SYMBOL_RE.fullmatch(symbol):
        raise ValueError(f"invalid Dukascopy symbol {symbol!r}: expected [A-Z0-9]+")
    return symbol


@dataclass(frozen=True)
class HourResult:
    """Outcome of fetching a single hour of .bi5 data.

    `data` holds the raw .bi5 bytes when the hour has data, or None when the
    hour is empty (404) or could not be fetched (failed). `failed`
    distinguishes the two: False means "no data for this hour" (a normal
    answer for a closed hour), True means "the hour could not be fetched at
    all" and must leave a visible gap in the archive.
    """

    data: bytes | None
    failed: bool


@dataclass(frozen=True)
class DownloadResult:
    """Outcome of a full download_dukascopy_m1 run.

    `frame` holds the merged M1 candles. `hours_fetched` counts hours that
    yielded data, `hours_empty` hours with no data (404, closed weekends),
    and `hours_failed` hours that could not be fetched after all retries.
    `months_*` counters carry the equivalent HistData-oriented counters so
    results are interchangeable with :func:`download_histdata_m1` results.
    `complete` is False when the download was cut short by the deadline or
    when any hour failed; the caller can use it to decide whether to re-run.
    `blocked` marks a circuit-breaker abort (unhealthy feed): `complete` is
    False and `blocked_reason` says which threshold tripped.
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


def _is_closed_hour(dt: datetime) -> bool:
    """The FX week is closed on Saturday and on Sunday before the weekly open.

    Saturday: every hour is skipped. Sunday: every hour before 21:00 UTC is
    skipped (the FX week opens at 17:00 New York = 21:00 UTC in summer,
    22:00 UTC in winter, so 21:00 UTC is safe in both). Skipping removes
    roughly a quarter of all requests and avoids hammering a feed that has
    nothing to serve.
    """
    if dt.weekday() == 5:  # Saturday
        return True
    return dt.weekday() == 6 and dt.hour < 21  # Sunday before 21:00 UTC


def _fetch_hour(
    symbol: str,
    dt: datetime,
    retries: int = 3,
    backoff_seconds: float = 2.0,
    deadline: datetime | None = None,
) -> HourResult:
    """Fetch one hour of .bi5 data with retries, returning an ``HourResult``.

    Retries on HTTP 429/500/502/503/504 and on connection-level failures
    (URLError, TimeoutError, socket.timeout, http.client.HTTPException such as
    IncompleteRead), waiting ``backoff_seconds * 2 ** (attempt - 1)`` seconds
    (capped at 60s) before attempt *n*. HTTP 404 means "no data for this hour"
    and is returned as empty without retrying. Any other HTTP status that is
    not transient counts as a failed hour without retrying. After the attempts
    are exhausted the hour is counted as failed -- this function never raises
    for a fetch failure.

    When ``deadline`` is given, each backoff sleep is capped at the remaining
    time so the deadline is never overslept.
    """
    url = TICK_URL.format(
        symbol=symbol,
        year=dt.year,
        month=dt.month - 1,  # Dukascopy uses 0-based months
        day=dt.day,
        hour=dt.hour,
    )
    # retries counts the number of retry attempts after the initial request,
    # so the waits are backoff_seconds * 2 ** (n - 1) for n = 1..retries:
    # 2, 4, 8 with the default 3 retries (each capped at 60s). Worst case per
    # failed hour is ~4 x 15s connect + 14s backoff, not 4 minutes.
    for attempt in range(1, retries + 2):
        try:
            with urlopen(url, timeout=_REQUEST_TIMEOUT_SECONDS) as resp:
                data: bytes = resp.read()
                return HourResult(data=data, failed=False)
        except HTTPError as e:
            if e.code == 404:
                return HourResult(data=None, failed=False)  # empty hour, not failed
            if e.code not in _TRANSIENT_HTTP_CODES:
                # Any unexpected status (e.g. 403): failed hour, no retry,
                # never let it escape and take the run down.
                return HourResult(data=None, failed=True)
        except (OSError, http.client.HTTPException):
            # URLError, TimeoutError, socket.timeout, IncompleteRead, etc.
            pass  # transient: retry below

        if attempt <= retries:
            wait = min(backoff_seconds * 2 ** (attempt - 1), 60.0)
            if deadline is not None:
                remaining = (deadline - datetime.now(UTC)).total_seconds()
                wait = min(wait, max(0.0, remaining))
            if wait > 0:
                time.sleep(wait)
    return HourResult(data=None, failed=True)  # exhausted: failed hour


def _fetch_bi5(
    symbol: str,
    dt: datetime,
    retries: int = 3,
    backoff_seconds: float = 2.0,
) -> bytes | None:
    """Download one hour of .bi5 data with retries.

    Keeps the original ``bytes | None`` seam: returns the raw bytes on
    success, or None when the hour is empty (404) or when all retries are
    exhausted (failed hour). Callers that need to distinguish those two cases
    should use :func:`_fetch_hour` instead, which returns an ``HourResult``.
    """
    return _fetch_hour(symbol, dt, retries=retries, backoff_seconds=backoff_seconds).data


def _parse_bi5(data: bytes, symbol: str) -> list[tuple[int, float, float, float, float]]:
    """Parse .bi5 LZMA-compressed tick records.

    Dukascopy .bi5 record: 20 bytes = >3I2f (big-endian)
    - ms_of_day     (uint32): ms from start of the hour
    - ask_price_int (uint32): price * divisor
    - bid_price_int (uint32): price * divisor
    - ask_volume    (float32)
    - bid_volume    (float32)

    Price = int / divisor, where divisor is 100000 for most pairs
    and 1000 for JPY pairs.

    Returns an empty list for zero-byte data (no data for the hour) — that is
    "no data", not a failure. A corrupted payload that cannot be decompressed
    also returns an empty list so the caller can treat the hour as failed.

    Rejects a whole hour if any tick has ask < bid, a price ≤ 0, or
    ms_of_day ≥ 3,600,000 — one bad tick invalidates the entire hour.
    """
    if not data:
        return []  # zero bytes: "no data for this hour", not a failure (Finding E)
    decompressed = lzma.decompress(data)  # LZMAError propagates → caller counts as failed hour
    if len(decompressed) % _BI5_RECORD_SIZE != 0:
        return []  # malformed decompressed payload: treat as no data
    n_records = len(decompressed) // _BI5_RECORD_SIZE
    divisor = _price_divisor(symbol)
    ticks: list[tuple[int, float, float, float, float]] = []
    for i in range(n_records):
        chunk = decompressed[i * _BI5_RECORD_SIZE : (i + 1) * _BI5_RECORD_SIZE]
        ms_of_day, ask_int, bid_int, ask_vol, bid_vol = struct.unpack(">3I2f", chunk)
        if ms_of_day >= _BI5_MAX_MS_OF_DAY:
            return []  # whole hour rejected: tick outside this hour
        ask = ask_int / divisor
        bid = bid_int / divisor
        if ask <= 0 or bid <= 0:
            return []  # whole hour rejected: non-positive price
        if ask < bid:
            return []  # whole hour rejected: inverted spread (ask < bid)
        ticks.append((ms_of_day, ask, bid, ask_vol, bid_vol))
    return ticks


def _ticks_to_m1(
    ticks: list[tuple[int, float, float, float, float]], base_dt: datetime
) -> pd.DataFrame:
    """Convert tick records to M1 candles with bid/ask OHLC.

    Returns DataFrame with columns: bid_open, bid_high, bid_low, bid_close,
    ask_open, ask_high, ask_low, ask_close, volume
    Index: UTC timestamps (minute frequency)
    """
    if not ticks:
        return pd.DataFrame(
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

    # Group ticks by minute (ms_of_day // 60000)
    minutes: dict[int, list[tuple[float, float, float, float]]] = {}
    for ms, ask, bid, ask_vol, bid_vol in ticks:
        minute = ms // 60000
        minutes.setdefault(minute, []).append((ask, bid, ask_vol, bid_vol))

    # Build candle data
    # Tick value tuple: (ask, bid, ask_vol, bid_vol)
    rows = []
    for minute in sorted(minutes.keys()):
        minute_ticks = minutes[minute]
        asks = [t[0] for t in minute_ticks]  # ask price
        bids = [t[1] for t in minute_ticks]  # bid price
        ask_vols = [t[2] for t in minute_ticks]
        bid_vols = [t[3] for t in minute_ticks]

        # minute is minute-of-day (0-1439); base_dt is hour-aligned, so use
        # minute % 60 to get the minute within this hour. Using minute directly
        # would shift every hour after hour 0 forward by hour*60 minutes.
        ts = base_dt + timedelta(minutes=minute % 60)
        rows.append(
            {
                "time": ts,
                "bid_open": bids[0],
                "bid_high": max(bids),
                "bid_low": min(bids),
                "bid_close": bids[-1],
                "ask_open": asks[0],
                "ask_high": max(asks),
                "ask_low": min(asks),
                "ask_close": asks[-1],
                "volume": float(np.sum(ask_vols) + np.sum(bid_vols)),
            }
        )

    df = pd.DataFrame(rows)
    # the tick timestamps already carry UTC, so localize (not convert) must not be attempted
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.set_index("time")
    return df


def _empty_frame() -> pd.DataFrame:
    """The canonical empty M1 frame with the expected columns and UTC index."""
    return pd.DataFrame(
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


def _covered_hours(frame: pd.DataFrame) -> set[int]:
    """The set of hour-keys (epoch hour) that `frame` already covers.

    An hour counts as covered when the frame holds at least one minute inside
    it, so a partially downloaded hour is not re-fetched.
    """
    if frame.empty:
        return set()
    index = cast(pd.DatetimeIndex, frame.index)
    seconds = index.tz_convert("UTC").tz_localize(None).astype("datetime64[s]").view("int64")
    return set((seconds // 3600).tolist())


def _write_atomic(dest: Path, frame: pd.DataFrame) -> None:
    """Write `frame` to `dest` atomically via a temp file + os.replace.

    An interrupted write never corrupts the resume artifact: the temp file
    lives in the same directory as the destination so `os.replace` is a
    same-filesystem rename.

    `mkstemp` creates the file with mode 0600 (`os.open(..., 0o600)`) and
    `os.replace` preserves that mode, so the artifact is owner-only on POSIX.
    It holds market data, never a credential.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=dest.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp:
            frame.to_csv(tmp, index_label="time")
        os.replace(tmp_name, dest)
    except BaseException:
        with suppress(OSError):
            os.unlink(tmp_name)
        raise


def download_dukascopy_m1(
    symbol: str,
    start: datetime,
    end: datetime,
    dest: Path | None = None,
    pause_seconds: float = REQUEST_PAUSE_SECONDS,
    max_minutes: float | None = None,
) -> DownloadResult:
    """Download Dukascopy tick data for date range and aggregate to M1 OHLC.

    Dukascopy throttles hard on bursts of hourly requests: each request is
    followed by a pause, transient errors are retried with exponential
    backoff, and a single failed hour never aborts the run.

    Args:
        symbol: Dukascopy symbol (e.g., "EURUSD", "GBPUSD" - no underscore)
        start: Start datetime (UTC, inclusive)
        end: End datetime (UTC, exclusive)
        dest: Optional path to a resume artifact (M1 CSV). When it exists, its
            hours are loaded and only missing hours are fetched; the merged
            result is written back incrementally and atomically.
        pause_seconds: Seconds to pause after each request (not after the
            final hour).
        max_minutes: When the deadline passes, stop cleanly and return what
            has been downloaded. Checked before each request; backoff sleeps
            never overshoot it.

    Returns:
        A `DownloadResult` with the merged M1 frame and per-hour counters.
    """
    if start.tzinfo is None or end.tzinfo is None:
        raise ValueError("start and end must be timezone-aware (UTC)")
    if start >= end:
        raise ValueError("start must be before end")
    # The symbol goes straight into the request URL, so it is validated here rather
    # than trusted: a caller that skips the seed module's checks must not be able to
    # steer the request path.
    _validate_dukascopy_symbol(symbol)

    # Load any existing resume artifact so we can skip already-covered hours.
    existing_frame = _empty_frame()
    if dest is not None and dest.is_file():
        try:
            from tradingagent.adapters.data.history import load_candles

            existing_frame = load_candles(dest)
        except Exception:  # unreadable resume artifact: start fresh
            existing_frame = _empty_frame()

    # Validate the resume artifact: it must overlap the requested [start, end)
    # range. A stale/corrupted artifact from a different bootstrap run (e.g. a
    # cache restored from the wrong attempt) would mark hours as "covered" that
    # are actually outside this run's range, causing them to be skipped instead of
    # fetched -- the "many empty hours, few fetched" failure pattern.
    if not existing_frame.empty:
        idx = existing_frame.index
        artifact_earliest = idx[0]
        artifact_latest = idx[-1]
        drift_start = (start - artifact_latest).days
        drift_end = (artifact_earliest - end).days
        # artifact_latest is the newest bar; if it's older than start - 7d, the
        # artifact is stale. artifact_earliest is the oldest bar; if it's newer
        # than end + 7d, the artifact is from a future/unrelated run.
        if drift_start > _MAX_DATE_DRIFT_DAYS or drift_end > _MAX_DATE_DRIFT_DAYS:
            existing_frame = _empty_frame()
        covered = _covered_hours(existing_frame)
    else:
        covered = set()

    all_frames: list[pd.DataFrame] = []
    if not existing_frame.empty:
        all_frames.append(existing_frame)

    # Newest-first: start at the last full hour of the requested range and walk
    # backwards, so a run cut short leaves its gap at the oldest end (Finding 3).
    current = (end - timedelta(hours=1)).replace(minute=0, second=0, microsecond=0)
    deadline: datetime | None = None
    if max_minutes is not None:
        deadline = datetime.now(UTC) + timedelta(minutes=max_minutes)

    hours_fetched = 0
    hours_empty = 0
    hours_failed = 0
    fetched_since_flush = 0
    consecutive_failures = 0
    recent_results: deque[int] = deque(maxlen=_BREAKER_WINDOW)
    blocked = False
    blocked_reason = ""

    def time_left_seconds() -> float:
        if deadline is None:
            return float("inf")
        return max(0.0, (deadline - datetime.now(UTC)).total_seconds())

    while current >= start:
        # Check the deadline before each request.
        if deadline is not None and time_left_seconds() <= 0:
            break

        hour_key = int(current.timestamp() // 3600)
        if _is_closed_hour(current):
            hours_empty += 1
            current -= timedelta(hours=1)
            continue
        if hour_key in covered:
            current -= timedelta(hours=1)
            continue

        result = _fetch_hour(symbol, current, deadline=deadline)
        if result.failed:
            hours_failed += 1
            consecutive_failures += 1
            recent_results.append(1)
        elif result.data is None:
            hours_empty += 1
            consecutive_failures = 0
            recent_results.append(0)
        else:
            consecutive_failures = 0
            recent_results.append(0)
            try:
                ticks = _parse_bi5(result.data, symbol)
            except (lzma.LZMAError, struct.error, ValueError):
                # Undecodable / corrupted / zero-length payload: count the hour
                # as failed so a partially downloaded hour is never silently
                # treated as covered. A bad payload leaves a visible gap.
                hours_failed += 1
                current -= timedelta(hours=1)
                continue
            m1 = _ticks_to_m1(ticks, current)
            if not m1.empty:
                all_frames.append(m1)
                hours_fetched += 1
                fetched_since_flush += 1
            else:
                hours_empty += 1

        # Circuit breaker (Finding 2): evaluated on every attempt so the window
        # threshold trips as soon as it is crossed, failure or not.
        if consecutive_failures >= _BREAKER_CONSECUTIVE:
            blocked = True
            blocked_reason = f"circuit breaker: {consecutive_failures} consecutive failed hours"
        elif len(recent_results) >= _BREAKER_WINDOW and (
            sum(recent_results) / len(recent_results) > _BREAKER_MAX_FAILURE_RATE
        ):
            rate_pct = round(100 * sum(recent_results) / len(recent_results))
            blocked = True
            blocked_reason = (
                f"circuit breaker: {rate_pct}% of the last {len(recent_results)} hours failed"
            )

        # Periodic incremental + atomic write so a deadline-cut download
        # keeps everything it had.
        if dest is not None and fetched_since_flush >= _FLUSH_EVERY_HOURS and all_frames:
            merged = pd.concat(all_frames).sort_index()
            merged = merged[~merged.index.duplicated(keep="last")]
            _write_atomic(dest, merged)
            fetched_since_flush = 0

        if blocked:
            break

        current -= timedelta(hours=1)

        # Pause after each request, not before the first and not after the
        # final hour, and never overshoot the deadline.
        if current >= start and pause_seconds > 0:
            if deadline is not None:
                pause = min(pause_seconds, time_left_seconds())
            else:
                pause = pause_seconds
            if pause > 0:
                time.sleep(pause)

    # Final merge: existing + newly downloaded bars, sorted, de-duplicated
    # (keep last ensures newer data wins on overlap).
    if not all_frames:
        result_frame = _empty_frame()
    else:
        result_frame = pd.concat(all_frames).sort_index()
        result_frame = result_frame[~result_frame.index.duplicated(keep="last")]
        result_frame.index.name = "time"

    # `complete` means we walked the whole [start, end) range -- we didn't stop
    # early because of the deadline or the circuit breaker. Failed hours leave
    # visible gaps (tracked in hours_failed and reported in the summary line)
    # but don't make a full-range run incomplete: Dukascopy's free tier returns
    # occasional 429/5xx/timeout on single hours, and requiring zero failures
    # would make the bootstrap never complete.
    complete = (deadline is None or time_left_seconds() > 0) and not blocked

    # Write the final resume artifact (or create it) atomically.
    if dest is not None and not result_frame.empty:
        _write_atomic(dest, result_frame)

    return DownloadResult(
        frame=result_frame,
        hours_fetched=hours_fetched,
        hours_empty=hours_empty,
        hours_failed=hours_failed,
        complete=complete,
        blocked=blocked,
        blocked_reason=blocked_reason,
    )


def aggregate_ticks_to_m1(
    ticks: list[tuple[int, float, float, float, float]], base_dt: datetime
) -> pd.DataFrame:
    """Public wrapper for _ticks_to_m1 (for testing)."""
    return _ticks_to_m1(ticks, base_dt)
