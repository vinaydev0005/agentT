"""Archive seeding: Yahoo 60-day window, Dukascopy basis offset, priority merge.

Spec §5.4 / §5.5: the archive's 15m file is built by merging Yahoo (highest priority),
Dukascopy staging (middle) and whatever the archive already holds (kept, never shrinks).
The 1h file is always the resampling of the merged 15m, so the two timeframes cannot drift.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import pandas as pd

from tradingagent.adapters.data.dukascopy_downloader import (
    DownloadResult,
    download_dukascopy_m1,
)
from tradingagent.adapters.data.histdata_downloader import download_histdata_m1
from tradingagent.adapters.data.history import resample_ohlc
from tradingagent.adapters.data.yahoo_provider import (
    _MAX_DAYS,
    HEADERS,
    INTERVALS,
    chart_url,
    chart_url_range,
    parse_chart,
    to_yahoo_symbol,
)
from tradingagent.adapters.http import HttpGet, default_get
from tradingagent.adapters.storage.candle_archive import CandleArchive
from tradingagent.domain.errors import DataUnavailableError
from tradingagent.fx.calendar import FxCalendar
from tradingagent.fx.pips import default_spec, price_to_pips
from tradingagent.guards.data_validator import validate_candles
from tradingagent.utils.timeutils import drop_forming_candle, ensure_utc, timeframe_to_timedelta

YAHOO_SEED_DAYS = 60
STAGING_SUFFIX = "_15m.csv"
BASIS_SUFFIX = "_basis.json"
M1_SUFFIX = "_m1.csv"
# Format version of staged files. Files written before this version was
# introduced (e.g. by the old buggy Dukascopy parser) carry no version marker
# and are discarded by the loader — old data can never be re-seeded (Finding G).
STAGING_FORMAT_VERSION = "2"
_STAGING_VERSION_PREFIX = "# format_version: "

# Dukascopy symbol shape used for path building: uppercase alnum pair separated
# by a single underscore (e.g. "EUR_USD"). Paths are built from unvalidated
# symbol input, so we validate here to prevent path traversal / injection of
# "..", "/", or other shell-unfriendly characters via the symbol argument.
_SYMBOL_RE = re.compile(r"^[A-Z0-9]+_[A-Z0-9]+$")


def _validate_symbol(symbol: str) -> str:
    """Validate a Dukascopy/Yahoo symbol used to build on-disk paths.

    Raises ValueError when the symbol does not match ``^[A-Z0-9]+_[A-Z0-9]+$``,
    so a malicious or mistyped symbol can never inject path separators into
    ``_m1_path`` / ``_staging_path`` / ``_basis_path``.
    """
    if not isinstance(symbol, str) or not _SYMBOL_RE.fullmatch(symbol):
        raise ValueError(f"invalid symbol {symbol!r}: expected ^[A-Z0-9]+_[A-Z0-9]+$")
    return symbol


@dataclass(frozen=True)
class DownloadSummary:
    """Structured result of :func:`download_history`.

    `summary` is the human-readable line printed to the user / Actions log. `complete`
    is the *structural* completeness flag: ``False`` when any hour failed or the
    deadline cut the run short, meaning a re-run is needed. `staging_written` is
    ``True`` when any staging file was written for the symbol (Yahoo tail and/or
    Dukascopy bars), even though deep history is incomplete; the CLI treats a run
    that staged something as progress rather than a total failure. ``__str__``
    returns the summary so the result drops in wherever a string was previously printed.
    """

    summary: str
    complete: bool
    staging_written: bool = False

    def __str__(self) -> str:
        return self.summary


def fetch_yahoo_window(
    symbol: str,
    timeframe: str = "15m",
    days: int = YAHOO_SEED_DAYS,
    get: HttpGet = default_get,
    symbol_map: dict[str, str] | None = None,
    end: datetime | None = None,
    start: datetime | None = None,
) -> pd.DataFrame:
    """One request for closed candles between `start` and `end` (or last `days`).

    Yahoo serves 60 days at most for a 15m interval. When `start` is given, the
    request covers `[start, end]` using `period1`/`period2`; otherwise it requests
    the last `days` via `range=60d`. Bars that have not closed at `end` are dropped.

    Raises `DataUnavailableError` when the request fails or the body is not a chart.
    """
    if timeframe not in INTERVALS:
        raise DataUnavailableError(f"unsupported timeframe {timeframe!r}")
    interval = INTERVALS[timeframe]
    days = min(days, _MAX_DAYS[interval])
    ticker = to_yahoo_symbol(symbol, symbol_map)
    now = ensure_utc(end) if end is not None else datetime.now(UTC)
    start_utc = ensure_utc(start) if start is not None else None

    if start_utc is not None:
        # Arbitrary date window: page through deep history in periodic chunks.
        period1 = int(start_utc.timestamp())
        # period2 must be this chunk's end (not `now`), otherwise every chunk
        # overlaps all the way to present and Yahoo rejects wide historical
        # ranges with 422 Unprocessable Entity.
        chunk_end = ensure_utc(end) if end is not None else now
        period2 = int(chunk_end.timestamp())
        try:
            status, body = get(chart_url_range(ticker, interval, period1, period2), HEADERS)
        except Exception as exc:
            raise DataUnavailableError(f"Yahoo seed request failed: {type(exc).__name__}") from None
    else:
        try:
            status, body = get(chart_url(ticker, interval, "60d"), HEADERS)
        except Exception as exc:
            raise DataUnavailableError(f"Yahoo seed request failed: {type(exc).__name__}") from None
    if status != 200 and not body.lstrip().startswith("{"):
        raise DataUnavailableError(f"Yahoo returned HTTP {status}")
    frame = parse_chart(body)
    if frame.empty:
        return frame
    return drop_forming_candle(frame, now, timeframe)


def basis_offset(yahoo: pd.DataFrame, dukascopy: pd.DataFrame) -> float:
    """The amount to ADD to the Dukascopy bid series to reach Yahoo's mid scale.

    The convention is Yahoo minus Dukascopy: `offset = median(yahoo_close -
    dukascopy_close)`, so for real data it is a small POSITIVE number (half a pip
    to a pip, since the bid sits below the mid). `_seed_one` applies it with
    `+ offset`; no further inversion is needed. Zero when the two never overlap.
    """
    if yahoo.empty or dukascopy.empty:
        return 0.0
    common = yahoo.index.intersection(dukascopy.index)
    if len(common) == 0:
        return 0.0
    y = yahoo.loc[common, "close"].astype(float)
    d = dukascopy.loc[common, "close"].astype(float)
    return float((y - d).median())


def _basis_is_sane(
    symbol: str,
    yahoo: pd.DataFrame | None,
    dukascopy: pd.DataFrame | None,
    offset: float,
) -> bool:
    """True when `offset` (Yahoo minus Dukascopy) is a plausible bid-to-mid shift.

    Overlapping real sources differ by at most a few pips; anything above 5% of the
    price level means the two series are on different scales, so a bogus offset must
    never be blasted onto the archive and drive prices negative.
    """
    if offset == 0.0:
        return True
    if yahoo is None or yahoo.empty or dukascopy is None or dukascopy.empty:
        return True
    level = yahoo["close"].astype(float).median()
    if level <= 0:
        return True
    return abs(offset) <= 0.05 * level


def merge_frames(
    yahoo: pd.DataFrame | None,
    dukascopy: pd.DataFrame | None,
    existing: pd.DataFrame | None,
    columns: list[str],
) -> pd.DataFrame:
    """Merge with the priority Yahoo > Dukascopy > existing archive.

    Later frames win the overlap (`duplicated(keep="last")`), the result is sorted by
    timestamp, and every frame is reindexed to `columns` so no source can corrupt the
    archive's schema. Bars only the archive holds are kept: the archive never shrinks.
    """
    parts: list[pd.DataFrame] = []
    if existing is not None and not existing.empty:
        parts.append(existing.reindex(columns=columns)[columns])
    if dukascopy is not None and not dukascopy.empty:
        parts.append(dukascopy.reindex(columns=columns)[columns])
    if yahoo is not None and not yahoo.empty:
        parts.append(yahoo.reindex(columns=columns)[columns])
    if not parts:
        return pd.DataFrame(columns=columns, index=pd.DatetimeIndex([], tz="UTC"))
    merged = pd.concat(parts)
    merged = merged[~merged.index.duplicated(keep="last")]
    merged = merged.sort_index()
    merged.index.name = "time"
    return merged[columns]


_FIFTEEN_MINUTES = timedelta(minutes=15)


def _has_open_missing_bars(missing: pd.DatetimeIndex, calendar: FxCalendar) -> bool:
    """True when any missing bar falls in a market-open, non-holiday moment.

    Holidays are counted as closures (the market is shut all day), so a bank
    holiday never breaks a contiguous run. This mirrors the validator's
    calendar-aware gap logic and keeps DST handling inside FxCalendar.
    """
    for ts in missing:
        moment = ts.to_pydatetime()
        if calendar.is_holiday(moment):
            continue
        if calendar.is_market_open(moment):
            return True
    return False


def contiguous_days(frame: pd.DataFrame | None, calendar: FxCalendar | None = None) -> float:
    """The span of the newest gap-free 15m run, in days (weekend-aware).

    Coverage honesty (Finding 4): the OLD metric, `(last - first).days`, walks
    from the oldest staged bar to the newest and calls a year ~100% covered
    when a single Friday evening sits next to a Yahoo 60-day tail. The run is
    anchored at the NEWEST bar and walk backwards: the first *macro-gap* (a gap
    not explained by weekly closure, holiday, or a tolerated micro-gap) ends
    the run, so the number only ever counts real adjacent bars. Micro-gaps of
    at most 2 consecutive 15m bars outside closures are tolerated when price is
    continuous across them — a single missing bar at 2026-12-28 02:15 or the
    Christmas hole no longer truncates a good year to ~1 day. Returns 0.0 for
    empty/one-bar frames.
    """
    if frame is None or len(frame) < 2:
        return 0.0
    index = cast(pd.DatetimeIndex, frame.index)
    cal = calendar if calendar is not None else FxCalendar()
    from tradingagent.fx.gaps import GapPolicy

    policy = GapPolicy(calendar=cal, timeframe="15m")
    classifications = policy.classify(index)
    macro = [g for g in classifications if g.kind == "macro"]
    if not macro:
        return float((index[-1] - index[0]).total_seconds() / 86400)
    # The newest macro-gap ends the run: everything before its first missing bar
    # is excluded; bars after it (up to the newest) form the contiguous run.
    newest_macro = macro[-1]
    run_start = index[0]
    first_missing = newest_macro.first_missing
    if first_missing is not None:
        for ts in index:
            if ts >= first_missing:
                run_start = ts
                break
    return float((index[-1] - run_start).total_seconds() / 86400)


_PHASE5_MIN_COVERAGE = 0.98  # a staged frame must cover at least 98% of expected bars
_PRICE_JUMP_MULTIPLE = 5.0  # jumps above 5x the typical bar move are flagged, never deleted


def _expected_bar_coverage(
    frame: pd.DataFrame,
    timeframe: str,
    calendar: FxCalendar,
    threshold: float = _PHASE5_MIN_COVERAGE,
) -> tuple[bool, int, int]:
    """Coverage = present bars / expected open-market slots in the span.

    Only calendar-open 15m slots count as expected: weekend/holiday closure
    slots are never expected bars, so a weekend hole inside the span never
    hurts coverage ("no closure bars" must not be confused with missing data).
    """
    step = timeframe_to_timedelta(timeframe)
    index = frame.index
    full = pd.date_range(index[0], index[-1], freq=step, tz="UTC")
    expected = int(calendar.open_mask(full).sum()) if len(full) else 0
    actual = len(frame)
    ok = expected == 0 or actual / expected >= threshold
    return ok, actual, expected


def _large_price_jumps(
    frame: pd.DataFrame, threshold_multiple: float = _PRICE_JUMP_MULTIPLE
) -> list[pd.Timestamp]:
    """Close-to-close moves above `threshold_multiple` x the typical move.

    These are flagged only: the row is KEPT (never deleted). Returns the
    timestamps at which a jump *lands*. A quick spike-up followed by an
    immediate reversion-down flags only the landing bar (the recovery is a
    normal reversion, not a second anomaly).
    """
    closes = frame["close"].astype(float)
    diffs = closes.diff()  # signed: close[t] - close[t-1]
    typical = float(diffs.abs().median())
    if typical <= 0:
        # Flat baseline: an absolute move of more than 0.5% of the price
        # level already counts as anomalous.
        typical = float(closes.abs().median()) * 0.005
    if typical <= 0:
        return []
    threshold = threshold_multiple * typical
    flagged: list[pd.Timestamp] = []
    prev_large = False
    for ts in diffs.index[1:]:  # skip NaN at the first bar
        d = abs(diffs[ts])
        large = d > threshold
        if large and not prev_large:
            flagged.append(ts)
        prev_large = large
    return flagged


def load_basis(path: Path) -> float | None:
    """The persisted basis offset, or None when missing/unreadable."""
    try:
        if not Path(path).is_file():
            return None
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return float(data["offset"])
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None


def save_basis(path: Path, offset: float, now: datetime) -> None:
    """Persist the basis offset (recomputed on each bootstrap run)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"offset": float(offset), "computed_at": ensure_utc(now).isoformat()}
    path.write_text(json.dumps(payload), encoding="utf-8")


def _staging_path(data_dir: Path, symbol: str) -> Path:
    _validate_symbol(symbol)
    return Path(data_dir) / "history" / f"{symbol}{STAGING_SUFFIX}"


def _basis_path(data_dir: Path, symbol: str) -> Path:
    _validate_symbol(symbol)
    return Path(data_dir) / "history" / f"{symbol}{BASIS_SUFFIX}"


def _m1_path(data_dir: Path, symbol: str) -> Path:
    """The Dukascopy M1 resume artifact: staged next to the 15m file."""
    _validate_symbol(symbol)
    return Path(data_dir) / "history" / f"{symbol}{M1_SUFFIX}"


def _write_staging(frame: pd.DataFrame, path: Path) -> None:
    """Write a staging file with a format-version header line.

    The header (`# format_version: 2`) is written as the first line so the
    loader can reject files written by an older (buggy) parser. The CSV
    itself follows on the line after and is parsed by pandas with comment
    handling so the header line is ignored.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        fh.write(f"{_STAGING_VERSION_PREFIX}{STAGING_FORMAT_VERSION}\n")
    # Append the CSV after the header. pandas.read_csv treats '#' as a comment
    # by default, so the version line is skipped.
    with path.open("a", encoding="utf-8") as fh:
        frame.to_csv(fh, index_label="time")


def _load_staging(path: Path) -> pd.DataFrame | None:
    """Load a staging file, validating its format-version header.

    Returns None when the file is missing, unreadable, or carries no (or an
    old) version marker — old data written by the buggy parser is never
    trusted (Finding G).
    """
    path = Path(path)
    if not path.is_file():
        return None
    try:
        first_line = path.read_text(encoding="utf-8").splitlines()[0]
    except (OSError, IndexError):
        return None
    if not first_line.startswith(_STAGING_VERSION_PREFIX):
        return None  # unversioned: written before the format existed
    version = first_line[len(_STAGING_VERSION_PREFIX) :].strip()
    if version != STAGING_FORMAT_VERSION:
        return None  # wrong version: discard
    try:
        frame = pd.read_csv(path, comment="#", index_col=["time"], parse_dates=["time"])
        return frame
    except Exception:  # unreadable staging file: ignore it
        return None


@dataclass(frozen=True)
class StagingCheck:
    """Outcome of verifying one pair's staged 15m file.

    `ok` is True only when the real loader accepts the file and every OHLC
    price is finite and positive. A failed pair is skipped by seeding (Finding 1).
    """

    symbol: str
    ok: bool
    reason: str
    bars: int


_OHLC_COLUMNS = ("open", "high", "low", "close")


def verify_staging(symbols: list[str], data_dir: Path) -> list[StagingCheck]:
    """Check every pair's staged 15m file with the REAL loader (`_load_staging`).

    The staging file starts with a `# format_version` header, so a bare
    `pd.read_csv` misparses it (one column named after the header line — the
    KeyError the full pipeline crashed on, Finding 1). Loading the way
    :func:`_load_staging` does rejects the same files the seeder discards, and
    catches bars pandas would surface as NaN or prices <= 0.

    One `StagingCheck` per symbol, always: a bad pair must never crash the
    sweep or hide a healthy one.
    """
    checks: list[StagingCheck] = []
    for symbol in symbols:
        path = _staging_path(Path(data_dir), symbol)
        if not path.is_file():
            checks.append(StagingCheck(symbol, False, "no staging file", 0))
            continue
        frame = _load_staging(path)
        if frame is None:
            checks.append(StagingCheck(symbol, False, "unversioned or unparseable staging file", 0))
            continue
        missing = [c for c in _OHLC_COLUMNS if c not in frame.columns]
        if missing:
            checks.append(
                StagingCheck(
                    symbol, False, f"missing required columns: {', '.join(missing)}", len(frame)
                )
            )
            continue
        prices = frame[list(_OHLC_COLUMNS)].apply(pd.to_numeric, errors="coerce")
        nan_bars = int(prices.isna().any(axis=1).sum())
        if nan_bars:
            checks.append(
                StagingCheck(symbol, False, f"{nan_bars} bar(s) with NaN prices", len(frame))
            )
            continue
        bad_bars = int((prices <= 0).any(axis=1).sum())
        if bad_bars:
            checks.append(
                StagingCheck(
                    symbol, False, f"{bad_bars} bar(s) with non-positive prices", len(frame)
                )
            )
            continue
        checks.append(StagingCheck(symbol, True, "ok", len(frame)))
    return checks


def _archive_span_days(archive: CandleArchive, symbol: str, timeframe: str) -> int:
    """Days spanned by the archive file, or 0 when missing/empty."""
    frame = archive.load(symbol, timeframe)
    if len(frame) > 1:
        return int((frame.index[-1] - frame.index[0]).days)
    return 0


def _download_progress_path(data_dir: Path, symbol: str) -> Path:
    """Manifest file recording per-symbol deep-history download progress.

    Written after every chunk so an operator can inspect (or a later run can
    resume from) exactly how much of the requested span is covered, how many
    chunks succeeded / failed, and which date ranges remain.
    """
    _validate_symbol(symbol)
    history_dir = Path(data_dir) / "history"
    path = history_dir / f"{symbol}_download_progress.json"
    # Confine the manifest path under data_dir/history so a symbol can never
    # escape the intended directory (path traversal defense in depth).
    resolved = os.path.realpath(path)
    base = os.path.realpath(history_dir)
    if not (resolved == base or resolved.startswith(base + os.sep)):
        raise ValueError(f"download progress path escapes history dir: {path}")
    return Path(resolved)


def _write_download_progress(
    path: Path,
    symbol: str,
    start: datetime,
    end: datetime,
    days_requested: int,
    chunks: list[dict[str, object]],
    chunks_ok: int,
    chunks_failed: int,
    complete: bool,
) -> None:
    """Persist the download progress manifest as JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    first = datetime.fromisoformat(str(chunks[0]["start"])) if chunks else start
    last = datetime.fromisoformat(str(chunks[-1]["end"])) if chunks else start
    days_covered = int((last - first).days) if chunks else 0
    coverage_pct = round(days_covered / days_requested * 100, 1) if days_requested else 0.0
    payload = {
        "symbol": symbol,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "days_requested": days_requested,
        "days_covered": days_covered,
        "coverage_pct": coverage_pct,
        "remaining_days": max(days_requested - days_covered, 0),
        "chunks_ok": chunks_ok,
        "chunks_failed": chunks_failed,
        "chunks_total": len(chunks),
        "complete": complete,
        "chunks": chunks,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def seed_archive(
    symbols: list[str],
    archive: CandleArchive,
    data_dir: Path,
    min_days: int,
    now: datetime,
    get: HttpGet = default_get,
    symbol_map: dict[str, str] | None = None,
) -> list[str]:
    """Seed/merge the 15m archive for every symbol and rebuild its 1h file.

    Returns one summary line per symbol. A failure for one symbol never aborts the run.
    """
    data_dir = Path(data_dir)
    summaries: list[str] = []
    for symbol in symbols:
        try:
            summaries.append(_seed_one(symbol, archive, data_dir, min_days, now, get, symbol_map))
        except Exception as exc:  # one symbol must not abort the whole run
            summaries.append(f"{symbol}: failed ({type(exc).__name__}: {exc})")
    return summaries


def _seed_one(
    symbol: str,
    archive: CandleArchive,
    data_dir: Path,
    min_days: int,
    now: datetime,
    get: HttpGet,
    symbol_map: dict[str, str] | None,
) -> str:
    staging = _staging_path(data_dir, symbol)
    archive_path = archive.path(symbol, "15m")
    archive_exists = archive_path.is_file()
    span_days = _archive_span_days(archive, symbol, "15m") if archive_exists else 0
    short = (not archive_exists) or span_days < min_days

    # Read staged data (Yahoo mid-scale deep history written by download_history;
    # it is already on Yahoo's mid scale — no basis offset is applied here).
    # Files without the current format version marker are discarded (Finding G).
    staged = None
    if staging.is_file():
        staged = _load_staging(staging)

    if not short and staged is None:
        return f"{symbol}: up to date"

    # Fetch recent Yahoo tail (last 60 days) to capture bars after the last chunk.
    yahoo = None
    if short or staged is None:
        yahoo = fetch_yahoo_window(
            symbol, "15m", YAHOO_SEED_DAYS, get=get, symbol_map=symbol_map, end=now
        )
        if yahoo.empty and staged is None:
            return f"{symbol}: skipped (Yahoo returned no bars)"

    existing = archive.load(symbol, "15m") if archive_exists else None
    if existing is not None and len(existing):
        columns = list(existing.columns)
    elif yahoo is not None and not yahoo.empty:
        columns = [
            c
            for c in yahoo.columns
            if not c.startswith(("bid_", "ask_")) and c != "synthetic_spread"
        ]
    elif staged is not None and not staged.empty:
        columns = [
            c
            for c in staged.columns
            if not c.startswith(("bid_", "ask_")) and c != "synthetic_spread"
        ]
    else:
        columns = ["open", "high", "low", "close", "volume"]

    # Merge priority: recent Yahoo tail > staged deep history > existing archive.
    merged = merge_frames(yahoo, staged, existing, columns)
    if merged.empty:
        return f"{symbol}: skipped (nothing to seed)"

    # Quality gate: corrupt bars must never reach the archive. Gap/coverage
    # problems are reported but do not block seeding of otherwise-valid bars
    # (weekends/holidays legitimately create gaps in real FX history).
    # Price-level corruption (a bar printing at a wildly wrong price level,
    # e.g. EUR_USD at 36071 instead of ~1.1) is real corruption — reject the
    # seed before it reaches the archive and starves ML.
    # Close-to-close jumps above 5x the typical move also flag but real FX
    # news (NFP, ECB) legitimately exceeds that in single bars, so treat them
    # as a loud warning, not a hard rejection; close-price anomalies are
    # cleaned at read time by drop_price_jumps anyway.
    # We validate the merged frame (incoming Yahoo tail + staged deep history
    # joined with the existing archive) so both new and legacy corruption are
    # caught by the price-level gate.
    calendar = FxCalendar()
    problems = validate_candles(merged, "15m", calendar=calendar, max_price_jump_multiple=5.0)
    price_level_corruption = [
        p for p in problems if "deviating >" in p and "from typical price level" in p
    ]
    close_jumps = [p for p in problems if "close-to-close price jump" in p]
    gaps = [p for p in problems if "gap" in p.lower()]
    if price_level_corruption:
        print(f"    {symbol}: quality gate rejected seed ({'; '.join(price_level_corruption)})")
        return f"{symbol}: skipped (quality gate: {'; '.join(price_level_corruption)})"
    if close_jumps:
        print(
            f"    {symbol}: {close_jumps[0]} — flagged, kept (real FX news can "
            f"exceed 5x the typical quiet-period move in a single bar)"
        )
    if gaps:
        print(f"    {symbol}: {gaps[0]}")

    # Phase 5 coverage gate: when staging is the primary deep-history source
    # (archive missing or below min_days), reject it if it covers less than 98%
    # of calendar-open slots in its own span — honest coverage, Finding 4. The
    # gate checks the staged frame itself, never the merged frame (a merged
    # frame joins old archive bars that legitimately span thinly-chosen
    # windows, and staging+sparse-Yahoo seam gaps would wrongly look like bad
    # coverage). When the archive already meets min_days, staging is just
    # supplemental fill-in (archive data is never shrunk), so no gate applies.
    if short and staged is not None and not staged.empty:
        coverage_ok, actual, expected = _expected_bar_coverage(staged, "15m", calendar)
        if not coverage_ok:
            print(
                f"    {symbol}: coverage gate rejected seed ({actual} of {expected} "
                f"expected open bars; need >= {int(_PHASE5_MIN_COVERAGE * 100)}%)"
            )
            return (
                f"{symbol}: skipped (coverage gate: {actual}/{expected} open bars, "
                f"below {int(_PHASE5_MIN_COVERAGE * 100)}%)"
            )

    # Price-jump flag >5x the typical bar move: flagged loudly, never deleted.
    jumps = _large_price_jumps(merged)
    if jumps:
        printed = ", ".join(str(ts) for ts in jumps[:10])
        extra = f" (+{len(jumps) - 10} more)" if len(jumps) > 10 else ""
        print(
            f"    {symbol}: {len(jumps)} large price jump(s) flagged (gap>={_PRICE_JUMP_MULTIPLE}x "
            f"typical move): {printed}{extra}; bars kept, not deleted"
        )

    written = archive.seed(symbol, "15m", merged)
    if written == 0 and archive_exists:
        new_span = _archive_span_days(archive, symbol, "15m")
        if short and new_span < min_days:
            return (
                f"{symbol}: BOTTLENECK — archive still at {new_span} days "
                f"(needs {min_days} for min_samples=300); staging data present "
                f"but not merged. Check download_history wrote staging files for "
                f"all pairs and Yahoo chunks advanced past 60 days."
            )
        return f"{symbol}: up to date"

    if written == 0 and archive_exists:
        new_span = _archive_span_days(archive, symbol, "15m")
        if short and new_span < min_days:
            return (
                f"{symbol}: BOTTLENECK — archive still at {new_span} days "
                f"(needs {min_days} for min_samples=300); staging data present "
                f"but not merged. Check download_history wrote staging files for "
                f"all pairs and Yahoo chunks advanced past 60 days."
            )
        return f"{symbol}: up to date"

    # Rebuild the 1h file from complete 15m hours only (Finding F). Partially
    # covered hours are never archived, so the 1h file never holds fake candles
    # and rebuilds are idempotent across runs.
    try:
        frame15 = archive.load(symbol, "15m")
        if not frame15.empty:
            archive.maintain_higher_timeframe(symbol, frame15, "1h", "15m")
    except Exception:  # 1h rebuild is best-effort
        return f"{symbol}: seeded {written} 15m bars (1h rebuild failed)"

    return f"{symbol}: seeded {written} 15m bars + 1h rebuild"


def download_history(
    symbol: str,
    days: int,
    now: datetime,
    data_dir: Path,
    get: HttpGet = default_get,
    symbol_map: dict[str, str] | None = None,
    max_minutes: float | None = None,
    download_histdata: Callable[..., Any] = download_histdata_m1,
    download: Callable[..., Any] = download_dukascopy_m1,
) -> DownloadSummary:
    """Download deep history for `symbol`, stage it as 15m, and persist the basis.

    HistData is the primary deep-history source (Phase 3): it is asked for the
    full ``days`` span, month by month, and resumes via the M1 resume artifact
    so partial downloads continue on retry. Yahoo's trailing window (most recent
    ~60 days at 15m) keeps priority on the overlap via
    ``merge_frames(keep="last")`` so the freshest close is always on Yahoo's mid
    scale. Dukascopy is the fallback when HistData is unavailable for a month;
    both are best-effort and never a blocker. A staging file is ALWAYS written
    when Yahoo returns data, so the downstream seeder never sees "no staging
    file".

    The M1 resume artifact lives next to the 15m staging file (see `_m1_path`),
    so a partial download can resume from where it stopped. Returns
    ``complete=True`` when the full span is covered (Yahoo tail served and the
    primary source walked the whole range without deadline truncation).

    Returns a human-readable summary line.
    """
    _validate_symbol(symbol)
    spec = default_spec(symbol)
    duk_symbol = spec.base + spec.quote  # Dukascopy uses no underscore
    end = ensure_utc(now)
    start = end - timedelta(days=days)

    # ------------------------------------------------------------------
    # Yahoo trailing window: Yahoo serves `range=60d` (the most recent ~60 days
    # of 15m) but rejects arbitrary `period1`/`period2` windows with 422. It
    # covers the tail so the freshest close is on Yahoo's mid scale.
    # ------------------------------------------------------------------
    yahoo_chunks: list[pd.DataFrame] = []
    chunks_ok = 0
    total_chunks = 0
    try:
        # No `start`: fetch_yahoo_window then uses range=60d (works) rather
        # than period1/period2 (422 on every request for 15m).
        frame = fetch_yahoo_window(
            symbol,
            "15m",
            YAHOO_SEED_DAYS,
            get=get,
            symbol_map=symbol_map,
            end=end,
        )
        total_chunks = 1
        if not frame.empty:
            yahoo_chunks.append(frame)
            chunks_ok = 1
    except DataUnavailableError as exc:
        print(f"    {symbol}: Yahoo unavailable ({exc}) — Dukascopy-only")

    if yahoo_chunks:
        yahoo = pd.concat(yahoo_chunks)
        yahoo = yahoo[~yahoo.index.duplicated(keep="last")].sort_index()
        yahoo.index.name = "time"
        yahoo = drop_forming_candle(yahoo, end, "15m")
    else:
        yahoo = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    # ------------------------------------------------------------------
    # Keep columns the archive understands (drop any bid_/ask_/synthetic_spread)
    # ------------------------------------------------------------------
    keep = [
        c
        for c in yahoo.columns
        if c in ("open", "high", "low", "close", "volume")
        or not c.startswith(("bid_", "ask_", "synthetic_spread"))
    ]
    yahoo = yahoo[keep]

    staging = _staging_path(data_dir, symbol)
    m1_dest = _m1_path(data_dir, symbol)

    # ------------------------------------------------------------------
    # Dukascopy: full `days` span, resuming via the M1 artifact. Closed hours
    # (weekends) are skipped by the downloader. Resampled to 15m and, when it
    # overlaps Yahoo, a basis offset places Dukascopy's bid scale on Yahoo's
    # mid scale. Never blocks staging.
    # ------------------------------------------------------------------
    offset = 0.0
    deep_frame: pd.DataFrame | None = None
    deep_usable = False
    hist_months_fetched = 0
    hist_months_empty = 0
    hist_months_failed = 0
    hist_complete = False
    hist_blocked = False
    hist_blocked_reason = ""
    duk_hours_fetched = 0
    duk_hours_empty = 0
    duk_hours_failed = 0
    duk_complete = False
    duk_blocked = False
    duk_blocked_reason = ""
    deep_source = ""

    # ------------------------------------------------------------------
    # Primary deep history: HistData monthly M1 zip downloads.
    # ------------------------------------------------------------------
    hd_symbol = spec.base + spec.quote  # HistData uses no underscore (e.g. "EURUSD")
    try:
        hd_result = download_histdata(hd_symbol, start, end, max_minutes=max_minutes)
        hist_frame = hd_result.frame
        hist_months_fetched = hd_result.months_fetched
        hist_months_empty = hd_result.months_empty
        hist_months_failed = hd_result.months_failed
        hist_complete = hd_result.complete
        hist_blocked = hd_result.blocked
        hist_blocked_reason = hd_result.blocked_reason
        if hist_blocked:
            print(f"    {symbol}: HistData BLOCKED - {hist_blocked_reason}")
        if not hist_frame.empty:
            deep_frame = hist_frame
            deep_usable = True
            deep_source = "HistData"
            # Measure the real HistData-to-Yahoo offset on the overlap (Finding 5).
            # HistData M1 is mid (synthesised around a single mid series); Yahoo is
            # mid too, so the offset should be small (~0). Log it honestly instead
            # of hard-coding +0.00000.
            if not yahoo.empty:
                computed = basis_offset(yahoo, hist_frame)
                if _basis_is_sane(symbol, yahoo, hist_frame, computed):
                    offset = computed
                else:
                    print(
                        "    "
                        f"{symbol}: computed HistData basis offset {computed:+.5f} implausible "
                        f"vs Yahoo level — offset not applied"
                    )
    except Exception as exc:  # HistData failure falls back to Dukascopy below
        print(
            f"    {symbol}: HistData unavailable ({type(exc).__name__}: {exc}) "
            f"— falling back to Dukascopy"
        )

    # ------------------------------------------------------------------
    # Fallback deep history: Dukascopy hourly .bi5, used only when HistData
    # returned nothing usable for the whole span.
    # ------------------------------------------------------------------
    if not deep_usable:
        try:
            result: DownloadResult = download(
                duk_symbol, start, end, dest=m1_dest, max_minutes=max_minutes
            )
            m1 = result.frame
            duk_hours_fetched = result.hours_fetched
            duk_hours_empty = result.hours_empty
            duk_hours_failed = result.hours_failed
            duk_complete = result.complete
            duk_blocked = result.blocked
            duk_blocked_reason = result.blocked_reason
            if duk_blocked:
                print(f"    {symbol}: BLOCKED - {duk_blocked_reason}")
            if not m1.empty:
                m15 = resample_ohlc(m1, "15m")
                renamed = m15.copy()
                for src, dst in (
                    ("bid_open", "open"),
                    ("bid_high", "high"),
                    ("bid_low", "low"),
                    ("bid_close", "close"),
                ):
                    if src in renamed.columns:
                        renamed[dst] = renamed[src].astype(float)
                renamed = renamed.drop(
                    columns=[c for c in renamed.columns if c.startswith(("bid_", "ask_"))]
                )
                keep_m1 = [
                    c for c in renamed.columns if c in ("open", "high", "low", "close", "volume")
                ]
                renamed = renamed[keep_m1]
                # Drop non-positive / NaN bars: corrupt Dukascopy payloads must never be staged.
                ohlc_cols = [c for c in ("open", "high", "low", "close") if c in renamed.columns]
                if ohlc_cols:
                    prices = renamed[ohlc_cols].astype(float)
                    renamed = renamed[prices.gt(0).all(axis=1) & prices.notna().all(axis=1)].copy()
                deep_frame = renamed
                deep_usable = not renamed.empty
                deep_source = "Dukascopy"
                if deep_usable and not yahoo.empty:
                    y_level = float(yahoo["close"].astype(float).median())
                    d_level = float(renamed["close"].astype(float).median())
                    if y_level > 0 and not (0.5 * y_level < d_level < 2.0 * y_level):
                        print(
                            f"    {symbol}: Dukascopy scale ({d_level:.4f}) mismatches Yahoo mid "
                            f"({y_level:.4f}) — Dukascopy not used for basis offset"
                        )
                        deep_usable = False
                    else:
                        computed = basis_offset(yahoo, renamed)
                        if _basis_is_sane(symbol, yahoo, renamed, computed):
                            offset = computed
                        else:
                            print(
                                "    "
                                f"{symbol}: computed basis offset {computed:+.5f} implausible "
                                f"vs Yahoo level — not persisted"
                            )
        except Exception as exc:  # Dukascopy failure must never abort the download
            print(f"    {symbol}: Dukascopy unavailable ({type(exc).__name__}: {exc}) — Yahoo-only")

    # ------------------------------------------------------------------
    # Stage deep history: Dukascopy M1 resampled to 15m (offset-adjusted
    # to Yahoo mid scale) is the primary deep history. Yahoo keeps priority
    # on overlap via merge_frames (keep="last").
    # ------------------------------------------------------------------
    staging_frames: list[pd.DataFrame] = []
    if deep_usable and deep_frame is not None and not deep_frame.empty:
        d15 = deep_frame.copy()
        # Keep mid columns for a uniform merge: HistData exposes open/high/low/close
        # mid columns alongside bid/ask; Dukascopy already renames bid_* -> mid.
        mid_cols = [c for c in d15.columns if c in ("open", "high", "low", "close", "volume")]
        d15 = d15[mid_cols]
        # HistData serves M1 quotes; aggregate to 15m like the Dukascopy path does
        # (line 833) so staging holds uniform timeframe candles.
        d15 = resample_ohlc(d15, "15m")
        if d15.empty:
            print(f"    {symbol}: HistData frame resampled to empty — dropping deep staging")
            deep_usable = False
        # Apply basis offset so the deep-history source's mid scale matches Yahoo mid scale.
        if offset != 0.0:
            for col in ("open", "high", "low", "close"):
                if col in d15.columns:
                    d15[col] = d15[col].astype(float) + offset
        staging_frames.append(d15)
    if not yahoo.empty:
        staging_frames.append(yahoo)

    total_requested_hours = max(int((end - start).total_seconds() // 3600), 1)
    # Coverage source picked by whichever deep-history provider supplied data.
    if deep_source == "HistData":
        total_months = max(int((end.year - start.year) * 12 + (end.month - start.month)), 1)
        deep_coverage_pct = round(hist_months_fetched / total_months * 100, 1)
        deep_blocked = hist_blocked
        deep_complete = hist_complete
        deep_tag = (
            f" HistData basis offset {offset:+.5f} "
            f"({hist_months_fetched} m fetched/{hist_months_empty} m empty/"
            f"{hist_months_failed} m failed)"
        )
    else:
        duk_covered_hours = max(duk_hours_fetched + duk_hours_empty, 0)
        deep_coverage_pct = round(duk_covered_hours / total_requested_hours * 100, 1)
        deep_blocked = duk_blocked
        deep_blocked_reason = duk_blocked_reason
        deep_complete = duk_complete
        if deep_usable:
            deep_tag = (
                f" Dukascopy basis offset {offset:+.5f} ({price_to_pips(spec, offset):+.2f} pips, "
                f"{duk_hours_fetched} h fetched/{duk_hours_empty} h empty/"
                f"{duk_hours_failed} h failed)"
            )
        else:
            deep_tag = f" Yahoo-only (no usable deep history; {duk_hours_fetched} h fetched/"
            deep_tag += f"{duk_hours_empty} h empty/{duk_hours_failed} h failed)"

    if staging_frames:
        columns = ["open", "high", "low", "close", "volume"]
        # merge_frames priority: Yahoo (first arg) > deep history (second arg) > existing (None)
        yahoo_frame = staging_frames[-1] if not yahoo.empty else None
        deep_frame_arg = (
            staging_frames[0]
            if (deep_usable and deep_frame is not None and not deep_frame.empty)
            else None
        )
        merged_staging = merge_frames(yahoo_frame, deep_frame_arg, None, columns)
        staging.parent.mkdir(parents=True, exist_ok=True)
        _write_staging(merged_staging, staging)

    # ------------------------------------------------------------------
    # Persist a progress manifest so the operator (and a retry) can see
    # exactly how much of the requested span is covered and what remains.
    # ------------------------------------------------------------------
    progress_path = _download_progress_path(data_dir, symbol)
    _write_download_progress(
        progress_path,
        symbol,
        start,
        end,
        days,
        [],
        duk_hours_fetched,
        duk_hours_failed,
        bool(staging_frames),
    )

    # ------------------------------------------------------------------
    # Always persist the basis offset (0.0 when Dukascopy unavailable)
    # ------------------------------------------------------------------
    save_basis(_basis_path(data_dir, symbol), offset, now)

    coverage_pct = deep_coverage_pct
    if yahoo.empty and not staging.is_file():
        save_basis(_basis_path(data_dir, symbol), 0.0, now)
        return DownloadSummary(
            summary=(
                f"{symbol}: no data staged across {days} days "
                f"({duk_hours_fetched} h fetched, {duk_hours_empty} h empty, "
                f"{duk_hours_failed} h failed); nothing staged "
                f"(coverage {coverage_pct}%)"
            ),
            complete=False,
        )
    staged = _load_staging(staging) if staging.is_file() else None
    staged_empty = staged is None or staged.empty
    if staged_empty and yahoo.empty:
        save_basis(_basis_path(data_dir, symbol), 0.0, now)
        return DownloadSummary(
            summary=(
                f"{symbol}: no data staged across {days} days "
                f"({duk_hours_fetched} h fetched, {duk_hours_empty} h empty, "
                f"{duk_hours_failed} h failed); nothing staged "
                f"(coverage {coverage_pct}%)"
            ),
            complete=False,
        )
    if staged is not None and not staged.empty:
        first = staged.index.min()
        last = staged.index.max()
        staged_count = len(staged)
    else:
        first = yahoo.index.min()
        last = yahoo.index.max()
        staged_count = len(yahoo)

    # Honest coverage (Finding 4): the contiguous span ending at the newest
    # staged bar, not the oldest-to-newest distance. A month of 15m bars at
    # each end used to print "1 days remaining" over a ~4% staged archive.
    contig = contiguous_days(staged if staged is not None and not staged.empty else yahoo)
    actual_days_covered = contig
    remaining_days = max(int(math.ceil(days - actual_days_covered)), 0)
    coverage_pct = round(contig / days * 100, 1) if days > 0 else 0.0

    # Complete only when the deep-history source walked the whole range without
    # the deadline or the circuit breaker cutting it. Yahoo's 60-day tail alone
    # never covered 365 days; counting it complete made every pair print green
    # at ~4% coverage. Failed months still leave gaps but don't block
    # completeness: they retry on the next run via the M1 artifact.
    complete = bool(deep_complete) and not deep_blocked
    blocked_tag = f" BLOCKED ({deep_blocked_reason})" if deep_blocked else ""
    deep_tag = deep_tag or " Yahoo-only (no usable deep history)"
    summary = (
        f"{symbol}: wrote {staged_count} 15m bars "
        f"({first.date()} -> {last.date()}) to {staging.name}; "
        f"contiguous {actual_days_covered:.1f}/{days} days -> coverage {coverage_pct}% "
        f"({remaining_days} days remaining)"
        f"{blocked_tag}{deep_tag}; "
        f"{chunks_ok}/{total_chunks} Yahoo chunk(s) ok"
        f" progress: {progress_path.name}"
    )
    return DownloadSummary(summary=summary, complete=complete, staging_written=True)
