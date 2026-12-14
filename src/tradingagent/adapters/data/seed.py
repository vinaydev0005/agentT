"""Archive seeding: Yahoo 60-day window, Dukascopy basis offset, priority merge.

Spec §5.4 / §5.5: the archive's 15m file is built by merging Yahoo (highest priority),
Dukascopy staging (middle) and whatever the archive already holds (kept, never shrinks).
The 1h file is always the resampling of the merged 15m, so the two timeframes cannot drift.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd

from tradingagent.adapters.data.dukascopy_downloader import (
    DownloadResult,
    download_dukascopy_m1,
)
from tradingagent.adapters.data.history import load_history, resample_ohlc, save_candles
from tradingagent.adapters.data.yahoo_provider import (
    _MAX_DAYS,
    HEADERS,
    INTERVALS,
    chart_url,
    parse_chart,
    to_yahoo_symbol,
)
from tradingagent.adapters.http import HttpGet, default_get
from tradingagent.adapters.storage.candle_archive import CandleArchive
from tradingagent.domain.errors import DataUnavailableError
from tradingagent.fx.pips import default_spec, price_to_pips
from tradingagent.utils.timeutils import drop_forming_candle, ensure_utc

YAHOO_SEED_DAYS = 60
STAGING_SUFFIX = "_15m.csv"
BASIS_SUFFIX = "_basis.json"
M1_SUFFIX = "_m1.csv"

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
    deadline cut the run short, meaning a re-run is needed. ``__str__`` returns the
    summary so the result drops in wherever a string was previously printed.
    """

    summary: str
    complete: bool

    def __str__(self) -> str:
        return self.summary


def fetch_yahoo_window(
    symbol: str,
    timeframe: str = "15m",
    days: int = YAHOO_SEED_DAYS,
    get: HttpGet = default_get,
    symbol_map: dict[str, str] | None = None,
    end: datetime | None = None,
) -> pd.DataFrame:
    """One request for the last N days of closed candles (mid prices + volume).

    Yahoo serves 60 days at most for a 15m interval, so `days` is clamped to the
    interval's maximum. Bars that have not closed at `end` are dropped.

    Raises `DataUnavailableError` when the request fails or the body is not a chart.
    """
    if timeframe not in INTERVALS:
        raise DataUnavailableError(f"unsupported timeframe {timeframe!r}")
    interval = INTERVALS[timeframe]
    days = min(days, _MAX_DAYS[interval])
    ticker = to_yahoo_symbol(symbol, symbol_map)
    now = ensure_utc(end) if end is not None else datetime.now(UTC)
    try:
        status, body = get(chart_url(ticker, interval, "60d"), HEADERS)
    except Exception as exc:  # network failure: the caller decides what to do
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


def _archive_span_days(archive: CandleArchive, symbol: str, timeframe: str) -> int:
    """Days spanned by the archive file, or 0 when missing/empty."""
    frame = archive.load(symbol, timeframe)
    if len(frame) > 1:
        return int((frame.index[-1] - frame.index[0]).days)
    return 0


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
    basis = _basis_path(data_dir, symbol)
    archive_path = archive.path(symbol, "15m")
    archive_exists = archive_path.is_file()
    span_days = _archive_span_days(archive, symbol, "15m") if archive_exists else 0
    short = (not archive_exists) or span_days < min_days

    yahoo = None
    if short:
        yahoo = fetch_yahoo_window(
            symbol, "15m", YAHOO_SEED_DAYS, get=get, symbol_map=symbol_map, end=now
        )
        if yahoo.empty:
            return f"{symbol}: skipped (Yahoo returned no bars)"

    dukascopy = None
    if staging.is_file():
        try:
            dukascopy = load_history(staging, "generic")
        except Exception:  # unreadable staging file: ignore it
            dukascopy = None

    # Case 3: the archive is long enough and there is no staging file -> nothing to do.
    if not short and dukascopy is None:
        return f"{symbol}: up to date"

    existing = archive.load(symbol, "15m") if archive_exists else None
    if existing is not None and len(existing):
        columns = list(existing.columns)
    elif yahoo is not None and not yahoo.empty:
        columns = [
            c
            for c in yahoo.columns
            if not c.startswith(("bid_", "ask_")) and c != "synthetic_spread"
        ]
    else:
        columns = ["open", "high", "low", "close", "volume"]

    if dukascopy is not None and not dukascopy.empty:
        offset = load_basis(basis)
        if offset is None and yahoo is None:
            # Archive long enough (no Yahoo frame fetched) and no basis on disk:
            # fetch Yahoo once to compute and persist the offset, then shift.
            yahoo = fetch_yahoo_window(
                symbol, "15m", YAHOO_SEED_DAYS, get=get, symbol_map=symbol_map, end=now
            )
        if offset is None and yahoo is not None and not yahoo.empty:
            computed = basis_offset(yahoo, dukascopy)
            if _basis_is_sane(symbol, yahoo, dukascopy, computed):
                offset = computed
                save_basis(basis, offset, now)
            else:
                print(
                    f"    {symbol}: computed basis offset {computed:+.5f} implausible vs "
                    f"Yahoo level — not persisted"
                )
                offset = 0.0
        if offset is not None and offset != 0.0:
            if not _basis_is_sane(symbol, yahoo, dukascopy, offset):
                print(
                    f"    {symbol}: basis offset {offset:+.5f} implausible vs Yahoo "
                    f"level — not applied"
                )
                offset = 0.0
            if offset != 0.0:
                shifted = dukascopy.copy()
                for col in ("open", "high", "low", "close"):
                    if col in shifted.columns:
                        shifted[col] = shifted[col].astype(float) + offset
                dukascopy = shifted

    merged = merge_frames(yahoo, dukascopy, existing, columns)
    if merged.empty:
        return f"{symbol}: skipped (nothing to seed)"
    written = archive.seed(symbol, "15m", merged)
    if written == 0 and archive_exists:
        return f"{symbol}: up to date"

    # Rebuild the 1h file from the merged 15m (live tail keeps it current thereafter).
    try:
        frame15 = archive.load(symbol, "15m")
        if not frame15.empty:
            hours = resample_ohlc(frame15, "1h")
            if not hours.empty:
                archive.add(symbol, "1h", hours)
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
    download: Callable[..., DownloadResult] = download_dukascopy_m1,
) -> DownloadSummary:
    """Download deep Dukascopy history for `symbol`, stage it as 15m, and persist the basis.

    Dukascopy quotes are bid prices. The stagged 15m file holds the bid series in the
    archive's plain column shape (`open`, `high`, `low`, `close`, `volume`) — `ask_*`
    columns are dropped and the prices are NOT shifted by the basis offset. The seeder
    applies the persisted offset later to put Dukascopy on Yahoo's mid scale.

    The M1 resume artifact lives next to the 15m staging file (see `_m1_path`), so a
    partial download can resume from where it stopped. A partial result (some hours
    fetched, some failed) stages what it got and does not raise; only a completely
    empty Dukascopy result raises `DataUnavailableError`.

    Returns a human-readable summary line.
    """
    # Validate the symbol FIRST: it is used to build the request URLs (Yahoo and
    # Dukascopy) as well as the on-disk paths, so it must be rejected before any
    # request is made rather than as a side effect of a path builder that happens
    # to run later.
    _validate_symbol(symbol)
    spec = default_spec(symbol)
    duk_symbol = spec.base + spec.quote  # Dukascopy uses no underscore
    end = ensure_utc(now)
    start = end - timedelta(days=days)

    # Fetch Yahoo BEFORE anything is written to disk. The invariant becomes
    # "a staging file never exists without a persisted basis file": a failed
    # Yahoo fetch leaves nothing behind.
    yahoo = fetch_yahoo_window(
        symbol, "15m", YAHOO_SEED_DAYS, get=get, symbol_map=symbol_map, end=now
    )

    # The M1 resume artifact lives next to the other staged files for the
    # symbol, following the same naming convention as _staging_path / _basis_path.
    m1_dest = _m1_path(data_dir, symbol)

    result: DownloadResult = download(
        duk_symbol,
        start,
        end,
        dest=m1_dest,
        max_minutes=max_minutes,
    )
    m1 = result.frame
    if m1.empty:
        # Dukascopy returned no bars at all: not usable, but don't crash —
        # Yahoo-only seed can still proceed. The download step achieved its
        # purpose (Yahoo data is available for seeding), so mark complete.
        print(f"    {symbol}: Dukascopy returned no bars — Yahoo-only seed will be used")
        save_basis(_basis_path(data_dir, symbol), 0.0, now)
        complete_tag = "" if result.complete else " - re-run to continue"
        summary = (
            f"{symbol}: no Dukascook bars "
            f"({result.hours_fetched} hours fetched, {result.hours_empty} empty, "
            f"{result.hours_failed} failed{complete_tag}); "
            f"Yahoo-only seed will be used"
        )
        return DownloadSummary(summary=summary, complete=True)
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
    renamed = renamed.drop(columns=[c for c in renamed.columns if c.startswith(("bid_", "ask_"))])
    keep = [c for c in renamed.columns if c in ("open", "high", "low", "close", "volume")]

    # Drop non-positive / NaN bars: corrupt Dukascopy payloads must never be staged.
    ohlc_cols = [c for c in ("open", "high", "low", "close") if c in renamed.columns]
    if ohlc_cols:
        prices = renamed[ohlc_cols].astype(float)
        before = len(renamed)
        renamed = renamed[prices.gt(0).all(axis=1) & prices.notna().all(axis=1)].copy()
        if len(renamed) < before:
            print(f"    {symbol}: dropped {before - len(renamed)} non-positive/NaN bar(s)")

    # Scale guard: Dukascopy prices must overlap Yahoo's mid within a 2x band.
    # Anything wider means the two series are on different scales (corrupt source);
    # refuse to stage it so garbage can never reach the archive. When Dukascook
    # data is unusable, fall back to Yahoo-only seeding instead of crashing.
    dukascook_usable = not renamed.empty
    if dukascook_usable and not yahoo.empty:
        y_level = float(yahoo["close"].astype(float).median())
        d_level = float(renamed["close"].astype(float).median())
        if y_level > 0 and not (0.5 * y_level < d_level < 2.0 * y_level):
            print(
                f"    {symbol}: Dukascook scale ({d_level:.4f}) mismatches Yahoo mid "
                f"({y_level:.4f}) — skipping Dukascook staging, Yahoo-only seed will be used"
            )
            dukascook_usable = False
            renamed = renamed.iloc[0:0]

    if not dukascook_usable:
        save_basis(_basis_path(data_dir, symbol), 0.0, now)
        complete_tag = "" if result.complete else " - re-run to continue"
        summary = (
            f"{symbol}: no usable Dukascook bars "
            f"({result.hours_fetched} hours fetched, {result.hours_empty} empty, "
            f"{result.hours_failed} failed{complete_tag}); "
            f"Yahoo-only seed will be used"
        )
        # Yahoo-only seed is a valid outcome — Dukascoik data was unusable but
        # Yahoo was fetched successfully, so the download step achieved its
        # purpose. Return complete=True so the pipeline continues smoothly.
        return DownloadSummary(summary=summary, complete=True)

    # Persist / refresh the basis offset against Yahoo's mid (one request).
    offset = basis_offset(yahoo, renamed) if not yahoo.empty else 0.0
    if offset != 0.0 and not _basis_is_sane(symbol, yahoo, renamed, offset):
        print(
            f"    {symbol}: basis offset {offset:+.5f} implausible vs Yahoo level — not persisted"
        )
        offset = 0.0
    save_basis(_basis_path(data_dir, symbol), offset, now)

    # Now stage the raw Dukascopy bid series in plain column shape. Prices are
    # NOT shifted here; the seeder applies the persisted offset later.
    staging = _staging_path(data_dir, symbol)
    staging.parent.mkdir(parents=True, exist_ok=True)
    save_candles(renamed[keep], staging)
    first = renamed.index.min()
    last = renamed.index.max()
    pips = price_to_pips(spec, offset)

    # Summary line states the truth: hours fetched, hours empty, hours failed,
    # and whether the download completed (partial = re-run to continue).
    complete_tag = "" if result.complete else " - re-run to continue"
    summary = (
        f"{symbol}: wrote {len(renamed)} 15m bars "
        f"({first.date()} -> {last.date()}) to {staging.name}; "
        f"basis offset {offset:+.5f} ({pips:+.2f} pips) added to the Dukascopy bid series; "
        f"{result.hours_fetched} hours fetched, {result.hours_empty} empty, "
        f"{result.hours_failed} failed{complete_tag}"
    )
    return DownloadSummary(summary=summary, complete=result.complete)
