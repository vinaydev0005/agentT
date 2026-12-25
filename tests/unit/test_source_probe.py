"""Phase 0 probe: measure what candidate deep-history sources actually return.

The Phase 3 choice between Dukascopy, HistData and Twelve Data must rest on
observed responses, not documented promises. These tests pin the probe's
sampling plan (60 hours across 12 months per symbol, open AND closed), its
classification of every response kind, and the report text the workflow shows.
Every test injects fakes; no probe here touches the network.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from tradingagent.adapters.data.dukascopy_downloader import HourResult
from tradingagent.adapters.data.source_probe import (
    HistDataProbe,
    YahooProbe,
    build_report,
    probe_dukascopy,
    probe_histdata,
    probe_twelvedata,
    probe_yahoo,
    sample_hours,
)
from tradingagent.domain.errors import DataUnavailableError

PROBE_NOW = datetime(2026, 12, 24, tzinfo=UTC)


# ---------------- sampling plan ----------------


def test_sample_hours_gives_60_hours_across_12_months() -> None:
    hours = sample_hours(PROBE_NOW)
    assert len(hours) == 60
    months = {(h.year, h.month) for h in hours}
    assert len(months) == 12
    # The trailing 12 months including the present one: the 365-day deep
    # window ends at `now`, so its newest weeks are inside the current month
    # and must be probed too.
    assert min(months) == (2026, 1)
    assert max(months) == (2026, 12)
    for h in hours:
        assert h.tzinfo is not None


def test_sample_hours_includes_weekly_closures_every_month() -> None:
    """Two closed-market samples per month (Saturday 12:00, Sunday 10:00 UTC).

    The probe must see what the feed serves outside trading hours, otherwise a
    source that only ever answers for open hours would look perfect.
    """
    hours = sample_hours(PROBE_NOW)
    weekend = [h for h in hours if h.weekday() >= 5]
    assert len(weekend) == 24  # 2 months x 12
    assert {h.hour for h in weekend} == {10, 12}
    weekday = [h for h in hours if h.weekday() < 5]
    assert len(weekday) == 36


# ---------------- Dukascopy classification ----------------


def _real_bi5() -> bytes:
    """One valid .bi5 hour: LZMA of a single 20-byte tick record (>3I2f)."""
    import lzma
    import struct

    return lzma.compress(struct.pack(">3I2f", 1, 110_000, 109_900, 1.0, 1.0))


def _duka(symbols: list[str], fetch, **kwargs) -> list:
    kwargs.setdefault("pause_seconds", 0.0)
    return probe_dukascopy(symbols, PROBE_NOW, fetch=fetch, **kwargs)


def test_dukascopy_probe_skips_closed_samples_without_fetching() -> None:
    """Closed-market samples are classified by the calendar, never fetched."""
    requested: list[datetime] = []

    def fetch(symbol: str, dt: datetime) -> HourResult:
        requested.append(dt)
        return HourResult(data=None, failed=False)

    (result,) = _duka(["EURUSD"], fetch)
    assert len(requested) == 36  # 3 open samples x 12 months; weekends skipped
    assert result.closed == 24
    assert result.empty == 36
    assert result.fetched == 0
    assert result.open_hours == 36
    assert result.success_share == 0.0


def test_dukascopy_probe_counts_fetched_and_failed_hours() -> None:
    payload = _real_bi5()

    def fetch(symbol: str, dt: datetime) -> HourResult:
        if dt.hour == 13:  # fail every 13:00 open sample (12 months x 1)
            return HourResult(data=None, failed=True)
        return HourResult(data=payload, failed=False)

    (result,) = _duka(["EURUSD"], fetch)
    assert result.fetched == 24  # 3 open x 12 months minus 12 13:00 samples
    assert result.failed == 12
    assert result.success_share == pytest.approx(24 / 36)
    assert result.median_bytes > 0


def test_dukascopy_probe_counts_undecodable_payloads_as_corrupt() -> None:
    """Bytes that are not LZMA must show up as corrupt, never as fetched."""

    def fetch(symbol: str, dt: datetime) -> HourResult:
        return HourResult(data=b"not-lzma-payload", failed=False)

    (result,) = _duka(["EURUSD"], fetch)
    assert result.corrupt == 36
    assert result.fetched == 0


def test_dukascopy_probe_every_symbol_is_probed_with_the_same_plan() -> None:
    symbols_seen: list[str] = []

    def fetch(symbol: str, dt: datetime) -> HourResult:
        symbols_seen.append(symbol)
        return HourResult(data=None, failed=False)

    results = _duka(["EURUSD", "USDJPY"], fetch)
    assert [r.symbol for r in results] == ["EURUSD", "USDJPY"]
    assert set(symbols_seen) == {"EURUSD", "USDJPY"}


def test_dukascopy_probe_budget_is_not_shared_across_symbols() -> None:
    """Each symbol must get its own fair slice of the global budget.

    Before the fix, ``started`` was taken once at function entry, so EURUSD's
    retries consumed the whole budget and tail symbols (NZDJPY / USDSEK) were
    starved to 0 attempts. Each symbol now gets ``max_seconds / len(symbols)``
    and total wall-clock never exceeds ``max_seconds`` (global deadline).
    """
    payload = _real_bi5()
    attempts: dict[str, int] = {}
    clock = {"t": 0.0}

    def fetch(symbol: str, dt: datetime) -> HourResult:
        attempts[symbol] = attempts.get(symbol, 0) + 1
        return HourResult(data=payload, failed=False)

    def clock_fn() -> float:
        # ~1s per clock read: negligible per-call overhead, so the per-symbol
        # slice (not clock-call overhead) is what bounds each symbol.
        clock["t"] += 1.0
        return clock["t"]

    results = _duka(
        ["EURUSD", "USDJPY"], fetch, clock=clock_fn, pause_seconds=0.0, max_seconds=30.0
    )

    # max_seconds=30 split evenly -> 15s slice per symbol. Each symbol must
    # land at least one fetch before its slice ends.
    assert attempts.get("EURUSD", 0) > 0
    assert attempts.get("USDJPY", 0) > 0, "USDJPY starved: budget shared across symbols"
    assert [r.symbol for r in results] == ["EURUSD", "USDJPY"]


def test_dukascopy_probe_respects_a_deadline() -> None:
    """A probe must not grind on forever when the feed hangs; it reports early."""
    payload = _real_bi5()
    ticks = {"n": 0}
    clock = {"t": 0.0}

    def fetch(symbol: str, dt: datetime) -> HourResult:
        ticks["n"] += 1
        return HourResult(data=payload, failed=False)

    def clock_fn() -> float:
        clock["t"] += 100.0
        return clock["t"]

    (result,) = _duka(["EURUSD"], fetch, clock=clock_fn, max_seconds=1000.0)
    assert ticks["n"] < 15  # stopped long before the 36 open hours
    assert result.fetched > 0
    assert result.fetched < 36


# ---------------- HistData ----------------


def test_histdata_probe_reports_catalog_reachability() -> None:
    def get(url, headers):
        assert "histdata.com" in url
        return 200, "<html>EURUSD-2024-06 EURUSD-2024-07</html>"

    result = probe_histdata(get=get)
    assert result.reachable is True
    assert result.catalog_status == 200
    assert result.pair_links_found == 2


def test_histdata_probe_reports_an_unreachable_catalog() -> None:
    result = probe_histdata(get=lambda url, headers: (503, ""))
    assert result.reachable is False
    assert result.catalog_status == 503


# ---------------- Twelve Data ----------------


def test_twelvedata_probe_is_skipped_without_a_key() -> None:
    result = probe_twelvedata(get=lambda url, headers: (200, "{}"), api_key="")
    assert result.skipped is True


def test_twelvedata_probe_records_the_answer() -> None:
    def get(url, headers):
        # key in the Authorization header, never in the URL (same as the provider)
        assert "api_key=" not in url and "apikey" not in url
        assert headers["Authorization"] == "apikey k"
        return 200, json.dumps({"status": "ok", "values": [{"x": i} for i in range(10)]})

    result = probe_twelvedata(get=get, api_key="k", now=PROBE_NOW)
    assert result.skipped is False
    assert result.status == "ok"


def test_twelvedata_probe_records_an_error_message() -> None:
    def get(url, headers):
        return 429, json.dumps({"code": 429, "message": "limit reached"})

    result = probe_twelvedata(get=get, api_key="k", now=PROBE_NOW)
    assert result.status == "error"
    assert "limit reached" in result.detail


# ---------------- Yahoo ----------------


def test_yahoo_probe_measures_both_the_recent_window_and_a_deep_window() -> None:
    def fetch(symbol, timeframe="15m", days=60, get=None, symbol_map=None, end=None, start=None):
        if start is None:
            return pd.DataFrame(
                {"close": [1.0] * 5},
                index=pd.date_range("2026-11-02", periods=5, freq="15min", tz="UTC"),
            )
        raise DataUnavailableError("Yahoo returned HTTP 422")

    result = probe_yahoo(fetch=fetch, now=PROBE_NOW)
    assert result.recent_bars == 5
    assert result.recent_ok is True
    assert result.deep_ok is False
    assert "422" in result.deep_detail


def test_yahoo_probe_also_reports_when_the_deep_window_works() -> None:
    def fetch(symbol, timeframe="15m", days=60, get=None, symbol_map=None, end=None, start=None):
        return pd.DataFrame(
            {"close": [1.0] * 700},
            index=pd.date_range("2026-06-01", periods=700, freq="15min", tz="UTC"),
        )

    result = probe_yahoo(fetch=fetch, now=PROBE_NOW)
    assert result.deep_ok is True
    assert result.deep_bars == 700


def test_yahoo_probe_delivers_raw_dataclass() -> None:
    assert YahooProbe(
        recent_bars=0, recent_ok=False, deep_bars=0, deep_ok=False, deep_detail=""
    ) == YahooProbe(recent_bars=0, recent_ok=False, deep_bars=0, deep_ok=False, deep_detail="")


# ---------------- report ----------------


def test_build_report_lists_each_source_and_judges_it() -> None:
    payload = _real_bi5()
    duka = list(
        probe_dukascopy(
            ["EURUSD"],
            PROBE_NOW,
            fetch=lambda s, dt: HourResult(data=payload, failed=False),
            pause_seconds=0.0,
        )
    )
    report = build_report(
        duka=duka,
        histdata=HistDataProbe(
            reachable=True, catalog_status=200, pair_links_found=4, detail="HTTP 200"
        ),
        twelvedata=probe_twelvedata(get=lambda u, h: (200, "{}"), api_key="", now=PROBE_NOW),
        yahoo=YahooProbe(
            recent_bars=1824,
            recent_ok=True,
            deep_bars=0,
            deep_ok=False,
            deep_detail="Yahoo returned HTTP 422",
        ),
    )
    assert "EURUSD" in report
    assert "HistData" in report
    assert "Twelve" in report
    assert "Yahoo" in report
    # The decision threshold must be written into the report itself.
    assert "95%" in report


# ---------------- CLI ----------------


def test_cli_probe_sources_prints_and_writes_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    import tradingagent.cli as cli
    from tradingagent.adapters.data.source_probe import DukascopyProbe

    monkeypatch.setattr(
        "tradingagent.config.loader.load_config",
        lambda config_dir: SimpleNamespace(
            symbols=SimpleNamespace(forex=SimpleNamespace(symbols=["EUR_USD"]))
        ),
    )

    def fake_duka(symbols, now, fetch=None, pause_seconds=0.0, **kwargs):
        return [
            DukascopyProbe(
                symbol=symbols[0],
                fetched=34,
                empty=2,
                closed=24,
                failed=0,
                corrupt=0,
                median_bytes=5124,
            )
        ]

    monkeypatch.setattr("tradingagent.adapters.data.source_probe.probe_dukascopy", fake_duka)
    monkeypatch.setattr(
        "tradingagent.adapters.data.source_probe.probe_histdata",
        lambda **kwargs: HistDataProbe(
            reachable=True, catalog_status=200, pair_links_found=1, detail="HTTP 200"
        ),
    )
    monkeypatch.setattr(
        "tradingagent.adapters.data.source_probe.probe_twelvedata",
        lambda **kwargs: SimpleNamespace(skipped=True, status="skipped", detail="no key"),
    )
    monkeypatch.setattr(
        "tradingagent.adapters.data.source_probe.probe_yahoo",
        lambda **kwargs: YahooProbe(
            recent_bars=1824,
            recent_ok=True,
            deep_bars=0,
            deep_ok=False,
            deep_detail="Yahoo returned HTTP 422",
        ),
    )

    args = argparse.Namespace(config_dir="config", db=str(tmp_path / "agent.db"))
    rc = cli._cmd_probe_sources(args)
    out = capsys.readouterr().out
    assert rc == 0
    assert "EUR_USD" in out or "EURUSD" in out
    artifact = tmp_path / "probe-sources.txt"
    assert artifact.is_file()
    assert "Yahoo" in artifact.read_text(encoding="utf-8")
