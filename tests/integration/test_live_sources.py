"""Real-time sources end to end: wiring, the live pipeline, analysis and the CLI."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from tests.integration.test_wiring import REAL_CONFIG, make_config
from tests.unit.live_fakes import failing_get, twelvedata_get, yahoo_get
from tests.unit.strategy_data import frame_from_closes, pullback_closes, uptrend_htf
from tradingagent import cli
from tradingagent.adapters.clock import FakeClock
from tradingagent.adapters.data.caching import CachingProvider
from tradingagent.adapters.data.fallback import FallbackProvider
from tradingagent.adapters.data.replay_provider import ReplayProvider
from tradingagent.adapters.data.spread import AssumedSpreadProvider
from tradingagent.config.loader import load_config
from tradingagent.config.schemas import MarketConfig
from tradingagent.domain.errors import ConfigError, DataUnavailableError
from tradingagent.engine.analysis import analyze_symbol
from tradingagent.engine.scheduler import run_once
from tradingagent.fx.calendar import FxCalendar
from tradingagent.pipeline.orchestrator import ActiveStrategy
from tradingagent.strategies.ema_adx import EmaAdx
from tradingagent.strategies.trend_pullback import TrendPullback
from tradingagent.wiring import build_data_provider, build_live, build_single_source

START = datetime(2024, 1, 8, tzinfo=UTC)
ENTRY = frame_from_closes(pullback_closes())
HTF = uptrend_htf()


def market(**kw) -> MarketConfig:
    return MarketConfig(enabled=True, symbols=["EUR_USD"], timeframes=["15m"], **kw)


# ---------------------------------------------------------------- wiring
def test_every_source_builds_with_its_own_requirements() -> None:
    clock = FakeClock(START)
    env = {"OANDA_API_KEY": "o", "TWELVEDATA_API_KEY": "t"}
    for name in ("oanda", "twelvedata", "yahoo"):
        assert build_single_source(name, market(), env, clock) is not None
    build_single_source("yahoo", market(), {}, clock)  # needs no key at all
    with pytest.raises(ConfigError, match="TWELVEDATA_API_KEY"):
        build_single_source("twelvedata", market(), {}, clock)
    with pytest.raises(ConfigError, match="OANDA_API_KEY"):
        build_single_source("oanda", market(), {}, clock)
    with pytest.raises(ConfigError, match="cannot run live"):
        build_single_source("replay", market(), env, clock)


def test_provider_chain_composition_and_validation() -> None:
    clock = FakeClock(START)
    single = build_data_provider(market(provider="yahoo"), {}, clock)
    assert isinstance(single, CachingProvider)
    chain = build_data_provider(
        market(provider="yahoo", fallback_providers=["twelvedata"]),
        {"TWELVEDATA_API_KEY": "k"},
        clock,
    )
    assert isinstance(chain._inner, FallbackProvider)  # type: ignore[attr-defined]
    with pytest.raises(ConfigError, match="listed twice"):
        build_data_provider(market(provider="yahoo", fallback_providers=["yahoo"]), {}, clock)
    # The primary source is required ...
    with pytest.raises(ConfigError, match="TWELVEDATA_API_KEY"):
        build_data_provider(market(provider="twelvedata"), {}, clock)
    # ... but a fallback whose key is absent is skipped: the keyed sources are optional
    # upgrades, so the agent runs with Yahoo alone.
    without_key = build_data_provider(
        market(provider="yahoo", fallback_providers=["twelvedata"]), {}, clock
    )
    assert isinstance(without_key._inner, AssumedSpreadProvider)  # type: ignore[attr-defined]


def test_budgets_are_persisted_next_to_the_database(tmp_path: Path) -> None:
    clock = FakeClock(START)
    provider = build_single_source(
        "twelvedata",
        market(),
        {"TWELVEDATA_API_KEY": "k"},
        clock,
        http_get=lambda url, headers: (500, "x"),
        state_dir=tmp_path,
        sleep=lambda s: None,
    )
    with pytest.raises(DataUnavailableError):
        provider.get_candles("EUR_USD", "15m", 5)
    assert (tmp_path / "twelvedata_budget.json").read_text().startswith("{")


# ------------------------------------------------ the live pipeline fed by a real-time source
def live_setup(tmp_path: Path, provider_name: str, get_factory, **market_extra):
    clock = FakeClock(START + timedelta(minutes=15 * 82 + 5))  # just after candle #81 closed
    cfg = make_config(tmp_path, provider=provider_name)
    config = load_config(cfg)
    config.symbols.forex.assumed_spread_pips = 1.0
    for k, v in market_extra.items():
        setattr(config.symbols.forex, k, v)
    config.strategies["trend_pullback"].sessions = []
    env = {"TWELVEDATA_API_KEY": "k", "OANDA_API_KEY": "o"}
    entry = frame_from_closes(pullback_closes())
    setup = build_live(
        config,
        cfg,
        env,
        db_path=tmp_path / "db" / "a.db",
        clock=clock,
        http_get=get_factory(entry, clock),
    )
    return setup, clock


def routed(entry_getter, htf_getter):
    def get(url, headers):
        return (
            htf_getter(url, headers)
            if "interval=60m" in url or "interval=1h" in url
            else entry_getter(url, headers)
        )

    return get


def yahoo_world(entry, clock):
    return routed(yahoo_get(entry, clock), yahoo_get(HTF, clock))


def twelve_world(entry, clock):
    return routed(twelvedata_get(entry, clock), twelvedata_get(HTF, clock))


@pytest.mark.parametrize(("name", "world"), [("yahoo", yahoo_world), ("twelvedata", twelve_world)])
def test_a_realtime_source_drives_the_whole_pipeline(tmp_path: Path, name, world) -> None:
    setup, clock = live_setup(tmp_path, name, world)
    assert setup.deps.calendar is not None
    run_once(setup.deps, setup.scheduler, clock.now())
    store = setup.deps.store
    assert store.count_events("CandleClosed") == 1  # type: ignore[attr-defined]
    assert store.count_events("DataRejected") == 0, "valid live data must pass the data gate"  # type: ignore[attr-defined]
    archive = setup.deps.archive.load("EUR_USD", "15m")  # type: ignore[union-attr]
    assert len(archive) >= 1 and "bid_close" not in archive.columns  # invented spreads not stored
    assert len(setup.deps.archive.load("EUR_USD", "1h")) >= 1  # type: ignore[union-attr]


def test_the_chain_survives_a_dead_primary_source(tmp_path: Path) -> None:
    def world(entry, clock):
        return lambda url, headers: (
            twelve_world(entry, clock)(url, headers) if "twelvedata" in url else (503, "down")
        )

    setup, clock = live_setup(tmp_path, "yahoo", world, fallback_providers=["twelvedata"])
    run_once(setup.deps, setup.scheduler, clock.now())
    store = setup.deps.store
    assert store.count_events("DataRejected") == 0 and store.count_events("ComponentError") == 0  # type: ignore[attr-defined]
    assert setup.deps.data._inner.last_source == "twelvedata"  # type: ignore[attr-defined]


def test_a_dead_source_is_reported_not_crashed_on(tmp_path: Path) -> None:
    setup, clock = live_setup(tmp_path, "yahoo", lambda e, c: failing_get(503))
    run_once(setup.deps, setup.scheduler, clock.now())
    assert setup.deps.store.count_events("ComponentError") == 1  # type: ignore[attr-defined]


# ---------------------------------------------------------------- analysis
def replay_world(clock: FakeClock):
    return ReplayProvider({("EUR_USD", "15m"): ENTRY, ("EUR_USD", "1h"): HTF}, clock)


def test_analysis_describes_market_data_indicators_and_strategies() -> None:
    at = START + timedelta(minutes=15 * 82)  # right after the RSI recovery candle
    clock = FakeClock(at)
    strategies = [ActiveStrategy(TrendPullback(), "shadow"), ActiveStrategy(EmaAdx(), "shadow")]
    result = analyze_symbol(replay_world(clock), clock, FxCalendar(), strategies, "EUR_USD", "15m")
    text = result.text
    assert "Market: OPEN" in text and "sessions:" in text
    assert "Data: 82 closed candles" in text and "newest closed" in text
    assert "Indicators: RSI14" in text and "ATR14" in text and "pips" in text
    assert "Strategy trend_pullback [shadow]: SIGNAL BUY" in text  # the crafted pullback fires
    assert "Strategy ema_adx [shadow]: no signal - " in text and "EMA20 is" in text
    assert result.ok


def test_analysis_explains_why_there_is_no_signal() -> None:
    clock = FakeClock(START + timedelta(minutes=15 * 70))
    text = analyze_symbol(
        replay_world(clock),
        clock,
        FxCalendar(),
        [ActiveStrategy(TrendPullback(), "shadow")],
        "EUR_USD",
        "15m",
    ).text
    assert "no signal - 1h up-trend; waiting for RSI14 to recover through 40" in text


def test_analysis_flags_stale_failed_and_closed_markets() -> None:
    frozen_feed = replay_world(FakeClock(START + timedelta(minutes=15 * 82)))  # stopped updating
    stale_clock = FakeClock(START + timedelta(minutes=15 * 82 + 90))  # ...90 minutes ago
    stale = analyze_symbol(frozen_feed, stale_clock, FxCalendar(), [], "EUR_USD", "15m")
    assert "STALE" in stale.text and not stale.ok

    class Down:
        def get_candles(self, *a, **k):
            raise DataUnavailableError("HTTP 503")

    failed = analyze_symbol(Down(), FakeClock(START), FxCalendar(), [], "EUR_USD", "15m")
    assert "Data: FAILED (HTTP 503)" in failed.text and not failed.ok
    saturday = FakeClock(datetime(2024, 1, 13, 12, 0, tzinfo=UTC))
    closed = analyze_symbol(
        ReplayProvider({("EUR_USD", "15m"): ENTRY, ("EUR_USD", "1h"): HTF}, saturday),
        saturday,
        FxCalendar(),
        [],
        "EUR_USD",
        "15m",
    )
    assert "Market: CLOSED" in closed.text and "STALE" not in closed.text  # no false alarm


# ---------------------------------------------------------------- CLI
def fresh_api(monkeypatch, getter_factory):
    """A fake API whose newest candle is 'now', whatever the real time is."""
    now = datetime.now(UTC)
    base = now.replace(minute=now.minute // 15 * 15, second=0, microsecond=0)
    entry_start = base - timedelta(minutes=15 * 400)
    entry = frame_from_closes([1.10 + 0.0001 * i for i in range(402)], start=entry_start)
    htf_start = base.replace(minute=0) - timedelta(hours=300)
    htf = frame_from_closes([1.0 + 0.0003 * i for i in range(302)], freq="1h", start=htf_start)
    clock = FakeClock(now)
    monkeypatch.setattr(
        cli, "_http_get", routed(getter_factory(entry, clock), getter_factory(htf, clock))
    )


def test_cli_datacheck_and_analyze(monkeypatch, tmp_path: Path, capsys) -> None:
    fresh_api(monkeypatch, yahoo_get)
    db = str(tmp_path / "d" / "a.db")
    assert cli.main(["datacheck", "--provider", "yahoo", "--db", db]) == 0
    out = capsys.readouterr().out
    assert (
        "EUR_USD 15m analysis" in out and "EUR_USD 1h analysis" in out and "DATA SOURCE OK" in out
    )
    assert cli.main(["analyze", "--provider", "yahoo", "--db", db]) == 0
    out = capsys.readouterr().out
    assert "Strategy trend_pullback" in out and "Strategy ema_adx" in out and "Indicators:" in out


def test_cli_datacheck_reports_a_failing_source(monkeypatch, tmp_path: Path, capsys) -> None:
    monkeypatch.setattr(cli, "_http_get", failing_get(503))
    assert cli.main(["datacheck", "--provider", "yahoo", "--db", str(tmp_path / "a.db")]) == 1
    out = capsys.readouterr().out
    assert "FAILED" in out and "HAS PROBLEMS" in out
    assert cli.main(["datacheck", "--provider", "twelvedata", "--db", str(tmp_path / "a.db")]) == 2
    assert "TWELVEDATA_API_KEY" in capsys.readouterr().out


def test_the_shipped_config_uses_a_keyless_realtime_source() -> None:
    config = load_config(REAL_CONFIG)
    forex = config.symbols.forex
    assert forex.provider == "yahoo" and "ema_adx" in config.strategies
    assert forex.fallback_providers == ["twelvedata", "oanda"]  # optional real-bid/ask upgrades
    assert len(forex.symbols) == 17
    assert pd  # imported for symmetry
