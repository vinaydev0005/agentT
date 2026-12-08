from pathlib import Path

import pytest

from tests.unit.test_adapters_http import fake_get
from tradingagent import cli
from tradingagent.adapters.clock import FakeClock
from tradingagent.adapters.notify.console import ConsoleNotifier
from tradingagent.adapters.notify.telegram import TelegramNotifier
from tradingagent.config.loader import load_config
from tradingagent.domain.errors import ConfigError
from tradingagent.engine.scheduler import run_once
from tradingagent.filters.fx_filters import HolidayFilter, NewsFilter, RolloverFilter
from tradingagent.learning.overrides import OverrideStore
from tradingagent.wiring import build_live, build_strategies

REAL_CONFIG = Path(__file__).resolve().parents[2] / "config"


def make_config(
    tmp_path: Path,
    *,
    provider="oanda",
    mode="signal_only",
    strategy_mode="shadow",
    enabled=True,
    params="",
    account_currency="USD",
    lot_step_units=1000,
) -> Path:
    d = tmp_path / "cfg"
    d.mkdir()
    risk = (REAL_CONFIG / "risk.yaml").read_text()
    risk = risk.replace("account_currency: USD", f"account_currency: {account_currency}")
    risk = risk.replace("lot_step_units: 1000", f"lot_step_units: {lot_step_units}")
    (d / "risk.yaml").write_text(risk)
    (d / "settings.yaml").write_text(f"mode: {mode}\n")
    symbols = (
        "forex:\n  enabled: true\n"
        f"  provider: {provider}\n  symbols: ['EUR_USD']\n  timeframes: ['15m']\n"
    )
    (d / "symbols.yaml").write_text(symbols)
    strategies = (
        "trend_pullback:\n"
        f"  enabled: {str(enabled).lower()}\n  mode: '{strategy_mode}'\n  version: '1.2.3'\n"
        f"  sessions: ['london']\n  params:\n    ema_trend: 50\n{params}"
    )
    (d / "strategies.yaml").write_text(strategies)
    return d


ENV = {"OANDA_API_KEY": "key", "HEALTHCHECK_URL": "https://hc.example/ping"}


def build(tmp_path: Path, cfg: Path, env=None, **kw):
    clock = FakeClock(
        __import__("datetime").datetime(2024, 1, 2, 10, 7, tzinfo=__import__("datetime").UTC)
    )
    return build_live(
        load_config(cfg),
        cfg,
        env if env is not None else ENV,
        db_path=tmp_path / "db" / "a.db",
        clock=clock,
        http_get=fake_get([], clock),
        **kw,
    ), clock


def test_builds_everything_from_config(tmp_path: Path) -> None:
    setup, _ = build(tmp_path, make_config(tmp_path))
    deps = setup.deps
    (active,) = deps.strategies
    assert active.mode == "shadow" and active.strategy.version == "1.2.3"
    assert active.strategy.sessions == ("london",) and active.strategy.ema_trend == 50  # type: ignore[attr-defined]
    kinds = {type(f) for f in deps.filters._filters}
    assert kinds == {RolloverFilter, HolidayFilter, NewsFilter}
    assert deps.calendar is not None and isinstance(deps.notify, ConsoleNotifier)
    assert setup.scheduler.pairs == [("EUR_USD", "15m")]
    assert setup.heartbeat_url == "https://hc.example/ping"
    assert str(deps.kill_switch._flag_file).endswith("KILL_SWITCH")


def test_telegram_is_used_when_configured(tmp_path: Path) -> None:
    env = {**ENV, "TELEGRAM_BOT_TOKEN": "t", "TELEGRAM_CHAT_ID": "1"}
    setup, _ = build(tmp_path, make_config(tmp_path), env)
    assert isinstance(setup.deps.notify, TelegramNotifier)


def test_the_equity_comes_from_the_secret_and_the_currency_from_the_config(tmp_path: Path) -> None:
    env = {**ENV, "ACCOUNT_EQUITY": "2500"}
    setup, _ = build(tmp_path, make_config(tmp_path, account_currency="INR"), env)
    assert setup.deps.account_equity == 2500.0
    assert setup.deps.account_currency == "INR"
    assert setup.deps.lot_step_units == 1000


def test_the_configured_fallback_equity_keeps_the_agent_running(tmp_path: Path) -> None:
    setup, _ = build(tmp_path, make_config(tmp_path))
    assert setup.deps.account_equity == 100.0  # equity_fallback from risk.yaml


def test_a_bad_equity_secret_stops_the_startup(tmp_path: Path) -> None:
    env = {**ENV, "ACCOUNT_EQUITY": "not a number"}
    with pytest.raises(ConfigError, match="ACCOUNT_EQUITY"):
        build(tmp_path, make_config(tmp_path), env)


@pytest.mark.parametrize(
    ("kwargs", "env", "message"),
    [
        ({"mode": "paper"}, ENV, "Phase 9"),
        ({"provider": "replay"}, ENV, "cannot run live"),
        ({}, {}, "OANDA_API_KEY"),
        ({"enabled": False}, ENV, "no strategy is enabled"),
        ({"params": "    not_a_param: 1\n"}, ENV, "could not be created"),
    ],
)
def test_unsafe_or_incomplete_setups_are_refused(tmp_path: Path, kwargs, env, message) -> None:
    with pytest.raises(ConfigError, match=message):
        build(tmp_path, make_config(tmp_path, **kwargs), env)


def test_a_live_pass_runs_and_persists_events(tmp_path: Path) -> None:
    setup, clock = build(tmp_path, make_config(tmp_path))
    run_once(setup.deps, setup.scheduler, clock.now())
    assert setup.deps.store.count_events("CandleClosed") == 1  # type: ignore[attr-defined]
    assert run_once(setup.deps, setup.scheduler, clock.now()) == []  # same candle: not repeated
    assert setup.deps.store.count_events("CandleClosed") == 1  # type: ignore[attr-defined]


def test_cli_run_refuses_to_start_until_a_strategy_is_enabled(tmp_path: Path, capsys) -> None:
    cfg = make_config(tmp_path, enabled=False)
    assert (
        cli.main(["run", "--once", "--config-dir", str(cfg), "--db", str(tmp_path / "x.db")]) == 2
    )
    assert "no strategy is enabled" in capsys.readouterr().out


def test_shipped_config_has_all_strategies_enabled_in_shadow() -> None:
    """D1: the shipped config loads and all strategies are enabled, in shadow."""
    config = load_config(REAL_CONFIG)
    active = build_strategies(config)
    assert {s.strategy.name for s in active} == {
        "trend_pullback",
        "ema_adx",
        "bollinger_reversion",
    }
    assert all(s.mode == "shadow" for s in active)


def test_live_override_enables_a_config_disabled_strategy(tmp_path: Path) -> None:
    """A /live "live" override flips a strategy on even when config disabled it."""
    cfg = make_config(tmp_path, enabled=False, strategy_mode="shadow")
    config = load_config(cfg)
    overrides = OverrideStore(tmp_path / "o.json")
    overrides.promote_strategy("trend_pullback")
    active = build_strategies(config, overrides)
    assert [a.strategy.name for a in active] == ["trend_pullback"]
    assert active[0].mode == "live"


def test_shadow_override_does_not_start_a_config_disabled_strategy(tmp_path: Path) -> None:
    """A "shadow" override never starts a config-off strategy; it only lowers a running one."""
    cfg = make_config(tmp_path, enabled=False, strategy_mode="shadow")
    config = load_config(cfg)
    overrides = OverrideStore(tmp_path / "o.json")
    overrides.demote_to_shadow("trend_pullback")
    assert build_strategies(config, overrides) == []


def test_shadow_override_does_not_start_a_strategy_the_config_switched_off(tmp_path: Path) -> None:
    """mode: "off" is a switch-off as well, so a shadow override must not start it."""
    cfg = make_config(tmp_path, enabled=True, strategy_mode="off")
    config = load_config(cfg)
    overrides = OverrideStore(tmp_path / "o.json")
    overrides.demote_to_shadow("trend_pullback")
    assert build_strategies(config, overrides) == []


def test_kill_switch_file_pauses_a_live_setup(tmp_path: Path) -> None:
    setup, clock = build(tmp_path, make_config(tmp_path))
    (tmp_path / "db" / "KILL_SWITCH").touch()
    assert run_once(setup.deps, setup.scheduler, clock.now()) == []
    assert setup.deps.kill_switch.engaged()
    assert setup.deps.store.count_events("SignalSuppressed") == 1  # type: ignore[attr-defined]
