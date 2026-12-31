"""Phase 2: shadow alerts via shadow_alerts setting + suppression counts in digest."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from tests.unit.strategy_data import (
    START,
    crossing_index,
    frame_from_closes,
    pullback_closes,
    uptrend_htf,
)
from tradingagent.adapters.clock import FakeClock
from tradingagent.adapters.data.replay_provider import ReplayProvider
from tradingagent.adapters.notify.console import RecordingNotifier
from tradingagent.adapters.storage.digest_state import DigestState
from tradingagent.adapters.storage.memory_store import InMemoryStore
from tradingagent.config.schemas import AppConfig, MarketConfig, RiskConfig, Settings, SymbolsConfig
from tradingagent.domain.events import CandleClosed
from tradingagent.domain.models import Side, Signal
from tradingagent.engine.digest import check_daily_digest
from tradingagent.fx.calendar import FxCalendar
from tradingagent.guards.kill_switch import KillSwitch
from tradingagent.pipeline import orchestrator as _orchestrator
from tradingagent.pipeline.orchestrator import (
    ActiveStrategy,
    Deps,
    _count_suppression,
    on_candle_closed,
)
from tradingagent.risk.chain import RiskChain
from tradingagent.strategies.trend_pullback import TrendPullback

SYMBOL = "EUR_USD"
CLOSES = pullback_closes()
FRAME = frame_from_closes(CLOSES)
HTF = uptrend_htf()


@pytest.fixture(autouse=True)
def _reset_pipeline_counters():
    """Clear module-global suppression / shadow-alert counters between tests.

    Resets the real attributes on tradingagent.pipeline.orchestrator (not the
    local import aliases, which `reconcile_*`/`reset_*` rebind). This keeps every
    test's state isolated regardless of global test ordering in the full suite.
    """
    _orchestrator._SUPPRESSION_COUNTS = {}
    _orchestrator._SHADOW_ALERT_COUNTS = {}
    yield
    _orchestrator._SUPPRESSION_COUNTS = {}
    _orchestrator._SHADOW_ALERT_COUNTS = {}


def _config(shadow_alerts: bool = False, shadow_alerts_per_day: int = 20) -> AppConfig:
    return AppConfig(
        settings=Settings(
            mode="signal_only",
            timezone="UTC",
            selftest_on_start=True,
            shadow_alerts=shadow_alerts,
            shadow_alerts_per_day=shadow_alerts_per_day,
        ),
        risk=RiskConfig(
            risk_per_trade_pct=0.5,
            min_risk_reward=1.5,
            max_open_signals=5,
            max_net_currency_exposure_pct=10.0,
            daily_loss_limit_r=1.0,
            consecutive_loss_pause=3,
            cooldown_candles=0,
            max_stop_distance_atr=4.0,
            lot_step_units=1000,
            equity_env="ACCOUNT_EQUITY",
            equity_fallback=100000.0,
        ),
        symbols=SymbolsConfig(forex=MarketConfig(symbols=[SYMBOL], timeframes=["15m"])),
        strategies={},
    )


def _make_deps(tmp_path, clock, config_kw, digest=False):
    provider = ReplayProvider({(SYMBOL, "15m"): FRAME, (SYMBOL, "1h"): HTF}, clock)
    store, notifier = InMemoryStore(), RecordingNotifier()
    kwargs = dict(
        data=provider,
        clock=clock,
        store=store,
        notify=notifier,
        strategies=[ActiveStrategy(TrendPullback(), mode="shadow")],
        risk=RiskChain(),
        kill_switch=KillSwitch(),
        calendar=FxCalendar(),
        config=_config(**config_kw),
    )
    if digest:
        kwargs["digest_state"] = DigestState(tmp_path / "digest_state.json")
    return Deps(**kwargs), store, notifier


def _crossing_event(clock: FakeClock) -> CandleClosed:
    at = START + timedelta(minutes=15 * (crossing_index(CLOSES) + 1))
    clock.set(at)
    return CandleClosed(at=at, symbol=SYMBOL, timeframe="15m")


def test_shadow_signal_sent_as_paper_alert(tmp_path) -> None:
    clock = FakeClock(datetime(2023, 1, 8, 21, 30, tzinfo=UTC))
    deps, store, notifier = _make_deps(tmp_path, clock, {"shadow_alerts": True})

    signals = on_candle_closed(_crossing_event(clock), deps)
    assert len(signals) == 1
    assert store.all_signals() == signals
    assert len(notifier.messages) == 1
    assert "PAPER (shadow)" in notifier.messages[0][1]


def test_shadow_signal_not_sent_when_shadow_alerts_off(tmp_path) -> None:
    clock = FakeClock(datetime(2023, 1, 8, 21, 30, tzinfo=UTC))
    deps, store, notifier = _make_deps(tmp_path, clock, {"shadow_alerts": False})

    on_candle_closed(_crossing_event(clock), deps)
    assert store.all_signals()
    assert notifier.messages == []
    assert notifier.admin_messages == []


def test_digest_includes_suppression_counts(tmp_path) -> None:
    # fixture already resets module state; start explicitly clean per ordering
    _orchestrator._SUPPRESSION_COUNTS = {}
    yesterday = datetime(2026, 12, 29, 10, 0, tzinfo=UTC)
    today = datetime(2026, 12, 30, 10, 0, tzinfo=UTC)
    clock = FakeClock(today)
    deps, store, notifier = _make_deps(tmp_path, clock, {}, digest=True)
    # a shadow signal yesterday so the first-run heartbeat sends yesterday's digest
    sig = Signal(
        timestamp=yesterday,
        symbol="EUR_USD",
        market="forex",
        timeframe="15m",
        strategy="trend_pullback",
        strategy_version="1.0.0",
        side=Side.BUY,
        entry=1.0935,
        stop_loss=1.0928,
        take_profit=1.0949,
        reason="test",
        mode="shadow",
    )
    store.save_signal(sig)
    _count_suppression("EUR_USD", "15m", "market closed", yesterday)
    _count_suppression("EUR_USD", "15m", "market closed", yesterday)
    assert check_daily_digest(deps) is True
    msgs = "\n".join(notifier.admin_messages)
    assert "Suppressed:" in msgs
    assert "EUR_USD 15m market closed ×2" in msgs


def test_digest_suppressions_omit_when_empty(tmp_path) -> None:
    today = datetime(2026, 12, 30, 10, 0, tzinfo=UTC)
    clock = FakeClock(today)
    deps, store, notifier = _make_deps(tmp_path, clock, {}, digest=True)
    # no shadow signals yesterday → first-run heartbeat skips yesterday
    assert check_daily_digest(deps) is False
    assert "Suppressed:" not in "\n".join(notifier.admin_messages)


def test_shadow_signal_stored_for_learning_when_alerted(tmp_path) -> None:
    clock = FakeClock(datetime(2023, 1, 8, 21, 30, tzinfo=UTC))
    deps, store, notifier = _make_deps(tmp_path, clock, {"shadow_alerts": True})

    on_candle_closed(_crossing_event(clock), deps)
    signals = store.all_signals()
    assert len(signals) == 1
    assert signals[0].mode == "shadow"
