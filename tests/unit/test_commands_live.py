"""Command-level tests for the /live surface."""

from __future__ import annotations

import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

from tradingagent.adapters.clock import FakeClock
from tradingagent.adapters.storage.memory_store import InMemoryStore
from tradingagent.domain.models import Outcome, Side, Signal, SignalStatus
from tradingagent.engine.commands import CommandHandler
from tradingagent.evaluation.metrics import summarize
from tradingagent.learning.overrides import OverrideStore
from tradingagent.learning.proposals import ProposalStore

NOW = datetime(2024, 1, 2, 12, 0, tzinfo=UTC)


def _store_signal(store, strategy: str, offset_minutes: int = 0) -> Signal:
    signal = Signal(
        timestamp=NOW + timedelta(minutes=offset_minutes),
        symbol="EUR_USD",
        market="forex",
        timeframe="15m",
        strategy=strategy,
        strategy_version="1",
        side=Side.BUY,
        entry=1.1,
        stop_loss=1.09,
        take_profit=1.12,
        reason="test",
    )
    store.save_signal(signal)
    return signal


def _resolve(store, signal: Signal, r: float) -> None:
    result = SignalStatus.TP_HIT if r > 0 else SignalStatus.SL_HIT
    store.save_outcome(Outcome(signal.id, signal.timestamp, result, r, 1))


def _handler(configured_modes=None) -> CommandHandler:
    store = InMemoryStore()
    overrides = OverrideStore(Path(tempfile.mkdtemp()) / "overrides.json")
    proposals = ProposalStore(Path(tempfile.mkdtemp()) / "proposals")
    return CommandHandler(
        store,
        overrides,
        proposals,
        Path(tempfile.mkdtemp()) / "KILL_SWITCH",
        FakeClock(NOW),
        configured_modes=configured_modes,
    )


def test_live_on_demoted_strategy_refuses_and_mentions_force() -> None:
    h = _handler({"trend_pullback": "shadow", "ema_adx": "shadow"})
    h._overrides.demote("trend_pullback", "bad performance", NOW)
    reply = h.handle("live", ["on", "trend_pullback"])
    assert "force" in reply
    assert "learning layer" in reply.lower()
    # Mode unchanged: not promoted.
    assert h._overrides.get_mode_override("trend_pullback") != "live"
    assert h._overrides.effective_mode("trend_pullback", "shadow") == "shadow"


def test_live_on_demoted_with_force_promotes_and_clears() -> None:
    h = _handler({"trend_pullback": "shadow"})
    h._overrides.demote("trend_pullback", "bad performance", datetime.now(UTC))
    reply = h.handle("live", ["on", "trend_pullback", "force"])
    assert "trend_pullback is now LIVE." in reply
    assert "Shadow record" in reply
    assert h._overrides.get_mode_override("trend_pullback") == "live"
    assert "trend_pullback" not in h._overrides.demoted()


def test_live_on_non_demoted_promotes() -> None:
    h = _handler({"trend_pullback": "shadow"})
    reply = h.handle("live", ["on", "trend_pullback"])
    assert "trend_pullback is now LIVE." in reply
    assert "Shadow record: no signals yet" in reply
    assert h._overrides.get_mode_override("trend_pullback") == "live"


def test_live_on_non_demoted_thin_evidence_is_labelled_but_flips() -> None:
    h = _handler({"trend_pullback": "shadow"})
    sig = _store_signal(h._store, "trend_pullback")
    _resolve(h._store, sig, 2.0)
    reply = h.handle("live", ["on", "trend_pullback"])
    assert "trend_pullback is now LIVE." in reply
    assert "— thin evidence." in reply
    assert h._overrides.get_mode_override("trend_pullback") == "live"


def test_live_off_then_on_round_trip_without_force() -> None:
    h = _handler({"trend_pullback": "live"})
    h.handle("live", ["off", "trend_pullback"])
    assert h._overrides.get_mode_override("trend_pullback") == "shadow"
    # Operator's own off->on needs no force.
    h.handle("live", ["on", "trend_pullback"])
    assert h._overrides.get_mode_override("trend_pullback") == "live"


def test_live_no_args_no_signals_yet() -> None:
    h = _handler({"trend_pullback": "shadow", "ema_adx": "shadow"})
    text = h.handle("live", [])
    assert "trend_pullback: shadow — no signals yet" in text
    assert "ema_adx: shadow — no signals yet" in text


def test_live_no_args_lists_mode_and_record() -> None:
    h = _handler({"trend_pullback": "shadow", "ema_adx": "live"})
    sig = _store_signal(h._store, "trend_pullback", offset_minutes=0)
    _resolve(h._store, sig, 2.0)
    sig2 = _store_signal(h._store, "trend_pullback", offset_minutes=15)
    _resolve(h._store, sig2, -1.0)
    # Two outcomes at the same timestamp -> zero-day span, no "over N days" clause.
    record = handler_record(h, "trend_pullback")
    text = h.handle("live", [])
    assert f"trend_pullback: shadow — {record}" in text
    assert "ema_adx: live — no signals yet" in text


def handler_record(h: CommandHandler, name: str) -> str:
    signals = {s.id: s.strategy for s in h._store.all_signals()}
    outcomes = [o for o in h._store.get_outcomes() if signals.get(o.signal_id) == name]
    m = summarize(outcomes)
    record = (
        f"{m.trades} signals, win rate {m.win_rate:.0%}, "
        f"avg {m.avg_r:+.2f}R, total {m.total_r:+.1f}R."
    )
    if m.trades < 30:
        record = f"{record[:-1]} — thin evidence."
    return record


def test_live_bad_shape_usage_error() -> None:
    h = _handler()
    # Bare /live with no strategies configured is not an error.
    assert h.handle("live", []) == "No strategies configured."
    assert "usage" in h.handle("live", ["on"]).lower()
    assert "usage" in h.handle("live", ["bogus", "x"]).lower()
    # force is meaningless on /live off.
    assert "usage" in h.handle("live", ["off", "x", "force"]).lower()
