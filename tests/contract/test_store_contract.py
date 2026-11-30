"""Every Store implementation must behave identically."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from tests.unit.test_models import make
from tradingagent.adapters.storage.memory_store import InMemoryStore
from tradingagent.adapters.storage.sqlite_store import SCHEMA_VERSION, SQLiteStore
from tradingagent.domain.events import CandleClosed
from tradingagent.domain.models import Outcome, Side, SignalStatus
from tradingagent.ports import Store
from tradingagent.risk.state import build_portfolio_state

NOW = datetime(2024, 1, 2, 12, 0, tzinfo=UTC)


@pytest.fixture(params=["memory", "sqlite"])
def store(request: pytest.FixtureRequest):
    return InMemoryStore() if request.param == "memory" else SQLiteStore(":memory:")


def test_implements_port(store) -> None:
    assert isinstance(store, Store)


def test_save_exists_and_duplicates(store) -> None:
    signal = make()
    assert not store.exists(signal.id)
    store.save_signal(signal)
    assert store.exists(signal.id)
    with pytest.raises(ValueError):
        store.save_signal(signal)


def test_round_trip_preserves_every_field(store) -> None:
    original = make(
        side=Side.SELL,
        stop_loss=1.11,
        take_profit=1.08,
        confidence=0.7,
        model_version="m@1",
        units=1000,
        risk_pct=0.70,
    )
    store.save_signal(original)
    assert store.all_signals() == [original] and store.all_signals()[0].id == original.id
    assert store.all_signals()[0].units == 1000
    assert store.all_signals()[0].risk_pct == pytest.approx(0.70)


def test_outcome_closes_the_signal(store) -> None:
    signal = make()
    store.save_signal(signal)
    assert list(store.get_open_signals()) == [signal]
    outcome = Outcome(signal.id, NOW, SignalStatus.TP_HIT, 2.0, 3)
    store.save_outcome(outcome)
    assert list(store.get_open_signals()) == []
    assert list(store.get_outcomes()) == [outcome]
    with pytest.raises(ValueError):
        store.save_outcome(outcome)
    with pytest.raises(ValueError):
        store.save_outcome(Outcome("nope", NOW, SignalStatus.SL_HIT, -1.0, 1))


def test_events_are_counted_by_type(store) -> None:
    store.log_event(CandleClosed(at=NOW, symbol="EUR_USD", timeframe="15m"))
    store.log_event(CandleClosed(at=NOW, symbol="EUR_USD", timeframe="15m"))
    assert store.count_events("CandleClosed") == 2 and store.count_events("Other") == 0


def test_portfolio_state_from_outcomes(store) -> None:
    for i, r in enumerate([1.0, -1.0, -1.0]):
        signal = make(timestamp=NOW + timedelta(minutes=15 * i))
        store.save_signal(signal)
        result = SignalStatus.TP_HIT if r > 0 else SignalStatus.SL_HIT
        store.save_outcome(Outcome(signal.id, NOW + timedelta(minutes=15 * i + 5), result, r, 1))
    store.save_signal(make(timestamp=NOW + timedelta(hours=2)))  # still open
    state = build_portfolio_state(store, NOW + timedelta(hours=3))
    assert state.open_signals == 1 and state.consecutive_losses == 2
    assert state.realized_r_today == pytest.approx(-1.0)
    next_day = build_portfolio_state(store, NOW + timedelta(days=1))
    assert next_day.realized_r_today == 0.0 and next_day.consecutive_losses == 2


def test_sqlite_persists_and_is_versioned(tmp_path: Path) -> None:
    path = tmp_path / "sub" / "agent.db"
    first = SQLiteStore(path)
    first.save_signal(make())
    assert first.schema_version == SCHEMA_VERSION and first.integrity_ok()
    first.close()
    second = SQLiteStore(path)
    assert len(second.all_signals()) == 1
    second.close()


def test_sqlite_refuses_a_newer_schema(tmp_path: Path) -> None:
    path = tmp_path / "agent.db"
    SQLiteStore(path).close()
    import sqlite3

    with sqlite3.connect(path) as db:
        db.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
    with pytest.raises(RuntimeError):
        SQLiteStore(path)
