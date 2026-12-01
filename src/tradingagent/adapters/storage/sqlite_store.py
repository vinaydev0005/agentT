"""SQLite store (stdlib only). Same behaviour as InMemoryStore, persisted to a file."""

from __future__ import annotations

import dataclasses
import json
import sqlite3
from collections.abc import Sequence
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

from tradingagent.domain.events import Event
from tradingagent.domain.models import Outcome, Side, Signal, SignalStatus

SCHEMA_VERSION = 3

_MIGRATIONS = {
    1: """
    CREATE TABLE signals (
        id TEXT PRIMARY KEY, timestamp TEXT NOT NULL, symbol TEXT NOT NULL, market TEXT NOT NULL,
        timeframe TEXT NOT NULL, strategy TEXT NOT NULL, strategy_version TEXT NOT NULL,
        side TEXT NOT NULL, entry REAL NOT NULL, stop_loss REAL NOT NULL,
        take_profit REAL NOT NULL, reason TEXT NOT NULL, confidence REAL,
        model_version TEXT, status TEXT NOT NULL
    );
    CREATE TABLE outcomes (
        signal_id TEXT PRIMARY KEY REFERENCES signals(id), resolved_at TEXT NOT NULL,
        result TEXT NOT NULL, r_multiple REAL NOT NULL, bars INTEGER NOT NULL
    );
    CREATE TABLE events (
        id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT NOT NULL, type TEXT NOT NULL,
        payload TEXT NOT NULL
    );
    CREATE INDEX idx_events_type ON events(type);
    """,
    2: """
    ALTER TABLE signals ADD COLUMN units INTEGER NOT NULL DEFAULT 0;
    ALTER TABLE signals ADD COLUMN risk_pct REAL NOT NULL DEFAULT 0;
    """,
    3: """
    ALTER TABLE signals ADD COLUMN mode TEXT NOT NULL DEFAULT 'live';
    """,
}


def _json_default(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Enum):
        return value.value
    raise TypeError(f"cannot serialise {type(value)!r}")


class SQLiteStore:
    def __init__(self, path: Path | str = ":memory:") -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path))
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        self._migrate()

    def _migrate(self) -> None:
        current = int(self._db.execute("PRAGMA user_version").fetchone()[0])
        if current > SCHEMA_VERSION:
            raise RuntimeError(f"database schema {current} is newer than this code")
        for version in range(current + 1, SCHEMA_VERSION + 1):
            self._db.executescript(_MIGRATIONS[version])
            self._db.execute(f"PRAGMA user_version = {version}")
        self._db.commit()

    @property
    def schema_version(self) -> int:
        return int(self._db.execute("PRAGMA user_version").fetchone()[0])

    def integrity_ok(self) -> bool:
        return bool(self._db.execute("PRAGMA integrity_check").fetchone()[0] == "ok")

    def close(self) -> None:
        self._db.close()

    # ---- signals ----
    def save_signal(self, signal: Signal) -> None:
        try:
            self._db.execute(
                "INSERT INTO signals (id, timestamp, symbol, market, timeframe, strategy, "
                "strategy_version, side, entry, stop_loss, take_profit, reason, confidence, "
                "model_version, status, units, risk_pct, mode) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    signal.id,
                    signal.timestamp.isoformat(),
                    signal.symbol,
                    signal.market,
                    signal.timeframe,
                    signal.strategy,
                    signal.strategy_version,
                    signal.side.value,
                    signal.entry,
                    signal.stop_loss,
                    signal.take_profit,
                    signal.reason,
                    signal.confidence,
                    signal.model_version,
                    signal.status.value,
                    signal.units,
                    signal.risk_pct,
                    signal.mode,
                ),
            )
            self._db.commit()
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"duplicate signal id {signal.id}") from exc

    def exists(self, signal_id: str) -> bool:
        row = self._db.execute("SELECT 1 FROM signals WHERE id = ?", (signal_id,)).fetchone()
        return row is not None

    @staticmethod
    def _signal(row: sqlite3.Row) -> Signal:
        return Signal(
            timestamp=datetime.fromisoformat(row["timestamp"]),
            symbol=row["symbol"],
            market=row["market"],
            timeframe=row["timeframe"],
            strategy=row["strategy"],
            strategy_version=row["strategy_version"],
            side=Side(row["side"]),
            entry=row["entry"],
            stop_loss=row["stop_loss"],
            take_profit=row["take_profit"],
            reason=row["reason"],
            confidence=row["confidence"],
            model_version=row["model_version"],
            status=SignalStatus(row["status"]),
            units=row["units"],
            risk_pct=row["risk_pct"],
            mode=row["mode"],
        )

    def get_open_signals(self) -> Sequence[Signal]:
        rows = self._db.execute(
            "SELECT s.* FROM signals s LEFT JOIN outcomes o ON o.signal_id = s.id "
            "WHERE o.signal_id IS NULL ORDER BY s.timestamp, s.id"
        ).fetchall()
        return [self._signal(r) for r in rows]

    def all_signals(self) -> Sequence[Signal]:
        rows = self._db.execute("SELECT * FROM signals ORDER BY timestamp, id").fetchall()
        return [self._signal(r) for r in rows]

    # ---- outcomes ----
    def save_outcome(self, outcome: Outcome) -> None:
        if not self.exists(outcome.signal_id):
            raise ValueError(f"unknown signal {outcome.signal_id}")
        try:
            self._db.execute(
                "INSERT INTO outcomes VALUES (?,?,?,?,?)",
                (
                    outcome.signal_id,
                    outcome.resolved_at.isoformat(),
                    outcome.result.value,
                    outcome.r_multiple,
                    outcome.bars,
                ),
            )
            self._db.commit()
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"outcome already recorded for {outcome.signal_id}") from exc

    def get_outcomes(self) -> Sequence[Outcome]:
        rows = self._db.execute("SELECT * FROM outcomes ORDER BY resolved_at").fetchall()
        return [
            Outcome(
                r["signal_id"],
                datetime.fromisoformat(r["resolved_at"]),
                SignalStatus(r["result"]),
                r["r_multiple"],
                r["bars"],
            )
            for r in rows
        ]

    # ---- events ----
    def log_event(self, event: Event) -> None:
        payload = json.dumps(dataclasses.asdict(event), default=_json_default)
        self._db.execute(
            "INSERT INTO events (at, type, payload) VALUES (?,?,?)",
            (event.at.isoformat(), type(event).__name__, payload),
        )
        self._db.commit()

    def count_events(self, event_type: str) -> int:
        row = self._db.execute(
            "SELECT COUNT(*) FROM events WHERE type = ?", (event_type,)
        ).fetchone()
        return int(row[0])
