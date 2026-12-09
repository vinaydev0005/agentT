"""Trade journal: per-symbol × per-strategy × per-session expectancy tracking.

Records every resolved signal with full context (regime, session, spread, R-multiple)
so the analytics layer can detect where an edge lives — and where it dies — before
it costs real money. Purely additive: reads/writes its own table; existing tables
and queries are untouched.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from tradingagent.domain.models import SignalStatus
from tradingagent.fx.calendar import FxCalendar


@dataclass(frozen=True, slots=True)
class JournalRecord:
    """One resolved signal with full market context."""

    signal_id: str
    symbol: str
    strategy: str
    strategy_version: str
    side: str
    session: str | None
    regime: str | None
    entry: float
    stop_loss: float
    take_profit: float
    r_multiple: float
    result: SignalStatus
    bars: int
    spread_pips: float | None
    resolved_at: datetime


class TradeJournal:
    """SQLite-backed trade journal. Owns its own `journal` table; never touches
    the existing `signals`/`outcomes` tables."""

    def __init__(self, path: Path | str) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path))
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        self._create()

    def _create(self) -> None:
        self._db.execute(
            """
            CREATE TABLE IF NOT EXISTS journal (
                signal_id    TEXT PRIMARY KEY,
                symbol       TEXT NOT NULL,
                strategy     TEXT NOT NULL,
                strategy_version TEXT NOT NULL,
                side         TEXT NOT NULL,
                session      TEXT,
                regime       TEXT,
                entry        REAL NOT NULL,
                stop_loss    REAL NOT NULL,
                take_profit  REAL NOT NULL,
                r_multiple   REAL NOT NULL,
                result       TEXT NOT NULL,
                bars         INTEGER NOT NULL,
                spread_pips  REAL,
                resolved_at  TEXT NOT NULL
            )
            """
        )
        self._db.execute(
            "CREATE INDEX IF NOT EXISTS idx_journal_symbol_strategy ON journal(symbol, strategy)"
        )
        self._db.execute(
            "CREATE INDEX IF NOT EXISTS idx_journal_session_regime ON journal(session, regime)"
        )
        self._db.execute(
            "CREATE INDEX IF NOT EXISTS idx_journal_resolved_at ON journal(resolved_at)"
        )
        self._db.commit()

    def record(
        self,
        signal_id: str,
        symbol: str,
        strategy: str,
        strategy_version: str,
        side: str,
        session: str | None,
        regime: str | None,
        entry: float,
        stop_loss: float,
        take_profit: float,
        r_multiple: float,
        result: SignalStatus,
        bars: int,
        spread_pips: float | None,
        resolved_at: datetime,
    ) -> None:
        self._db.execute(
            """
            INSERT OR REPLACE INTO journal
            (signal_id, symbol, strategy, strategy_version, side, session, regime,
             entry, stop_loss, take_profit, r_multiple, result, bars, spread_pips, resolved_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                signal_id,
                symbol,
                strategy,
                strategy_version,
                side,
                session,
                regime,
                entry,
                stop_loss,
                take_profit,
                r_multiple,
                result.value,
                bars,
                spread_pips,
                resolved_at.isoformat(),
            ),
        )
        self._db.commit()

    def close(self) -> None:
        self._db.close()

    # ---- expectancy queries -------------------------------------------------

    @dataclass(frozen=True, slots=True)
    class SliceStats:
        """Expectancy for one (symbol, strategy, session, regime) slice."""

        symbol: str
        strategy: str
        session: str | None
        regime: str | None
        trades: int
        wins: int
        losses: int
        avg_r: float
        total_r: float
        win_rate: float
        profit_factor: float
        avg_spread_pips: float | None

    def slices(self) -> list[SliceStats]:
        """Expectancy per (symbol, strategy, session, regime) slice."""
        rows = self._db.execute(
            """
            SELECT symbol, strategy, session, regime,
                   COUNT(*) AS trades,
                   SUM(CASE WHEN r_multiple > 0 THEN 1 ELSE 0 END) AS wins,
                   SUM(CASE WHEN r_multiple < 0 THEN 1 ELSE 0 END) AS losses,
                   AVG(r_multiple) AS avg_r,
                   SUM(r_multiple) AS total_r,
                   AVG(spread_pips) AS avg_spread_pips
            FROM journal
            GROUP BY symbol, strategy, session, regime
            ORDER BY total_r DESC
            """
        ).fetchall()
        out: list[TradeJournal.SliceStats] = []
        for r in rows:
            trades = int(r["trades"])
            wins = int(r["wins"] or 0)
            losses = int(r["losses"] or 0)
            avg_r = float(r["avg_r"])
            total_r = float(r["total_r"])
            win_rate = wins / trades if trades else 0.0
            gross_wins = (
                self._db.execute(
                    "SELECT SUM(r_multiple) FROM journal WHERE symbol=? AND strategy=? "
                    "AND (session IS NULL OR session=?) AND (regime IS NULL OR regime=?) "
                    "AND r_multiple > 0",
                    (r["symbol"], r["strategy"], r["session"], r["regime"]),
                ).fetchone()[0]
                or 0.0
            )
            gross_losses = abs(
                self._db.execute(
                    "SELECT SUM(r_multiple) FROM journal WHERE symbol=? AND strategy=? "
                    "AND (session IS NULL OR session=?) AND (regime IS NULL OR regime=?) "
                    "AND r_multiple < 0",
                    (r["symbol"], r["strategy"], r["session"], r["regime"]),
                ).fetchone()[0]
                or 0.0
            )
            profit_factor = gross_wins / gross_losses if gross_losses > 0 else float("inf")
            out.append(
                TradeJournal.SliceStats(
                    symbol=r["symbol"],
                    strategy=r["strategy"],
                    session=r["session"],
                    regime=r["regime"],
                    trades=trades,
                    wins=wins,
                    losses=losses,
                    avg_r=avg_r,
                    total_r=total_r,
                    win_rate=win_rate,
                    profit_factor=profit_factor,
                    avg_spread_pips=(
                        float(r["avg_spread_pips"]) if r["avg_spread_pips"] is not None else None
                    ),
                )
            )
        return out

    def slice_for(
        self, symbol: str, strategy: str, session: str | None, regime: str | None
    ) -> SliceStats | None:
        """Expectancy for one exact slice; None when there are no resolved trades."""
        row = self._db.execute(
            """
            SELECT symbol, strategy, session, regime,
                   COUNT(*) AS trades,
                   SUM(CASE WHEN r_multiple > 0 THEN 1 ELSE 0 END) AS wins,
                   SUM(CASE WHEN r_multiple < 0 THEN 1 ELSE 0 END) AS losses,
                   AVG(r_multiple) AS avg_r,
                   SUM(r_multiple) AS total_r,
                   AVG(spread_pips) AS avg_spread_pips
            FROM journal
            WHERE symbol=? AND strategy=?
              AND (session IS NULL OR session=?)
              AND (regime IS NULL OR regime=?)
            GROUP BY symbol, strategy, session, regime
            """,
            (symbol, strategy, session, regime),
        ).fetchone()
        if row is None or int(row["trades"]) == 0:
            return None
        trades = int(row["trades"])
        wins = int(row["wins"] or 0)
        losses = int(row["losses"] or 0)
        avg_r = float(row["avg_r"])
        total_r = float(row["total_r"])
        return TradeJournal.SliceStats(
            symbol=row["symbol"],
            strategy=row["strategy"],
            session=row["session"],
            regime=row["regime"],
            trades=trades,
            wins=wins,
            losses=losses,
            avg_r=avg_r,
            total_r=total_r,
            win_rate=wins / trades,
            profit_factor=0.0,
            avg_spread_pips=(
                float(row["avg_spread_pips"]) if row["avg_spread_pips"] is not None else None
            ),
        )

    def expectancy_report(self) -> str:
        """Human-readable expectancy-by-slice report for the operator."""
        slices = self.slices()
        if not slices:
            return "No resolved signals journaled yet."
        lines = [
            "Trade Journal — expectancy by (symbol, strategy, session, regime):",
            f"{'Symbol':<12} {'Strategy':<16} {'Session':<14} {'Regime':<10} "
            f"{'Trades':>6} {'Win%':>6} {'Avg R':>8} {'Total R':>9} {'PF':>6} {'Spread':>7}",
        ]
        for s in slices:
            lines.append(
                f"{s.symbol:<12} {s.strategy:<16} {(s.session or '-'):<14} "
                f"{(s.regime or '-'):<10} {s.trades:>6} {s.win_rate * 100:>6.1f} "
                f"{s.avg_r:>8.3f} {s.total_r:>9.3f} "
                f"{('∞' if s.profit_factor == float('inf') else f'{s.profit_factor:.2f}'):>6} "
                f"{('n/a' if s.avg_spread_pips is None else f'{s.avg_spread_pips:.2f}'):>7}"
            )
        return "\n".join(lines)


def session_of(calendar: FxCalendar | None, at: datetime | None) -> str | None:
    """Best-effort active session name for a timestamp; None when unknown."""
    if calendar is None or at is None:
        return None
    try:
        active = calendar.active_sessions(at)
    except Exception:
        return None
    if not active:
        return None
    if "london_ny_overlap" in active:
        return "london_ny_overlap"
    for name in ("london", "new_york", "tokyo"):
        if name in active:
            return name
    return sorted(active)[0]
