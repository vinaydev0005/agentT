"""L1 learning: measure what actually works, and act on it within strict bounds.

Per strategy / strategy x symbol / strategy x session the agent computes expectancy (average R)
with a significance test. Segments that are significantly NEGATIVE are demoted (whole strategy)
or blocked (symbol / session) = moved to shadow, never deleted. Shadow signals keep being
measured, so a segment is restored automatically if it later proves significantly positive.

Guards against noise-driven decisions: a minimum number of trades, a Bonferroni-corrected
significance level across all segments tested, and normal-approximation p-values (reasonable from
~30 trades; the default minimum is higher).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from tradingagent.domain.models import Outcome, Signal
from tradingagent.fx.calendar import OVERLAP, FxCalendar
from tradingagent.learning.overrides import OverrideStore
from tradingagent.learning.validation import mean, normal_p_below, std

_SESSION_PRIORITY = (OVERLAP, "new_york", "london", "tokyo")


@dataclass(frozen=True, slots=True)
class Record:
    strategy: str
    symbol: str
    session: str
    side: str
    r: float
    signal_time: datetime
    resolved_at: datetime


@dataclass(frozen=True, slots=True)
class SegmentStats:
    n: int
    avg_r: float
    std_r: float
    win_rate: float
    total_r: float
    p_below: float  # P(mean this low | true mean 0): small = significantly negative
    p_above: float  # P(mean this high | true mean 0): small = significantly positive


@dataclass(frozen=True, slots=True)
class Recommendation:
    action: str  # "demote" | "block" | "restore_strategy" | "unblock"
    strategy: str
    symbol: str | None
    session: str | None
    stats: SegmentStats
    reason: str


def session_label(calendar: FxCalendar, at: datetime) -> str:
    active = calendar.active_sessions(at)
    for name in _SESSION_PRIORITY:
        if name in active:
            return name
    return "other"


def build_records(
    signals: Sequence[Signal], outcomes: Sequence[Outcome], calendar: FxCalendar
) -> list[Record]:
    by_id = {s.id: s for s in signals}
    records = []
    for outcome in outcomes:
        signal = by_id.get(outcome.signal_id)
        if signal is None:
            continue
        records.append(
            Record(
                strategy=signal.strategy,
                symbol=signal.symbol,
                session=session_label(calendar, signal.timestamp),
                side=signal.side.value,
                r=outcome.r_multiple,
                signal_time=signal.timestamp,
                resolved_at=outcome.resolved_at,
            )
        )
    return records


def segment_stats(rs: Sequence[float]) -> SegmentStats:
    n = len(rs)
    if n == 0:
        return SegmentStats(0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0)
    m, s = mean(rs), std(rs)
    p_below = normal_p_below(m, s, n)
    p_above = normal_p_below(-m, s, n)
    return SegmentStats(
        n=n,
        avg_r=m,
        std_r=s,
        win_rate=sum(1 for r in rs if r > 0) / n,
        total_r=sum(rs),
        p_below=p_below,
        p_above=p_above,
    )


def _segments(records: Sequence[Record]) -> dict[tuple[str, str | None, str | None], list[Record]]:
    out: dict[tuple[str, str | None, str | None], list[Record]] = {}
    for r in records:
        for key in (
            (r.strategy, None, None),
            (r.strategy, r.symbol, None),
            (r.strategy, None, r.session),
        ):
            out.setdefault(key, []).append(r)
    return out


def _label(strategy: str, symbol: str | None, session: str | None) -> str:
    return strategy + (f"/{symbol}" if symbol else "") + (f"/{session}" if session else "")


def _significantly_negative(stats: SegmentStats, min_trades: int, alpha: float) -> bool:
    return stats.n >= min_trades and stats.avg_r < 0 and stats.p_below < alpha


def _restore_recommendations(
    records: Sequence[Record], overrides: OverrideStore, min_trades: int, alpha: float
) -> list[Recommendation]:
    """A restricted segment is judged ONLY on signals produced after the restriction (its shadow
    record) and is restored when that record is significantly positive."""
    recs: list[Recommendation] = []
    held: list[tuple[str, str | None, str | None, str]] = [
        (name, None, None, info["at"]) for name, info in overrides.demoted().items()
    ] + [
        (b["strategy"], b.get("symbol"), b.get("session"), b["at"])
        for b in overrides.blocked_segments()
    ]
    for strategy, symbol, session, at in held:
        since = datetime.fromisoformat(at)
        fresh = [
            r.r
            for r in records
            if r.strategy == strategy
            and (symbol is None or r.symbol == symbol)
            and (session is None or r.session == session)
            and r.signal_time > since
        ]
        stats = segment_stats(fresh)
        if stats.n >= min_trades and stats.p_above < alpha:
            label = _label(strategy, symbol, session)
            recs.append(
                Recommendation(
                    "restore_strategy" if symbol is None and session is None else "unblock",
                    strategy,
                    symbol,
                    session,
                    stats,
                    f"{label}: shadow expectancy {stats.avg_r:+.2f}R over {stats.n} trades "
                    f"is significantly positive (p={stats.p_above:.4f})",
                )
            )
    return recs


def _restriction_recommendations(
    strategy: str,
    records: Sequence[Record],
    overrides: OverrideStore,
    min_trades: int,
    alpha: float,
) -> list[Recommendation]:
    """Mildest effective fix for one live strategy.

    Greedy: while some symbol/session segment of the remaining trades is significantly negative,
    block the worst one and re-test what is left. If the remaining trades are still significantly
    negative and no healthy part is left (or nothing isolable), demote the whole strategy.
    """
    blocked = {
        (b.get("symbol"), b.get("session"))
        for b in overrides.blocked_segments()
        if b["strategy"] == strategy
    }
    remaining = [
        r for r in records if (r.symbol, None) not in blocked and (None, r.session) not in blocked
    ]
    chosen: list[Recommendation] = []
    while True:
        overall = segment_stats([r.r for r in remaining])
        overall_bad = _significantly_negative(overall, min_trades, alpha)
        candidates: list[tuple[str | None, str | None, SegmentStats]] = []
        for name in {r.symbol for r in remaining}:
            st = segment_stats([r.r for r in remaining if r.symbol == name])
            if _significantly_negative(st, min_trades, alpha):
                candidates.append((name, None, st))
        for label in {r.session for r in remaining}:
            st = segment_stats([r.r for r in remaining if r.session == label])
            if _significantly_negative(st, min_trades, alpha):
                candidates.append((None, label, st))
        if not candidates:
            if overall_bad:
                return [
                    Recommendation(
                        "demote",
                        strategy,
                        None,
                        None,
                        overall,
                        f"{strategy}: expectancy {overall.avg_r:+.2f}R over {overall.n} trades is "
                        f"significantly negative (p={overall.p_below:.4f}, corrected alpha "
                        f"{alpha:.4f}) and no symbol/session explains it",
                    )
                ]
            return chosen
        symbol, session, stats = min(candidates, key=lambda c: (c[2].avg_r, str(c[:2])))
        left = [
            r
            for r in remaining
            if not ((symbol and r.symbol == symbol) or (session and r.session == session))
        ]
        if overall_bad and len(left) < min_trades:
            return [
                Recommendation(
                    "demote",
                    strategy,
                    None,
                    None,
                    overall,
                    f"{strategy}: expectancy {overall.avg_r:+.2f}R over {overall.n} trades is "
                    f"significantly negative (p={overall.p_below:.4f}, corrected alpha "
                    f"{alpha:.4f}) and nothing healthy is left after removing the worst segment",
                )
            ]
        chosen.append(
            Recommendation(
                "block",
                strategy,
                symbol,
                session,
                stats,
                f"{_label(strategy, symbol, session)}: expectancy {stats.avg_r:+.2f}R over "
                f"{stats.n} trades is significantly negative (p={stats.p_below:.4f}, "
                f"corrected alpha {alpha:.4f})",
            )
        )
        remaining = left


def analyze(
    records: Sequence[Record],
    overrides: OverrideStore,
    *,
    min_trades: int = 100,
    alpha: float = 0.05,
) -> list[Recommendation]:
    """Recommendations from outcomes, as bounded actions on the overrides file.

    The significance level is Bonferroni-corrected by the number of segments that have enough
    trades to be tested at all, so many segments cannot manufacture a false alarm.
    """
    segments = _segments(records)
    tested = sum(1 for rows in segments.values() if len(rows) >= min_trades)
    corrected = alpha / max(tested, 1)
    recs = _restore_recommendations(records, overrides, min_trades, corrected)
    demoted = overrides.demoted()
    for strategy in sorted({r.strategy for r in records}):
        if strategy in demoted:
            continue  # already shadow as a whole; finer segments add nothing
        mine = [r for r in records if r.strategy == strategy]
        recs.extend(_restriction_recommendations(strategy, mine, overrides, min_trades, corrected))
    return recs


def apply_recommendations(
    recs: Sequence[Recommendation], overrides: OverrideStore, now: datetime
) -> list[str]:
    """Apply bounded actions to the overrides file; returns human-readable log lines."""
    log = []
    for rec in recs:
        if rec.action == "demote":
            overrides.demote(rec.strategy, rec.reason, now)
        elif rec.action == "block":
            overrides.block_segment(rec.strategy, rec.symbol, rec.session, rec.reason, now)
        elif rec.action == "restore_strategy":
            overrides.restore_strategy(rec.strategy)
        elif rec.action == "unblock":
            overrides.unblock_segment(rec.strategy, rec.symbol, rec.session)
        else:
            raise ValueError(f"unknown action {rec.action!r}")
        log.append(f"{rec.action.upper()}: {rec.reason}")
    return log
