from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from tradingagent.domain.models import Outcome


@dataclass(frozen=True, slots=True)
class Metrics:
    trades: int
    wins: int
    losses: int
    win_rate: float
    total_r: float
    avg_r: float  # expectancy per trade, in R
    profit_factor: float  # gross profit / gross loss (inf when there are no losses)
    max_drawdown_r: float  # worst peak-to-trough fall of cumulative R (>= 0)


def summarize(outcomes: Iterable[Outcome]) -> Metrics:
    ordered = sorted(outcomes, key=lambda o: o.resolved_at)
    if not ordered:
        return Metrics(0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0)
    rs = [o.r_multiple for o in ordered]
    wins = sum(1 for r in rs if r > 0)
    losses = sum(1 for r in rs if r < 0)
    gross_win = sum(r for r in rs if r > 0)
    gross_loss = -sum(r for r in rs if r < 0)
    peak = cumulative = drawdown = 0.0
    for r in rs:
        cumulative += r
        peak = max(peak, cumulative)
        drawdown = max(drawdown, peak - cumulative)
    return Metrics(
        trades=len(rs),
        wins=wins,
        losses=losses,
        win_rate=wins / len(rs),
        total_r=sum(rs),
        avg_r=sum(rs) / len(rs),
        profit_factor=gross_win / gross_loss if gross_loss > 0 else math.inf,
        max_drawdown_r=drawdown,
    )


def summarize_by(outcomes: Iterable[Outcome], groups: Mapping[str, str]) -> dict[str, Metrics]:
    """Metrics per group, where `groups` maps signal_id -> group label (e.g. strategy)."""
    buckets: dict[str, list[Outcome]] = {}
    for outcome in outcomes:
        buckets.setdefault(groups.get(outcome.signal_id, "unknown"), []).append(outcome)
    return {label: summarize(items) for label, items in sorted(buckets.items())}
