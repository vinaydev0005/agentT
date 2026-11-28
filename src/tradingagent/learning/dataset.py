"""Turns a backtest into labelled training samples (features at decision time -> outcome)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import pandas as pd

from tradingagent.backtest.engine import run_backtest
from tradingagent.fx.calendar import FxCalendar
from tradingagent.learning.features import extract_features
from tradingagent.pipeline.orchestrator import ActiveStrategy
from tradingagent.ports import Strategy
from tradingagent.risk.chain import RiskChain
from tradingagent.utils.timeutils import close_times_of

HISTORY = 500  # candles shown to features, same as the live pipeline's history window


@dataclass(frozen=True, slots=True)
class Sample:
    signal_id: str
    symbol: str
    time: datetime  # decision time (signal candle close)
    label_end: datetime  # when the trade's result became known (used for purging)
    features: dict[str, float]
    y: int  # 1 = the trade ended with positive R
    r: float


def closed_slice(frame: pd.DataFrame, timeframe: str, at: datetime) -> pd.DataFrame:
    """Candles of `frame` that had closed at `at`, newest HISTORY of them."""
    end = int(close_times_of(frame.index, timeframe).searchsorted(pd.Timestamp(at), "right"))
    return frame.iloc[max(0, end - HISTORY) : end]


def build_samples(
    frames: dict[tuple[str, str], pd.DataFrame],
    symbol: str,
    entry_tf: str,
    htf_tf: str | None,
    strategy: Strategy,
    risk: RiskChain,
    *,
    calendar: FxCalendar | None = None,
    slippage: float = 0.0,
    outcome_max_bars: int = 48,
) -> list[Sample]:
    calendar = calendar or FxCalendar()
    report = run_backtest(
        frames,
        symbol,
        entry_tf,
        [ActiveStrategy(strategy, mode="shadow")],
        risk,
        slippage=slippage,
        outcome_max_bars=outcome_max_bars,
        calendar=calendar,
    )
    outcomes = {o.signal_id: o for o in report.outcomes}
    entry = frames[(symbol, entry_tf)]
    htf = frames.get((symbol, htf_tf)) if htf_tf else None
    samples: list[Sample] = []
    for signal in report.signals:
        outcome = outcomes.get(signal.id)
        if outcome is None:
            continue
        features = extract_features(
            signal,
            closed_slice(entry, entry_tf, signal.timestamp),
            closed_slice(htf, htf_tf, signal.timestamp) if htf is not None and htf_tf else None,
            calendar.active_sessions(signal.timestamp),
        )
        if features is None:
            continue
        samples.append(
            Sample(
                signal.id,
                symbol,
                signal.timestamp,
                outcome.resolved_at,
                features,
                int(outcome.r_multiple > 0),
                outcome.r_multiple,
            )
        )
    return samples
