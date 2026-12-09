"""Backtest = replay history through the real pipeline with realistic fills.

Costs: bid/ask spread (constant unless the data carries real bid/ask), optional slippage, and the
conservative stop-first rule of the outcome tracker. History is mid-priced, so the spread added
here is an ASSUMPTION; results are optimistic until validated on broker bid/ask data.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

import pandas as pd

from tradingagent.adapters.clock import FakeClock
from tradingagent.adapters.data.history import add_synthetic_spread, resample_ohlc
from tradingagent.adapters.data.replay_provider import ReplayProvider
from tradingagent.adapters.notify.console import RecordingNotifier
from tradingagent.adapters.storage.memory_store import InMemoryStore
from tradingagent.backtest.runner import run_replay
from tradingagent.domain.models import Outcome, Signal
from tradingagent.evaluation.metrics import Metrics, summarize, summarize_by
from tradingagent.filters.chain import FilterChain
from tradingagent.filters.fx_filters import HolidayFilter, RolloverFilter
from tradingagent.fx.calendar import FxCalendar
from tradingagent.fx.pips import default_spec
from tradingagent.guards.kill_switch import KillSwitch
from tradingagent.pipeline.orchestrator import ActiveStrategy, Deps
from tradingagent.risk.chain import RiskChain


@dataclass(frozen=True, slots=True)
class BacktestReport:
    symbol: str
    candles_processed: int
    signals: tuple[Signal, ...]
    outcomes: tuple[Outcome, ...]
    unresolved: int
    metrics: Metrics
    by_strategy: dict[str, Metrics]


def prepare_frames(
    m1: pd.DataFrame, symbol: str, entry_tf: str, htf: str | None, spread_pips: float
) -> dict[tuple[str, str], pd.DataFrame]:
    spec = default_spec(symbol)
    frames: dict[tuple[str, str], pd.DataFrame] = {}
    for timeframe in {entry_tf, *([htf] if htf else [])}:
        frames[(symbol, timeframe)] = add_synthetic_spread(
            resample_ohlc(m1, timeframe), spec, spread_pips
        )
    return frames


def run_backtest(
    frames: dict[tuple[str, str], pd.DataFrame],
    symbol: str,
    entry_tf: str,
    strategies: Sequence[ActiveStrategy],
    risk: RiskChain,
    *,
    slippage: float = 0.0,
    outcome_max_bars: int = 48,
    start: datetime | None = None,
    end: datetime | None = None,
    calendar: FxCalendar | None = None,
) -> BacktestReport:
    calendar = calendar or FxCalendar()
    entry = frames[(symbol, entry_tf)]
    clock = FakeClock(entry.index[0].to_pydatetime())
    provider = ReplayProvider(frames, clock)
    store = InMemoryStore()
    deps = Deps(
        data=provider,
        clock=clock,
        store=store,
        notify=RecordingNotifier(),
        strategies=list(strategies),
        risk=risk,
        kill_switch=KillSwitch(clock=clock),
        filters=FilterChain([RolloverFilter(calendar), HolidayFilter(calendar)]),
        calendar=calendar,
        slippage=slippage,
        outcome_max_bars=outcome_max_bars,
        account_equity=100000.0,  # Default for backtests
        account_currency="USD",
        risk_per_trade_pct=0.5,
    )
    result = run_replay(deps, clock, provider, symbol, entry_tf, start=start, end=end)
    outcomes = tuple(store.get_outcomes())
    groups = {s.id: s.strategy for s in store.all_signals()}
    return BacktestReport(
        symbol=symbol,
        candles_processed=result.candles_processed,
        signals=result.signals,
        outcomes=outcomes,
        unresolved=len(store.get_open_signals()),
        metrics=summarize(outcomes),
        by_strategy=summarize_by(outcomes, groups),
    )
