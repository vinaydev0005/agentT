"""Real evaluator for the tuner: replays history through the actual pipeline."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Any

import pandas as pd

from tradingagent.backtest.engine import run_backtest
from tradingagent.fx.pips import default_spec
from tradingagent.learning.tuner import EvalResult
from tradingagent.pipeline.orchestrator import ActiveStrategy
from tradingagent.risk.chain import RiskChain
from tradingagent.strategies import create_strategy

_FIELDS = ("open", "high", "low", "close")


def scale_spread(frame: pd.DataFrame, factor: float) -> pd.DataFrame:
    """Widen (factor > 1) or narrow the bid/ask spread around the mid price."""
    if factor == 1.0 or "bid_close" not in frame.columns:
        return frame
    out = frame.copy()
    for name in _FIELDS:
        mid = frame[name]
        out[f"bid_{name}"] = mid - (mid - frame[f"bid_{name}"]) * factor
        out[f"ask_{name}"] = mid + (frame[f"ask_{name}"] - mid) * factor
    return out


class BacktestEvaluator:
    """Evaluates parameter sets on a TRAIN window [start, split) and TEST window [split, end]."""

    def __init__(
        self,
        frames: dict[tuple[str, str], pd.DataFrame],
        symbol: str,
        entry_tf: str,
        strategy_name: str,
        base_params: Mapping[str, Any],
        risk: RiskChain,
        split_at: datetime,
        *,
        slippage_pips: float = 0.0,
        outcome_max_bars: int = 48,
    ) -> None:
        self._frames = frames
        self._symbol, self._entry_tf = symbol, entry_tf
        self._strategy, self._base = strategy_name, dict(base_params)
        self._risk = risk
        self._split = split_at
        self._slippage = slippage_pips * default_spec(symbol).pip_size
        self._max_bars = outcome_max_bars
        self._scaled: dict[float, dict[tuple[str, str], pd.DataFrame]] = {}

    def _frames_for(self, cost: float) -> dict[tuple[str, str], pd.DataFrame]:
        if cost not in self._scaled:
            self._scaled[cost] = {k: scale_spread(v, cost) for k, v in self._frames.items()}
        return self._scaled[cost]

    def __call__(self, params: Mapping[str, float], window: str, cost: float = 1.0) -> EvalResult:
        merged = {
            **self._base,
            **{
                k: (int(v) if float(v).is_integer() and k in self._ints() else v)
                for k, v in params.items()
            },
        }
        strategy = create_strategy(self._strategy, **merged)
        if cost != 1.0 and hasattr(strategy, "max_spread_pips"):
            # a cost stress must measure what costs do to trades taken, so the strategy's own
            # spread filter is widened by the same factor instead of silently blocking everything
            merged["max_spread_pips"] = strategy.max_spread_pips * cost
            strategy = create_strategy(self._strategy, **merged)
        start, end = (None, self._split) if window == "train" else (self._split, None)
        report = run_backtest(
            self._frames_for(cost),
            self._symbol,
            self._entry_tf,
            [ActiveStrategy(strategy, mode="shadow")],
            self._risk,
            slippage=self._slippage * cost,
            outcome_max_bars=self._max_bars,
            start=start,
            end=end,
        )
        return EvalResult(report.metrics, tuple(o.r_multiple for o in report.outcomes))

    def _ints(self) -> set[str]:
        return {k for k, v in self._base.items() if isinstance(v, int) and not isinstance(v, bool)}
