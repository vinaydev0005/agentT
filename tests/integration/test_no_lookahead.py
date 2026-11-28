"""End-to-end proof that decisions at time T cannot depend on data after T."""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from tests.conftest import Env
from tradingagent.backtest.runner import run_replay
from tradingagent.domain.models import Signal, StrategyContext
from tradingagent.pipeline.orchestrator import ActiveStrategy
from tradingagent.selftest.golden import GOLDEN_SYMBOL, GOLDEN_TIMEFRAME
from tradingagent.utils.timeutils import timeframe_to_timedelta


def _signature(signals: Sequence[Signal]) -> list[tuple]:
    return [(s.timestamp, s.side, s.entry, s.stop_loss, s.take_profit) for s in signals]


def test_signals_up_to_t_do_not_change_when_the_future_changes(candles: pd.DataFrame) -> None:
    cut = 35  # decisions up to the close of candle #35
    cutoff = candles.index[cut].to_pydatetime() + timeframe_to_timedelta(GOLDEN_TIMEFRAME)

    future_scrambled = candles.copy()
    rng = np.random.default_rng(7)
    noise = rng.uniform(0.5, 1.5, size=(len(candles) - cut - 1, 4))
    future_scrambled.iloc[cut + 1 :, :4] = future_scrambled.iloc[cut + 1 :, :4].to_numpy() * noise

    results = []
    for frame in (candles, future_scrambled):
        env = Env(frame)
        results.append(
            run_replay(
                env.deps, env.clock, env.provider, GOLDEN_SYMBOL, GOLDEN_TIMEFRAME, end=cutoff
            ).signals
        )
    assert results[0] and _signature(results[0]) == _signature(results[1])


class _Spy:
    """Records the newest candle each strategy call can see."""

    name = "spy"
    version = "0"
    warmup_bars = 1

    def __init__(self) -> None:
        self.seen: list[tuple[pd.Timestamp, pd.Timestamp]] = []

    def generate(self, candles: pd.DataFrame, ctx: StrategyContext) -> Sequence[Signal]:
        self.seen.append((candles.index[-1], pd.Timestamp(ctx.now)))
        return []


def test_strategy_never_sees_the_forming_or_future_candle(candles: pd.DataFrame) -> None:
    env = Env(candles)
    spy = _Spy()
    env.deps.strategies = [ActiveStrategy(spy, mode="shadow")]
    run_replay(env.deps, env.clock, env.provider, GOLDEN_SYMBOL, GOLDEN_TIMEFRAME)
    delta = timeframe_to_timedelta(GOLDEN_TIMEFRAME)
    assert len(spy.seen) == len(candles)
    assert all(newest + delta <= now for newest, now in spy.seen)
