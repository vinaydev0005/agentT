"""Golden test: the dummy strategy on the fixed dataset must produce this exact, reviewed list.
If this test fails, either a bug was introduced or the change is intentional and the snapshot
must be re-reviewed before it is updated."""

import json
from pathlib import Path

from tests.conftest import Env
from tradingagent.backtest.runner import run_replay
from tradingagent.selftest.golden import GOLDEN_SYMBOL, GOLDEN_TIMEFRAME, golden_candles

SNAPSHOT = Path(__file__).resolve().parents[1] / "fixtures" / "golden_dummy_signals.json"


def test_dummy_strategy_matches_reviewed_snapshot() -> None:
    env = Env(golden_candles())
    result = run_replay(env.deps, env.clock, env.provider, GOLDEN_SYMBOL, GOLDEN_TIMEFRAME)
    actual = [
        {
            "timestamp": s.timestamp.isoformat(),
            "side": s.side.value,
            "entry": round(s.entry, 6),
            "stop_loss": round(s.stop_loss, 6),
            "take_profit": round(s.take_profit, 6),
            "id": s.id,
        }
        for s in result.signals
    ]
    assert actual == json.loads(SNAPSHOT.read_text())
