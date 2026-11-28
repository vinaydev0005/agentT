from datetime import UTC, datetime

from hypothesis import given
from hypothesis import strategies as st

from tradingagent.domain.models import Side, Signal

prices = st.floats(min_value=0.0001, max_value=100000, allow_nan=False, allow_infinity=False)
distances = st.floats(min_value=1e-6, max_value=1000, allow_nan=False, allow_infinity=False)


@given(entry=prices, risk=distances, reward=distances, side=st.sampled_from(Side))
def test_valid_levels_always_satisfy_invariants(
    entry: float, risk: float, reward: float, side: Side
) -> None:
    if side is Side.BUY:
        sl, tp = entry - risk, entry + reward
    else:
        sl, tp = entry + risk, entry - reward
    if min(sl, tp) <= 0 or entry in (sl, tp):
        return  # not a constructible price set; covered by the invalid-signal unit tests
    signal = Signal(
        timestamp=datetime(2024, 1, 1, tzinfo=UTC),
        symbol="EUR_USD",
        market="forex",
        timeframe="15m",
        strategy="s",
        strategy_version="1",
        side=side,
        entry=entry,
        stop_loss=sl,
        take_profit=tp,
        reason="prop",
    )
    assert signal.risk_reward > 0
    if side is Side.BUY:
        assert signal.stop_loss < signal.entry < signal.take_profit
    else:
        assert signal.take_profit < signal.entry < signal.stop_loss
