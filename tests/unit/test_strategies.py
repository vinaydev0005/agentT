from datetime import timedelta

import pandas as pd
import pytest

from tests.unit.strategy_data import (
    context,
    crossing_index,
    downtrend_htf,
    frame_from_closes,
    mirror,
    pullback_closes,
    uptrend_htf,
)
from tests.unit.test_indicators import adx_ref, tr_ref, wilder_ref
from tradingagent.domain.models import Side
from tradingagent.strategies import available_strategies, create_strategy
from tradingagent.strategies.ema_adx import EmaAdx
from tradingagent.strategies.trend_pullback import TrendPullback

CLOSES = pullback_closes()
CROSS = crossing_index(CLOSES)


def entry_frame(upto: int = CROSS, **kwargs) -> pd.DataFrame:
    return frame_from_closes(CLOSES, **kwargs).iloc[: upto + 1]


def expected_atr(frame: pd.DataFrame, period: int = 14) -> float:
    tr = tr_ref(frame.high.tolist(), frame.low.tolist(), frame.close.tolist())
    return wilder_ref(tr, period)[-1]


def test_registry_has_all_strategies() -> None:
    assert {"dummy_bullish", "trend_pullback", "ema_adx"} <= set(available_strategies())
    strat = create_strategy("trend_pullback", sessions=["london"], ema_trend=50, version="2.0")
    assert strat.version == "2.0" and strat.sessions == ("london",)  # type: ignore[attr-defined]


def test_buy_signal_with_exact_levels() -> None:
    frame = entry_frame()
    (signal,) = TrendPullback().generate(frame, context(uptrend_htf()))
    atr = expected_atr(frame)
    assert signal.side is Side.BUY and signal.strategy == "trend_pullback"
    assert signal.entry == pytest.approx(frame.close.iloc[-1])
    assert signal.stop_loss == pytest.approx(signal.entry - 1.2 * atr)
    assert signal.take_profit == pytest.approx(signal.entry + 4.0 * atr)
    assert signal.risk_reward == pytest.approx(4.0 / 1.2)
    assert signal.timestamp == frame.index[-1].to_pydatetime() + timedelta(minutes=15)
    assert "up-trend" in signal.reason and "RSI14" in signal.reason


def test_no_signal_one_bar_before_the_cross_or_after_it() -> None:
    htf = uptrend_htf()
    assert TrendPullback().generate(entry_frame(CROSS - 1), context(htf)) == []
    assert TrendPullback().generate(entry_frame(CROSS + 1), context(htf)) == []  # already crossed


def test_requires_a_confirming_higher_timeframe_trend() -> None:
    frame = entry_frame()
    strat = TrendPullback()
    assert strat.generate(frame, context(downtrend_htf())) == []  # wrong direction
    assert strat.generate(frame, context(None)) == []  # no HTF data
    assert strat.generate(frame, context(uptrend_htf(bars=100))) == []  # not enough HTF bars
    flat = frame_from_closes([1.1] * 300, freq="1h")
    assert strat.generate(frame, context(flat)) == []  # no trend


def test_sell_signal_in_a_downtrend() -> None:
    mirrored = mirror(CLOSES)
    frame = frame_from_closes(mirrored).iloc[: CROSS + 1]
    (signal,) = TrendPullback().generate(frame, context(downtrend_htf()))
    atr = expected_atr(frame)
    assert signal.side is Side.SELL
    assert signal.stop_loss == pytest.approx(signal.entry + 1.2 * atr)
    assert signal.take_profit == pytest.approx(signal.entry - 4.0 * atr)
    assert "down-trend" in signal.reason


def test_session_gate() -> None:
    frame, htf = entry_frame(), uptrend_htf()
    strat = TrendPullback(sessions=["london", "london_ny_overlap"])
    assert strat.generate(frame, context(htf, frozenset({"tokyo"}))) == []
    assert strat.generate(frame, context(htf, frozenset({"london"}))) != []
    assert strat.generate(frame, context(htf, None)) != []  # unknown sessions: no gating
    assert TrendPullback().generate(frame, context(htf, frozenset({"tokyo"}))) != []  # no rule


def test_spread_filter_and_bid_ask_fills() -> None:
    htf = uptrend_htf()
    wide = entry_frame(spread=0.0003)  # 3 pips
    assert TrendPullback(max_spread_pips=1.5).generate(wide, context(htf)) == []
    tight = entry_frame(spread=0.0001)  # 1 pip
    (signal,) = TrendPullback(max_spread_pips=1.5).generate(tight, context(htf))
    assert signal.entry == pytest.approx(tight.ask_close.iloc[-1])  # BUY fills at the ask
    mirrored = frame_from_closes(mirror(CLOSES), spread=0.0001).iloc[: CROSS + 1]
    (sell,) = TrendPullback().generate(mirrored, context(downtrend_htf()))
    assert sell.entry == pytest.approx(mirrored.bid_close.iloc[-1])  # SELL fills at the bid


def test_not_enough_entry_candles() -> None:
    assert TrendPullback().generate(entry_frame(10), context(uptrend_htf())) == []


@pytest.mark.parametrize(
    "kwargs", [{"rsi_pullback_level": 0}, {"rsi_pullback_level": 60}, {"sl_atr_mult": 0}]
)
def test_parameter_validation(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        TrendPullback(**kwargs)


def test_prefix_independence() -> None:
    """Signals for a candle must not change when later candles exist in the data."""
    full = frame_from_closes(CLOSES)
    htf = uptrend_htf()
    seen = []
    for i in range(CROSS - 3, CROSS + 4):
        seen.append(bool(TrendPullback().generate(full.iloc[: i + 1], context(htf))))
    assert seen.count(True) == 1 and seen[3] is True  # only the crossing candle


# ------------------------------ ema_adx ------------------------------
def trend_after_flat() -> list[float]:
    closes = [1.10 + 0.0001 * ((-1) ** i) for i in range(80)]  # flat, tiny zig-zag
    for _ in range(60):
        closes.append(closes[-1] + 0.0004)
    return closes


def ema_cross_index(closes: list[float], fast: int = 20, slow: int = 50) -> int:
    s = pd.Series(closes)
    f, sl = s.ewm(span=fast, adjust=False).mean(), s.ewm(span=slow, adjust=False).mean()
    for i in range(slow + 30, len(closes)):
        if f.iloc[i - 1] <= sl.iloc[i - 1] and f.iloc[i] > sl.iloc[i]:
            return i
    raise AssertionError("no EMA cross")


def test_ema_adx_buy_on_cross_when_adx_is_high_enough() -> None:
    closes = trend_after_flat()
    cross = ema_cross_index(closes)
    frame = frame_from_closes(closes).iloc[: cross + 1]
    (signal,) = EmaAdx(adx_min=0).generate(frame, context(None))
    assert signal.side is Side.BUY and "EMA20/50" in signal.reason
    atr = expected_atr(frame)
    assert signal.stop_loss == pytest.approx(signal.entry - 1.5 * atr)
    # the ADX gate sits exactly on the independently computed ADX value
    strength = adx_ref(frame.high.tolist(), frame.low.tolist(), frame.close.tolist(), 14)[-1]
    assert EmaAdx(adx_min=strength - 0.01).generate(frame, context(None)) != []
    assert EmaAdx(adx_min=strength + 0.01).generate(frame, context(None)) == []
    # and no signal on the bar before the cross
    assert EmaAdx(adx_min=0).generate(frame.iloc[:-1], context(None)) == []


def test_ema_adx_sell_mirror_and_validation() -> None:
    closes = mirror(trend_after_flat())
    s = pd.Series(closes)
    f, sl = s.ewm(span=20, adjust=False).mean(), s.ewm(span=50, adjust=False).mean()
    cross = next(
        i
        for i in range(80, len(closes))
        if f.iloc[i - 1] >= sl.iloc[i - 1] and f.iloc[i] < sl.iloc[i]
    )
    frame = frame_from_closes(closes).iloc[: cross + 1]
    (signal,) = EmaAdx(adx_min=0).generate(frame, context(None))
    assert signal.side is Side.SELL
    with pytest.raises(ValueError):
        EmaAdx(fast=50, slow=20)


def test_ema_adx_gates_by_session_and_warmup() -> None:
    closes = trend_after_flat()
    frame = frame_from_closes(closes).iloc[: ema_cross_index(closes) + 1]
    gated = EmaAdx(adx_min=0, sessions=["london"])
    assert gated.generate(frame, context(None, frozenset({"tokyo"}))) == []
    assert gated.generate(frame.iloc[:30], context(None)) == []
    assert adx_ref  # reference implementation is shared with the indicator tests


@pytest.mark.parametrize(
    ("previous", "latest", "fires"),
    [
        (39.9, 40.0, True),  # crosses up to exactly the level
        (39.0, 41.0, True),
        (40.0, 41.0, False),  # was already AT the level: not a fresh recovery
        (39.0, 39.9, False),  # has not recovered yet
        (41.0, 42.0, False),
    ],
)
def test_buy_trigger_boundaries(monkeypatch, previous: float, latest: float, fires: bool) -> None:
    monkeypatch.setattr(
        "tradingagent.strategies.trend_pullback.rsi",
        lambda close, period: pd.Series([previous, latest]),
    )
    got = TrendPullback().generate(entry_frame(), context(uptrend_htf()))
    assert bool(got) is fires


@pytest.mark.parametrize(
    ("previous", "latest", "fires"),
    [(60.1, 60.0, True), (61.0, 59.0, True), (60.0, 59.0, False), (61.0, 60.1, False)],
)
def test_sell_trigger_boundaries(monkeypatch, previous: float, latest: float, fires: bool) -> None:
    monkeypatch.setattr(
        "tradingagent.strategies.trend_pullback.rsi",
        lambda close, period: pd.Series([previous, latest]),
    )
    got = TrendPullback().generate(entry_frame(), context(downtrend_htf()))
    assert bool(got) is fires
