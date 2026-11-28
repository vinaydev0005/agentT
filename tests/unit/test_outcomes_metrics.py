from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from tradingagent.domain.models import Outcome, Side, Signal, SignalStatus
from tradingagent.evaluation.metrics import summarize, summarize_by
from tradingagent.evaluation.outcome_tracker import resolve_signal
from tradingagent.fx.calendar import fx_trading_day

T0 = datetime(2024, 1, 2, 9, 0, tzinfo=UTC)  # signal candle close; next candle opens here


def signal(side: Side = Side.BUY) -> Signal:
    if side is Side.BUY:
        sl, tp = 1.0990, 1.1020
    else:
        sl, tp = 1.1010, 1.0980
    return Signal(
        timestamp=T0,
        symbol="EUR_USD",
        market="forex",
        timeframe="15m",
        strategy="s",
        strategy_version="1",
        side=side,
        entry=1.1000,
        stop_loss=sl,
        take_profit=tp,
        reason="t",
    )


def candles(rows: list[tuple[float, float, float]], spread: float = 0.0) -> pd.DataFrame:
    """rows: (high, low, close) mid prices; bid/ask are mid -/+ spread/2."""
    index = pd.date_range(T0, periods=len(rows), freq="15min", tz="UTC")
    out = pd.DataFrame(rows, columns=["high", "low", "close"], index=index)
    out["open"] = out["close"]
    if spread:
        for col in ("high", "low", "close"):
            out[f"bid_{col}"] = out[col] - spread / 2
            out[f"ask_{col}"] = out[col] + spread / 2
    return out


def test_buy_take_profit() -> None:
    out = resolve_signal(
        signal(),
        candles([(1.1005, 1.0995, 1.1), (1.1010, 1.0998, 1.1005), (1.1021, 1.1004, 1.1018)]),
    )
    assert out is not None
    assert out.result is SignalStatus.TP_HIT and out.bars == 3
    assert out.r_multiple == pytest.approx(2.0)
    assert out.resolved_at == T0 + timedelta(minutes=45)  # open of 3rd candle + 15m


def test_buy_stop_loss() -> None:
    out = resolve_signal(signal(), candles([(1.1005, 1.0989, 1.0995)]))
    assert out is not None and out.result is SignalStatus.SL_HIT
    assert out.r_multiple == pytest.approx(-1.0)


def test_both_levels_in_one_candle_assumes_stop_first() -> None:
    out = resolve_signal(signal(), candles([(1.1025, 1.0985, 1.1)]))
    assert out is not None and out.result is SignalStatus.SL_HIT


def test_sell_levels_and_r() -> None:
    tp = resolve_signal(signal(Side.SELL), candles([(1.1002, 1.0979, 1.0985)]))
    assert tp is not None and tp.result is SignalStatus.TP_HIT and tp.r_multiple == pytest.approx(2)
    sl = resolve_signal(signal(Side.SELL), candles([(1.1011, 1.0995, 1.1005)]))
    assert (
        sl is not None and sl.result is SignalStatus.SL_HIT and sl.r_multiple == pytest.approx(-1)
    )


def test_spread_makes_take_profit_harder_for_buys() -> None:
    rows = [(1.1021, 1.1000, 1.1015)]  # mid high just above TP
    assert resolve_signal(signal(), candles(rows)) is not None  # mid-only: TP hit
    # 4-pip spread: bid high = 1.1019 < TP 1.1020 -> not hit
    assert resolve_signal(signal(), candles(rows, spread=0.0004), max_bars=1).result is (
        SignalStatus.EXPIRED
    )


def test_spread_makes_stops_easier_for_sells() -> None:
    rows = [(1.1008, 1.0995, 1.1000)]  # mid high below SL 1.1010
    assert resolve_signal(signal(Side.SELL), candles(rows), max_bars=1).result is (
        SignalStatus.EXPIRED
    )
    out = resolve_signal(signal(Side.SELL), candles(rows, spread=0.0004))  # ask high 1.1010
    assert out is not None and out.result is SignalStatus.SL_HIT


def test_slippage_hurts_entry_and_stops_but_not_take_profit() -> None:
    sl = resolve_signal(signal(), candles([(1.1005, 1.0989, 1.0995)]), slippage=0.0001)
    assert sl is not None and sl.r_multiple == pytest.approx(-1.2)
    tp = resolve_signal(signal(), candles([(1.1025, 1.1000, 1.1020)]), slippage=0.0001)
    assert tp is not None and tp.r_multiple == pytest.approx(1.9)


def test_expiry_uses_exit_side_close() -> None:
    out = resolve_signal(signal(), candles([(1.1005, 1.0995, 1.1005)] * 3), max_bars=3)
    assert out is not None and out.result is SignalStatus.EXPIRED
    assert out.bars == 3 and out.r_multiple == pytest.approx(0.5)


def test_still_open_returns_none_and_validates() -> None:
    assert resolve_signal(signal(), candles([(1.1005, 1.0995, 1.1)]), max_bars=5) is None
    assert resolve_signal(signal(), candles([])) is None
    with pytest.raises(ValueError):
        resolve_signal(signal(), candles([]), max_bars=0)
    with pytest.raises(ValueError):
        resolve_signal(signal(), candles([]), slippage=-1)


def outcome(r: float, minutes: int, sid: str = "a") -> Outcome:
    result = SignalStatus.TP_HIT if r > 0 else SignalStatus.SL_HIT
    return Outcome(sid, T0 + timedelta(minutes=minutes), result, r, 1)


def test_metrics_hand_computed() -> None:
    m = summarize([outcome(r, i) for i, r in enumerate([2, -1, -1, 2, -1])])
    assert (m.trades, m.wins, m.losses) == (5, 2, 3)
    assert m.win_rate == pytest.approx(0.4) and m.total_r == pytest.approx(1.0)
    assert m.avg_r == pytest.approx(0.2) and m.profit_factor == pytest.approx(4 / 3)
    assert m.max_drawdown_r == pytest.approx(2.0)


def test_metrics_edge_cases_and_grouping() -> None:
    assert summarize([]).trades == 0
    assert summarize([outcome(1.0, 0)]).profit_factor == float("inf")
    groups = {"a": "s1", "b": "s2"}
    by = summarize_by([outcome(1, 0, "a"), outcome(-1, 1, "b"), outcome(1, 2, "zzz")], groups)
    assert set(by) == {"s1", "s2", "unknown"} and by["s2"].losses == 1


def test_fx_trading_day_rolls_at_1700_new_york() -> None:
    assert fx_trading_day(datetime(2024, 1, 2, 21, 59, tzinfo=UTC)) == datetime(2024, 1, 2).date()
    assert fx_trading_day(datetime(2024, 1, 2, 22, 0, tzinfo=UTC)) == datetime(2024, 1, 3).date()
    assert fx_trading_day(datetime(2024, 7, 2, 20, 59, tzinfo=UTC)) == datetime(2024, 7, 2).date()
    assert fx_trading_day(datetime(2024, 7, 2, 21, 0, tzinfo=UTC)) == datetime(2024, 7, 3).date()
