"""Indicators are checked three ways: hand-computed cases, an independent plain-Python
reference implementation, and a causality test (no look-ahead)."""

import math

import numpy as np
import pandas as pd
import pytest

from tradingagent.indicators.core import adx, atr, ema, rsi, sma, true_range, wilder

NAN = float("nan")


def ohlc(n: int = 300, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 1.1 + np.cumsum(rng.normal(0, 0.0007, n))
    open_ = np.concatenate([[1.1], close[:-1]])
    high = np.maximum(open_, close) + rng.uniform(0, 0.0005, n)
    low = np.minimum(open_, close) - rng.uniform(0, 0.0005, n)
    index = pd.date_range("2024-01-02", periods=n, freq="15min", tz="UTC")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close}, index=index)


# ---------- independent reference implementations (plain loops) ----------
def wilder_ref(values: list[float], n: int) -> list[float]:
    out = [NAN] * len(values)
    start = next(i for i, v in enumerate(values) if not math.isnan(v))
    avg = sum(values[start : start + n]) / n
    out[start + n - 1] = avg
    for i in range(start + n, len(values)):
        avg = (avg * (n - 1) + values[i]) / n
        out[i] = avg
    return out


def rsi_ref(closes: list[float], n: int) -> list[float]:
    gains = [max(closes[i] - closes[i - 1], 0.0) for i in range(1, len(closes))]
    losses = [max(closes[i - 1] - closes[i], 0.0) for i in range(1, len(closes))]
    out = [NAN] * len(closes)
    ag, al = sum(gains[:n]) / n, sum(losses[:n]) / n

    def value(g: float, loss: float) -> float:
        if loss == 0:
            return 50.0 if g == 0 else 100.0
        return 100 - 100 / (1 + g / loss)

    out[n] = value(ag, al)
    for j in range(n, len(gains)):
        ag = (ag * (n - 1) + gains[j]) / n
        al = (al * (n - 1) + losses[j]) / n
        out[j + 1] = value(ag, al)
    return out


def tr_ref(h: list[float], low: list[float], c: list[float]) -> list[float]:
    out = [h[0] - low[0]]
    for i in range(1, len(c)):
        out.append(max(h[i] - low[i], abs(h[i] - c[i - 1]), abs(low[i] - c[i - 1])))
    return out


def adx_ref(h: list[float], low: list[float], c: list[float], n: int) -> list[float]:
    tr = tr_ref(h, low, c)
    plus, minus = [NAN], [NAN]
    for i in range(1, len(c)):
        up, down = h[i] - h[i - 1], low[i - 1] - low[i]
        plus.append(up if up > down and up > 0 else 0.0)
        minus.append(down if down > up and down > 0 else 0.0)
    tr[0] = NAN
    s_tr, s_p, s_m = wilder_ref(tr, n), wilder_ref(plus, n), wilder_ref(minus, n)
    dx = [NAN] * len(c)
    for i in range(len(c)):
        if not math.isnan(s_tr[i]):
            pdi, mdi = 100 * s_p[i] / s_tr[i], 100 * s_m[i] / s_tr[i]
            dx[i] = 100 * abs(pdi - mdi) / (pdi + mdi)
    return wilder_ref(dx, n)


def close_enough(actual: pd.Series, expected: list[float]) -> None:
    np.testing.assert_allclose(actual.to_numpy(), np.array(expected), rtol=1e-9, equal_nan=True)


# ---------- hand-computed cases ----------
def test_sma_and_ema_hand_computed() -> None:
    s = pd.Series([1.0, 2.0, 3.0, 4.0])
    assert sma(s, 2).tolist()[1:] == [1.5, 2.5, 3.5]
    e = ema(s, 3)  # alpha = 0.5, seeded with the first value: 1, 1.5, 2.25, 3.125
    assert math.isnan(e.iloc[0]) and math.isnan(e.iloc[1])
    assert e.iloc[2] == pytest.approx(2.25) and e.iloc[3] == pytest.approx(3.125)


def test_rsi_hand_computed() -> None:
    out = rsi(pd.Series([1.0, 2.0, 3.0, 2.0, 3.0]), 2)
    assert out.iloc[:2].isna().all()
    assert out.iloc[2] == pytest.approx(100.0)
    assert out.iloc[3] == pytest.approx(50.0)
    assert out.iloc[4] == pytest.approx(75.0)


def test_rsi_flat_series_is_50_and_rising_is_100() -> None:
    assert rsi(pd.Series([1.0] * 10), 3).dropna().eq(50.0).all()
    assert rsi(pd.Series([float(i) for i in range(1, 12)]), 3).dropna().eq(100.0).all()


def test_atr_hand_computed() -> None:
    high = pd.Series([2.0, 3.0, 4.0])
    low = pd.Series([1.0, 1.0, 2.0])
    close = pd.Series([1.5, 2.5, 3.0])
    assert true_range(high, low, close).tolist() == [1.0, 2.0, 2.0]
    out = atr(high, low, close, 2)
    assert math.isnan(out.iloc[0])
    assert out.iloc[1] == pytest.approx(1.5) and out.iloc[2] == pytest.approx(1.75)


def test_wilder_not_enough_data_is_all_nan() -> None:
    assert wilder(pd.Series([1.0, 2.0]), 5).isna().all()


# ---------- independent reference cross-checks ----------
@pytest.mark.parametrize("period", [5, 14])
def test_matches_reference_implementations(period: int) -> None:
    d = ohlc()
    h, low, c = d.high.tolist(), d.low.tolist(), d.close.tolist()
    close_enough(rsi(d.close, period), rsi_ref(c, period))
    close_enough(atr(d.high, d.low, d.close, period), wilder_ref(tr_ref(h, low, c), period))
    close_enough(adx(d.high, d.low, d.close, period), adx_ref(h, low, c, period))


def test_ranges() -> None:
    d = ohlc()
    r = rsi(d.close).dropna()
    a = adx(d.high, d.low, d.close).dropna()
    assert r.between(0, 100).all() and a.between(0, 100).all()
    assert (atr(d.high, d.low, d.close).dropna() > 0).all()


# ---------- causality: no look-ahead ----------
@pytest.mark.parametrize(
    "fn",
    [
        lambda d: sma(d.close, 20),
        lambda d: ema(d.close, 20),
        lambda d: rsi(d.close, 14),
        lambda d: atr(d.high, d.low, d.close, 14),
        lambda d: adx(d.high, d.low, d.close, 14),
    ],
    ids=["sma", "ema", "rsi", "atr", "adx"],
)
def test_indicators_are_causal(fn) -> None:
    d = ohlc(200)
    full = fn(d)
    for i in range(60, 200, 17):
        prefix_last = fn(d.iloc[:i]).iloc[-1]
        assert prefix_last == pytest.approx(full.iloc[i - 1], rel=1e-9, nan_ok=True)
