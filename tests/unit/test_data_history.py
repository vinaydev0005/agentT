from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tradingagent.adapters.data.history import (
    add_synthetic_spread,
    load_candles,
    load_history,
    ohlc_is_consistent,
    parse_dukascopy_csv,
    parse_generic_csv,
    parse_histdata_m1,
    resample_ohlc,
    save_candles,
)
from tradingagent.adapters.data.synthetic import generate_m1
from tradingagent.fx.calendar import FxCalendar
from tradingagent.fx.pips import default_spec

EURUSD = default_spec("EUR_USD")


def write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text)
    return path


def test_histdata_is_converted_from_fixed_est_to_utc(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        "h.csv",
        "20240102 170000;1.10435;1.10441;1.10430;1.10438;0\n"
        "20240102 170100;1.10438;1.10450;1.10436;1.10449;0\n",
    )
    frame = parse_histdata_m1(path)
    assert frame.index[0] == pd.Timestamp("2024-01-02 22:00", tz="UTC")  # EST = UTC-5, no DST
    assert frame["close"].tolist() == [1.10438, 1.10449]


def test_dukascopy_parser(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        "d.csv",
        "Gmt time,Open,High,Low,Close,Volume\n"
        "02.01.2024 08:01:00.000,1.1,1.2,1.0,1.15,10\n"
        "02.01.2024 08:00:00.000,1.0,1.1,0.9,1.05,12\n",
    )
    frame = parse_dukascopy_csv(path)
    assert frame.index[0] == pd.Timestamp("2024-01-02 08:00", tz="UTC")  # sorted
    assert frame["volume"].tolist() == [12, 10]


def test_generic_parser_dedupes_keeping_last(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        "g.csv",
        "time,open,high,low,close\n2024-01-02T08:00:00Z,1,2,0.5,1.5\n2024-01-02T08:00:00Z,1,3,0.5,2.5\n",
    )
    frame = parse_generic_csv(path)
    assert len(frame) == 1 and frame["close"].iloc[0] == 2.5


def test_load_history_dispatch_and_unknown_format(tmp_path: Path) -> None:
    path = write(tmp_path, "g.csv", "time,open,high,low,close\n2024-01-02T08:00:00Z,1,2,0.5,1.5\n")
    assert len(load_history(path, "generic")) == 1
    with pytest.raises(ValueError):
        load_history(path, "mystery")


def m1_block() -> pd.DataFrame:
    index = pd.date_range("2024-01-02 08:00", periods=5, freq="min", tz="UTC")
    return pd.DataFrame(
        {
            "open": [1.0, 1.1, 1.2, 1.3, 1.4],
            "high": [1.2, 1.3, 1.5, 1.4, 1.6],
            "low": [0.9, 1.0, 1.1, 1.2, 1.3],
            "close": [1.1, 1.2, 1.3, 1.4, 1.5],
            "volume": [1, 2, 3, 4, 5],
        },
        index=index,
    )


def test_resample_aggregates_each_field_correctly() -> None:
    out = resample_ohlc(m1_block(), "5m")
    assert len(out) == 1
    row = out.iloc[0]
    assert (row.open, row.high, row.low, row.close, row.volume) == (1.0, 1.6, 0.9, 1.5, 15)
    assert out.index[0] == pd.Timestamp("2024-01-02 08:00", tz="UTC")  # labelled by OPEN time


def test_resample_drops_empty_bins_instead_of_inventing_candles() -> None:
    frame = m1_block()
    far = frame.copy()
    far.index = far.index + pd.Timedelta(hours=2)
    out = resample_ohlc(pd.concat([frame, far]), "15m")
    assert len(out) == 2


def test_resample_handles_bid_ask_columns() -> None:
    spread = add_synthetic_spread(m1_block(), EURUSD, 2.0)
    out = resample_ohlc(spread, "5m").iloc[0]
    assert out.ask_high == pytest.approx(1.6 + 0.0001) and out.bid_low == pytest.approx(
        0.9 - 0.0001
    )
    assert out.bid_open == pytest.approx(1.0 - 0.0001) and out.ask_close == pytest.approx(
        1.5 + 0.0001
    )


def test_synthetic_spread() -> None:
    out = add_synthetic_spread(m1_block(), EURUSD, 1.0)
    assert (out["ask_close"] - out["bid_close"]).tolist() == pytest.approx([0.0001] * 5)
    assert ((out["ask_close"] + out["bid_close"]) / 2).tolist() == pytest.approx(
        m1_block()["close"].tolist()
    )
    with pytest.raises(ValueError):
        add_synthetic_spread(m1_block(), EURUSD, -1)


def test_cache_round_trip(tmp_path: Path) -> None:
    frame = add_synthetic_spread(m1_block(), EURUSD, 1.0).rename_axis("time")
    save_candles(frame, tmp_path / "sub" / "c.csv")
    loaded = load_candles(tmp_path / "sub" / "c.csv")
    pd.testing.assert_frame_equal(loaded, frame, check_freq=False, check_index_type=False)


def test_synthetic_generator_is_deterministic_and_market_hours_only() -> None:
    a = generate_m1(EURUSD, days=10, seed=3)
    b = generate_m1(EURUSD, days=10, seed=3)
    c = generate_m1(EURUSD, days=10, seed=4)
    assert a.equals(b) and not a.equals(c)
    assert FxCalendar().open_mask(a.index).all()
    assert ohlc_is_consistent(a)
    gaps = pd.Series(a.index).diff().dropna()
    assert gaps.max() > pd.Timedelta(hours=40)  # the weekend is a real gap


def test_no_tuple_index_deprecation() -> None:
    import warnings

    import pandas as pd

    warnings.filterwarnings("error", category=FutureWarning, module="pandas")
    idx = pd.MultiIndex.from_tuples([("x", 1), ("x", 2)])
    df = pd.DataFrame({"a": [1, 2], "b": [3, 4]}, index=idx)
    # This should NOT raise FutureWarning in our fixed code
    result = df.xs("x", level=0)
    assert len(result) == 2


def test_open_mask_matches_the_scalar_calendar_across_dst_weeks() -> None:
    calendar = FxCalendar()
    index = pd.date_range(
        datetime(2024, 3, 4, tzinfo=UTC), datetime(2024, 3, 18, tzinfo=UTC), freq="7min"
    )
    vector = calendar.open_mask(index)
    scalar = np.array([calendar.is_market_open(ts.to_pydatetime()) for ts in index])
    assert (vector == scalar).all()
    nov = pd.date_range(
        datetime(2024, 10, 28, tzinfo=UTC), datetime(2024, 11, 11, tzinfo=UTC), freq="11min"
    )
    assert (
        calendar.open_mask(nov)
        == np.array([calendar.is_market_open(t.to_pydatetime()) for t in nov])
    ).all()
