"""Integration tests for the 1h maintenance of the candle archive."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pandas as pd

from tradingagent.adapters.clock import FakeClock
from tradingagent.adapters.data.history import resample_ohlc
from tradingagent.adapters.data.replay_provider import ReplayProvider
from tradingagent.adapters.notify.console import RecordingNotifier
from tradingagent.adapters.storage.candle_archive import CandleArchive
from tradingagent.adapters.storage.memory_store import InMemoryStore
from tradingagent.domain.events import CandleClosed
from tradingagent.guards.kill_switch import KillSwitch
from tradingagent.pipeline.orchestrator import ActiveStrategy, Deps, on_candle_closed
from tradingagent.risk.chain import RiskChain
from tradingagent.risk.rules import MinRiskReward
from tradingagent.strategies import create_strategy
from tradingagent.utils.timeutils import timeframe_to_timedelta

SYMBOL = "EUR_USD"
TIMEFRAME = "15m"


def _frame15(ts) -> pd.DataFrame:
    n = len(ts)
    return pd.DataFrame(
        {
            "open": [1.10 + i * 0.0001 for i in range(n)],
            "high": [1.1005 + i * 0.0001 for i in range(n)],
            "low": [1.0995 + i * 0.0001 for i in range(n)],
            "close": [1.10 + i * 0.0001 for i in range(n)],
            "volume": [100.0] * n,
        },
        index=pd.DatetimeIndex(ts, tz="UTC"),
    )


def test_maintenance_writes_only_complete_hours(tmp_path: Path) -> None:
    """A partial hour writes nothing; a full hour writes exactly that hour."""
    archive = CandleArchive(tmp_path / "candles")
    # Three bars of the 08:00 hour: incomplete -> nothing written.
    partial = pd.DatetimeIndex(
        ["2024-01-01 08:00", "2024-01-01 08:15", "2024-01-01 08:30"], tz="UTC"
    )
    written = archive.maintain_higher_timeframe(SYMBOL, _frame15(partial), "1h", "15m")
    assert written == 0
    assert archive.load(SYMBOL, "1h").empty

    # Four bars complete the 08:00 hour.
    full = pd.DatetimeIndex(
        ["2024-01-01 08:00", "2024-01-01 08:15", "2024-01-01 08:30", "2024-01-01 08:45"],
        tz="UTC",
    )
    written = archive.maintain_higher_timeframe(SYMBOL, _frame15(full), "1h", "15m")
    assert written == 1
    loaded = archive.load(SYMBOL, "1h")
    assert len(loaded) == 1
    assert loaded.index[0] == pd.Timestamp("2024-01-01 08:00", tz="UTC")


def test_maintenance_never_writes_the_forming_hour(tmp_path: Path) -> None:
    """An open (forming) hour never makes it into the 1h file."""
    archive = CandleArchive(tmp_path / "candles")
    # 08:00 hour complete, then two bars of the forming 09:00 hour.
    ts = pd.DatetimeIndex(
        [
            "2024-01-01 08:00",
            "2024-01-01 08:15",
            "2024-01-01 08:30",
            "2024-01-01 08:45",
            "2024-01-01 09:00",
            "2024-01-01 09:15",
        ],
        tz="UTC",
    )
    written = archive.maintain_higher_timeframe(SYMBOL, _frame15(ts), "1h", "15m")
    assert written == 1
    loaded = archive.load(SYMBOL, "1h")
    assert len(loaded) == 1
    assert loaded.index[0] == pd.Timestamp("2024-01-01 08:00", tz="UTC")


def test_maintenance_is_idempotent(tmp_path: Path) -> None:
    """A second maintenance call writes nothing new."""
    archive = CandleArchive(tmp_path / "candles")
    ts = pd.DatetimeIndex(
        ["2024-01-01 08:00", "2024-01-01 08:15", "2024-01-01 08:30", "2024-01-01 08:45"], tz="UTC"
    )
    frame = _frame15(ts)
    first = archive.maintain_higher_timeframe(SYMBOL, frame, "1h", "15m")
    second = archive.maintain_higher_timeframe(SYMBOL, frame, "1h", "15m")
    assert first == 1 and second == 0
    assert len(archive.load(SYMBOL, "1h")) == 1


def test_orchestrator_over_series_leaves_1h_equal_to_resampling(tmp_path: Path) -> None:
    """Replaying a 15m series leaves the 1h file equal to its resampling."""
    ts = pd.date_range("2024-01-01 08:00", periods=48, freq="15min", tz="UTC")
    candles = _frame15(ts)
    archive = CandleArchive(tmp_path / "candles")
    clock = FakeClock(ts[0].to_pydatetime())
    provider = ReplayProvider({(SYMBOL, TIMEFRAME): candles}, clock)
    deps = Deps(
        data=provider,
        clock=clock,
        store=InMemoryStore(),
        notify=RecordingNotifier(),
        strategies=[ActiveStrategy(create_strategy("dummy_bullish"), mode="live")],
        risk=RiskChain([MinRiskReward(1.5)]),
        kill_switch=KillSwitch(),
        archive=archive,
        account_equity=100000.0,
        account_currency="USD",
        risk_per_trade_pct=0.5,
    )
    delta = timeframe_to_timedelta(TIMEFRAME)
    for i in range(len(ts)):
        close = ts[i] + delta
        clock.set(close + timedelta(minutes=1))
        event = CandleClosed(at=close, symbol=SYMBOL, timeframe=TIMEFRAME)
        on_candle_closed(event, deps)

    loaded_15 = archive.load(SYMBOL, TIMEFRAME)
    loaded_1h = archive.load(SYMBOL, "1h")
    assert len(loaded_15) == len(ts)
    expected = resample_ohlc(loaded_15, "1h")
    assert len(loaded_1h) == len(expected)
    pd.testing.assert_frame_equal(
        loaded_1h.sort_index(),
        expected.sort_index(),
        check_exact=False,
        rtol=1e-6,
        atol=1e-9,
        check_freq=False,
    )


def test_archive_rejects_dirty_frame_fail_closed(tmp_path: Path) -> None:
    """A frame that fails validation is never written to the archive (fail-closed).

    The 15m AND the 1h file must both stay clean; maintain_higher_timeframe is not
    reached for a rejected frame.
    """
    dirty = _frame15(
        pd.DatetimeIndex(["2024-01-01 08:00", "2024-01-01 08:15"], tz="UTC")
    ).copy()
    dirty.loc[dirty.index[1], "close"] = float("nan")  # NaN in OHLC -> rejected

    archive = CandleArchive(tmp_path / "candles")
    clock = FakeClock(dirty.index[1].to_pydatetime() + timedelta(minutes=15))
    provider = ReplayProvider({(SYMBOL, TIMEFRAME): dirty}, clock)
    deps = Deps(
        data=provider,
        clock=clock,
        store=InMemoryStore(),
        notify=RecordingNotifier(),
        strategies=[],  # nothing runs after rejection
        risk=RiskChain(),
        kill_switch=KillSwitch(),
        archive=archive,
        account_equity=100000.0,
        account_currency="USD",
        risk_per_trade_pct=0.5,
    )
    event = CandleClosed(
        at=dirty.index[1].to_pydatetime() + timedelta(minutes=15),
        symbol=SYMBOL,
        timeframe=TIMEFRAME,
    )
    on_candle_closed(event, deps)

    # Neither the 15m nor the 1h file may contain the dirty bar.
    assert not archive.path(SYMBOL, TIMEFRAME).is_file()
    assert not archive.path(SYMBOL, "1h").is_file()
