from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from tests.conftest import Env
from tradingagent.adapters.storage.candle_archive import CandleArchive
from tradingagent.backtest.runner import run_replay
from tradingagent.domain.events import OutcomeResolved, SignalApproved
from tradingagent.fx.calendar import FxCalendar
from tradingagent.learning.overrides import OverrideStore
from tradingagent.selftest.golden import GOLDEN_SYMBOL, GOLDEN_TIMEFRAME

NOW = datetime(2024, 1, 2, tzinfo=UTC)


def replay(env: Env) -> None:
    run_replay(env.deps, env.clock, env.provider, GOLDEN_SYMBOL, GOLDEN_TIMEFRAME)


def delivered(env: Env) -> list[bool]:
    return [e.delivered for e in env.store.events if isinstance(e, SignalApproved)]


def test_demoted_strategy_is_stored_but_never_sent(env: Env, tmp_path: Path) -> None:
    overrides = OverrideStore(tmp_path / "o.json")
    overrides.demote("dummy_bullish", "bad", NOW)
    env.deps.overrides = overrides
    replay(env)
    assert env.store.all_signals() and not env.notifier.messages  # not even "closed" alerts
    assert delivered(env) and not any(delivered(env))
    assert any(isinstance(e, OutcomeResolved) for e in env.store.events)  # still measured


def test_restored_strategy_is_live_again(env: Env, tmp_path: Path) -> None:
    overrides = OverrideStore(tmp_path / "o.json")
    overrides.demote("dummy_bullish", "bad", NOW)
    overrides.restore_strategy("dummy_bullish")
    env.deps.overrides = overrides
    replay(env)
    assert all(delivered(env)) and env.notifier.messages


def test_blocked_symbol_goes_to_shadow_but_other_symbols_do_not(env: Env, tmp_path: Path) -> None:
    overrides = OverrideStore(tmp_path / "o.json")
    overrides.block_segment("dummy_bullish", "USD_JPY", None, "bad", NOW)
    env.deps.overrides = overrides
    replay(env)  # the golden data is EUR_USD
    assert all(delivered(env)) and delivered(env)
    overrides.block_segment("dummy_bullish", GOLDEN_SYMBOL, None, "bad", NOW)
    env2 = Env(env.candles)
    env2.deps.overrides = overrides
    replay(env2)
    assert not any(delivered(env2)) and delivered(env2)


def test_blocked_session_only_affects_that_session(env: Env, tmp_path: Path) -> None:
    overrides = OverrideStore(tmp_path / "o.json")
    overrides.block_segment("dummy_bullish", None, "london", "bad", NOW)
    env.deps.overrides = overrides
    env.deps.calendar = FxCalendar()
    replay(env)
    flags = {
        e.signal.timestamp.hour < 17: e.delivered
        for e in env.store.events
        if isinstance(e, SignalApproved)
    }
    # london session is 08:00-17:00 UTC in January: signals in it are shadow, later ones live
    assert flags == {True: False, False: True}


def test_archive_appends_dedupes_and_persists(tmp_path: Path, candles: pd.DataFrame) -> None:
    archive = CandleArchive(tmp_path / "arch")
    assert archive.load("EUR_USD", "15m").empty
    assert archive.add("EUR_USD", "15m", candles.iloc[:10]) == 10
    assert archive.add("EUR_USD", "15m", candles.iloc[5:15]) == 5  # only the new ones
    assert archive.add("EUR_USD", "15m", candles.iloc[:15]) == 0
    assert archive.add("EUR_USD", "15m", candles.iloc[0:0]) == 0
    reopened = CandleArchive(tmp_path / "arch")  # a new process continues where it stopped
    assert reopened.add("EUR_USD", "15m", candles.iloc[10:20]) == 5
    loaded = reopened.load("EUR_USD", "15m")
    assert (
        len(loaded) == 20
        and loaded.index.is_monotonic_increasing
        and not loaded.index.has_duplicates
    )
    assert loaded["close"].tolist() == candles["close"].iloc[:20].tolist()


def test_archive_keeps_the_original_columns(tmp_path: Path, candles: pd.DataFrame) -> None:
    archive = CandleArchive(tmp_path)
    archive.add("X", "15m", candles.iloc[:5])
    extra = candles.iloc[5:8].assign(bid_close=1.0)  # new column appears later: ignored, no crash
    assert archive.add("X", "15m", extra) == 3
    assert list(archive.load("X", "15m").columns) == list(candles.columns)


def test_pipeline_archives_every_closed_candle(env: Env, tmp_path: Path) -> None:
    env.deps.archive = CandleArchive(tmp_path / "arch")
    replay(env)
    stored = env.deps.archive.load(GOLDEN_SYMBOL, GOLDEN_TIMEFRAME)
    assert len(stored) == len(env.candles)
    assert stored["close"].tolist() == env.candles["close"].tolist()


def test_a_failing_archive_never_breaks_trading(env: Env) -> None:
    class Broken:
        def add(self, *args: object) -> int:
            raise OSError("disk full")

    env.deps.archive = Broken()  # type: ignore[assignment]
    replay(env)
    assert env.store.all_signals()
