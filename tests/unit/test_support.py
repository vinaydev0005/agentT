"""Kill switch, event bus, predictors, registry, formatting, replay provider, config."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from tests.unit.test_models import make
from tradingagent.adapters.clock import FakeClock
from tradingagent.adapters.data.replay_provider import ReplayProvider
from tradingagent.adapters.notify.formatting import format_signal
from tradingagent.config.loader import load_config
from tradingagent.domain.errors import ConfigError, DataUnavailableError
from tradingagent.domain.events import Event
from tradingagent.guards.kill_switch import KillSwitch
from tradingagent.pipeline.event_bus import EventBus
from tradingagent.pipeline.predictors import PredictorChain
from tradingagent.strategies import available_strategies, create_strategy, register_strategy

CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"


def test_kill_switch_memory_and_file(tmp_path: Path) -> None:
    flag = tmp_path / "KILL"
    switch = KillSwitch(flag)
    assert not switch.engaged() and switch.reason is None
    switch.engage("test")
    assert switch.engaged() and switch.reason == "test"
    switch.release()
    assert not switch.engaged()
    flag.touch()
    assert switch.engaged() and "flag file" in (switch.reason or "")


def test_event_bus_isolates_failing_subscriber() -> None:
    bus = EventBus()
    seen: list[Event] = []

    def boom(_: Event) -> None:
        raise RuntimeError("subscriber bug")

    bus.subscribe(boom)
    bus.subscribe(seen.append)
    event = Event(at=datetime(2024, 1, 1, tzinfo=UTC))
    bus.publish(event)
    assert seen == [event]
    assert "subscriber bug" in bus.subscriber_errors[0]


class _Fixed:
    def __init__(self, name: str, value: float) -> None:
        self.name, self.version, self._value = name, "1", value

    def score(self, signal: object) -> float:
        return self._value


def test_predictor_chain_noop_and_average() -> None:
    signal = make()
    assert PredictorChain().apply(signal) is signal
    scored = PredictorChain([_Fixed("a", 0.8), _Fixed("b", 0.4)]).apply(signal)
    assert scored.confidence == pytest.approx(0.6)
    assert scored.model_version == "a@1,b@1"
    assert scored.id == signal.id


def test_registry() -> None:
    assert "dummy_bullish" in available_strategies()
    assert create_strategy("dummy_bullish").name == "dummy_bullish"
    with pytest.raises(KeyError):
        create_strategy("nope")
    with pytest.raises(ValueError):
        register_strategy("dummy_bullish")(lambda: create_strategy("dummy_bullish"))


def test_format_signal_contains_key_fields() -> None:
    text = format_signal(make(confidence=0.72))
    for token in (
        "EUR_USD BUY",
        "Entry 1.10000",
        "SL 1.09000",
        "TP 1.12000",
        "(R:R 2.0)",
        "Confidence: 72%",
    ):
        assert token in text


def test_replay_provider_validates_input(candles: pd.DataFrame) -> None:
    clock = FakeClock(candles.index[0].to_pydatetime())
    with pytest.raises(ValueError):
        ReplayProvider({("X", "15m"): candles.drop(columns=["close"])}, clock)
    naive = candles.copy()
    naive.index = naive.index.tz_localize(None)
    with pytest.raises(ValueError):
        ReplayProvider({("X", "15m"): naive}, clock)
    provider = ReplayProvider({("X", "15m"): candles}, clock)
    with pytest.raises(DataUnavailableError):
        provider.get_candles("Y", "15m", 10)
    with pytest.raises(DataUnavailableError):
        provider.close_times("Y", "15m")


def test_replay_provider_end_parameter(candles: pd.DataFrame) -> None:
    clock = FakeClock(candles.index[-1].to_pydatetime() + timedelta(hours=1))
    provider = ReplayProvider({("X", "15m"): candles}, clock)
    cutoff = candles.index[9].to_pydatetime() + timedelta(minutes=15)
    out = provider.get_candles("X", "15m", 500, end=cutoff)
    assert len(out) == 10 and out.index[-1] == candles.index[9]


def test_real_config_loads() -> None:
    config = load_config(CONFIG_DIR)
    assert config.settings.mode.value == "signal_only"
    # D1: both strategies ship enabled, in shadow.
    tp = config.strategies["trend_pullback"]
    assert tp.enabled and tp.mode == "shadow"
    ea = config.strategies["ema_adx"]
    assert ea.enabled and ea.mode == "shadow"


def _write_config(directory: Path, **overrides: str) -> None:
    files = {
        "settings.yaml": "mode: signal_only\n",
        "risk.yaml": (CONFIG_DIR / "risk.yaml").read_text(),
        "symbols.yaml": (CONFIG_DIR / "symbols.yaml").read_text(),
        "strategies.yaml": "{}\n",
    }
    files.update(overrides)
    for name, content in files.items():
        (directory / name).write_text(content)


def test_config_rejects_unknown_keys_and_bad_values(tmp_path: Path) -> None:
    _write_config(tmp_path, **{"settings.yaml": "mode: signal_only\nmystery: 1\n"})
    with pytest.raises(ConfigError):
        load_config(tmp_path)
    _write_config(tmp_path, **{"risk.yaml": "risk_per_trade_pct: 50\n"})
    with pytest.raises(ConfigError):
        load_config(tmp_path)
    _write_config(
        tmp_path,
        **{"symbols.yaml": "forex:\n  enabled: true\n  timeframes: ['7x']\n"},
    )
    with pytest.raises(ConfigError):
        load_config(tmp_path)


def test_config_missing_file_and_bad_yaml(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_config(tmp_path)
    _write_config(tmp_path, **{"settings.yaml": "mode: [unclosed\n"})
    with pytest.raises(ConfigError):
        load_config(tmp_path)


def test_unquoted_yaml_off_is_accepted(tmp_path: Path) -> None:
    _write_config(tmp_path, **{"strategies.yaml": "s:\n  enabled: false\n  mode: off\n"})
    assert load_config(tmp_path).strategies["s"].mode == "off"
