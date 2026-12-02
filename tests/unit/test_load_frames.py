"""Tests for load_frames applying synthetic spread to archive data."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest

from tradingagent.adapters.storage.candle_archive import CandleArchive
from tradingagent.config.schemas import AppConfig
from tradingagent.learning.config import LearningConfig
from tradingagent.learning.jobs import LearningContext, load_frames
from tradingagent.learning.overrides import OverrideStore
from tradingagent.learning.proposals import ProposalStore
from tradingagent.learning.registry import ModelRegistry


class MockStore:
    def all_signals(self):
        return []

    def get_outcomes(self):
        return []


class MockNotifier:
    async def send_admin(self, msg: str):
        pass

    async def send(self, msg: str):
        pass


def _make_app_config() -> AppConfig:
    """Create a minimal AppConfig for testing."""
    raw = {
        "settings": {"mode": "signal_only", "timezone": "UTC", "selftest_on_start": False},
        "risk": {
            "risk_per_trade_pct": 1.0,
            "min_risk_reward": 1.5,
            "max_open_signals": 5,
            "max_net_currency_exposure_pct": 20.0,
            "daily_loss_limit_r": 3.0,
            "consecutive_loss_pause": 3,
            "cooldown_candles": 0,
            "max_stop_distance_atr": 3.0,
        },
        "symbols": {
            "forex": {
                "enabled": True,
                "provider": "yahoo",
                "fallback_providers": [],
                "assumed_spread_pips": 1.0,
                "symbols": ["EUR_USD"],
                "timeframes": ["15m"],
                "price_components": "BA",
                "rollover_blackout_minutes": [-15, 30],
                "symbol_map": {"EUR_USD": "EURUSD=X"},
                "max_bar_lag_bars": 2,
            },
            "crypto": {"enabled": False, "provider": "ccxt", "symbols": [], "timeframes": []},
        },
        "strategies": {
            "trend_pullback": {
                "enabled": True,
                "mode": "shadow",
                "version": "0.1.0",
                "sessions": ["london", "ny"],
                "params": {},
            }
        },
    }
    return AppConfig.model_validate(raw)


def _make_mid_only_frame(periods: int = 1000) -> pd.DataFrame:
    """Create mid-only frame (no bid/ask columns)."""
    idx = pd.date_range("2024-01-01", periods=periods, freq="15min", tz="UTC")
    return pd.DataFrame(
        {"open": 1.1, "high": 1.101, "low": 1.099, "close": 1.1005, "volume": 100.0},
        index=idx,
    )


def _make_bid_ask_frame(periods: int = 1000) -> pd.DataFrame:
    """Create frame with bid/ask columns (real broker data)."""
    idx = pd.date_range("2024-01-01", periods=periods, freq="15min", tz="UTC")
    return pd.DataFrame(
        {
            "bid_open": 1.1,
            "bid_high": 1.101,
            "bid_low": 1.099,
            "bid_close": 1.1005,
            "ask_open": 1.1001,
            "ask_high": 1.1011,
            "ask_low": 1.0991,
            "ask_close": 1.1006,
            "volume": 100.0,
        },
        index=idx,
    )


def test_load_frames_adds_synthetic_spread_to_mid_only_archive(tmp_path: Path) -> None:
    """Mid-only archive frames get synthetic bid/ask columns added."""
    archive = CandleArchive(tmp_path / "candles")
    # Add mid-only data to archive
    mid_frame = _make_mid_only_frame()
    entry_tf = "15m"
    archive.add("EUR_USD", entry_tf, mid_frame)

    config = _make_app_config()
    learning_config = LearningConfig(
        min_archive_days=1,
        spread_pips=1.0,
    )
    ctx = LearningContext(
        config=config,
        learning=learning_config,
        store=MockStore(),
        overrides=OverrideStore(tmp_path / "overrides.json"),
        proposals=ProposalStore(tmp_path / "proposals"),
        registry=ModelRegistry(tmp_path / "models"),
        notifier=MockNotifier(),
        now=datetime.now(UTC),
        config_dir=tmp_path,
        archive=archive,
    )

    frames = load_frames(ctx, "EUR_USD", entry_tf, None)

    assert frames is not None
    entry_frame = frames[("EUR_USD", entry_tf)]
    # Should have bid/ask columns now
    assert "bid_open" in entry_frame.columns
    assert "ask_open" in entry_frame.columns
    assert "bid_close" in entry_frame.columns
    assert "ask_close" in entry_frame.columns


def test_load_frames_does_not_double_add_to_bid_ask_archive(tmp_path: Path) -> None:
    """Archive frames already with bid/ask should not get synthetic spread added again."""
    archive = CandleArchive(tmp_path / "candles")
    # Add bid/ask data to archive
    ba_frame = _make_bid_ask_frame()
    entry_tf = "15m"
    archive.add("EUR_USD", entry_tf, ba_frame)

    config = _make_app_config()
    learning_config = LearningConfig(
        min_archive_days=1,
        spread_pips=1.0,
    )
    ctx = LearningContext(
        config=config,
        learning=learning_config,
        store=MockStore(),
        overrides=OverrideStore(tmp_path / "overrides.json"),
        proposals=ProposalStore(tmp_path / "proposals"),
        registry=ModelRegistry(tmp_path / "models"),
        notifier=MockNotifier(),
        now=datetime.now(UTC),
        config_dir=tmp_path,
        archive=archive,
    )

    frames = load_frames(ctx, "EUR_USD", entry_tf, None)

    assert frames is not None
    entry_frame = frames[("EUR_USD", entry_tf)]
    # Should keep original bid/ask values (not shifted by spread again)
    # Original mid was ~1.1005, bid=1.1005, ask=1.1006
    # If doubled, bid would be ~1.1004 and ask ~1.1007
    assert entry_frame["bid_close"].iloc[0] == pytest.approx(1.1005)
    assert entry_frame["ask_close"].iloc[0] == pytest.approx(1.1006)


def test_load_frames_applies_spread_to_both_entry_and_htf(tmp_path: Path) -> None:
    """Both entry timeframe and higher timeframe get synthetic spread when needed."""
    archive = CandleArchive(tmp_path / "candles")
    # Add mid-only data for both timeframes
    entry_mid = _make_mid_only_frame()
    htf_mid = _make_mid_only_frame(200)  # fewer 1h candles
    archive.add("EUR_USD", "15m", entry_mid)
    archive.add("EUR_USD", "1h", htf_mid)

    config = _make_app_config()
    learning_config = LearningConfig(
        min_archive_days=1,
        spread_pips=1.0,
    )
    ctx = LearningContext(
        config=config,
        learning=learning_config,
        store=MockStore(),
        overrides=OverrideStore(tmp_path / "overrides.json"),
        proposals=ProposalStore(tmp_path / "proposals"),
        registry=ModelRegistry(tmp_path / "models"),
        notifier=MockNotifier(),
        now=datetime.now(UTC),
        config_dir=tmp_path,
        archive=archive,
    )

    frames = load_frames(ctx, "EUR_USD", "15m", "1h")

    assert frames is not None
    # Both should have bid/ask
    entry_frame = frames[("EUR_USD", "15m")]
    htf_frame = frames[("EUR_USD", "1h")]
    for col in ["bid_open", "ask_open", "bid_close", "ask_close"]:
        assert col in entry_frame.columns
        assert col in htf_frame.columns


def test_load_frames_returns_none_when_archive_too_short(tmp_path: Path) -> None:
    """When archive span is less than min_archive_days, returns None."""
    archive = CandleArchive(tmp_path / "candles")
    # Very short archive (same day)
    idx = pd.date_range("2024-01-01", periods=10, freq="15min", tz="UTC")
    short_frame = pd.DataFrame(
        {"open": 1.1, "high": 1.101, "low": 1.099, "close": 1.1005, "volume": 100.0},
        index=idx,
    )
    archive.add("EUR_USD", "15m", short_frame)

    config = _make_app_config()
    learning_config = LearningConfig(
        min_archive_days=30,  # need 30 days, have < 1 day
        spread_pips=1.0,
    )
    ctx = LearningContext(
        config=config,
        learning=learning_config,
        store=MockStore(),
        overrides=OverrideStore(tmp_path / "overrides.json"),
        proposals=ProposalStore(tmp_path / "proposals"),
        registry=ModelRegistry(tmp_path / "models"),
        notifier=MockNotifier(),
        now=datetime.now(UTC),
        config_dir=tmp_path,
        archive=archive,
    )

    frames = load_frames(ctx, "EUR_USD", "15m", None)
    assert frames is None


def test_load_frames_uses_custom_spread_pips_from_config(tmp_path: Path) -> None:
    """Synthetic spread uses learning.spread_pips from config."""
    archive = CandleArchive(tmp_path / "candles")
    mid_frame = _make_mid_only_frame()
    archive.add("EUR_USD", "15m", mid_frame)

    config = _make_app_config()
    learning_config = LearningConfig(
        min_archive_days=1,
        spread_pips=2.5,  # Custom spread
    )
    ctx = LearningContext(
        config=config,
        learning=learning_config,
        store=MockStore(),
        overrides=OverrideStore(tmp_path / "overrides.json"),
        proposals=ProposalStore(tmp_path / "proposals"),
        registry=ModelRegistry(tmp_path / "models"),
        notifier=MockNotifier(),
        now=datetime.now(UTC),
        config_dir=tmp_path,
        archive=archive,
    )

    frames = load_frames(ctx, "EUR_USD", "15m", None)

    assert frames is not None
    entry_frame = frames[("EUR_USD", "15m")]
    # Default EUR_USD pip_size = 0.0001, half spread = 2.5 * 0.0001 / 2 = 0.000125
    # mid close = 1.1005, bid = 1.1005 - 0.000125 = 1.100375
    assert entry_frame["bid_close"].iloc[0] == pytest.approx(1.100375)
    assert entry_frame["ask_close"].iloc[0] == pytest.approx(1.100625)
