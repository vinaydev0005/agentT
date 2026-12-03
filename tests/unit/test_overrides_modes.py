"""Tests for OverrideStore strategy mode overrides (/live command)."""

from __future__ import annotations

import tempfile
from datetime import UTC, datetime
from pathlib import Path

from tradingagent.learning.overrides import OverrideStore


def test_promote_strategy():
    """promote_strategy sets mode to live without clearing a learning demotion."""
    with tempfile.TemporaryDirectory() as d:
        store = OverrideStore(Path(d) / "overrides.json")
        store.promote_strategy("trend_pullback")
        assert store.get_mode_override("trend_pullback") == "live"
        # A plain promotion does NOT clear a learning demotion.
        assert store.effective_mode("trend_pullback", "live") == "live"


def test_promote_strategy_does_not_clear_demotion():
    """A plain promotion leaves a learning demotion in place (demotion still wins)."""
    with tempfile.TemporaryDirectory() as d:
        store = OverrideStore(Path(d) / "overrides.json")
        store.demote("trend_pullback", "bad performance", datetime.now(UTC))
        assert store.effective_mode("trend_pullback", "live") == "shadow"
        # Plain promotion does not clear the demotion.
        store.promote_strategy("trend_pullback")
        assert store.get_mode_override("trend_pullback") == "live"
        assert store.effective_mode("trend_pullback", "live") == "shadow"
        assert "trend_pullback" in store.demoted()


def test_promote_strategy_force_clears_demotion():
    """promote_strategy(force=True) clears the learning demotion."""
    with tempfile.TemporaryDirectory() as d:
        store = OverrideStore(Path(d) / "overrides.json")
        now = datetime.now(UTC)
        store.demote("trend_pullback", "bad performance", now)
        store.promote_strategy("trend_pullback", force=True)
        assert store.get_mode_override("trend_pullback") == "live"
        assert store.effective_mode("trend_pullback", "live") == "live"
        assert "trend_pullback" not in store.demoted()


def test_demote_to_shadow():
    """demote_to_shadow sets mode to shadow and does not write the demoted map."""
    with tempfile.TemporaryDirectory() as d:
        store = OverrideStore(Path(d) / "overrides.json")
        store.demote_to_shadow("ema_adx")
        assert store.get_mode_override("ema_adx") == "shadow"
        assert "ema_adx" not in store.demoted()


def test_demote_to_shadow_overrides_promote():
    """Demoting after promoting sets mode back to shadow."""
    with tempfile.TemporaryDirectory() as d:
        store = OverrideStore(Path(d) / "overrides.json")
        store.promote_strategy("trend_pullback")
        assert store.get_mode_override("trend_pullback") == "live"
        store.demote_to_shadow("trend_pullback")
        assert store.get_mode_override("trend_pullback") == "shadow"


def test_get_mode_override_none_when_not_set():
    """get_mode_override returns None when no override is set."""
    with tempfile.TemporaryDirectory() as d:
        store = OverrideStore(Path(d) / "overrides.json")
        assert store.get_mode_override("unknown_strategy") is None


def test_modes_persist_across_reload():
    """Mode overrides survive file reload (version increments)."""
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "overrides.json"
        store = OverrideStore(path)
        store.promote_strategy("trend_pullback")
        v1 = store.version

        # New instance loads from file
        store2 = OverrideStore(path)
        assert store2.version == v1
        assert store2.get_mode_override("trend_pullback") == "live"


def test_effective_mode_demotion_beats_live_override():
    """effective_mode lets a learning demotion beat an explicit "live" override."""
    with tempfile.TemporaryDirectory() as d:
        store = OverrideStore(Path(d) / "overrides.json")
        now = datetime.now(UTC)

        # No override: effective_mode follows demotion logic
        assert store.effective_mode("strat", "live") == "live"
        store.demote("strat", "test", now)
        assert store.effective_mode("strat", "live") == "shadow"

        # A "live" override does NOT beat a demotion: demotion wins.
        store.promote_strategy("strat")
        assert store.effective_mode("strat", "live") == "shadow"

        # A force promotion clears the demotion, then the override applies.
        store.promote_strategy("strat", force=True)
        assert store.effective_mode("strat", "live") == "live"

        # Override=shadow: effective_mode returns shadow.
        store.demote_to_shadow("strat")
        assert store.effective_mode("strat", "live") == "shadow"

    # Test with configured=off
    with tempfile.TemporaryDirectory() as d:
        store = OverrideStore(Path(d) / "overrides.json")
        now = datetime.now(UTC)
        store.promote_strategy("strat")
        assert store.effective_mode("strat", "off") == "live"  # override wins


def test_multiple_strategies_independent():
    """Each strategy has its own independent mode override."""
    with tempfile.TemporaryDirectory() as d:
        store = OverrideStore(Path(d) / "overrides.json")
        store.promote_strategy("trend_pullback")
        store.demote_to_shadow("ema_adx")

        assert store.get_mode_override("trend_pullback") == "live"
        assert store.get_mode_override("ema_adx") == "shadow"
        assert store.get_mode_override("unknown") is None


def test_version_increments_on_mode_changes():
    """Version increments on promote/demote operations."""
    with tempfile.TemporaryDirectory() as d:
        store = OverrideStore(Path(d) / "overrides.json")
        v0 = store.version

        store.promote_strategy("strat")
        assert store.version == v0 + 1

        store.demote_to_shadow("strat")
        assert store.version == v0 + 2
