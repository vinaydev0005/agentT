"""Tests for OverrideStore strategy mode overrides (/live command)."""

from __future__ import annotations

import tempfile
from datetime import UTC, datetime
from pathlib import Path

from tradingagent.learning.overrides import OverrideStore


def test_promote_strategy():
    """promote_strategy sets mode to live and clears demotion."""
    with tempfile.TemporaryDirectory() as d:
        store = OverrideStore(Path(d) / "overrides.json")
        now = datetime.now(UTC)
        store.promote_strategy("trend_pullback", now)
        assert store.get_mode_override("trend_pullback") == "live"
        # Demoted should be cleared
        assert "trend_pullback" not in store.demoted()


def test_promote_strategy_clears_demotion():
    """Promoting a previously demoted strategy clears the demotion."""
    with tempfile.TemporaryDirectory() as d:
        store = OverrideStore(Path(d) / "overrides.json")
        now = datetime.now(UTC)
        # First demote
        store.demote("trend_pullback", "bad performance", now)
        assert store.effective_mode("trend_pullback", "live") == "shadow"
        # Then promote
        store.promote_strategy("trend_pullback", now)
        assert store.get_mode_override("trend_pullback") == "live"
        assert store.effective_mode("trend_pullback", "live") == "live"
        assert "trend_pullback" not in store.demoted()


def test_demote_to_shadow():
    """demote_to_shadow sets mode to shadow and records demotion."""
    with tempfile.TemporaryDirectory() as d:
        store = OverrideStore(Path(d) / "overrides.json")
        now = datetime.now(UTC)
        store.demote_to_shadow("ema_adx", "manual via /live off", now)
        assert store.get_mode_override("ema_adx") == "shadow"
        demoted = store.demoted()
        assert "ema_adx" in demoted
        assert demoted["ema_adx"]["reason"] == "manual via /live off"


def test_demote_to_shadow_overrides_promote():
    """Demoting after promoting sets mode back to shadow."""
    with tempfile.TemporaryDirectory() as d:
        store = OverrideStore(Path(d) / "overrides.json")
        now = datetime.now(UTC)
        store.promote_strategy("trend_pullback", now)
        assert store.get_mode_override("trend_pullback") == "live"
        store.demote_to_shadow("trend_pullback", "user request", now)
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
        now = datetime.now(UTC)
        store.promote_strategy("trend_pullback", now)
        v1 = store.version

        # New instance loads from file
        store2 = OverrideStore(path)
        assert store2.version == v1
        assert store2.get_mode_override("trend_pullback") == "live"


def test_effective_mode_respects_override():
    """effective_mode returns override mode when set, else demotion logic."""
    with tempfile.TemporaryDirectory() as d:
        store = OverrideStore(Path(d) / "overrides.json")
        now = datetime.now(UTC)

        # No override: effective_mode follows demotion logic
        assert store.effective_mode("strat", "live") == "live"
        store.demote("strat", "test", now)
        assert store.effective_mode("strat", "live") == "shadow"

        # With override=live: effective_mode returns live even if demoted
        store.promote_strategy("strat", now)
        assert store.effective_mode("strat", "live") == "live"

        # Override=shadow: effective_mode returns shadow
        store.demote_to_shadow("strat", "test2", now)
        assert store.effective_mode("strat", "live") == "shadow"

    # Test with configured=off
    with tempfile.TemporaryDirectory() as d:
        store = OverrideStore(Path(d) / "overrides.json")
        now = datetime.now(UTC)
        store.promote_strategy("strat", now)
        assert store.effective_mode("strat", "off") == "live"  # override wins


def test_multiple_strategies_independent():
    """Each strategy has its own independent mode override."""
    with tempfile.TemporaryDirectory() as d:
        store = OverrideStore(Path(d) / "overrides.json")
        now = datetime.now(UTC)
        store.promote_strategy("trend_pullback", now)
        store.demote_to_shadow("ema_adx", "test", now)

        assert store.get_mode_override("trend_pullback") == "live"
        assert store.get_mode_override("ema_adx") == "shadow"
        assert store.get_mode_override("unknown") is None


def test_version_increments_on_mode_changes():
    """Version increments on promote/demote operations."""
    with tempfile.TemporaryDirectory() as d:
        store = OverrideStore(Path(d) / "overrides.json")
        now = datetime.now(UTC)

        v0 = store.version
        store.promote_strategy("strat", now)
        assert store.version == v0 + 1

        store.demote_to_shadow("strat", "reason", now)
        assert store.version == v0 + 2
