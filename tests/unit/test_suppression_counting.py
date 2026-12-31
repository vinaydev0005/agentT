"""Per-reason suppression counters and per-day shadow-alert caps."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import pytest

from tradingagent.pipeline import orchestrator as _orchestrator
from tradingagent.pipeline.orchestrator import (
    _count_suppression,
    _increment_shadow_alert,
    _shadow_alert_count,
    reconcile_shadow_alerts,
    reconcile_suppressions,
    reset_shadow_alerts_for_day,
    reset_suppressions_for_day,
    suppression_counts_for_day,
)


@pytest.fixture(autouse=True)
def _reset_pipeline_counters():
    """Clear module-global suppression / shadow-alert counters between tests.

    Resets the real attributes on tradingagent.pipeline.orchestrator (not the
    local import aliases, which `reconcile_*`/`reset_*` rebind). This keeps every
    test's state isolated regardless of test ordering in the full suite.
    """
    _orchestrator._SUPPRESSION_COUNTS = {}
    _orchestrator._SHADOW_ALERT_COUNTS = {}
    yield
    _orchestrator._SUPPRESSION_COUNTS = {}
    _orchestrator._SHADOW_ALERT_COUNTS = {}


def test_count_suppression_groups_by_reason_and_day() -> None:
    day = date(2026, 12, 30)
    now = datetime(day.year, day.month, day.day, 10, 0, tzinfo=UTC)
    _count_suppression("EUR_USD", "15m", "market closed", now)
    _count_suppression("EUR_USD", "15m", "market closed", now)
    _count_suppression("EUR_USD", "15m", "kill switch engaged", now)
    _count_suppression("GBP_USD", "15m", "market closed", now)
    counts = suppression_counts_for_day(day)
    assert counts == {
        ("EUR_USD", "15m", "market closed"): 2,
        ("EUR_USD", "15m", "kill switch engaged"): 1,
        ("GBP_USD", "15m", "market closed"): 1,
    }


def test_reset_suppressions_for_day_drops_only_that_day() -> None:
    # fixture already resets module state; start explicitly clean per ordering
    _orchestrator._SUPPRESSION_COUNTS = {}
    now = datetime(2026, 12, 30, 10, 0, tzinfo=UTC)
    _count_suppression("EUR_USD", "15m", "market closed", now)
    _count_suppression("EUR_USD", "15m", "market closed", now - timedelta(days=1))
    reset_suppressions_for_day(date(2026, 12, 30))
    assert suppression_counts_for_day(date(2026, 12, 30)) == {}
    assert suppression_counts_for_day(date(2026, 12, 29)) == {
        ("EUR_USD", "15m", "market closed"): 1
    }


def test_reconcile_suppressions_keeps_only_today() -> None:
    now = datetime(2026, 12, 30, 10, 0, tzinfo=UTC)
    _count_suppression("EUR_USD", "15m", "market closed", now - timedelta(days=2))
    _count_suppression("EUR_USD", "15m", "market closed", now)
    reconcile_suppressions(today=date(2026, 12, 30))  # today is 2026-12-30 trading day
    assert suppression_counts_for_day(date(2026, 12, 30)) == {
        ("EUR_USD", "15m", "market closed"): 1
    }
    assert suppression_counts_for_day(date(2026, 12, 28)) == {}


def test_shadow_alert_cap_per_day() -> None:
    day = date(2026, 12, 30)
    assert _shadow_alert_count(day) == 0
    _increment_shadow_alert(day)
    _increment_shadow_alert(day)
    assert _shadow_alert_count(day) == 2
    # a different day starts at zero
    assert _shadow_alert_count(date(2026, 12, 29)) == 0


def test_reset_shadow_alerts_for_day_drops_only_that_day() -> None:
    day = datetime(2026, 12, 30, 10, 0, tzinfo=UTC)
    _increment_shadow_alert(day.date())
    _increment_shadow_alert((day - timedelta(days=1)).date())
    reset_shadow_alerts_for_day(day.date())
    assert _shadow_alert_count(day.date()) == 0
    assert _shadow_alert_count((day - timedelta(days=1)).date()) == 1


def test_reconcile_shadow_alerts_keeps_only_today() -> None:
    day = datetime(2026, 12, 30, 10, 0, tzinfo=UTC)
    _increment_shadow_alert(day.date())
    _increment_shadow_alert((day - timedelta(days=2)).date())
    reconcile_shadow_alerts(today=date(2026, 12, 30))  # today is 2026-12-30 trading day
    assert _shadow_alert_count(date(2026, 12, 30)) == 1
    assert _shadow_alert_count(date(2026, 12, 28)) == 0
