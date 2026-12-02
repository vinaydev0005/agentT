"""Idempotency markers shared by the daily L1 and weekly L2 learning schedules.

Pins the marker ids (FX trading-day rollover; the weekly slot anchored to the most
recent scheduled moment) and the log state machine read from ``learning_log.jsonl``.
The claim/complete/release lifecycle is spec §8.2: a mid-cycle handover must never
double-run a day or week.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from tradingagent.engine.learning_schedule import (
    DAILY_PREFIX,
    WEEKLY_PREFIX,
    LearningSchedule,
)
from tradingagent.fx.calendar import fx_trading_day
from tradingagent.learning.config import WeeklyConfig
from tradingagent.learning.jobs import LearningContext, LearningReport, _log


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


def schedule_for(tmp_path: Path, weekly: WeeklyConfig | None = None) -> LearningSchedule:
    return LearningSchedule(tmp_path / "learning_log.jsonl", weekly=weekly)


def append_line(path: Path, entry: dict[str, object]) -> None:
    """Append one JSONL line exactly as ``learning/jobs.py::_log`` writes a completion."""
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")


def completion_line(run_id: str, now: datetime) -> dict[str, object]:
    """A completion line: ``run_id`` verbatim and no ``phase`` key, as ``_log`` writes."""
    return {"at": now.isoformat(), "run_id": run_id, "lines": ["cycle complete"]}


def most_recent_slot(now: datetime, *, day_of_week: int, hour: int) -> datetime:
    """The most recent (day_of_week, hour) UTC slot at or before ``now``.

    The weekly marker anchors on this moment, so the ISO week of the slot is the
    independent check of the marker literals.
    """
    days = (now.weekday() - day_of_week) % 7
    slot = now.replace(hour=hour, minute=0, second=0, microsecond=0) - timedelta(days=days)
    if slot > now:
        slot -= timedelta(days=7)  # this week's slot has not arrived yet -> last week's
    return slot


def iso_week_label(moment: datetime) -> str:
    """The weekly marker label of a moment, derived from ``datetime.isocalendar()``."""
    iso = moment.isocalendar()
    return f"{WEEKLY_PREFIX}{iso.year}-W{iso.week:02d}"


# ---------------------------------------------------------------- marker ids


@pytest.mark.parametrize(
    ("moment", "expected"),
    [
        # 21:45 UTC is 16:45 New York: still the FX trading day 2024-11-18
        (utc(2024, 11, 18, 21, 45), f"{DAILY_PREFIX}2024-11-18"),
        # 22:00 UTC is 17:00 New York: the rollover to trading day 2024-11-19
        (utc(2024, 11, 18, 22, 0), f"{DAILY_PREFIX}2024-11-19"),
    ],
)
def test_daily_marker_id_fx_trading_day_rollover(moment: datetime, expected: str) -> None:
    assert LearningSchedule(None).daily_marker_id(moment) == expected
    assert fx_trading_day(moment).isoformat() == expected[len(DAILY_PREFIX) :]


@pytest.mark.parametrize(
    ("moment", "expected"),
    [
        # the Saturday 04:00 UTC slot has arrived: week of 2026-11-28
        (utc(2026, 11, 28, 5, 0), f"{WEEKLY_PREFIX}2026-W48"),
        # this week's slot has not arrived yet: most recent is Saturday 2026-11-21
        (utc(2026, 11, 28, 3, 0), f"{WEEKLY_PREFIX}2026-W47"),
        # the catch-up week is still ISO week 48
        (utc(2026, 11, 30, 12, 0), f"{WEEKLY_PREFIX}2026-W48"),
        (utc(2026, 12, 5, 5, 0), f"{WEEKLY_PREFIX}2026-W49"),
    ],
)
def test_weekly_marker_id_default_config(moment: datetime, expected: str) -> None:
    assert LearningSchedule(None).weekly_marker_id(moment) == expected
    # the literal and the ISO week of the most recent slot must agree
    assert iso_week_label(most_recent_slot(moment, day_of_week=5, hour=4)) == expected


def test_weekly_marker_id_respects_custom_config() -> None:
    # Sunday 02:00 UTC slot: on Sat 2026-11-28 05:00 UTC that week's slot (2026-11-29
    # 02:00 UTC) has not arrived yet, so the marker anchors on the previous Sunday.
    weekly = WeeklyConfig(day_of_week=6, hour=2)
    before = utc(2026, 11, 28, 5, 0)
    after = utc(2026, 11, 29, 3, 0)
    week47 = f"{WEEKLY_PREFIX}2026-W47"
    week48 = f"{WEEKLY_PREFIX}2026-W48"
    assert LearningSchedule(None, weekly=weekly).weekly_marker_id(before) == week47
    assert iso_week_label(most_recent_slot(before, day_of_week=6, hour=2)) == week47
    assert LearningSchedule(None, weekly=weekly).weekly_marker_id(after) == week48
    assert iso_week_label(most_recent_slot(after, day_of_week=6, hour=2)) == week48


# ---------------------------------------------------------------- state machine


def test_claimed_false_for_never_written_marker(tmp_path: Path) -> None:
    schedule = schedule_for(tmp_path)
    assert schedule.claimed(f"{DAILY_PREFIX}2024-01-01") is False


def test_claim_writes_started_line_and_claims(tmp_path: Path) -> None:
    path = tmp_path / "learning_log.jsonl"
    schedule = schedule_for(tmp_path)
    marker = f"{DAILY_PREFIX}2024-01-01"
    now = utc(2024, 1, 1, 12, 0)

    assert schedule.claim(marker, now) is True
    assert schedule.claimed(marker) is True  # worker killed mid-cycle: not retried

    line = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    assert line == {"at": now.isoformat(), "run_id": marker, "phase": "started"}


def test_claimed_true_after_hand_appended_completion_line(tmp_path: Path) -> None:
    path = tmp_path / "learning_log.jsonl"
    schedule = schedule_for(tmp_path)
    now = utc(2024, 1, 1, 12, 0)
    marker = f"{DAILY_PREFIX}2024-01-01"

    append_line(path, completion_line(marker, now))

    # no ``phase`` key: the cycle completed, so it stays claimed (spec §8.2)
    assert schedule.claimed(marker) is True


def test_release_writes_failed_line_and_unclaims(tmp_path: Path) -> None:
    path = tmp_path / "learning_log.jsonl"
    schedule = schedule_for(tmp_path)
    marker = f"{DAILY_PREFIX}2024-01-01"
    now = utc(2024, 1, 1, 12, 0)

    assert schedule.claim(marker, now) is True
    assert schedule.release(marker, now) is True
    assert schedule.claimed(marker) is False  # the attempt failed: a later pass retries

    lines = path.read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[-1]) == {
        "at": now.isoformat(),
        "run_id": marker,
        "phase": "failed",
    }


def test_last_line_wins_claim_release_claim(tmp_path: Path) -> None:
    schedule = schedule_for(tmp_path)
    marker = f"{DAILY_PREFIX}2024-01-01"
    base = utc(2024, 1, 1, 12, 0)

    schedule.claim(marker, base)
    assert schedule.claimed(marker) is True
    schedule.release(marker, base + timedelta(minutes=1))
    assert schedule.claimed(marker) is False
    schedule.claim(marker, base + timedelta(minutes=2))
    assert schedule.claimed(marker) is True  # the last ``started`` line re-claims it


def test_last_line_wins_claim_release(tmp_path: Path) -> None:
    schedule = schedule_for(tmp_path)
    marker = f"{DAILY_PREFIX}2024-01-01"
    base = utc(2024, 1, 1, 12, 0)

    schedule.claim(marker, base)
    schedule.release(marker, base + timedelta(minutes=1))
    assert schedule.claimed(marker) is False


def test_daily_and_weekly_markers_do_not_interfere(tmp_path: Path) -> None:
    schedule = schedule_for(tmp_path)
    daily = schedule.daily_marker_id(utc(2024, 1, 1, 12, 0))
    weekly = schedule.weekly_marker_id(utc(2024, 1, 1, 12, 0))
    assert daily.startswith(DAILY_PREFIX) and weekly.startswith(WEEKLY_PREFIX)
    assert daily != weekly

    schedule.claim(daily, utc(2024, 1, 1, 12, 0))
    assert schedule.claimed(daily) is True
    assert schedule.claimed(weekly) is False  # the weekly marker stays unclaimed

    schedule.claim(weekly, utc(2024, 1, 1, 12, 0))
    assert schedule.claimed(weekly) is True
    assert schedule.claimed(daily) is True  # still claimed from before


# ---------------------------------------------------------------- log reader robustness


def test_blank_lines_are_skipped(tmp_path: Path) -> None:
    path = tmp_path / "learning_log.jsonl"
    schedule = schedule_for(tmp_path)
    marker = f"{DAILY_PREFIX}2024-01-01"
    now = utc(2024, 1, 1, 12, 0)

    with path.open("a", encoding="utf-8") as handle:
        handle.write("\n\n")
        entry = {"at": now.isoformat(), "run_id": marker, "phase": "started"}
        handle.write(json.dumps(entry) + "\n")
        handle.write("\n")

    assert schedule.claimed(marker) is True


def test_malformed_lines_are_skipped(tmp_path: Path) -> None:
    path = tmp_path / "learning_log.jsonl"
    schedule = schedule_for(tmp_path)
    marker = f"{DAILY_PREFIX}2024-01-01"
    now = utc(2024, 1, 1, 12, 0)

    with path.open("a", encoding="utf-8") as handle:
        handle.write("{not json\n")
        entry = {"at": now.isoformat(), "run_id": marker, "phase": "failed"}
        handle.write(json.dumps(entry) + "\n")
        handle.write("garbage\n")

    assert schedule.claimed(marker) is False


def test_missing_log_file_means_nothing_claimed(tmp_path: Path) -> None:
    # the log file was never created: no exception, nothing claimed
    schedule = schedule_for(tmp_path / "does_not_exist" / "learning_log.jsonl")
    assert schedule.claimed(f"{DAILY_PREFIX}2024-01-01") is False


def test_claim_creates_parent_directory(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "dir" / "learning_log.jsonl"
    schedule = LearningSchedule(path)
    marker = f"{DAILY_PREFIX}2024-01-01"

    assert schedule.claim(marker, utc(2024, 1, 1, 12, 0)) is True
    assert path.is_file()
    assert schedule.claimed(marker) is True


def test_log_with_no_path_is_never_claimed() -> None:
    schedule = LearningSchedule(None)
    assert schedule.claimed(f"{DAILY_PREFIX}2024-01-01") is False
    assert schedule.claim(f"{DAILY_PREFIX}2024-01-01", utc(2024, 1, 1, 12, 0)) is False
    assert schedule.release(f"{DAILY_PREFIX}2024-01-01", utc(2024, 1, 1, 12, 0)) is False


# ---------------------------------------------------------------- _log contract


def test_completion_line_makes_run_id_claimed(tmp_path: Path) -> None:
    """The real ``learning/jobs.py::_log`` writes a completion line carrying
    ``run_id`` verbatim with no ``phase`` key, so ``claimed(run_id)`` is True."""
    path = tmp_path / "learning_log.jsonl"
    schedule = LearningSchedule(path)
    run_id = f"{DAILY_PREFIX}2024-01-01"
    now = utc(2024, 1, 1, 12, 0)

    ctx = LearningContext(
        config=SimpleNamespace(),
        learning=SimpleNamespace(),
        store=SimpleNamespace(),
        overrides=SimpleNamespace(),
        proposals=SimpleNamespace(),
        registry=SimpleNamespace(),
        notifier=SimpleNamespace(),
        now=now,
        config_dir=tmp_path,
        log_path=path,
        run_id=run_id,
    )
    report = LearningReport(lines=["cycle complete"])

    _log(ctx, report)

    assert schedule.claimed(run_id) is True
    entry = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    assert entry == {"at": now.isoformat(), "run_id": run_id, "lines": ["cycle complete"]}
    assert "phase" not in entry
