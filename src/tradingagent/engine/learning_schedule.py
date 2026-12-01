"""Daily L1 learning-cycle schedule: decide whether the cycle should run, then run it.

The worker is a chain of short-lived GitHub Actions processes, so the "have we run
already?" state must survive a restart. `learning_log.jsonl` (written by
`learning/jobs.py::_log`) is the marker store: every claim and every completed cycle
appends a line stamped with `at` and `run_id` (the daily marker id `L1-<FX trading day>`).
Reading whether today's marker id already appears in the log makes a mid-cycle handover
safe — the day is claimed *before* the cycle runs, so a killed or handed-over worker
never double-runs it.

Markers:
  * daily: L1-<fx trading day ISO date>   (one run per FX trading day, 17:00 New York rollover)
  * weekly: L2-<ISO year>-W<week>      (one run per ISO week, Saturday 04:00 UTC by default)

This module decides AND runs: `run_due_learning_cycle` claims today's marker, builds a
`LearningContext` from the same fields `_learning_setup` uses, and runs the L1 cycle
(`skip_tuning=True, skip_ml=True`). `run_due_weekly_learning_cycle` does the same for the
weekly L2/L3 cycle (`skip_daily=True`). `run_due_learning_cycles` runs both phases in order;
`scheduler.py` stays a one-line call.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime, time, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tradingagent.config.schemas import AppConfig
from tradingagent.fx.calendar import fx_trading_day
from tradingagent.learning.config import LearningConfig, WeeklyConfig, load_learning_config
from tradingagent.learning.jobs import LearningContext, run_learning_cycle
from tradingagent.utils.timeutils import ensure_utc

if TYPE_CHECKING:
    from tradingagent.pipeline.orchestrator import Deps

logger = logging.getLogger(__name__)

DAILY_PREFIX = "L1-"
WEEKLY_PREFIX = "L2-"


class LearningSchedule:
    """Decides whether the daily L1 cycle should run, from the disk marker store."""

    def __init__(
        self, log_path: Path | None, weekly: WeeklyConfig | None = None
    ) -> None:
        self._log_path = Path(log_path) if log_path is not None else None
        self._weekly = weekly if weekly is not None else WeeklyConfig()

    def _entries(self) -> list[dict[str, Any]]:
        """Every parsed entry in the log, oldest first."""
        if self._log_path is None or not self._log_path.is_file():
            return []
        entries: list[dict[str, Any]] = []
        for line in self._log_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                entries.append(json.loads(line))
            except ValueError:
                logger.warning("unreadable learning log line; skipping")
        return entries

    def daily_marker_id(self, now: datetime) -> str:
        """Today's daily marker id: `L1-<FX trading day ISO date>`."""
        return f"{DAILY_PREFIX}{fx_trading_day(now).isoformat()}"

    def _last_scheduled_moment(self, now: datetime) -> datetime:
        """The latest weekly scheduled moment at or before `now`.

        The slot recurs every week on `day_of_week` at `hour` (UTC). When this week's
        slot has not arrived yet, fall back to last week's slot so the marker anchors on
        the most recent scheduled moment — exactly one cycle per ISO week.
        """
        now = ensure_utc(now)
        monday = now.date() - timedelta(days=now.isoweekday() - 1)  # Monday of now's ISO week
        scheduled = monday + timedelta(days=self._weekly.day_of_week)
        moment = datetime.combine(scheduled, time(self._weekly.hour), tzinfo=UTC)
        if moment > now:
            moment -= timedelta(days=7)  # this week's slot has not arrived yet -> last week's
        return moment

    def weekly_marker_id(self, now: datetime) -> str:
        """The weekly marker id: `L2-<ISO year>-W<week>` of the most recent scheduled moment."""
        moment = self._last_scheduled_moment(now)
        iso = moment.isocalendar()
        return f"{WEEKLY_PREFIX}{iso.year}-W{iso.week:02d}"

    def claimed(self, marker_id: str) -> bool:
        """True when the day is still claimed for `marker_id`.

        The decision comes from the **last** log entry carrying `marker_id` as its run id:
        a missing `phase` (a completion line from `_log`) means the day ran and stays claimed;
        `phase: "started"` means a mid-cycle handover and stays claimed (spec §8.2);
        `phase: "failed"` releases the claim so a later worker pass can retry the day.
        """
        last: dict[str, Any] | None = None
        for entry in self._entries():
            if str(entry.get("run_id")) == marker_id:
                last = entry
        if last is None:
            return False
        return str(last.get("phase")) != "failed"

    def claim(self, marker_id: str, now: datetime) -> bool:
        """Append a `started` claim line for `marker_id`; return whether it was written.

        If the claim cannot be appended the error is logged and False is returned so the
        caller can skip running an unmarkable cycle.
        """
        if self._log_path is None:
            logger.error("cannot claim daily learning: no log path configured")
            return False
        try:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            with self._log_path.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps({"at": now.isoformat(), "run_id": marker_id, "phase": "started"})
                    + "\n"
                )
            return True
        except OSError as exc:  # unwritable directory, etc.: do not run unmarkable cycle
            logger.exception("daily learning claim for %s failed: %s", marker_id, exc)
            return False

    def release(self, marker_id: str, now: datetime) -> bool:
        """Append a `phase: failed` line for `marker_id`, releasing the claim.

        A failed learning cycle abandons its `started` claim so the day can be retried on
        the next worker pass. Returns whether the line was written.
        """
        if self._log_path is None:
            logger.error("cannot release daily learning claim: no log path configured")
            return False
        try:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            with self._log_path.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps({"at": now.isoformat(), "run_id": marker_id, "phase": "failed"})
                    + "\n"
                )
            return True
        except OSError as exc:
            logger.exception("daily learning release for %s failed: %s", marker_id, exc)
            return False


def config_and_learning(
    deps: Deps,
) -> tuple[AppConfig | None, LearningConfig | None, Path | None]:
    """Load config and learning config from deps; returns None parts when unavailable."""
    if deps.config is None or deps.config_dir is None:
        return None, None, None
    config_dir = Path(deps.config_dir)
    return deps.config, load_learning_config(config_dir), config_dir


def run_due_learning_cycle(deps: Deps, now: datetime | None = None) -> None:
    """Run the daily L1 learning cycle if today's marker is not already claimed.

    Safe to call on every `run_once` pass: claims today's marker before running, does
    nothing when the marker is already present, and never aborts the trading loop.
    Learning can be switched off via `config/learning.yaml` (`enabled: false`).

    A failing attempt releases its `started` claim with a `phase: failed` line so the day
    can be retried on the next worker pass. A worker killed mid-cycle leaves only the
    `started` line, so the day stays claimed (spec §8.2) and is not retried.
    """
    now = ensure_utc(now or deps.clock.now())
    try:
        _run_due_learning_cycle(deps, now)
    except Exception:  # a failing learning cycle must never stop the trading loop
        logger.exception("daily learning cycle failed")


def _run_due_learning_cycle(deps: Deps, now: datetime) -> None:
    config, learning, config_dir = config_and_learning(deps)
    if config is None or config_dir is None or learning is None:
        logger.debug("daily learning skipped: no config/config_dir available")
        return
    if not learning.enabled:
        logger.info("daily learning skipped: disabled in config/learning.yaml")
        return
    if deps.data_dir is None:
        logger.debug("daily learning skipped: no data_dir available")
        return
    if deps.overrides is None or deps.proposals is None or deps.registry is None:
        logger.debug("daily learning skipped: missing learning stores")
        return
    if deps.notify is None:
        logger.debug("daily learning skipped: no notifier available")
        return
    log_path = deps.data_dir / "learning_log.jsonl"
    schedule = LearningSchedule(log_path)
    marker_id = schedule.daily_marker_id(now)
    if schedule.claimed(marker_id):
        logger.debug("daily learning already claimed for %s", marker_id)
        return
    if not schedule.claim(marker_id, now):
        return  # claim failed (logged): skip running an unmarkable cycle
    ctx = LearningContext(
        config=config,
        learning=learning,
        store=deps.store,
        overrides=deps.overrides,
        proposals=deps.proposals,
        registry=deps.registry,
        notifier=deps.notify,
        now=now,
        config_dir=config_dir,
        archive=deps.archive,
        log_path=log_path,
        run_id=marker_id,
    )
    try:
        report = run_learning_cycle(ctx, skip_tuning=True, skip_ml=True)
    except Exception:
        schedule.release(marker_id, now)
        raise
    logger.info("Daily learning: %s", report.text())


def run_due_weekly_learning_cycle(deps: Deps, now: datetime | None = None) -> None:
    """Run the weekly L2/L3 cycle when this ISO week's slot is due and not yet claimed.

    Safe to call on every `run_once` pass: claims this week's marker before running, does
    nothing when the marker is already present, and never aborts the trading loop.
    Learning can be switched off via `config/learning.yaml` (`enabled: false`).

    A failing attempt releases its `started` claim with a `phase: failed` line so the week
    can be retried on the next worker pass. A worker killed mid-cycle leaves only the
    `started` line, so the week stays claimed (spec §8.2) and is not retried.
    """
    now = ensure_utc(now or deps.clock.now())
    try:
        _run_due_weekly_learning_cycle(deps, now)
    except Exception:  # a failing learning cycle must never stop the trading loop
        logger.exception("weekly learning cycle failed")


def _run_due_weekly_learning_cycle(deps: Deps, now: datetime) -> None:
    config, learning, config_dir = config_and_learning(deps)
    if config is None or config_dir is None or learning is None:
        logger.debug("weekly learning skipped: no config/config_dir available")
        return
    if not learning.enabled:
        logger.info("weekly learning skipped: disabled in config/learning.yaml")
        return
    if deps.data_dir is None:
        logger.debug("weekly learning skipped: no data_dir available")
        return
    if deps.overrides is None or deps.proposals is None or deps.registry is None:
        logger.debug("weekly learning skipped: missing learning stores")
        return
    if deps.notify is None:
        logger.debug("weekly learning skipped: no notifier available")
        return
    log_path = deps.data_dir / "learning_log.jsonl"
    schedule = LearningSchedule(log_path, weekly=learning.weekly)
    marker_id = schedule.weekly_marker_id(now)
    if schedule.claimed(marker_id):
        logger.debug("weekly learning already claimed for %s", marker_id)
        return
    if not schedule.claim(marker_id, now):
        return  # claim failed (logged): skip running an unmarkable cycle
    ctx = LearningContext(
        config=config,
        learning=learning,
        store=deps.store,
        overrides=deps.overrides,
        proposals=deps.proposals,
        registry=deps.registry,
        notifier=deps.notify,
        now=now,
        config_dir=config_dir,
        archive=deps.archive,
        log_path=log_path,
        run_id=marker_id,
    )
    try:
        report = run_learning_cycle(ctx, skip_daily=True, skip_tuning=False, skip_ml=False)
    except Exception:
        schedule.release(marker_id, now)
        raise
    logger.info("Weekly learning: %s", report.text())


def run_due_learning_cycles(deps: Deps, now: datetime | None = None) -> None:
    """Run the daily L1 phase, then the weekly L2/L3 phase (spec §4.1, §8.2)."""
    run_due_learning_cycle(deps, now)
    run_due_weekly_learning_cycle(deps, now)
