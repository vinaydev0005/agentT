"""Daily/weekly learning-cycle schedule: decide whether the L1 cycle should run, then run it.

The worker is a chain of short-lived GitHub Actions processes, so the "have we run already?"
state must survive a restart. `learning_log.jsonl` (written by `learning/jobs.py::_log`) is the
marker store: each run appends an entry stamped with `at` and `run_id`, so the last entry tells
us whether today's cycle already ran, and a handover mid-cycle cannot double-run it.

Markers:
  * daily:   L1-<fx trading day ISO date>   (one run per FX trading day, 17:00 New York rollover)
  * weekly:  L2-<ISO year>-W<week>          (next task; the naming is built in so it fits)

This module decides AND runs: `run_due_learning_cycle` reads the marker, builds a
`LearningContext` from the same fields `_learning_setup` uses, and runs the L1 cycle
(`skip_tuning=True, skip_ml=True`). `scheduler.py` stays a one-line call.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tradingagent.adapters.notify.console import ConsoleNotifier
from tradingagent.adapters.notify.telegram import TelegramNotifier
from tradingagent.adapters.storage.sqlite_store import SQLiteStore
from tradingagent.config.schemas import AppConfig
from tradingagent.fx.calendar import fx_trading_day, iso_week
from tradingagent.learning.config import LearningConfig, load_learning_config
from tradingagent.learning.jobs import LearningContext, run_learning_cycle
from tradingagent.ports import Notifier

if TYPE_CHECKING:
    from tradingagent.pipeline.orchestrator import Deps

logger = logging.getLogger(__name__)

DAILY_PREFIX = "L1-"
WEEKLY_PREFIX = "L2-"


class LearningSchedule:
    """Decides whether the daily/weekly learning cycle should run, from the disk marker store."""

    def __init__(self, log_path: Path | None) -> None:
        self._log_path = Path(log_path) if log_path is not None else None

    def _last_entry(self) -> dict[str, Any] | None:
        """The most recent learning_log.jsonl entry, or None when the log is absent/empty."""
        if self._log_path is None or not self._log_path.is_file():
            return None
        last: dict[str, Any] | None = None
        for line in self._log_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                last = json.loads(line)
            except ValueError:
                logger.warning("unreadable learning log line; skipping")
        return last

    @staticmethod
    def _entry_at(entry: dict[str, Any] | None) -> datetime | None:
        if entry is None:
            return None
        try:
            return datetime.fromisoformat(str(entry["at"]))
        except (KeyError, ValueError, TypeError):
            return None

    def should_run_daily(self, now: datetime) -> bool:
        """True when the daily L1 cycle has not run for today's FX trading day.

        The FX trading day rolls at 17:00 New York, so a bar at 21:45 UTC and one at 12:00 UTC
        the next calendar day may still be the same trading day and must not double-run.
        """
        at = self._entry_at(self._last_entry())
        if at is None:
            return True
        return fx_trading_day(at) != fx_trading_day(now)

    def should_run_weekly(self, now: datetime) -> bool:
        """True when the weekly L2 cycle has not run for this ISO year-week (next task)."""
        at = self._entry_at(self._last_entry())
        if at is None:
            return True
        return iso_week(at) != iso_week(now)


def config_and_learning(
    deps: Deps,
) -> tuple[AppConfig | None, LearningConfig | None, Path | None]:
    """Load config and learning config from deps; returns None parts when unavailable."""
    if deps.config is None or deps.config_dir is None:
        return None, None, None
    config_dir = Path(deps.config_dir)
    return deps.config, load_learning_config(config_dir), config_dir


def notifier_for_env() -> Notifier:
    """Build the notifier the worker uses, mirroring `_learning_setup`."""
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN", ""), os.environ.get("TELEGRAM_CHAT_ID", "")
    if token and chat:
        return TelegramNotifier(token, chat, os.environ.get("TELEGRAM_ADMIN_CHAT_ID") or None)
    return ConsoleNotifier()


def run_due_learning_cycle(deps: Deps, now: datetime | None = None) -> None:
    """Run the daily L1 learning cycle if it has not run today already.

    Safe to call on every `run_once` pass: it checks the `learning_log.jsonl` marker first,
    does nothing when today's cycle already ran, and swallows every exception so a failing
    learning cycle never aborts the trading loop. Learning can be switched off via
    `config/learning.yaml` (`enabled: false`).
    """
    try:
        _run_due_learning_cycle(deps, now or datetime.now(UTC))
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
    schedule = LearningSchedule(deps.data_dir / "learning_log.jsonl")
    if not schedule.should_run_daily(now):
        logger.debug("daily learning already ran for %s", fx_trading_day(now))
        return
    store = deps.store or SQLiteStore(deps.data_dir / "agent.db")
    ctx = LearningContext(
        config=config,
        learning=learning,
        store=store,
        overrides=deps.overrides,
        proposals=deps.proposals,
        registry=deps.registry,
        notifier=notifier_for_env(),
        now=now,
        config_dir=config_dir,
        archive=deps.archive,
        log_path=deps.data_dir / "learning_log.jsonl",
    )
    report = run_learning_cycle(ctx, skip_tuning=True, skip_ml=True)
    logger.info("Daily learning: %s", report.text())
