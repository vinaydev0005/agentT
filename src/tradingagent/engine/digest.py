"""The daily shadow digest: a heartbeat that proves the shadow strategies are working.

Shadow mode is silent by design, so without a daily summary a quiet bot looks broken
(spec §6.6). The digest is built from the stored signals of the trading day that ended,
so it survives the worker restarting between two runs.
"""

from __future__ import annotations

import logging
from datetime import date, timedelta
from typing import TYPE_CHECKING

from tradingagent.adapters.notify.formatting import format_shadow_digest
from tradingagent.adapters.storage.digest_state import DigestState
from tradingagent.domain.models import Signal
from tradingagent.fx.calendar import fx_trading_day
from tradingagent.pipeline.orchestrator import suppression_counts_for_day

if TYPE_CHECKING:
    from tradingagent.pipeline.orchestrator import Deps

logger = logging.getLogger(__name__)


def shadow_signals_of(deps: Deps, day: date) -> list[Signal]:
    """The shadow signals of one FX trading day (the day rolls over at 17:00 New York)."""
    return [
        signal
        for signal in deps.store.all_signals()
        if signal.mode == "shadow" and fx_trading_day(signal.timestamp) == day
    ]


def send_digest(deps: Deps, day: date) -> bool:
    """Send the shadow digest of one trading day. Returns whether a message went out.

    Goes out for every trading day, zero-signal days included: a silent bot looks broken,
    so the heartbeat is the daily summary (spec §6.6). The formatter already renders the
    zero-signal case as "Shadow summary (...) — no signals." which is an acceptable heartbeat.
    """
    outcomes = {outcome.signal_id: outcome for outcome in deps.store.get_outcomes()}
    signals = shadow_signals_of(deps, day)
    try:
        deps.notify.send_admin(
            format_shadow_digest(
                signals,
                outcomes,
                day,
                suppressions=suppression_counts_for_day(day),
            )
        )
    except Exception:  # a failed digest must never stop the pipeline
        logger.exception("shadow digest failed")
        return False
    return True


def check_daily_digest(deps: Deps, state: DigestState | None = None) -> bool:
    """Send the digests that are due. Safe to call on every pass.

    A trading day ends when the next one starts, so the digest of a day goes out once the
    next trading day has begun. Days that passed while the worker was down are digested
    when it comes back.
    """
    tracker = state if state is not None else deps.digest_state
    if tracker is None:
        return False
    today = fx_trading_day(deps.clock.now())
    last = tracker.last_day
    if last is None:
        # First run: the agent was not watching yesterday, so it must not emit an empty
        # heartbeat for it. Send yesterday's digest only if it genuinely holds shadow
        # signals (the digest-state file may have been lost); otherwise mark silently.
        yesterday = today - timedelta(days=1)
        sent = False
        if shadow_signals_of(deps, yesterday):
            sent = send_digest(deps, yesterday)
        tracker.mark(yesterday)
        return sent
    day = last + timedelta(days=1)
    if day >= today:
        return False
    sent = False
    while day < today:
        sent = send_digest(deps, day) or sent
        day += timedelta(days=1)
    tracker.mark(today - timedelta(days=1))
    return sent
