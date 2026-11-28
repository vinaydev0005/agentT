"""Typed, immutable pipeline events. Every pipeline decision is an event."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from tradingagent.domain.models import Outcome, Signal


@dataclass(frozen=True, slots=True)
class Event:
    at: datetime


@dataclass(frozen=True, slots=True)
class CandleClosed(Event):
    symbol: str
    timeframe: str


@dataclass(frozen=True, slots=True)
class DataRejected(Event):
    symbol: str
    timeframe: str
    problems: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SignalSuppressed(Event):
    symbol: str
    timeframe: str
    reason: str


@dataclass(frozen=True, slots=True)
class SignalProposed(Event):
    signal: Signal


@dataclass(frozen=True, slots=True)
class SignalRejected(Event):
    signal: Signal
    rule: str
    reason: str


@dataclass(frozen=True, slots=True)
class SignalApproved(Event):
    signal: Signal
    delivered: bool  # True when sent to the notifier (live mode), False in shadow mode


@dataclass(frozen=True, slots=True)
class ComponentError(Event):
    component: str
    detail: str


@dataclass(frozen=True, slots=True)
class OutcomeResolved(Event):
    outcome: Outcome
