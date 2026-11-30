"""The risk chain: every rule judges the same signal against the same portfolio state."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from tradingagent.domain.models import PortfolioState, RiskDecision, Signal


class RiskRule(Protocol):
    def check(self, signal: Signal, state: PortfolioState) -> RiskDecision: ...


class RiskChain:
    """Runs rules in order; the first rejection wins and its reason is logged.

    Rules only ever see `(signal, state)` - anything a rule needs from the account or the
    market travels in the `PortfolioState` snapshot, so the chain stays easy to reason about.
    """

    def __init__(self, rules: Sequence[RiskRule] = ()) -> None:
        self._rules = list(rules)

    def check(self, signal: Signal, state: PortfolioState) -> RiskDecision:
        for rule in self._rules:
            decision = rule.check(signal, state)
            if not decision.approved:
                return decision
        return RiskDecision.approve()
