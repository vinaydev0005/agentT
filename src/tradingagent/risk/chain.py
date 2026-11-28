from __future__ import annotations

from collections.abc import Sequence

from tradingagent.domain.models import PortfolioState, RiskDecision, Signal
from tradingagent.ports import RiskRule


class RiskChain:
    """Runs rules in order; the first rejection wins and its reason is logged."""

    def __init__(self, rules: Sequence[RiskRule] = ()) -> None:
        self._rules = list(rules)

    def check(self, signal: Signal, state: PortfolioState) -> RiskDecision:
        for rule in self._rules:
            decision = rule.check(signal, state)
            if not decision.approved:
                return decision
        return RiskDecision.approve()
