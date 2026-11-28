"""Change proposals that need a human decision before they affect the live agent."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from tradingagent.learning.overrides import OverrideStore

PENDING, APPROVED, REJECTED, EXPIRED = "pending", "approved", "rejected", "expired"
KINDS = {"params", "model_activation"}


@dataclass(frozen=True, slots=True)
class Proposal:
    id: str
    kind: str
    strategy: str
    created_at: str
    status: str
    summary: str
    payload: dict[str, Any]
    evidence: list[dict[str, Any]]


class ProposalStore:
    def __init__(self, directory: Path | str) -> None:
        self._dir = Path(directory)

    def _path(self, proposal_id: str) -> Path:
        if not proposal_id.replace("-", "").replace("_", "").isalnum():
            raise ValueError("invalid proposal id")  # also blocks path traversal
        return self._dir / f"{proposal_id}.json"

    def _write(self, proposal: Proposal) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        self._path(proposal.id).write_text(json.dumps(asdict(proposal), indent=1), encoding="utf-8")

    def create(
        self,
        kind: str,
        strategy: str,
        payload: dict[str, Any],
        evidence: list[dict[str, Any]],
        summary: str,
        now: datetime,
    ) -> Proposal:
        if kind not in KINDS:
            raise ValueError(f"unknown proposal kind {kind!r}")
        existing = len(list(self._dir.glob("*.json"))) if self._dir.exists() else 0
        proposal = Proposal(
            id=f"{now:%Y%m%d%H%M%S}-{existing + 1}",
            kind=kind,
            strategy=strategy,
            created_at=now.isoformat(),
            status=PENDING,
            summary=summary,
            payload=payload,
            evidence=evidence,
        )
        self._write(proposal)
        return proposal

    def get(self, proposal_id: str) -> Proposal:
        path = self._path(proposal_id)
        if not path.is_file():
            raise KeyError(f"no proposal {proposal_id!r}")
        return Proposal(**json.loads(path.read_text(encoding="utf-8")))

    def items(self, status: str | None = None) -> list[Proposal]:
        if not self._dir.exists():
            return []
        items = [
            Proposal(**json.loads(p.read_text(encoding="utf-8"))) for p in self._dir.glob("*.json")
        ]
        items.sort(key=lambda p: p.created_at)
        return [p for p in items if status is None or p.status == status]

    def set_status(self, proposal_id: str, status: str) -> Proposal:
        current = self.get(proposal_id)
        updated = Proposal(**{**asdict(current), "status": status})
        self._write(updated)
        return updated

    def expire_older_than(self, days: int, now: datetime) -> list[str]:
        expired = []
        for proposal in self.items(PENDING):
            if now - datetime.fromisoformat(proposal.created_at) > timedelta(days=days):
                self.set_status(proposal.id, EXPIRED)
                expired.append(proposal.id)
        return expired


def approve(proposal_id: str, proposals: ProposalStore, overrides: OverrideStore) -> Proposal:
    """Apply an approved proposal to the overrides file. Only pending proposals can be approved."""
    proposal = proposals.get(proposal_id)
    if proposal.status != PENDING:
        raise ValueError(f"proposal {proposal_id} is {proposal.status}, not pending")
    if proposal.kind == "params":
        overrides.set_params(proposal.strategy, proposal.payload["params"])
    else:  # model_activation
        payload = proposal.payload
        overrides.set_model(payload["name"], payload["version"], "active", payload["threshold"])
    return proposals.set_status(proposal_id, APPROVED)


def reject(proposal_id: str, proposals: ProposalStore) -> Proposal:
    proposal = proposals.get(proposal_id)
    if proposal.status != PENDING:
        raise ValueError(f"proposal {proposal_id} is {proposal.status}, not pending")
    return proposals.set_status(proposal_id, REJECTED)
