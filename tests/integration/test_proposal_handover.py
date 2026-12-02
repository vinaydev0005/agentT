"""The approval round-trip survives a handover.

The worker is a chain of short-lived GitHub Actions processes: a proposal is created by one
process and approved by a later one. Nothing may live in memory, so this module proves that the
proposal and the applied override survive a process replacement — a "handover" here is a brand-new
store instance built on the same directory, reading only what the previous process left on disk.

Spec §8.4: the learning layer proposes, a human approves; a proposal never changes live trading
without that approval.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from tradingagent.learning.overrides import OverrideStore
from tradingagent.learning.proposals import (
    APPROVED,
    PENDING,
    REJECTED,
    ProposalStore,
    approve,
    reject,
)

NOW = datetime(2024, 11, 18, 12, 0, tzinfo=UTC)
STRATEGY = "trend_pullback"
# a real parameter of the trend_pullback strategy (strategies/trend_pullback.py)
RSI_PULLBACK_LEVEL = 37.0


def stores(tmp_path: Path) -> tuple[ProposalStore, OverrideStore]:
    """A fresh process: a new proposal store and a new override store on the same files."""
    return ProposalStore(tmp_path / "proposals"), OverrideStore(tmp_path / "overrides.json")


def params_proposal(props: ProposalStore, now: datetime = NOW) -> str:
    proposal = props.create(
        "params",
        STRATEGY,
        {"params": {"rsi_pullback_level": RSI_PULLBACK_LEVEL}},
        [{"metric": "r_multiple", "value": 1.4}],
        "trend_pullback: rsi_pullback_level 40 -> 37",
        now,
    )
    return proposal.id


def model_proposal(props: ProposalStore, now: datetime = NOW) -> str:
    proposal = props.create(
        "model_activation",
        STRATEGY,
        {"name": "meta_label", "version": "3", "threshold": 0.62},
        [{"metric": "precision", "value": 0.61}],
        "activate meta_label v3",
        now,
    )
    return proposal.id


def test_params_proposal_survives_restart(tmp_path: Path) -> None:
    props, overrides = stores(tmp_path)
    proposal_id = params_proposal(props)

    # the handover: a brand-new process reads only the files on disk
    props2, overrides2 = stores(tmp_path)
    approved = approve(proposal_id, props2, overrides2)

    assert approved.status == APPROVED
    assert overrides2.get_params(STRATEGY) == {"rsi_pullback_level": RSI_PULLBACK_LEVEL}


def test_approved_status_is_persisted(tmp_path: Path) -> None:
    props, _ = stores(tmp_path)
    proposal_id = params_proposal(props)

    props2, overrides2 = stores(tmp_path)
    approve(proposal_id, props2, overrides2)

    # a third process still sees the approved status and the applied override
    props3, overrides3 = stores(tmp_path)
    assert props3.get(proposal_id).status == APPROVED
    assert overrides3.get_params(STRATEGY) == {"rsi_pullback_level": RSI_PULLBACK_LEVEL}

    # and it cannot be approved twice: it is no longer pending
    with pytest.raises(ValueError, match="not pending"):
        approve(proposal_id, props3, overrides3)


def test_model_activation_proposal_survives_restart(tmp_path: Path) -> None:
    props, _ = stores(tmp_path)
    proposal_id = model_proposal(props)

    props2, overrides2 = stores(tmp_path)
    approve(proposal_id, props2, overrides2)

    model = overrides2.model()
    assert model is not None
    assert model["name"] == "meta_label"
    assert model["version"] == "3"
    assert model["mode"] == "active"
    assert model["threshold"] == 0.62

    # a fresh store instance reads the pointer back from the file
    _, overrides3 = stores(tmp_path)
    assert overrides3.model() == model


def test_pending_proposal_is_visible_to_the_next_process(tmp_path: Path) -> None:
    props, _ = stores(tmp_path)
    proposal_id = params_proposal(props)

    prop2, _ = stores(tmp_path)
    pending = prop2.items(PENDING)

    assert [p.id for p in pending] == [proposal_id]
    assert pending[0].status == PENDING
    assert pending[0].payload == {"params": {"rsi_pullback_level": RSI_PULLBACK_LEVEL}}


def test_rejected_proposal_is_not_applied(tmp_path: Path) -> None:
    props, _ = stores(tmp_path)
    proposal_id = params_proposal(props)

    props2, overrides2 = stores(tmp_path)
    rejected = reject(proposal_id, props2)

    assert rejected.status == REJECTED
    assert overrides2.get_params(STRATEGY) == {}

    # the next process sees the rejection, and the proposal is no longer pending
    props3, overrides3 = stores(tmp_path)
    assert props3.get(proposal_id).status == REJECTED
    assert props3.items(PENDING) == []
    assert overrides3.get_params(STRATEGY) == {}


def test_the_proposal_lives_in_a_file_not_in_memory(tmp_path: Path) -> None:
    """The handover reads the file, not a cached object: the id is on disk as JSON."""
    props, _ = stores(tmp_path)
    proposal_id = params_proposal(props)

    path = tmp_path / "proposals" / f"{proposal_id}.json"
    stored = json.loads(path.read_text(encoding="utf-8"))

    assert stored["status"] == PENDING
    assert stored["kind"] == "params"
    assert stored["strategy"] == STRATEGY
    assert stored["payload"] == {"params": {"rsi_pullback_level": RSI_PULLBACK_LEVEL}}
