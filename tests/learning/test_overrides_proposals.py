import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from tradingagent.learning.overrides import OverrideStore
from tradingagent.learning.proposals import (
    APPROVED,
    EXPIRED,
    PENDING,
    REJECTED,
    ProposalStore,
    approve,
    reject,
)

NOW = datetime(2024, 3, 1, 12, 0, tzinfo=UTC)


def test_defaults_and_version(tmp_path: Path) -> None:
    store = OverrideStore(tmp_path / "o.json")
    assert store.version == 0 and store.demoted() == {} and store.blocked_segments() == []
    assert store.get_params("x") == {} and store.model() is None
    assert store.effective_mode("s", "live") == "live"


def test_changes_persist_and_bump_the_version(tmp_path: Path) -> None:
    path = tmp_path / "sub" / "o.json"
    a = OverrideStore(path)
    a.demote("s", "bad", NOW)
    a.set_params("s", {"rsi_pullback_level": 38})
    assert a.version == 2
    b = OverrideStore(path)  # a fresh process sees the same state
    assert b.demoted()["s"]["reason"] == "bad" and b.get_params("s") == {"rsi_pullback_level": 38}
    assert not list(path.parent.glob("*.tmp"))  # atomic write leaves no temp files


def test_running_agent_notices_changes_made_by_another_process(tmp_path: Path) -> None:
    path = tmp_path / "o.json"
    running, learner = OverrideStore(path), OverrideStore(path)
    assert running.effective_mode("s", "live") == "live"
    learner.demote("s", "bad", NOW)
    stat = path.stat()
    os.utime(path, (stat.st_atime, stat.st_mtime + 5))  # guarantee a visible mtime change
    assert running.effective_mode("s", "live") == "shadow"
    assert running.version == learner.version


def test_effective_mode_only_lowers_live(tmp_path: Path) -> None:
    store = OverrideStore(tmp_path / "o.json")
    store.demote("s", "bad", NOW)
    assert store.effective_mode("s", "live") == "shadow"
    assert store.effective_mode("s", "shadow") == "shadow"
    assert store.effective_mode("other", "live") == "live"
    # A demotion beats whatever configured mode is supplied (spec §6.2 precedence).
    assert store.effective_mode("s", "off") == "shadow"
    store.restore_strategy("s")
    assert store.effective_mode("s", "live") == "live"


def test_blocked_segment_matching(tmp_path: Path) -> None:
    store = OverrideStore(tmp_path / "o.json")
    store.block_segment("s", "USD_JPY", None, "r", NOW)
    store.block_segment("s", None, "tokyo", "r", NOW)
    store.block_segment("s", None, "tokyo", "dup", NOW)  # duplicates are ignored
    assert len(store.blocked_segments()) == 2
    assert store.is_blocked("s", "USD_JPY", frozenset({"london"}))
    assert not store.is_blocked("s", "EUR_USD", frozenset({"london"}))
    assert store.is_blocked("s", "EUR_USD", frozenset({"tokyo", "london"}))
    assert not store.is_blocked("s", "EUR_USD", None)  # unknown sessions never block
    assert not store.is_blocked("other", "USD_JPY", None)
    store.unblock_segment("s", "USD_JPY", None)
    assert not store.is_blocked("s", "USD_JPY", frozenset({"london"}))


def test_model_pointer(tmp_path: Path) -> None:
    store = OverrideStore(tmp_path / "o.json")
    store.set_model("m", "v1", "shadow", 0.55)
    assert store.model() == {"name": "m", "version": "v1", "mode": "shadow", "threshold": 0.55}
    with pytest.raises(ValueError):
        store.set_model("m", "v1", "live", 0.5)
    store.clear_model()
    assert store.model() is None


# ---------------- proposals ----------------
def test_proposal_lifecycle_and_params_approval(tmp_path: Path) -> None:
    proposals, overrides = ProposalStore(tmp_path / "p"), OverrideStore(tmp_path / "o.json")
    p = proposals.create(
        "params", "s", {"params": {"sl_atr_mult": 1.3}}, [{"check": "x"}], "tune", NOW
    )
    assert p.status == PENDING and proposals.items(PENDING) == [p]
    done = approve(p.id, proposals, overrides)
    assert done.status == APPROVED and overrides.get_params("s") == {"sl_atr_mult": 1.3}
    with pytest.raises(ValueError):  # cannot approve twice
        approve(p.id, proposals, overrides)


def test_model_activation_and_reject(tmp_path: Path) -> None:
    proposals, overrides = ProposalStore(tmp_path / "p"), OverrideStore(tmp_path / "o.json")
    m = proposals.create(
        "model_activation", "s", {"name": "m", "version": "v2", "threshold": 0.6}, [], "go", NOW
    )
    approve(m.id, proposals, overrides)
    assert overrides.model()["mode"] == "active" and overrides.model()["version"] == "v2"
    r = proposals.create("params", "s", {"params": {}}, [], "x", NOW + timedelta(seconds=1))
    assert reject(r.id, proposals).status == REJECTED
    assert overrides.get_params("s") == {}  # a rejected proposal changes nothing


def test_expiry_ids_and_safety(tmp_path: Path) -> None:
    proposals = ProposalStore(tmp_path / "p")
    old = proposals.create("params", "s", {"params": {}}, [], "old", NOW - timedelta(days=20))
    new = proposals.create("params", "s", {"params": {}}, [], "new", NOW)
    assert old.id != new.id
    assert proposals.expire_older_than(14, NOW) == [old.id]
    assert proposals.get(old.id).status == EXPIRED and proposals.get(new.id).status == PENDING
    with pytest.raises(ValueError):
        proposals.create("nonsense", "s", {}, [], "x", NOW)
    with pytest.raises(ValueError):
        proposals.get("../../etc/passwd")
    with pytest.raises(KeyError):
        proposals.get("20240101000000-9")
