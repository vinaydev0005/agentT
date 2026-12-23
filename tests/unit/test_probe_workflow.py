"""The probe-sources workflow: manual diagnostic only (Phase 0).

It must never run on a schedule (it exists to be dispatched when we want a new
measurement), never touch the archive/seed/learn paths, never reference the
banned provider, and it must save its report as an artifact so the measurement
is visible without re-running anything.
"""

from __future__ import annotations

from tests.unit.test_workflows import load, triggers


def test_probe_workflow_valid_yaml_and_manual_only() -> None:
    text, doc = load("probe-sources")
    assert doc is not None
    trig = triggers(doc)
    assert set(trig.keys()) == {"workflow_dispatch"}
    assert "schedule" not in trig
    assert "push" not in trig


def test_probe_workflow_runs_the_cli_probe() -> None:
    text, _ = load("probe-sources")
    assert "python -m tradingagent probe-sources" in text


def test_probe_workflow_never_touches_the_archive_paths() -> None:
    """The probe is read-only diagnostics: no seeding, no learning, no OANDA."""
    text, _ = load("probe-sources")
    assert "seed" not in text.lower()
    assert "learn" not in text.lower()
    assert "download-history" not in text.lower()
    assert "oanda" not in text.lower()


def test_probe_workflow_uploads_its_report() -> None:
    text, _ = load("probe-sources")
    assert "probe-sources.txt" in text
    assert "if-no-files-found: error" in text


def test_probe_workflow_is_bounded_in_time() -> None:
    _, doc = load("probe-sources")
    timeout = doc["jobs"]["probe"]["timeout-minutes"]
    assert isinstance(timeout, int) and 0 < timeout <= 30
