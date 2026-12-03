"""Verify the three 24x7 chain workflow files match the spec in task-5-brief.md.

The YAML files are parsed with ``yaml.safe_load``. Because YAML 1.1 treats a bare ``on:`` key as
the boolean ``True``, triggers are resolved through the ``triggers()`` helper (brief Step 4).
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"


def triggers(doc: dict) -> dict:
    """Resolve the ``on`` trigger key, handling the YAML 1.1 ``on`` -> ``True`` trap."""
    value = doc.get("on", doc.get(True))
    return value if isinstance(value, dict) else {}


def load(name: str) -> tuple[str, dict]:
    text = (WORKFLOWS / f"{name}.yml").read_text(encoding="utf-8")
    return text, yaml.safe_load(text)


# ---------------- worker.yml ----------------


def test_worker_valid_yaml() -> None:
    text, doc = load("worker")
    assert doc is not None


def test_worker_only_trigger_is_workflow_dispatch() -> None:
    _, doc = load("worker")
    trig = triggers(doc)
    assert set(trig.keys()) == {"workflow_dispatch"}
    assert "schedule" not in trig


def test_worker_declares_previous_run_input() -> None:
    _, doc = load("worker")
    wd = triggers(doc)["workflow_dispatch"]
    assert "previous_run" in wd["inputs"]


def test_worker_permissions() -> None:
    _, doc = load("worker")
    assert doc["permissions"]["actions"] == "write"
    assert doc["permissions"]["contents"] == "read"


def test_worker_job_timeout_is_355() -> None:
    _, doc = load("worker")
    assert doc["jobs"]["worker"]["timeout-minutes"] == 355


def test_worker_runs_max_minutes_340() -> None:
    _, doc = load("worker")
    runs = [step.get("run", "") for step in doc["jobs"]["worker"]["steps"]]
    # The word boundary matters: "--max-minutes 3400" contains "--max-minutes 340".
    assert any(re.search(r"--max-minutes\s+340\b", run) for run in runs)


def test_worker_has_cache_restore_and_save_steps() -> None:
    _, doc = load("worker")
    steps = doc["jobs"]["worker"]["steps"]
    restores = [s for s in steps if s.get("uses") == "actions/cache/restore@v4"]
    saves = [s for s in steps if s.get("uses") == "actions/cache/save@v4"]
    assert restores, "missing a cache/restore step"
    assert saves, "missing a cache/save step"
    for step in restores + saves:
        assert step["with"]["path"] == "data/"


def test_worker_cache_key_contains_run_id_and_attempt() -> None:
    _, doc = load("worker")
    steps = doc["jobs"]["worker"]["steps"]
    keys = [
        step["with"]["key"]
        for step in steps
        if step.get("uses")
        in {
            "actions/cache/restore@v4",
            "actions/cache/save@v4",
        }
    ]
    assert keys
    for key in keys:
        assert "github.run_id" in key
        assert "github.run_attempt" in key


def test_worker_cache_save_uses_if_always() -> None:
    _, doc = load("worker")
    saves = [s for s in doc["jobs"]["worker"]["steps"] if s.get("uses") == "actions/cache/save@v4"]
    assert saves
    assert saves[0].get("if") == "always()"


def test_worker_handoff_needs_and_if() -> None:
    _, doc = load("worker")
    handoff = doc["jobs"]["handoff"]
    assert handoff["needs"] == "worker"
    assert handoff.get("if") == "always()"


def test_worker_handoff_dispatches_worker_and_passes_previous_run() -> None:
    _, doc = load("worker")
    steps = doc["jobs"]["handoff"]["steps"]
    runs = [step.get("run", "") for step in steps]
    dispatch = next((r for r in runs if "gh workflow run worker.yml" in r), "")
    assert "gh workflow run worker.yml" in dispatch
    # The input must be passed by the dispatch itself, not merely mentioned somewhere.
    assert re.search(r"-f\s+previous_run=", dispatch)
    # The dispatch needs a token to authenticate with.
    tokens = [step.get("env", {}).get("GH_TOKEN", "") for step in steps]
    assert any("github.token" in token for token in tokens)


def test_worker_handoff_timeout_small() -> None:
    _, doc = load("worker")
    assert doc["jobs"]["handoff"]["timeout-minutes"] <= 10


def test_worker_secrets_are_secrets_references() -> None:
    text, doc = load("worker")
    env = doc.get("env", {})
    assert env
    for key, value in env.items():
        assert isinstance(value, str) and "secrets." in value, f"{key} is not a secrets.* ref"


SECRET_NAMES = (
    "TELEGRAM_BOT_TOKEN",
    "TELEGRAM_CHAT_ID",
    "TELEGRAM_ADMIN_CHAT_ID",
    "TWELVEDATA_API_KEY",
    "OANDA_API_KEY",
    "ACCOUNT_EQUITY",
    "HEALTHCHECK_URL",
)


def test_no_secret_name_appears_outside_a_secrets_reference() -> None:
    """A secret must never be given a value in the file - only a ``secrets.*`` reference.

    A literal could hide inside a multi-line ``run:`` block, so the raw text is swept.
    The order of the three strips matters:

    1. comments go first - a comment may legitimately *name* a secret without giving it
       a value, and a trailing comment would otherwise keep the key alive;
    2. every ``${{ secrets.NAME }}`` expression is removed, leaving ``NAME:`` empty;
    3. every key left empty by that removal is dropped.

    A key that still carries a value keeps its name, and the assertion fires.
    """
    comments = re.compile(r"(?:^|\s)#.*$", re.MULTILINE)
    for name in ("worker", "watchdog", "bootstrap"):
        text, _ = load(name)
        stripped = comments.sub("", text)
        stripped = re.sub(r"\$\{\{\s*secrets\.[A-Z_]+\s*\}\}", "", stripped)
        stripped = re.sub(r"^\s*[A-Z][A-Z_]*:\s*$", "", stripped, flags=re.MULTILINE)
        for secret in SECRET_NAMES:
            assert secret not in stripped, (
                f"{name}.yml spells {secret} out instead of referencing secrets.{secret}"
            )


# ---------------- watchdog.yml ----------------


def test_watchdog_valid_yaml() -> None:
    _, doc = load("watchdog")


def test_watchdog_schedule_trigger() -> None:
    _, doc = load("watchdog")
    trig = triggers(doc)
    assert "schedule" in trig
    assert trig["schedule"][0]["cron"] == "*/6 * * * *"


def test_watchdog_permissions_actions_write() -> None:
    _, doc = load("watchdog")
    assert doc["permissions"]["actions"] == "write"


def test_watchdog_dispatches_worker() -> None:
    _, doc = load("watchdog")
    steps = doc["jobs"]["check"]["steps"]
    runs = [step.get("run", "") for step in steps]
    assert any("gh workflow run worker.yml" in run for run in runs)


def test_watchdog_dispatch_guarded_by_check_output() -> None:
    _, doc = load("watchdog")
    dispatch_step = [
        s for s in doc["jobs"]["check"]["steps"] if "gh workflow run worker.yml" in s.get("run", "")
    ][0]
    assert "steps.check.outputs.alive" in dispatch_step.get("if", "")


def test_watchdog_treats_a_queued_run_as_alive() -> None:
    """A run waiting in the concurrency queue reports `queued`, not `in_progress`.

    Without it, a successor that sat in the queue for over 30 minutes would let the
    watchdog dispatch a second worker on top of a chain that was still alive.
    """
    _, doc = load("watchdog")
    check_step = next(s for s in doc["jobs"]["check"]["steps"] if s.get("id") == "check")
    live_filter = check_step["run"]
    assert '"queued"' in live_filter
    assert re.search(r'\.status\s*==\s*"in_progress"', live_filter)


# ---------------- bootstrap.yml ----------------


def test_bootstrap_valid_yaml() -> None:
    _, doc = load("bootstrap")


def test_bootstrap_only_trigger_is_workflow_dispatch() -> None:
    _, doc = load("bootstrap")
    assert set(triggers(doc).keys()) == {"workflow_dispatch"}


def test_bootstrap_runs_download_history() -> None:
    _, doc = load("bootstrap")
    runs = [step.get("run", "") for step in doc["jobs"]["bootstrap"]["steps"]]
    assert any("download-history" in run for run in runs)


def test_bootstrap_timeout_within_cap() -> None:
    _, doc = load("bootstrap")
    assert doc["jobs"]["bootstrap"]["timeout-minutes"] <= 360


def test_bootstrap_cache_key_starts_with_state_v1_bootstrap() -> None:
    _, doc = load("bootstrap")
    save_step = [
        s for s in doc["jobs"]["bootstrap"]["steps"] if s.get("uses") == "actions/cache/save@v4"
    ][0]
    assert save_step["with"]["key"].startswith("state-v1-bootstrap-")


# ---------------- file-level guards ----------------


def test_all_three_files_are_valid_yaml() -> None:
    for name in ("worker", "watchdog", "bootstrap"):
        text = (WORKFLOWS / f"{name}.yml").read_text(encoding="utf-8")
        yaml.safe_load(text)


def test_only_the_watchdog_has_a_schedule_trigger() -> None:
    """The accidental-second-chain guard applies to the WORKER only.

    A `schedule:` trigger on worker.yml would start a second, independent worker chain every
    hour - two chains trading the same symbols and fighting over the same cache key. The
    watchdog's own cron is the repair crew's only trigger and is required by design, so the
    guard is asserted against worker.yml alone.
    """
    _, worker = load("worker")
    _, watchdog = load("watchdog")
    assert "schedule" not in triggers(worker), "worker.yml adds a schedule trigger"
    assert "schedule" in triggers(watchdog), "watchdog.yml lost its repair-cron trigger"
