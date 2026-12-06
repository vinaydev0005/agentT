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
    for step in saves:
        assert step["with"]["path"] == "data/"
    # The state restore and the deep-history restore are separate steps on separate paths:
    # the cache version is a hash of the path, so one restore cannot serve both.
    paths = {step["with"]["path"] for step in restores}
    assert paths == {"data/", "data/history/"}


def _worker_state_restore(doc: dict) -> dict:
    """The worker's own state cache - the one that carries the database and the overrides."""
    for step in doc["jobs"]["worker"]["steps"]:
        if step.get("uses") == "actions/cache/restore@v4" and step["with"]["path"] == "data/":
            return step
    raise AssertionError("worker.yml has no state cache restore step at data/")


def _bootstrap_save_step(doc: dict) -> dict:
    saves = [
        s for s in doc["jobs"]["bootstrap"]["steps"] if s.get("uses") == "actions/cache/save@v4"
    ]
    assert saves, "bootstrap.yml is missing a cache/save step"
    return saves[0]


def _restore_prefixes(step: dict) -> list[str]:
    """The restore-key prefixes of a restore step, as a list (YAML may give a block)."""
    raw = step["with"].get("restore-keys", "")
    lines = [str(part) for part in raw] if isinstance(raw, list) else str(raw).splitlines()
    return [line.strip() for line in lines if line.strip()]


def test_worker_cache_key_contains_run_id_and_attempt() -> None:
    _, doc = load("worker")
    steps = doc["jobs"]["worker"]["steps"]
    keys = [
        step["with"]["key"]
        for step in steps
        if step.get("uses") in {"actions/cache/restore@v4", "actions/cache/save@v4"}
        and step["with"]["path"] == "data/"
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


def test_worker_restore_path_matches_its_save_path() -> None:
    """The cache version is a hash of the path: a restore at a different path than the save
    never finds the cache, and the worker would start every handover with no state."""
    _, doc = load("worker")
    steps = doc["jobs"]["worker"]["steps"]
    saves = [s for s in steps if s.get("uses") == "actions/cache/save@v4"]
    assert saves
    assert _worker_state_restore(doc)["with"]["path"] == saves[0]["with"]["path"]


def test_worker_handoff_needs_and_if() -> None:
    _, doc = load("worker")
    handoff = doc["jobs"]["handoff"]
    assert handoff["needs"] == "worker"
    assert handoff.get("if") == "always()"


def test_worker_handoff_dispatches_worker_and_passes_previous_run() -> None:
    _, doc = load("worker")
    steps = doc["jobs"]["handoff"]["steps"]
    dispatch_step = next(
        (s for s in steps if "gh workflow run worker.yml" in s.get("run", "")),
        None,
    )
    assert dispatch_step is not None, "the handoff job dispatches nothing"
    dispatch = dispatch_step["run"]
    # The input must be passed by the dispatch itself, not merely mentioned somewhere.
    assert re.search(r"-f\s+previous_run=", dispatch)
    # The dispatch needs a token to authenticate with - on that step.
    assert "github.token" in dispatch_step.get("env", {}).get("GH_TOKEN", "")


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
    The question is not "does the name appear" - a comment may legitimately name a
    secret - but "does the name carry a value". Two forms carry a value:

    * a YAML key at the start of a line: ``NAME: <value>``;
    * a shell assignment anywhere: ``NAME=<value>``.

    The value stops at the first whitespace or ``#``, so a trailing comment cannot make
    it look empty, and it must not be a bare pair of quotes - ``NAME: ""`` is what a
    reference collapses to once the ``${{ secrets.NAME }}`` expression is removed.

    Every ``${{ secrets.NAME }}`` expression is removed first. A key pointing at a secret
    is then left with an empty value and is not flagged; a key holding a literal still
    has one and is.
    """
    refs = re.compile(r"\$\{\{\s*secrets\.[A-Z_]+\s*\}\}")
    for name in ("worker", "watchdog", "bootstrap"):
        text, _ = load(name)
        stripped = refs.sub("", text)
        for secret in SECRET_NAMES:
            key_form = re.compile(rf"^[ \t]*{secret}[ \t]*:[ \t]*([^\s#]*)", re.MULTILINE)
            assign_form = re.compile(rf"{secret}(?![A-Za-z0-9_])[ \t]*=[ \t]*([^\s#]*)")
            for pattern in (key_form, assign_form):
                for value in pattern.findall(stripped):
                    # An empty value is a reference that was removed; a bare quote pair is
                    # a reference that collapsed to "" once the expression was taken out.
                    assert not value or value in ('""', "''"), (
                        f"{name}.yml gives {secret} the literal {value}"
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


def test_bootstrap_cache_key_starts_with_state_bootstrap_v1() -> None:
    """The bootstrap owns its own key namespace. It must NOT start with ``state-v1-``:
    the worker restores with ``restore-keys: state-v1-``, and restore-keys match by key
    PREFIX, so a bootstrap cache stored under that prefix would be restored by the worker
    in place of its own state cache."""
    _, doc = load("bootstrap")
    key = _bootstrap_save_step(doc)["with"]["key"]
    assert key.startswith("state-bootstrap-v1-")
    assert not key.startswith("state-v1-")


def test_bootstrap_cache_save_uses_if_always() -> None:
    """Spec §7: the cache save step must run even when the download step fails,
    so a partial download is still preserved across runs (resume works)."""
    _, doc = load("bootstrap")
    save_step = [
        s for s in doc["jobs"]["bootstrap"]["steps"] if s.get("uses") == "actions/cache/save@v4"
    ][0]
    assert save_step.get("if") == "always()"


def _bootstrap_steps(doc: dict) -> list[dict]:
    return doc["jobs"]["bootstrap"]["steps"]


def _bootstrap_restore_step(doc: dict) -> dict:
    restores = [s for s in _bootstrap_steps(doc) if s.get("uses") == "actions/cache/restore@v4"]
    assert restores, "bootstrap.yml is missing a cache/restore step"
    return restores[0]


def _bootstrap_download_step_index(doc: dict) -> int:
    for index, step in enumerate(_bootstrap_steps(doc)):
        if "download-history" in step.get("run", ""):
            return index
    raise AssertionError("bootstrap.yml has no download-history step")


def test_bootstrap_has_cache_restore_step() -> None:
    _, doc = load("bootstrap")
    _bootstrap_restore_step(doc)


def test_bootstrap_restore_path_matches_the_save_path() -> None:
    """The cache version is a hash of the path, so a restore at a different path than the
    save never finds the cache: the download would restart from hour zero on every run."""
    _, doc = load("bootstrap")
    steps = _bootstrap_steps(doc)
    restore = _bootstrap_restore_step(doc)
    saves = [s for s in steps if s.get("uses") == "actions/cache/save@v4"]
    assert saves, "bootstrap.yml is missing a cache/save step"
    assert restore["with"]["path"] == saves[0]["with"]["path"]


def test_bootstrap_restore_path_covers_the_history_directory() -> None:
    """The M1 resume artifact lives in data/history/, so the restored path must contain it."""
    _, doc = load("bootstrap")
    path = str(_bootstrap_restore_step(doc)["with"]["path"]).rstrip("/")
    assert "data/history".startswith(path)


def test_bootstrap_restore_key_starts_with_state_bootstrap_v1() -> None:
    _, doc = load("bootstrap")
    assert _bootstrap_restore_step(doc)["with"]["key"].startswith("state-bootstrap-v1-")


def test_bootstrap_restore_restore_keys_contains_bootstrap_prefix() -> None:
    _, doc = load("bootstrap")
    keys = _bootstrap_restore_step(doc)["with"]["restore-keys"]
    assert "state-bootstrap-v1-" in keys


def test_the_bootstrap_does_not_fall_back_to_the_worker_namespace() -> None:
    """The bootstrap must resume from its own cache only.

    A ``state-v1-`` fallback would pull in the worker's state and then save it back under
    the bootstrap's key - freezing a snapshot of the worker's database into every later
    handover, and rolling the worker back to it."""
    _, doc = load("bootstrap")
    prefixes = _restore_prefixes(_bootstrap_restore_step(doc))
    assert prefixes == ["state-bootstrap-v1-"]


def test_the_bootstrap_never_saves_the_worker_state() -> None:
    """The bootstrap cache holds the staging chain only.

    If it saved ``data/`` it would carry a copy of the worker's database, overrides,
    proposals and kill switch - so a worker restoring that cache would come back without
    them."""
    _, doc = load("bootstrap")
    path = str(_bootstrap_save_step(doc)["with"]["path"]).rstrip("/")
    assert path != "data"
    assert path.startswith("data/history")


def test_the_bootstrap_cache_cannot_replace_the_worker_state() -> None:
    """Two independent guards, because either one alone would be enough to break a
    handover: the cache version is a hash of the path, and restore-keys match by prefix."""
    _, worker = load("worker")
    _, bootstrap = load("bootstrap")
    bootstrap_save = _bootstrap_save_step(bootstrap)
    state_restore = _worker_state_restore(worker)
    # 1. A different path is a different cache version: the bootstrap cache is invisible to
    #    the worker's state restore.
    assert bootstrap_save["with"]["path"] != state_restore["with"]["path"]
    # 2. A different key namespace means the prefixes would not match either.
    for prefix in _restore_prefixes(state_restore):
        assert not bootstrap_save["with"]["key"].startswith(prefix)


def test_the_worker_still_receives_the_bootstrap_history() -> None:
    """The deep history is the whole point of the bootstrap.

    The worker must restore the staging at exactly the path the bootstrap SAVED it under -
    the cache version is a hash of that path - or the 365-day Dukascopy history never
    reaches the archive."""
    _, worker = load("worker")
    _, bootstrap = load("bootstrap")
    bootstrap_save = _bootstrap_save_step(bootstrap)
    bootstrap_prefix = bootstrap_save["with"]["key"].split("${{")[0]
    staging = [
        step
        for step in worker["jobs"]["worker"]["steps"]
        if step.get("uses") == "actions/cache/restore@v4"
        and step["with"]["path"] == bootstrap_save["with"]["path"]
    ]
    assert staging, "the worker cannot reach the bootstrap's cache: the path does not match"
    assert any(bootstrap_prefix.startswith(prefix) for prefix in _restore_prefixes(staging[0]))


def test_the_worker_restores_the_staging_before_it_seeds() -> None:
    """The staging has to be in place before the seeder merges it into the archive."""
    _, doc = load("worker")
    steps = doc["jobs"]["worker"]["steps"]
    staging_index = next(
        i
        for i, s in enumerate(steps)
        if s.get("uses") == "actions/cache/restore@v4" and s["with"]["path"] == "data/history/"
    )
    seed_index = next(i for i, s in enumerate(steps) if "tradingagent seed" in s.get("run", ""))
    assert staging_index < seed_index


def test_bootstrap_restores_the_previous_progress_before_the_download() -> None:
    """The restore step must run before the downloader, otherwise the resumed M1 file
    is restored only after the run has already restarted from hour zero and the defect
    stays in place."""
    _, doc = load("bootstrap")
    restore_index = next(
        i
        for i, s in enumerate(_bootstrap_steps(doc))
        if s.get("uses") == "actions/cache/restore@v4"
    )
    download_index = _bootstrap_download_step_index(doc)
    assert restore_index < download_index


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
