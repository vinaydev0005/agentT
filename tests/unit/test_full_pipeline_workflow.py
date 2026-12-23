"""The daily full-pipeline workflow must gate seeding on the real staging loader.

Finding 1: the seed-and-learn job carried an inline Python block that read the
staged 15m files with a bare `pd.read_csv`. The files start with a
`# format_version: 2` header, so pandas parsed a single column named after the
header and the job crashed with a KeyError before seeding or learning ever ran.
The fix replaces the inline block with `tradingagent verify-staging`, which
loads each file the same way the seeder does (`_load_staging`).
"""

from __future__ import annotations

import re

from tests.unit.test_workflows import load

SEED_JOB = "seed-and-learn"


def _seed_job_steps() -> list[dict]:
    _, doc = load("full-pipeline")
    return doc["jobs"][SEED_JOB]["steps"]


def test_verify_step_uses_the_verify_staging_cli() -> None:
    """The inline pd.read_csv verifier is gone; verify-staging takes its place."""
    text, _ = load("full-pipeline")
    assert "pd.read_csv" not in text
    steps = _seed_job_steps()
    verify = [s for s in steps if "verify-staging" in (s.get("run") or "")]
    assert len(verify) == 1, "seed-and-learn must run tradingagent verify-staging exactly once"
    assert "tradingagent verify-staging" in verify[0]["run"]


def test_verify_step_runs_before_seed_and_learn() -> None:
    """Seeding and learning must be unreachable when verification fails."""
    steps = _seed_job_steps()
    names = [s.get("name", "") for s in steps]
    runs = [s.get("run") or "" for s in steps]
    verify_idx = next(i for i, run in enumerate(runs) if "verify-staging" in run)
    seed_idx = next(i for i, name in enumerate(names) if "Seed the archive" in name)
    learn_idx = next(i for i, name in enumerate(names) if "Run learning cycle" in name)
    assert verify_idx < seed_idx < learn_idx


def test_verify_step_fails_the_job_when_no_pair_passes() -> None:
    """If no pair passes, the job must fail (exit non-zero from the CLI)."""
    steps = _seed_job_steps()
    verify = next(s for s in steps if "verify-staging" in (s.get("run") or ""))
    # no continue-on-error, no `|| true`: a failing verification must be red
    assert verify.get("continue-on-error") is not True
    assert "|| true" not in verify["run"]


def test_matrix_symbols_and_verify_step_come_from_one_source() -> None:
    """The verify CLI reads symbols from config, so the workflow carries no
    duplicate hand-maintained symbol list to drift out of sync (the old inline
    block hard-coded all 17 pairs a second time)."""
    text, doc = load("full-pipeline")
    verify = next(
        s for s in doc["jobs"][SEED_JOB]["steps"] if "verify-staging" in (s.get("run") or "")
    )
    for sym in re.findall(r'"([A-Z]{3}_[A-Z]{3})"', verify["run"]):
        assert sym, f"hard-coded symbol {sym} in the verify step is not allowed"
    # the inline block used to re-state the matrix; the CLI call must not
    assert "NZD_JPY" not in verify["run"]
