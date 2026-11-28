from pathlib import Path

from tradingagent import cli
from tradingagent.selftest import runner
from tradingagent.selftest.golden import golden_candles
from tradingagent.selftest.runner import CheckResult, SelfTestReport, run_selftest

CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"


def test_selftest_passes_on_a_healthy_install() -> None:
    report = run_selftest(CONFIG_DIR)
    assert report.passed, report.summary()
    assert "SELFTEST PASSED" in report.summary()


def test_selftest_runs_without_config_dir() -> None:
    report = run_selftest(None)
    assert not report.has_critical_failure()


def test_selftest_detects_a_broken_pipeline(monkeypatch) -> None:
    """The self-test must fail loudly if the pipeline is sabotaged (it is a real safety net)."""
    monkeypatch.setattr(runner, "expected_dummy_signal_times", lambda *_: [])
    report = run_selftest(None)
    assert report.has_critical_failure()
    assert any(r.name == "golden_pipeline" and not r.ok for r in report.results)


def test_crashing_check_is_reported_not_raised(monkeypatch) -> None:
    def boom(_: Path | None) -> CheckResult:
        raise RuntimeError("check bug")

    monkeypatch.setattr(runner, "CHECKS", [boom])
    report = run_selftest(None)
    assert report.has_critical_failure() and "crashed" in report.results[0].detail


def test_noncritical_failure_does_not_fail_the_report() -> None:
    report = SelfTestReport([CheckResult("x", False, "meh", critical=False)])
    assert not report.has_critical_failure() and not report.passed


def test_golden_data_is_deterministic() -> None:
    assert golden_candles().equals(golden_candles())


def test_cli_exit_codes(capsys) -> None:
    assert cli.main(["selftest", "--config-dir", str(CONFIG_DIR)]) == 0
    assert cli.main(["demo"]) == 0
    assert "signals" in capsys.readouterr().out


def test_all_check_names_are_reported() -> None:
    names = {r.name for r in run_selftest(CONFIG_DIR).results}
    assert {
        "config",
        "clock",
        "data_validator",
        "golden_pipeline",
        "risk_chain",
        "kill_switch",
        "notifier_format",
        "calendar",
        "indicators",
        "sqlite",
        "outcome_tracker",
        "learning",
        "data_parsers",
    } <= names


def test_calendar_check_catches_a_broken_calendar(monkeypatch) -> None:
    monkeypatch.setattr("tradingagent.fx.calendar.FxCalendar.is_market_open", lambda self, at: True)
    report = run_selftest(None)
    assert any(r.name == "calendar" and not r.ok for r in report.results)


def test_outcome_check_catches_wrong_fill_order(monkeypatch) -> None:
    monkeypatch.setattr(runner, "resolve_signal", lambda *a, **k: None)
    assert any(r.name == "outcome_tracker" and not r.ok for r in run_selftest(None).results)
