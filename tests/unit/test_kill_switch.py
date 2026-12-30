"""Kill switch: risk.yaml pause count, live-only losses, persisted state."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from tradingagent.adapters.clock import FakeClock
from tradingagent.domain.models import Side, Signal
from tradingagent.guards.kill_switch import KillSwitch


def _now() -> datetime:
    return datetime(2026, 12, 30, 12, 0, tzinfo=UTC)


def _signal(mode: str = "live") -> Signal:
    return Signal(
        timestamp=datetime(2026, 12, 30, 12, 0, tzinfo=UTC),
        symbol="EUR_USD",
        market="forex",
        timeframe="15m",
        strategy="trend_pullback",
        strategy_version="1.0.0",
        side=Side.BUY,
        entry=1.1,
        stop_loss=1.09,
        take_profit=1.12,
        reason="test",
        mode=mode,
    )


# ---------------------------------------------------------------- pause count


def test_pause_at_four_not_three(tmp_path: Path) -> None:
    """Consecutive-loss pause reads consecutive_loss_pause=4 from risk.yaml (not 3)."""
    clock = FakeClock(_now())
    ks = KillSwitch(
        max_consecutive_losses=4,
        clock=clock,
        flag_file=tmp_path / "KILL_SWITCH",
    )
    assert ks.check_consecutive_losses(3) is None
    assert not ks.engaged()
    assert ks.check_consecutive_losses(4) is not None
    assert ks.engaged()
    assert ks.reason == "4 consecutive losses (pause at 4)"


def test_default_still_three_when_not_configured(tmp_path: Path) -> None:
    """Without an explicit value the historical default is 3 (backwards compatible)."""
    clock = FakeClock(_now())
    ks = KillSwitch(clock=clock, flag_file=tmp_path / "KILL_SWITCH")
    assert ks.check_consecutive_losses(2) is None
    assert ks.check_consecutive_losses(3) is not None


# ---------------------------------------------------------------- engage/release


def test_engage_release_record_reason_and_time(tmp_path: Path) -> None:
    clock = FakeClock(_now())
    ks = KillSwitch(clock=clock, flag_file=tmp_path / "KILL_SWITCH")
    ks.engage("manual halt")
    assert ks.engaged()
    assert ks.reason == "manual halt"
    assert ks._engaged_at == _now()
    ks.release()
    assert not ks.engaged()
    assert ks.reason is None


def test_automatic_releases_after_cooldown(tmp_path: Path) -> None:
    """An automatic consecutive-loss halt expires by cooldown time."""
    clock = FakeClock(_now())
    ks = KillSwitch(cooldown_minutes=60, clock=clock, flag_file=tmp_path / "KILL_SWITCH")
    # Automatic engagement (not manual engage() which sets hard=True).
    assert ks.check_consecutive_losses(4) is not None
    assert ks.engaged()
    clock.advance(timedelta(minutes=59))
    assert ks.engaged()
    clock.advance(timedelta(minutes=1))
    assert not ks.engaged()


def test_manual_flag_file_stays_engaged(tmp_path: Path) -> None:
    flag = tmp_path / "KILL_SWITCH"
    clock = FakeClock(_now())
    ks = KillSwitch(flag_file=flag, clock=clock)
    flag.write_text("halt")
    assert ks.engaged()
    clock.advance(timedelta(hours=5))
    assert ks.engaged()


# ---------------------------------------------------------------- persistence


def _write_state(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def test_persists_engaged_state_to_disk(tmp_path: Path) -> None:
    clock = FakeClock(_now())
    state_dir = tmp_path / "state"
    ks = KillSwitch(
        clock=clock,
        flag_file=tmp_path / "KILL_SWITCH",
        state_path=state_dir / "kill_switch.json",
    )
    ks.engage("manual halt")
    saved = json.loads((state_dir / "kill_switch.json").read_text())
    assert saved["engaged"] is True
    assert saved["reason"] == "manual halt"
    assert saved["hard"] is True


def test_restores_manual_halt_on_restart(tmp_path: Path) -> None:
    """A manual halt survives a new KillSwitch process (restart)."""
    state_dir = tmp_path / "state"
    _write_state(
        state_dir / "kill_switch.json",
        {
            "engaged": True,
            "hard": True,
            "reason": "operator /kill",
            "engaged_at": _now().isoformat(),
        },
    )
    clock = FakeClock(_now())
    ks = KillSwitch(
        clock=clock,
        flag_file=tmp_path / "KILL_SWITCH",
        state_path=state_dir / "kill_switch.json",
    )
    assert ks.engaged()
    assert ks.reason == "operator /kill"
    assert ks._hard is True


def test_restored_automatic_halt_expires_by_time(tmp_path: Path) -> None:
    """An automatic halt loaded from disk still respects the cooldown clock."""
    state_dir = tmp_path / "state"
    _write_state(
        state_dir / "kill_switch.json",
        {
            "engaged": True,
            "hard": False,
            "reason": "4 consecutive losses (pause at 4)",
            "engaged_at": (_now() - timedelta(minutes=30)).isoformat(),
        },
    )
    clock = FakeClock(_now())
    ks = KillSwitch(
        cooldown_minutes=60,
        clock=clock,
        flag_file=tmp_path / "KILL_SWITCH",
        state_path=state_dir / "kill_switch.json",
    )
    assert ks.engaged()  # 30 min < 60 min cooldown
    clock.advance(timedelta(minutes=40))
    assert not ks.engaged()  # 70 min > 60 min cooldown


def test_release_clears_persisted_state(tmp_path: Path) -> None:
    clock = FakeClock(_now())
    state_dir = tmp_path / "state"
    ks = KillSwitch(
        clock=clock,
        flag_file=tmp_path / "KILL_SWITCH",
        state_path=state_dir / "kill_switch.json",
    )
    ks.engage("manual halt")
    ks.release()
    saved = json.loads((state_dir / "kill_switch.json").read_text())
    assert saved["engaged"] is False


def test_no_state_file_does_not_crash(tmp_path: Path) -> None:
    clock = FakeClock(_now())
    ks = KillSwitch(
        clock=clock,
        flag_file=tmp_path / "KILL_SWITCH",
        state_path=tmp_path / "state" / "kill_switch.json",
    )
    assert not ks.engaged()
