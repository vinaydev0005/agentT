from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from tests.unit.test_models import make
from tradingagent.domain.models import Outcome, Side, SignalStatus
from tradingagent.fx.calendar import FxCalendar
from tradingagent.learning.analytics import (
    Record,
    analyze,
    apply_recommendations,
    build_records,
    segment_stats,
    session_label,
)
from tradingagent.learning.overrides import OverrideStore

T0 = datetime(2024, 1, 2, 9, 0, tzinfo=UTC)


def rec(r: float, i: int, strategy="s", symbol="EUR_USD", session="london") -> Record:
    t = T0 + timedelta(hours=i)
    return Record(strategy, symbol, session, "BUY", r, t, t + timedelta(minutes=30))


def alternating(mean: float, n: int) -> list[float]:
    return [mean + (1.0 if i % 2 else -1.0) for i in range(n)]


def records_from(rs: list[float], **kw) -> list[Record]:
    return [rec(r, i, **kw) for i, r in enumerate(rs)]


def test_segment_stats() -> None:
    stats = segment_stats([1.0, -1.0, 2.0, -1.0])
    assert stats.n == 4 and stats.avg_r == pytest.approx(0.25) and stats.win_rate == 0.5
    assert stats.total_r == pytest.approx(1.0)
    assert segment_stats([]).n == 0 and segment_stats([]).p_below == 1.0


def test_significantly_negative_strategy_is_demoted(tmp_path: Path) -> None:
    overrides = OverrideStore(tmp_path / "o.json")
    recs = analyze(records_from(alternating(-0.5, 120)), overrides, min_trades=100)
    assert [r.action for r in recs] == ["demote"]
    assert "significantly negative" in recs[0].reason


def test_no_action_without_enough_trades_or_without_evidence(tmp_path: Path) -> None:
    overrides = OverrideStore(tmp_path / "o.json")
    assert analyze(records_from(alternating(-0.9, 40)), overrides, min_trades=100) == []
    assert analyze(records_from(alternating(0.4, 200)), overrides, min_trades=100) == []  # winning
    assert analyze(records_from(alternating(-0.02, 200)), overrides, min_trades=100) == []  # noise


def test_bonferroni_correction_protects_against_borderline_results(tmp_path: Path) -> None:
    overrides = OverrideStore(tmp_path / "o.json")
    data = records_from(alternating(-0.188, 100))  # p ~ 0.03: "significant" at 5% on its own
    assert analyze(data, overrides, min_trades=100, alpha=0.05) == []  # 3 segments tested
    recs = analyze(data, overrides, min_trades=100, alpha=0.15)
    assert [r.action for r in recs] == ["demote"]  # redundant segment blocks are dropped


def test_only_the_bad_symbol_is_blocked(tmp_path: Path) -> None:
    overrides = OverrideStore(tmp_path / "o.json")
    data = records_from(alternating(0.3, 150), symbol="EUR_USD") + [
        rec(r, 1000 + i, symbol="USD_JPY") for i, r in enumerate(alternating(-1.0, 150))
    ]
    actions = {(r.action, r.symbol) for r in analyze(data, overrides, min_trades=100)}
    assert ("block", "USD_JPY") in actions
    assert all(a != "demote" for a, _ in actions) and ("block", "EUR_USD") not in actions


def test_restore_uses_only_shadow_results_after_the_demotion(tmp_path: Path) -> None:
    overrides = OverrideStore(tmp_path / "o.json")
    cutoff = T0 + timedelta(hours=200)
    overrides.demote("s", "was bad", cutoff)
    before = records_from(alternating(-0.8, 200))  # the bad history that caused the demotion
    after_good = [rec(r, 300 + i) for i, r in enumerate(alternating(0.5, 120))]
    recs = analyze(before + after_good, overrides, min_trades=100)
    assert [r.action for r in recs] == ["restore_strategy"]
    # without enough good shadow results, or with bad ones, it stays demoted
    assert analyze(before + after_good[:50], overrides, min_trades=100) == []
    after_bad = [rec(r, 300 + i) for i, r in enumerate(alternating(-0.5, 120))]
    assert analyze(before + after_bad, overrides, min_trades=100) == []


def test_blocked_segment_can_be_unblocked(tmp_path: Path) -> None:
    overrides = OverrideStore(tmp_path / "o.json")
    overrides.block_segment("s", "USD_JPY", None, "bad", T0 + timedelta(hours=10))
    good = [rec(r, 50 + i, symbol="USD_JPY") for i, r in enumerate(alternating(0.6, 120))]
    recs = analyze(good, overrides, min_trades=100)
    assert [(r.action, r.symbol) for r in recs] == [("unblock", "USD_JPY")]


def test_apply_recommendations_changes_overrides_within_bounds(tmp_path: Path) -> None:
    overrides = OverrideStore(tmp_path / "o.json")
    stats = segment_stats([-1.0] * 10)
    from tradingagent.learning.analytics import Recommendation

    recs = [
        Recommendation("demote", "s", None, None, stats, "r1"),
        Recommendation("block", "t", "USD_JPY", None, stats, "r2"),
    ]
    log = apply_recommendations(recs, overrides, T0)
    assert "s" in overrides.demoted() and overrides.is_blocked("t", "USD_JPY", None)
    assert log == ["DEMOTE: r1", "BLOCK: r2"]
    apply_recommendations(
        [
            Recommendation("restore_strategy", "s", None, None, stats, "ok"),
            Recommendation("unblock", "t", "USD_JPY", None, stats, "ok"),
        ],
        overrides,
        T0,
    )
    assert overrides.demoted() == {} and overrides.blocked_segments() == []
    with pytest.raises(ValueError):
        apply_recommendations(
            [Recommendation("explode", "s", None, None, stats, "?")], overrides, T0
        )


def test_session_labels_and_record_building() -> None:
    cal = FxCalendar()
    assert session_label(cal, datetime(2024, 1, 2, 14, 0, tzinfo=UTC)) == "london_ny_overlap"
    assert session_label(cal, datetime(2024, 1, 2, 18, 0, tzinfo=UTC)) == "new_york"
    assert session_label(cal, datetime(2024, 1, 2, 9, 30, tzinfo=UTC)) == "london"
    assert session_label(cal, datetime(2024, 1, 2, 3, 0, tzinfo=UTC)) == "tokyo"
    assert session_label(cal, datetime(2024, 1, 2, 22, 30, tzinfo=UTC)) == "other"
    sig = make(timestamp=datetime(2024, 1, 2, 14, 0, tzinfo=UTC))
    out = Outcome(sig.id, sig.timestamp + timedelta(hours=1), SignalStatus.TP_HIT, 2.0, 4)
    orphan = Outcome("missing", sig.timestamp, SignalStatus.SL_HIT, -1.0, 1)
    (record,) = build_records([sig], [out, orphan], cal)
    assert (record.strategy, record.symbol, record.session, record.r) == (
        "s",
        "EUR_USD",
        "london_ny_overlap",
        2.0,
    )
    assert record.side == Side.BUY.value
