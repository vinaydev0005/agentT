from datetime import UTC, datetime

import pytest

from tradingagent import cli
from tradingagent.adapters.data.synthetic import generate_m1
from tradingagent.backtest.engine import prepare_frames, run_backtest
from tradingagent.backtest.reports import format_report
from tradingagent.backtest.walk_forward import consistency, walk_forward_windows
from tradingagent.fx.pips import default_spec
from tradingagent.pipeline.orchestrator import ActiveStrategy
from tradingagent.risk.chain import RiskChain
from tradingagent.risk.rules import MinRiskReward
from tradingagent.strategies.ema_adx import EmaAdx

SYMBOL = "EUR_USD"
M1 = generate_m1(default_spec(SYMBOL), start=datetime(2024, 1, 1, tzinfo=UTC), days=24, seed=1)


def backtest(m1=M1, spread=1.0, slippage=0.0, end=None):
    frames = prepare_frames(m1, SYMBOL, "15m", None, spread)
    strategy = EmaAdx(adx_min=0)  # fires on every cross: plenty of trades to check
    return run_backtest(
        frames,
        SYMBOL,
        "15m",
        [ActiveStrategy(strategy, mode="shadow")],
        RiskChain([MinRiskReward(1.5)]),
        slippage=slippage,
        end=end,
    )


@pytest.fixture(scope="module")
def baseline():
    return backtest()


def test_end_to_end_report_is_internally_consistent(baseline) -> None:
    r = baseline
    assert r.candles_processed > 1000 and len(r.signals) > 5 and r.outcomes
    assert r.metrics.trades == len(r.outcomes)
    assert len(r.outcomes) + r.unresolved == len(r.signals)
    assert r.metrics.wins + r.metrics.losses <= r.metrics.trades
    assert set(r.by_strategy) == {"ema_adx"}
    assert r.metrics.total_r == pytest.approx(sum(o.r_multiple for o in r.outcomes))
    ids = {s.id for s in r.signals}
    assert all(o.signal_id in ids for o in r.outcomes)
    assert all(-1.5 < o.r_multiple < 3.5 for o in r.outcomes)


def test_the_full_backtest_has_no_look_ahead(baseline) -> None:
    """Results up to a cutoff are identical whether or not later data exists."""
    cutoff = datetime(2024, 1, 17, 12, 0, tzinfo=UTC)  # a Wednesday, on a candle boundary
    with_future = backtest(M1, end=cutoff)
    truncated = backtest(M1[M1.index < cutoff])
    assert with_future.signals and with_future.signals == truncated.signals
    early = {o for o in with_future.outcomes if o.resolved_at <= cutoff}
    assert early and early == {o for o in truncated.outcomes if o.resolved_at <= cutoff}


def test_costs_reduce_results(baseline) -> None:
    wide = backtest(spread=4.0)
    assert wide.metrics.avg_r < baseline.metrics.avg_r
    slipped = backtest(slippage=3 * default_spec(SYMBOL).pip_size)
    assert slipped.metrics.avg_r < baseline.metrics.avg_r


def test_report_text(baseline) -> None:
    text = format_report(baseline)
    for token in ("Backtest EUR_USD", "trades", "win%", "ema_adx", "assumptions"):
        assert token in text


def test_walk_forward_windows() -> None:
    start, end = datetime(2024, 1, 1, tzinfo=UTC), datetime(2024, 3, 1, tzinfo=UTC)
    windows = walk_forward_windows(start, end, train_days=30, test_days=10)
    assert len(windows) == 3
    for w in windows:
        assert w.train_end == w.test_start and w.test_start < w.test_end <= end
    assert (
        windows[1].train_start - windows[0].train_start
        == windows[0].test_end - windows[0].test_start
    )
    assert walk_forward_windows(start, start, 30, 10) == []
    with pytest.raises(ValueError):
        walk_forward_windows(start, end, 0, 10)


def test_consistency_share(baseline) -> None:
    assert consistency([]) == 0.0
    assert consistency([baseline]) in (0.0, 1.0)


def test_cli_backtest_smoke(capsys) -> None:
    assert cli.main(["backtest", "--synthetic-days", "12", "--strategy", "ema_adx"]) == 0
    out = capsys.readouterr().out
    assert "SYNTHETIC" in out and "Backtest EUR_USD" in out


def test_cli_reports_config_errors_cleanly(capsys) -> None:
    assert cli.main(["backtest", "--strategy", "nope", "--synthetic-days", "5"]) == 2
    assert "Error:" in capsys.readouterr().out
    assert cli.main(["backtest", "--config-dir", "/nonexistent"]) == 2
