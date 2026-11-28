from __future__ import annotations

from tradingagent.backtest.engine import BacktestReport
from tradingagent.evaluation.metrics import Metrics


def _row(label: str, m: Metrics) -> str:
    pf = "inf" if m.profit_factor == float("inf") else f"{m.profit_factor:.2f}"
    return (
        f"{label:<18}{m.trades:>7}{m.win_rate:>8.1%}{m.avg_r:>9.3f}{pf:>8}"
        f"{m.total_r:>9.2f}{m.max_drawdown_r:>9.2f}"
    )


def format_report(report: BacktestReport) -> str:
    header = f"{'':<18}{'trades':>7}{'win%':>8}{'avg R':>9}{'PF':>8}{'total R':>9}{'maxDD R':>9}"
    lines = [
        f"Backtest {report.symbol}: {report.candles_processed} candles, "
        f"{len(report.signals)} signals, {len(report.outcomes)} resolved, "
        f"{report.unresolved} still open",
        header,
        _row("ALL", report.metrics),
        *(_row(name, m) for name, m in report.by_strategy.items()),
        "Note: spread/slippage are assumptions; treat results as optimistic until validated.",
    ]
    return "\n".join(lines)
