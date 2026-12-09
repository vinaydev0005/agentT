"""Built-in self-test: the bot checks itself on startup, in CI and on demand.

All checks run on isolated in-memory objects, so the self-test can never touch live data,
real stores or real notifiers.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd

from tradingagent.adapters.clock import FakeClock, SystemClock
from tradingagent.adapters.data.replay_provider import ReplayProvider
from tradingagent.adapters.data.twelvedata_provider import parse_time_series
from tradingagent.adapters.data.yahoo_provider import parse_chart
from tradingagent.adapters.notify.console import RecordingNotifier
from tradingagent.adapters.notify.formatting import SignalContext, format_signal
from tradingagent.adapters.storage.memory_store import InMemoryStore
from tradingagent.adapters.storage.sqlite_store import SQLiteStore
from tradingagent.backtest.runner import run_replay
from tradingagent.config.loader import load_config
from tradingagent.domain.events import CandleClosed
from tradingagent.domain.models import Outcome, PortfolioState, Side, Signal, SignalStatus
from tradingagent.evaluation.outcome_tracker import resolve_signal
from tradingagent.fx.calendar import FxCalendar
from tradingagent.guards.data_validator import validate_candles
from tradingagent.guards.kill_switch import KillSwitch
from tradingagent.indicators.core import atr, ema, rsi
from tradingagent.learning.analytics import Record, analyze
from tradingagent.learning.model import LogisticModel
from tradingagent.learning.overrides import OverrideStore
from tradingagent.learning.proposals import ProposalStore, approve
from tradingagent.learning.validation import auc, deflated_sharpe_ratio
from tradingagent.pipeline.orchestrator import ActiveStrategy, Deps, on_candle_closed
from tradingagent.risk.chain import RiskChain
from tradingagent.risk.rules import MinRiskReward
from tradingagent.selftest.golden import (
    GOLDEN_SYMBOL,
    GOLDEN_TIMEFRAME,
    expected_dummy_signal_times,
    golden_candles,
)
from tradingagent.strategies import available_strategies, create_strategy


@dataclass(frozen=True, slots=True)
class CheckResult:
    name: str
    ok: bool
    detail: str = ""
    critical: bool = True


@dataclass
class SelfTestReport:
    results: list[CheckResult] = field(default_factory=list)

    def has_critical_failure(self) -> bool:
        return any(not r.ok and r.critical for r in self.results)

    @property
    def passed(self) -> bool:
        return all(r.ok for r in self.results)

    def summary(self) -> str:
        lines = [
            f"[{'PASS' if r.ok else 'FAIL'}] {r.name}" + (f": {r.detail}" if r.detail else "")
            for r in self.results
        ]
        verdict = "SELFTEST PASSED" if not self.has_critical_failure() else "SELFTEST FAILED"
        return "\n".join([*lines, verdict])


def _golden_deps(
    risk: RiskChain, kill_switch: KillSwitch | None = None
) -> tuple[Deps, FakeClock, ReplayProvider, InMemoryStore, RecordingNotifier]:
    candles = golden_candles()
    clock = FakeClock(candles.index[0].to_pydatetime())
    provider = ReplayProvider({(GOLDEN_SYMBOL, GOLDEN_TIMEFRAME): candles}, clock)
    store = InMemoryStore()
    notifier = RecordingNotifier()
    deps = Deps(
        data=provider,
        clock=clock,
        store=store,
        notify=notifier,
        strategies=[ActiveStrategy(create_strategy("dummy_bullish"), mode="live")],
        risk=risk,
        kill_switch=kill_switch or KillSwitch(clock=clock),
        account_equity=100000.0,  # High equity for golden test to avoid position sizing limits
        account_currency="USD",
        risk_per_trade_pct=0.5,
    )
    return deps, clock, provider, store, notifier


def check_config(config_dir: Path | None) -> CheckResult:
    if config_dir is None:
        return CheckResult("config", True, "skipped (no config dir given)", critical=False)
    config = load_config(config_dir)
    unknown = [
        name
        for name, cfg in config.strategies.items()
        if cfg.enabled and name not in available_strategies()
    ]
    if unknown:
        return CheckResult("config", False, f"enabled strategies not implemented: {unknown}")
    return CheckResult("config", True, f"valid; mode={config.settings.mode.value}")


def check_clock(_: Path | None) -> CheckResult:
    now = SystemClock().now()
    if now.tzinfo is None or now.utcoffset() != timedelta(0):
        return CheckResult("clock", False, "system clock is not UTC-aware")
    fake = FakeClock(datetime(2024, 1, 1, tzinfo=UTC))
    fake.advance(timedelta(minutes=15))
    try:
        fake.set(datetime(2023, 1, 1, tzinfo=UTC))
    except ValueError:
        return CheckResult("clock", True, "UTC aware; fake clock is monotonic")
    return CheckResult("clock", False, "fake clock allowed time to move backwards")


def check_validator(_: Path | None) -> CheckResult:
    good = golden_candles()
    if validate_candles(good, GOLDEN_TIMEFRAME):
        return CheckResult("data_validator", False, "rejected valid golden data")
    bad = good.copy()
    bad.loc[bad.index[5], "high"] = bad.iloc[5]["low"] - 1  # impossible candle
    bad = pd.concat([bad, bad.iloc[[10]]])  # duplicate timestamp
    problems = validate_candles(bad, GOLDEN_TIMEFRAME)
    if len(problems) < 2:
        return CheckResult("data_validator", False, f"missed injected faults: {problems}")
    return CheckResult("data_validator", True, f"caught {len(problems)} injected faults")


def check_golden_pipeline(_: Path | None) -> CheckResult:
    deps, clock, provider, store, notifier = _golden_deps(RiskChain([MinRiskReward(1.5)]))
    result = run_replay(deps, clock, provider, GOLDEN_SYMBOL, GOLDEN_TIMEFRAME)
    expected = expected_dummy_signal_times(golden_candles(), GOLDEN_TIMEFRAME)
    actual = [s.timestamp for s in result.signals]
    if actual != expected:
        return CheckResult(
            "golden_pipeline", False, f"expected {len(expected)} signals, got {len(actual)}"
        )
    if len(notifier.messages) != len(expected) + len(store.get_outcomes()):
        return CheckResult("golden_pipeline", False, "alerts differ from signals + outcomes")
    if len(store.all_signals()) != len(expected):
        return CheckResult("golden_pipeline", False, "stored signal count differs")
    # re-processing a candle that already produced a signal must not duplicate it
    deps2, clock2, provider2, store2, notifier2 = _golden_deps(RiskChain([MinRiskReward(1.5)]))
    run_replay(deps2, clock2, provider2, GOLDEN_SYMBOL, GOLDEN_TIMEFRAME, end=expected[-1])
    again = on_candle_closed(
        CandleClosed(at=expected[-1], symbol=GOLDEN_SYMBOL, timeframe=GOLDEN_TIMEFRAME), deps2
    )
    if (
        again
        or len(store2.all_signals()) != len(expected)
        or len(notifier2.messages) != len(expected) + len(store2.get_outcomes())
    ):
        return CheckResult("golden_pipeline", False, "re-processing produced a duplicate signal")
    return CheckResult("golden_pipeline", True, f"{len(expected)} signals match; idempotent")


def check_risk_chain(_: Path | None) -> CheckResult:
    ts = datetime(2024, 1, 2, 9, 0, tzinfo=UTC)

    def make(rr: float) -> Signal:
        return Signal(
            timestamp=ts,
            symbol="EUR_USD",
            market="forex",
            timeframe="15m",
            strategy="selftest",
            strategy_version="0",
            side=Side.BUY,
            entry=1.1,
            stop_loss=1.0,
            take_profit=1.1 + 0.1 * rr,
            reason="selftest",
        )

    chain = RiskChain([MinRiskReward(1.5)])
    if chain.check(make(1.0), PortfolioState()).approved:
        return CheckResult("risk_chain", False, "approved a signal with R:R 1.0")
    if not chain.check(make(2.0), PortfolioState()).approved:
        return CheckResult("risk_chain", False, "rejected a signal with R:R 2.0")
    return CheckResult("risk_chain", True, "bad rejected, good approved")


def check_kill_switch(_: Path | None) -> CheckResult:
    switch = KillSwitch()
    switch.engage("selftest")
    deps, clock, provider, store, notifier = _golden_deps(RiskChain(), kill_switch=switch)
    result = run_replay(deps, clock, provider, GOLDEN_SYMBOL, GOLDEN_TIMEFRAME)
    if result.signals or notifier.messages:
        return CheckResult("kill_switch", False, "signals were produced while engaged")
    return CheckResult("kill_switch", True, "engaged switch blocks all signals")


def check_notifier_format(_: Path | None) -> CheckResult:
    deps, clock, provider, store, notifier = _golden_deps(RiskChain())
    result = run_replay(deps, clock, provider, GOLDEN_SYMBOL, GOLDEN_TIMEFRAME)
    if not result.signals:
        return CheckResult("notifier_format", False, "no signal to format")
    text = format_signal(result.signals[0], SignalContext(now=clock.now()))
    ok = all(token in text for token in ("BUY", "EUR_USD", "Entry", "SL", "TP"))
    return CheckResult("notifier_format", ok, "" if ok else "message missing fields")


def check_calendar(_: Path | None) -> CheckResult:
    calendar = FxCalendar()
    cases = [
        (datetime(2024, 1, 5, 21, 59, tzinfo=UTC), True),  # winter Friday, before 17:00 EST
        (datetime(2024, 1, 5, 22, 0, tzinfo=UTC), False),
        (datetime(2024, 7, 7, 23, 59, tzinfo=UTC), False),  # summer Sunday, before 20:00 EDT open
        (datetime(2024, 7, 8, 0, 0, tzinfo=UTC), True),  # exactly at the 20:00 EDT open
    ]
    for moment, expected in cases:
        if calendar.is_market_open(moment) is not expected:
            return CheckResult("calendar", False, f"market open wrong at {moment}")
    if not calendar.in_rollover_window(datetime(2024, 7, 2, 21, 0, tzinfo=UTC)):
        return CheckResult("calendar", False, "rollover window missed 17:00 New York")
    if "london" not in calendar.active_sessions(datetime(2024, 7, 2, 7, 0, tzinfo=UTC)):
        return CheckResult("calendar", False, "London session start ignores daylight saving")
    index = pd.date_range("2024-03-08", periods=400, freq="37min", tz="UTC")
    scalar = [calendar.is_market_open(t.to_pydatetime()) for t in index]
    if list(calendar.open_mask(index)) != scalar:
        return CheckResult("calendar", False, "vectorized and scalar calendars disagree")
    # the weekend break inside a 500-bar window must be explained, not flagged
    friday = pd.date_range("2024-01-05 20:00", "2024-01-05 21:45", freq="15min", tz="UTC")
    monday = pd.date_range("2024-01-08 01:00", "2024-01-08 02:00", freq="15min", tz="UTC")
    if calendar.unexpected_gaps(pd.DatetimeIndex(friday.append(monday)), "15m"):
        return CheckResult(
            "calendar", False, "weekend break inside a frame wrongly flagged as unexpected"
        )
    return CheckResult("calendar", True, "weekly open/close, rollover, sessions, DST")


def check_indicators(_: Path | None) -> CheckResult:
    values = rsi(pd.Series([1.0, 2.0, 3.0, 2.0, 3.0]), 2).tolist()
    if not (values[2] == 100.0 and values[3] == 50.0 and values[4] == 75.0):
        return CheckResult("indicators", False, f"RSI known answer wrong: {values}")
    smoothed = ema(pd.Series([1.0, 2.0, 3.0, 4.0]), 3)
    if abs(smoothed.iloc[3] - 3.125) > 1e-12:
        return CheckResult("indicators", False, "EMA known answer wrong")
    true_range = atr(
        pd.Series([2.0, 3.0, 4.0]), pd.Series([1.0, 1.0, 2.0]), pd.Series([1.5, 2.5, 3.0]), 2
    )
    if abs(true_range.iloc[2] - 1.75) > 1e-12:
        return CheckResult("indicators", False, "ATR known answer wrong")
    golden = golden_candles()["close"]
    for i in (30, 45):
        if abs(rsi(golden.iloc[:i], 14).iloc[-1] - rsi(golden, 14).iloc[i - 1]) > 1e-9:
            return CheckResult("indicators", False, "indicator looks into the future")
    return CheckResult("indicators", True, "known answers match; indicators are causal")


def check_sqlite(_: Path | None) -> CheckResult:
    store = SQLiteStore(":memory:")
    signal = Signal(
        timestamp=datetime(2024, 1, 2, 9, 0, tzinfo=UTC),
        symbol="EUR_USD",
        market="forex",
        timeframe="15m",
        strategy="selftest",
        strategy_version="0",
        side=Side.BUY,
        entry=1.1,
        stop_loss=1.09,
        take_profit=1.12,
        reason="selftest",
    )
    store.save_signal(signal)
    if list(store.get_open_signals()) != [signal]:
        return CheckResult("sqlite", False, "signal did not round-trip")
    store.save_outcome(Outcome(signal.id, signal.timestamp, SignalStatus.TP_HIT, 2.0, 1))
    if list(store.get_open_signals()) or len(store.get_outcomes()) != 1:
        return CheckResult("sqlite", False, "outcome did not close the signal")
    if not store.integrity_ok():
        return CheckResult("sqlite", False, "integrity check failed")
    store.close()
    return CheckResult("sqlite", True, "round trip and integrity ok")


def check_outcome_tracker(_: Path | None) -> CheckResult:
    start = datetime(2024, 1, 2, 9, 0, tzinfo=UTC)
    signal = Signal(
        timestamp=start,
        symbol="EUR_USD",
        market="forex",
        timeframe="15m",
        strategy="selftest",
        strategy_version="0",
        side=Side.BUY,
        entry=1.1,
        stop_loss=1.099,
        take_profit=1.102,
        reason="selftest",
    )
    index = pd.date_range(start, periods=1, freq="15min", tz="UTC")

    def candle(high: float, low: float) -> pd.DataFrame:
        return pd.DataFrame(
            {"high": [high], "low": [low], "close": [1.1], "open": [1.1]}, index=index
        )

    both = resolve_signal(signal, candle(1.103, 1.098))
    if both is None or both.result is not SignalStatus.SL_HIT or abs(both.r_multiple + 1) > 1e-9:
        return CheckResult("outcome_tracker", False, "stop must win when both levels are touched")
    win = resolve_signal(signal, candle(1.1025, 1.0995))
    if win is None or win.result is not SignalStatus.TP_HIT or abs(win.r_multiple - 2) > 1e-9:
        return CheckResult("outcome_tracker", False, "take-profit result wrong")
    return CheckResult("outcome_tracker", True, "stop-first rule and R multiples correct")


def check_learning(_: Path | None) -> CheckResult:
    """The learning layer's statistics and safeguards give known answers on tiny inputs."""
    import tempfile
    from datetime import timedelta

    import numpy as np

    start = datetime(2024, 1, 2, tzinfo=UTC)
    with tempfile.TemporaryDirectory() as tmp:
        overrides = OverrideStore(Path(tmp) / "o.json")
        losing = [
            Record(
                "s",
                "EUR_USD",
                "london",
                "BUY",
                -0.5 + (1.0 if i % 2 else -1.0),
                start + timedelta(hours=i),
                start + timedelta(hours=i, minutes=30),
            )
            for i in range(120)
        ]
        recs = analyze(losing, overrides, min_trades=100)
        if [r.action for r in recs] != ["demote"]:
            return CheckResult(
                "learning", False, f"analytics did not demote a losing strategy: {recs}"
            )
        if analyze(losing[:60], overrides, min_trades=100):
            return CheckResult("learning", False, "analytics acted on too few trades")
        proposals = ProposalStore(Path(tmp) / "p")
        proposal = proposals.create("params", "s", {"params": {"x": 1}}, [], "selftest", start)
        if overrides.get_params("s"):
            return CheckResult("learning", False, "a proposal changed the overrides unapproved")
        approve(proposal.id, proposals, overrides)
        if overrides.get_params("s") != {"x": 1}:
            return CheckResult("learning", False, "approval did not apply the proposal")
    edge = [0.3 + (1.0 if i % 2 else -1.0) for i in range(200)]
    many = [0.05 * i for i in range(-20, 21)]
    if not deflated_sharpe_ratio(edge, [0.3]) > deflated_sharpe_ratio(edge, many):
        return CheckResult("learning", False, "deflated Sharpe ignores the number of trials")
    if auc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) != 1.0:
        return CheckResult("learning", False, "AUC known answer wrong")
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 2))
    y = (x[:, 0] > 0).astype(float)
    model = LogisticModel.fit(x, y, names=("a", "b"))
    if not model.weights[0] > 0.5 > abs(model.weights[1]):
        return CheckResult("learning", False, "logistic model did not learn the true feature")
    return CheckResult("learning", True, "analytics, approval gate, DSR, AUC and model are sane")


def check_data_parsers(_: Path | None) -> CheckResult:
    """The real-time source parsers handle the documented response formats."""
    td = parse_time_series(
        '{"status": "ok", "values": ['
        '{"datetime": "2024-01-02 08:15:00", "open": "1.1", "high": "1.3",'
        ' "low": "1.0", "close": "1.2"},'
        '{"datetime": "2024-01-02 08:00:00", "open": "1.0", "high": "1.2",'
        ' "low": "0.9", "close": "1.1"}]}'
    )
    if len(td) != 2 or not td.index.is_monotonic_increasing or td["close"].iloc[0] != 1.1:
        return CheckResult("data_parsers", False, "Twelve Data sample parsed wrongly")
    yh = parse_chart(
        '{"chart": {"error": null, "result": [{"timestamp": [1704182400, 1704183300, 1704184200],'
        '"indicators": {"quote": [{"open": [1.0, null, 1.2], "high": [1.1, null, 1.3],'
        '"low": [0.9, null, 1.1], "close": [1.05, null, 1.25], "volume": [0, null, 0]}]}}]}}'
    )
    if len(yh) != 2 or yh.index[0] != pd.Timestamp("2024-01-02 08:00", tz="UTC"):
        return CheckResult(
            "data_parsers", False, "Yahoo sample parsed wrongly (null rows must drop)"
        )
    try:
        parse_time_series('{"code": 429, "message": "limit", "status": "error"}')
    except Exception:
        return CheckResult(
            "data_parsers", True, "Twelve Data and Yahoo formats parse; errors detected"
        )
    return CheckResult("data_parsers", False, "API error response was not detected")


CHECKS: list[Callable[[Path | None], CheckResult]] = [
    check_config,
    check_clock,
    check_validator,
    check_golden_pipeline,
    check_risk_chain,
    check_kill_switch,
    check_notifier_format,
    check_calendar,
    check_indicators,
    check_sqlite,
    check_outcome_tracker,
    check_learning,
    check_data_parsers,
]


def run_selftest(config_dir: Path | None = None) -> SelfTestReport:
    report = SelfTestReport()
    for check in CHECKS:
        try:
            report.results.append(check(config_dir))
        except Exception as exc:  # a crashing check is a failed check
            name = check.__name__.removeprefix("check_")
            report.results.append(CheckResult(name, False, f"crashed: {type(exc).__name__}: {exc}"))
    return report
