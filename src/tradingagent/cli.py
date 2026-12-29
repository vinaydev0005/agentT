"""Command line entry point: `tradingagent selftest` and `tradingagent demo`."""

from __future__ import annotations

import argparse
import logging
import re
from datetime import UTC, datetime
from pathlib import Path

from tradingagent.adapters.clock import FakeClock
from tradingagent.adapters.data.replay_provider import ReplayProvider
from tradingagent.adapters.http import default_get
from tradingagent.adapters.notify.console import ConsoleNotifier
from tradingagent.adapters.storage.memory_store import InMemoryStore
from tradingagent.backtest.runner import run_replay
from tradingagent.config.schemas import AppConfig
from tradingagent.domain.errors import ConfigError, DataUnavailableError
from tradingagent.guards.kill_switch import KillSwitch
from tradingagent.pipeline.orchestrator import ActiveStrategy, Deps
from tradingagent.risk.chain import RiskChain
from tradingagent.risk.rules import MinRiskReward
from tradingagent.selftest.golden import GOLDEN_SYMBOL, GOLDEN_TIMEFRAME, golden_candles
from tradingagent.selftest.runner import run_selftest
from tradingagent.strategies import create_strategy

logger = logging.getLogger(__name__)

_http_get = default_get  # tests replace this to avoid the network


def _cmd_selftest(args: argparse.Namespace) -> int:
    report = run_selftest(Path(args.config_dir) if args.config_dir else None)
    print(report.summary())
    return 1 if report.has_critical_failure() else 0


def _cmd_demo(_: argparse.Namespace) -> int:
    """Run the whole pipeline on built-in synthetic data with the pipeline-test strategy."""
    candles = golden_candles()
    clock = FakeClock(candles.index[0].to_pydatetime())
    provider = ReplayProvider({(GOLDEN_SYMBOL, GOLDEN_TIMEFRAME): candles}, clock)
    deps = Deps(
        data=provider,
        clock=clock,
        store=InMemoryStore(),
        notify=ConsoleNotifier(),
        strategies=[ActiveStrategy(create_strategy("dummy_bullish"), mode="live")],
        risk=RiskChain([MinRiskReward(1.5)]),
        kill_switch=KillSwitch(),
        account_equity=100000.0,  # High equity for demo to avoid position sizing limits
        account_currency="USD",
        risk_per_trade_pct=0.5,
    )
    result = run_replay(deps, clock, provider, GOLDEN_SYMBOL, GOLDEN_TIMEFRAME)
    print(f"Processed {result.candles_processed} candles, {len(result.signals)} signals.")
    return 0


def _cmd_backtest(args: argparse.Namespace) -> int:
    """Replay history through the real pipeline. Uses synthetic data unless --csv is given."""
    from datetime import UTC, datetime

    from tradingagent.adapters.data.history import load_history
    from tradingagent.adapters.data.synthetic import generate_m1
    from tradingagent.backtest.engine import prepare_frames, run_backtest
    from tradingagent.backtest.reports import format_report
    from tradingagent.config.loader import load_config
    from tradingagent.fx.pips import default_spec
    from tradingagent.pipeline.orchestrator import ActiveStrategy
    from tradingagent.wiring import build_risk_chain

    config = load_config(Path(args.config_dir))
    cfg = config.strategies.get(args.strategy)
    params = cfg.params if cfg else {}
    try:
        strategy = create_strategy(args.strategy, **params)
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigError(f"cannot create strategy {args.strategy!r}: {exc}") from exc
    spec = default_spec(args.symbol)
    if args.csv:
        m1 = load_history(args.csv, args.format)
    else:
        m1 = generate_m1(
            spec, start=datetime(2024, 1, 1, tzinfo=UTC), days=args.synthetic_days, seed=args.seed
        )
        print(f"Using SYNTHETIC data ({args.synthetic_days} days, seed {args.seed}): demo only.")
    htf = getattr(strategy, "higher_timeframe", None)
    frames = prepare_frames(m1, args.symbol, args.timeframe, htf, args.spread_pips)
    report = run_backtest(
        frames,
        args.symbol,
        args.timeframe,
        [ActiveStrategy(strategy, mode="shadow")],
        build_risk_chain(config),
        slippage=args.slippage_pips * spec.pip_size,
    )
    print(format_report(report))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    """Run the live signal loop (needs a data provider; Telegram optional)."""
    import time

    from tradingagent.adapters.config.env_loader import load_env
    from tradingagent.adapters.heartbeat import Heartbeat
    from tradingagent.adapters.logging.setup import setup_logging
    from tradingagent.config.loader import load_config
    from tradingagent.engine.scheduler import run_loop, run_once, run_shutdown
    from tradingagent.wiring import build_live

    config_dir = Path(args.config_dir)
    config = load_config(config_dir)
    if config.settings.selftest_on_start:
        report = run_selftest(config_dir)
        print(report.summary())
        if report.has_critical_failure():
            print("Refusing to start: self-test failed.")
            return 1
    try:
        env = load_env(config_dir)
        setup_logging(env=env)
        setup = build_live(config, config_dir, env, db_path=args.db)
    except ConfigError as exc:
        print(f"Configuration problem: {exc}")
        return 2
    # Spec §4.1 step 2: seed the archive before trading (idempotent and best-effort;
    # a failure must never stop the worker).
    try:
        _seed_archive_on_run(config, setup.deps, args.db, config_dir)
    except Exception as exc:  # pragma: no cover - defensive; the seed is best-effort
        logger.exception("archive seed failed")
        try:
            setup.deps.notify.send_admin(f"Archive seed failed: {exc}")
        except Exception:  # notifier problems must not stop the worker either
            logger.exception("admin notification failed")
    if args.once:
        setup.refresh()  # answer pending Telegram commands (e.g. /approve) first
        signals = run_once(setup.deps, setup.scheduler)
        run_shutdown(setup.deps, setup.deps.clock.now())
        print(f"Processed due candles; {len(signals)} new signal(s).")
        return 0
    print("Running. Press Ctrl+C to stop.")
    try:
        run_loop(
            setup.deps,
            setup.scheduler,
            clock=setup.deps.clock,
            sleep=time.sleep,
            heartbeat=Heartbeat(setup.heartbeat_url),
            refresh=setup.refresh,
            max_minutes=args.max_minutes,
        )
    except KeyboardInterrupt:
        print("Stopped.")
    return 0


def _seed_archive_on_run(config: AppConfig, deps: Deps, db_path: str, config_dir: Path) -> None:
    """Spec §4.1 step 2: seed the archive for every configured symbol before trading.

    Runs on every `tradingagent run`; idempotent and cheap once the archive is long enough.
    """
    from tradingagent.adapters.data.seed import seed_archive
    from tradingagent.learning.config import load_learning_config

    data_dir = Path(db_path).parent
    min_days = load_learning_config(config_dir).min_archive_days
    if deps.archive is None:
        print("seed: no archive configured, skipping")
        return
    summaries = seed_archive(
        list(config.symbols.forex.symbols),
        deps.archive,
        data_dir,
        min_days,
        deps.clock.now(),
        get=_http_get,
        symbol_map=config.symbols.forex.symbol_map,
    )
    for line in summaries:
        print(line)


def _cmd_seed(args: argparse.Namespace) -> int:
    """Seed and merge the candle archive (spec §5.4)."""
    from tradingagent.adapters.data.seed import seed_archive
    from tradingagent.adapters.storage.candle_archive import CandleArchive
    from tradingagent.config.loader import load_config

    config_dir = Path(args.config_dir)
    data_dir = Path(args.db).parent
    config = load_config(config_dir)
    archive = CandleArchive(data_dir / "candles")
    summaries = seed_archive(
        list(config.symbols.forex.symbols),
        archive,
        data_dir,
        int(args.min_days),
        datetime.now(UTC),
        get=_http_get,
        symbol_map=config.symbols.forex.symbol_map,
    )
    for line in summaries:
        print(line)
    return 0


def _cmd_verify_staging(args: argparse.Namespace) -> int:
    """Verify staged deep-history files with the real loader, one line per pair.

    Full-pipeline gate (Finding 1): a pair that fails verification is skipped
    for seeding and listed with its reason. Exits 0 when at least one pair
    passes; exits 1 when none pass so the workflow fails before seeding or
    learning instead of crashing with a traceback.
    """
    from tradingagent.adapters.data.seed import verify_staging
    from tradingagent.config.loader import load_config

    config = load_config(Path(args.config_dir))
    data_dir = Path(args.db).parent
    checks = verify_staging(list(config.symbols.forex.symbols), data_dir)
    passed = 0
    for check in checks:
        mark = "OK  " if check.ok else "FAIL"
        print(f"{mark} {check.symbol}: {check.reason} ({check.bars} bars)")
        if check.ok:
            passed += 1
    total = len(checks)
    print(f"{passed}/{total} pairs have valid staging data.")
    if passed == 0:
        print(
            "VERIFY FAILED - no pair has usable staged history; "
            "not seeding or learning. Check the download step output above."
        )
        return 1
    return 0


def _cmd_download_history(args: argparse.Namespace) -> int:
    """Download deep Dukascopy history (M1 -> 15m staging) and persist the basis offset."""
    from tradingagent.adapters.data.seed import download_history
    from tradingagent.config.loader import load_config

    config_dir = Path(args.config_dir)
    data_dir = Path(args.db).parent
    config = load_config(config_dir)
    try:
        result = download_history(
            args.symbol,
            int(args.days),
            datetime.now(UTC),
            data_dir,
            get=_http_get,
            symbol_map=config.symbols.forex.symbol_map,
            max_minutes=args.max_minutes,
        )
    except ValueError as exc:
        # A mistyped symbol is an input error, not a crash: the symbol arrives from a
        # free-text workflow input, so say what is wrong instead of printing a traceback.
        print(f"Error: {exc}")
        return 2
    print(result)
    # Deep history is best-effort: Dukascopy is never a blocker (see
    # seed.py download_history). A staging file is always written when Yahoo
    # returns data, so the downstream seeder never sees "no staging file".
    # Fail the job only when nothing was staged at all (a true total failure);
    # otherwise keep the BLOCKED/incomplete line visible for operators and
    # let the resume artifact / next run continue from where it stopped.
    if not result.complete and not result.staging_written:
        print("INCOMPLETE - no data staged; re-run the bootstrap to continue from where it stopped")
        return 1
    return 0


def _live_source(args: argparse.Namespace):  # type: ignore[no-untyped-def]
    """(config, calendar, provider, clock, symbol, entry timeframe) for datacheck/analyze."""
    import os

    from tradingagent.adapters.clock import SystemClock
    from tradingagent.config.loader import load_config
    from tradingagent.fx.calendar import FxCalendar
    from tradingagent.wiring import build_data_provider, build_single_source

    config = load_config(Path(args.config_dir))
    market = config.symbols.forex
    clock = SystemClock()
    before, after = -market.rollover_blackout_minutes[0], market.rollover_blackout_minutes[1]
    calendar = FxCalendar(rollover_before_minutes=before, rollover_after_minutes=after)
    state_dir = Path(args.db).parent
    if args.provider:
        provider = build_single_source(
            args.provider, market, os.environ, clock, http_get=_http_get, state_dir=state_dir
        )
    else:
        provider = build_data_provider(
            market, os.environ, clock, calendar=calendar, http_get=_http_get, state_dir=state_dir
        )
    return config, calendar, provider, clock, args.symbol or market.symbols[0], market.timeframes[0]


def _cmd_datacheck(args: argparse.Namespace) -> int:
    """Test the real-time data source: fetch live candles and validate them."""
    from tradingagent.engine.analysis import analyze_symbol

    config, calendar, provider, clock, symbol, entry_tf = _live_source(args)
    result = analyze_symbol(provider, clock, calendar, [], symbol, entry_tf)
    print(result.text)
    # also exercise the higher timeframe the strategies need
    higher = analyze_symbol(provider, clock, calendar, [], symbol, "1h")
    print("\n" + higher.text)
    ok = result.ok and higher.ok
    print("\nDATA SOURCE OK" if ok else "\nDATA SOURCE HAS PROBLEMS (see above)")
    return 0 if ok else 1


def _cmd_analyze(args: argparse.Namespace) -> int:
    """Read the live market now and show what each strategy sees (nothing is stored or sent)."""
    from tradingagent.engine.analysis import analyze_symbol
    from tradingagent.pipeline.orchestrator import ActiveStrategy
    from tradingagent.wiring import build_strategies

    config, calendar, provider, clock, symbol, entry_tf = _live_source(args)
    strategies = build_strategies(config)
    if not strategies:  # nothing enabled yet: show every configured strategy for information
        for name, cfg in config.strategies.items():
            enabled = cfg.model_copy(update={"enabled": True, "mode": "shadow"})
            config.strategies[name] = enabled
        strategies = build_strategies(config)
    print(
        analyze_symbol(
            provider,
            clock,
            calendar,
            [ActiveStrategy(a.strategy, "shadow") for a in strategies],
            symbol,
            entry_tf,
        ).text
    )
    return 0


def _learning_setup(args: argparse.Namespace):  # type: ignore[no-untyped-def]
    import os
    from datetime import UTC, datetime

    from tradingagent.adapters.notify.telegram import TelegramNotifier
    from tradingagent.adapters.storage.candle_archive import CandleArchive
    from tradingagent.adapters.storage.sqlite_store import SQLiteStore
    from tradingagent.config.loader import load_config
    from tradingagent.learning.config import load_learning_config
    from tradingagent.learning.jobs import LearningContext
    from tradingagent.learning.overrides import OverrideStore
    from tradingagent.learning.proposals import ProposalStore
    from tradingagent.learning.registry import ModelRegistry

    config_dir = Path(args.config_dir)
    data_dir = Path(args.db).parent
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN", ""), os.environ.get("TELEGRAM_CHAT_ID", "")
    notifier = (
        TelegramNotifier(token, chat, os.environ.get("TELEGRAM_ADMIN_CHAT_ID") or None)
        if token and chat and not getattr(args, "no_notify", False)
        else ConsoleNotifier()
    )
    return LearningContext(
        config=load_config(config_dir),
        learning=load_learning_config(config_dir),
        store=SQLiteStore(args.db),
        overrides=OverrideStore(data_dir / "overrides.json"),
        proposals=ProposalStore(data_dir / "proposals"),
        registry=ModelRegistry(data_dir / "models"),
        notifier=notifier,
        now=datetime.now(UTC),
        config_dir=config_dir,
        archive=CandleArchive(data_dir / "candles"),
        log_path=data_dir / "learning_log.jsonl",
    )


def _cmd_learn(args: argparse.Namespace) -> int:
    """Run the learning cycle: analytics, health checks, tuning, ML training (see docs)."""
    from tradingagent.adapters.config.env_loader import load_env
    from tradingagent.adapters.logging.setup import setup_logging
    from tradingagent.learning.jobs import run_learning_cycle

    config_dir = Path(args.config_dir)
    env = load_env(config_dir)
    setup_logging(env=env)

    ctx = _learning_setup(args)
    if not ctx.learning.enabled:
        print("Learning is disabled in config/learning.yaml (enabled: false).")
        return 0
    report = run_learning_cycle(ctx, skip_tuning=args.skip_tuning, skip_ml=args.skip_ml)
    print(report.text())
    return 0


def _control(args: argparse.Namespace, command: str, extra: list[str]) -> int:
    from tradingagent.adapters.clock import SystemClock
    from tradingagent.engine.commands import CommandHandler

    ctx = _learning_setup(args)
    handler = CommandHandler(
        ctx.store,
        ctx.overrides,
        ctx.proposals,
        Path(args.db).parent / "KILL_SWITCH",
        SystemClock(),
        configured_modes={name: cfg.mode for name, cfg in ctx.config.strategies.items()},
    )
    print(handler.handle(command, extra))
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    return _control(args, "status", [])


def _cmd_proposals(args: argparse.Namespace) -> int:
    ctx = _learning_setup(args)
    items = ctx.proposals.items(None if args.all else "pending")
    if not items:
        print("No proposals." if args.all else "No proposals waiting.")
    for p in items:
        print(f"{p.id} [{p.kind}] {p.status}: {p.summary}")
        for e in p.evidence:
            mark = "ok  " if e.get("passed") else "FAIL"
            print(
                f"    {mark} {e.get('name')}: {e.get('value'):.3f} (needs {e.get('threshold'):.3f})"
            )
    return 0


def _cmd_probe_sources(args: argparse.Namespace) -> int:
    """Manual diagnostic (Phase 0): measure what the candidate deep-history
    sources actually return from this network. Prints a report and saves it
    next to the database (data/probe-sources.txt) so the workflow artifact
    carries it. A failing source is a measurement, not a command failure, so
    the exit code stays 0 unless configuration itself cannot load."""
    import os

    from tradingagent.adapters.data.source_probe import (
        PROBE_FX_SYMBOLS,
        build_report,
        probe_dukascopy,
        probe_histdata,
        probe_twelvedata,
        probe_yahoo,
    )
    from tradingagent.config.loader import load_config

    config = load_config(Path(args.config_dir))
    configured = list(config.symbols.forex.symbols)
    symbols = [s for s in PROBE_FX_SYMBOLS if s in configured] or configured[:4]
    # Every symbol reaches the probe fetchers and is interpolated into request
    # URLs (Yahoo via fetch_yahoo_window, Dukascopy via _fetch_hour), so accept
    # only the strict symbol shape used everywhere else and drop anything else.
    _symbol_ok = re.compile(r"^[A-Z0-9]+_[A-Z0-9]+$").fullmatch
    symbols = [s for s in symbols if _symbol_ok(s)] or ["EUR_USD"]
    duka_names = [s.replace("_", "") for s in symbols]

    # Bound the Dukascopy sweep so Phase 0 completes inside the workflow's
    # 30-minute timeout (install + other probes + artifact upload need margin).
    # Each failed hour can burn ~70s, so an unbounded sweep easily overruns.
    duka = probe_dukascopy(duka_names, datetime.now(UTC), max_seconds=1200)
    histdata = probe_histdata()
    twelvedata = probe_twelvedata(api_key=os.environ.get("TWELVEDATA_API_KEY", ""))
    yahoo = probe_yahoo(symbol=symbols[0] if symbols else "EUR_USD")
    report = build_report(duka, histdata, twelvedata, yahoo)
    print(report)
    artifact = Path(args.db).parent / "probe-sources.txt"
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_text(report + "\n", encoding="utf-8")
    print(f"probe report saved to {artifact}")
    return 0


def _cmd_approve(args: argparse.Namespace) -> int:
    return _control(args, "approve", [args.id])


def _cmd_reject(args: argparse.Namespace) -> int:
    return _control(args, "reject", [args.id])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tradingagent")
    sub = parser.add_subparsers(dest="command", required=True)

    selftest = sub.add_parser("selftest", help="run the built-in self-test")
    selftest.add_argument("--config-dir", default=None, help="validate this config directory too")
    selftest.set_defaults(func=_cmd_selftest)

    demo = sub.add_parser("demo", help="run the pipeline on synthetic data (no network)")
    demo.set_defaults(func=_cmd_demo)

    backtest = sub.add_parser("backtest", help="replay history through the real pipeline")
    backtest.add_argument("--config-dir", default="config")
    backtest.add_argument("--symbol", default="EUR_USD")
    backtest.add_argument("--timeframe", default="15m")
    backtest.add_argument("--strategy", default="trend_pullback")
    backtest.add_argument("--csv", default=None, help="history file (M1); omit for synthetic data")
    backtest.add_argument(
        "--format", default="generic", choices=["generic", "histdata", "dukascopy"]
    )
    backtest.add_argument("--spread-pips", type=float, default=1.0)
    backtest.add_argument("--slippage-pips", type=float, default=0.0)
    backtest.add_argument("--synthetic-days", type=int, default=60)
    backtest.add_argument("--seed", type=int, default=1)
    backtest.set_defaults(func=_cmd_backtest)

    run = sub.add_parser("run", help="run the live signal loop (signal-only mode)")
    run.add_argument("--config-dir", default="config")
    run.add_argument("--db", default="data/agent.db")
    run.add_argument("--once", action="store_true", help="process due candles once and exit")
    run.add_argument(
        "--max-minutes",
        type=float,
        default=None,
        help="stop after this many minutes and run the shutdown phase",
    )
    run.set_defaults(func=_cmd_run)

    seed = sub.add_parser("seed", help="seed and merge the candle archive")
    seed.add_argument("--config-dir", default="config")
    seed.add_argument("--db", default="data/agent.db")
    seed.add_argument("--min-days", type=int, default=45)
    seed.set_defaults(func=_cmd_seed)

    download = sub.add_parser("download-history", help="download deep 15m history (Dukascopy)")
    download.add_argument("--config-dir", default="config")
    download.add_argument("--db", default="data/agent.db")
    download.add_argument("--symbol", default="EUR_USD")
    download.add_argument("--days", type=int, default=365)
    download.add_argument(
        "--max-minutes",
        type=float,
        default=None,
        help="stop after this many minutes and return what was downloaded",
    )
    download.set_defaults(func=_cmd_download_history)

    def add_common(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--config-dir", default="config")
        parser.add_argument("--db", default="data/agent.db")

    learn = sub.add_parser("learn", help="run the learning cycle (schedule weekly)")
    add_common(learn)
    learn.add_argument("--skip-tuning", action="store_true", help="skip the slow parameter search")
    learn.add_argument("--skip-ml", action="store_true")
    learn.add_argument("--no-notify", action="store_true", help="print only, no Telegram message")
    learn.set_defaults(func=_cmd_learn)

    verify = sub.add_parser(
        "verify-staging",
        help="verify staged deep-history files (one line per pair, exit 1 if none pass)",
    )
    add_common(verify)
    verify.set_defaults(func=_cmd_verify_staging)

    probe = sub.add_parser(
        "probe-sources",
        help="manual diagnostic: measure what candidate deep-history sources return",
    )
    add_common(probe)
    probe.set_defaults(func=_cmd_probe_sources)

    status = sub.add_parser("status", help="show the agent's state")
    add_common(status)
    status.set_defaults(func=_cmd_status)

    proposals = sub.add_parser("proposals", help="list changes waiting for your decision")
    add_common(proposals)
    proposals.add_argument("--all", action="store_true", help="include decided/expired ones")
    proposals.set_defaults(func=_cmd_proposals)

    for name, func in (("approve", _cmd_approve), ("reject", _cmd_reject)):
        decide = sub.add_parser(name, help=f"{name} a proposal by id")
        add_common(decide)
        decide.add_argument("id")
        decide.set_defaults(func=func)

    for name, func, text in (
        ("datacheck", _cmd_datacheck, "test the live data source (fetch + validate candles)"),
        ("analyze", _cmd_analyze, "read the live market now and explain what each strategy sees"),
    ):
        live = sub.add_parser(name, help=text)
        add_common(live)
        live.add_argument("--symbol", default=None, help="default: first symbol in symbols.yaml")
        live.add_argument(
            "--provider",
            default=None,
            choices=["oanda", "twelvedata", "yahoo"],
            help="test ONE source instead of the configured chain",
        )
        live.set_defaults(func=func)

    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ConfigError, DataUnavailableError) as exc:
        print(f"Error: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
