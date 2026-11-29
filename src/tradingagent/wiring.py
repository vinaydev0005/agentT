"""Builds a live `Deps` from validated configuration and environment variables."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

from tradingagent.adapters.clock import SystemClock
from tradingagent.adapters.config.env_loader import load_env, mask_secrets
from tradingagent.adapters.data.caching import CachingProvider
from tradingagent.adapters.data.fallback import FallbackProvider
from tradingagent.adapters.data.oanda_provider import OandaProvider
from tradingagent.adapters.data.ratelimit import RequestBudget, budgeted_get
from tradingagent.adapters.data.spread import AssumedSpreadProvider
from tradingagent.adapters.data.twelvedata_provider import TwelveDataProvider
from tradingagent.adapters.data.yahoo_provider import YahooProvider
from tradingagent.adapters.http import HttpGet, HttpPost, default_get, default_post
from tradingagent.adapters.notify.console import ConsoleNotifier
from tradingagent.adapters.notify.telegram import TelegramNotifier
from tradingagent.adapters.notify.telegram_commands import TelegramCommands
from tradingagent.adapters.storage.candle_archive import CandleArchive
from tradingagent.adapters.storage.sqlite_store import SQLiteStore
from tradingagent.config.schemas import AppConfig, MarketConfig, Mode
from tradingagent.domain.errors import ConfigError
from tradingagent.engine.commands import CommandHandler
from tradingagent.engine.scheduler import CandleScheduler
from tradingagent.filters.chain import FilterChain
from tradingagent.filters.fx_filters import (
    HolidayFilter,
    NewsFilter,
    RolloverFilter,
    load_news_blackouts,
)
from tradingagent.fx.calendar import FxCalendar
from tradingagent.guards.kill_switch import KillSwitch
from tradingagent.learning.overrides import OverrideStore
from tradingagent.learning.predictor import ModelManager
from tradingagent.learning.proposals import ProposalStore
from tradingagent.learning.registry import ModelRegistry
from tradingagent.pipeline.orchestrator import ActiveStrategy, Deps
from tradingagent.pipeline.predictors import PredictorChain
from tradingagent.ports import Clock, DataProvider, Notifier, Store
from tradingagent.risk.chain import RiskChain
from tradingagent.risk.rules import (
    ConsecutiveLossPause,
    DailyLossLimit,
    MaxOpenSignals,
    MinRiskReward,
)
from tradingagent.strategies import create_strategy


@dataclass(frozen=True, slots=True)
class LiveSetup:
    deps: Deps
    scheduler: CandleScheduler
    heartbeat_url: str | None
    refresh: Callable[[], None]  # reload learning overrides, answer Telegram commands
    overrides: OverrideStore
    proposals: ProposalStore
    registry: ModelRegistry
    commands: CommandHandler


def build_risk_chain(config: AppConfig) -> RiskChain:
    r = config.risk
    return RiskChain(
        [
            MinRiskReward(r.min_risk_reward),
            MaxOpenSignals(r.max_open_signals),
            DailyLossLimit(r.daily_loss_limit_r),
            ConsecutiveLossPause(r.consecutive_loss_pause),
        ]
    )


def build_strategies(
    config: AppConfig, overrides: OverrideStore | None = None
) -> list[ActiveStrategy]:
    """Strategies from config; parameters approved by the learning layer take precedence."""
    active: list[ActiveStrategy] = []
    for name, cfg in config.strategies.items():
        if not cfg.enabled or cfg.mode == "off":
            continue
        params = {**cfg.params, **(overrides.get_params(name) if overrides else {})}
        try:
            strategy = create_strategy(name, version=cfg.version, sessions=cfg.sessions, **params)
        except (KeyError, TypeError, ValueError) as exc:
            raise ConfigError(f"strategy {name!r} could not be created: {exc}") from exc
        active.append(ActiveStrategy(strategy, mode=cfg.mode))
    return active


KNOWN_SOURCES = ("oanda", "twelvedata", "yahoo")


def build_single_source(
    name: str,
    market: MarketConfig,
    env: Mapping[str, str],
    clock: Clock,
    *,
    http_get: HttpGet = default_get,
    state_dir: Path | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> DataProvider:
    """One real-time data source, with the pacing its free tier needs."""
    if name == "oanda":
        key = env.get("OANDA_API_KEY", "")
        if not key:
            raise ConfigError("OANDA_API_KEY is not set")
        return OandaProvider(key, clock, get=http_get)  # real bid/ask
    if name == "twelvedata":
        key = env.get("TWELVEDATA_API_KEY", "")
        if not key:
            raise ConfigError("TWELVEDATA_API_KEY is not set (free key: twelvedata.com/register)")
        budget = RequestBudget(
            7,
            700,
            clock,
            sleep=sleep,  # free plan: 8/min and 800/day, with a safety margin
            state_path=state_dir / "twelvedata_budget.json" if state_dir else None,
        )
        return AssumedSpreadProvider(
            TwelveDataProvider(key, clock, get=budgeted_get(http_get, budget)),
            market.assumed_spread_pips,
        )
    if name == "yahoo":
        budget = RequestBudget(30, None, clock, sleep=sleep)  # be polite to an unofficial endpoint
        return AssumedSpreadProvider(
            YahooProvider(clock, get=budgeted_get(http_get, budget), symbol_map=market.symbol_map),
            market.assumed_spread_pips,
        )
    raise ConfigError(
        f"provider {name!r} cannot run live; choose one of {', '.join(KNOWN_SOURCES)}"
    )


def build_data_provider(
    market: MarketConfig,
    env: Mapping[str, str],
    clock: Clock,
    *,
    calendar: FxCalendar | None = None,
    http_get: HttpGet = default_get,
    state_dir: Path | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> DataProvider:
    """Primary source + fallbacks (skipped when stale or failing) + a cache that saves requests."""
    names = [market.provider, *market.fallback_providers]
    if len(set(names)) != len(names):
        raise ConfigError("a data provider is listed twice (provider / fallback_providers)")
    sources = [
        (
            n,
            build_single_source(
                n, market, env, clock, http_get=http_get, state_dir=state_dir, sleep=sleep
            ),
        )
        for n in names
    ]
    inner: DataProvider = (
        sources[0][1] if len(sources) == 1 else FallbackProvider(sources, clock, calendar)
    )
    return CachingProvider(inner, clock)


def build_live(
    config: AppConfig,
    config_dir: Path,
    env: Mapping[str, str],
    *,
    db_path: Path | str = "data/agent.db",
    clock: Clock | None = None,
    data: DataProvider | None = None,
    store: Store | None = None,
    notifier: Notifier | None = None,
    http_get: HttpGet = default_get,
    http_post: HttpPost = default_post,
) -> LiveSetup:
    if config.settings.mode is not Mode.SIGNAL_ONLY:
        raise ConfigError(
            f"mode {config.settings.mode.value!r} is not available yet: order execution arrives "
            "in Phase 9. Use mode: signal_only."
        )
    market = config.symbols.forex
    if not market.enabled:
        raise ConfigError("forex is not enabled in symbols.yaml")
    clock = clock or SystemClock()

    env = load_env(config_dir)
    logger.info("Environment loaded with keys: %s", list(env.keys()))

    data_dir = Path(db_path).parent
    before, after = -market.rollover_blackout_minutes[0], market.rollover_blackout_minutes[1]
    calendar = FxCalendar(rollover_before_minutes=before, rollover_after_minutes=after)
    if data is None:
        data = build_data_provider(
            market, env, clock, calendar=calendar, http_get=http_get, state_dir=data_dir
        )

    if notifier is None:
        token, chat = env.get("TELEGRAM_BOT_TOKEN", ""), env.get("TELEGRAM_CHAT_ID", "")
        notifier = (
            TelegramNotifier(token, chat, env.get("TELEGRAM_ADMIN_CHAT_ID") or None, post=http_post)
            if token and chat
            else ConsoleNotifier()
        )

    overrides = OverrideStore(data_dir / "overrides.json")
    proposals = ProposalStore(data_dir / "proposals")
    registry = ModelRegistry(data_dir / "models")
    models = ModelManager(overrides, registry)

    strategies = build_strategies(config, overrides)
    if not strategies:
        raise ConfigError("no strategy is enabled (set enabled: true and mode: shadow|live)")

    filters = FilterChain(
        [
            RolloverFilter(calendar),
            HolidayFilter(calendar),
            NewsFilter(load_news_blackouts(config_dir / "news_blackout.csv")),
        ]
    )
    kill_flag = data_dir / "KILL_SWITCH"
    deps = Deps(
        data=data,
        clock=clock,
        store=store or SQLiteStore(db_path),
        notify=notifier,
        strategies=strategies,
        risk=build_risk_chain(config),
        kill_switch=KillSwitch(flag_file=kill_flag),
        filters=filters,
        calendar=calendar,
        max_gap_bars=market.max_bar_lag_bars,
        overrides=overrides,
        archive=CandleArchive(data_dir / "candles"),
        predictors=PredictorChain(models.predictors),
    )
    handler = CommandHandler(deps.store, overrides, proposals, kill_flag, clock)
    token, chat = env.get("TELEGRAM_BOT_TOKEN", ""), env.get("TELEGRAM_CHAT_ID", "")
    listener = (
        TelegramCommands(
            token,
            chat,
            handler.handle,
            clock,
            get=http_get,
            post=http_post,
            offset_path=data_dir / "telegram_offset.txt",
        )
        if token and chat
        else None
    )
    seen = {"version": overrides.version}

    def refresh() -> None:
        if overrides.version != seen["version"]:
            seen["version"] = overrides.version
            try:
                deps.strategies[:] = build_strategies(config, overrides)
            except ConfigError as exc:  # keep trading with the previous, working strategies
                notifier.send_admin(f"Approved parameters rejected, keeping old ones: {exc}")
        if listener is not None:
            listener.poll()

    scheduler = CandleScheduler(market.symbols, market.timeframes)
    return LiveSetup(
        deps,
        scheduler,
        env.get("HEALTHCHECK_URL") or None,
        refresh,
        overrides,
        proposals,
        registry,
        handler,
    )
