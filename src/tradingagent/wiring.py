"""Builds a live `Deps` from validated configuration and environment variables."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from tradingagent.adapters.clock import SystemClock
from tradingagent.adapters.config.env_loader import load_env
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
from tradingagent.adapters.regime.atr_adx import AtrAdxRegime
from tradingagent.adapters.storage.candle_archive import CandleArchive
from tradingagent.adapters.storage.digest_state import DigestState
from tradingagent.adapters.storage.sqlite_store import SQLiteStore
from tradingagent.adapters.storage.trade_journal import TradeJournal
from tradingagent.config.schemas import AppConfig, MarketConfig, Mode, RiskConfig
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
from tradingagent.learning.online_model import OnlineModelStore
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
    CooldownCandles,
    DailyLossLimit,
    MaxCurrencyExposure,
    MaxOpenSignals,
    MinRiskReward,
)
from tradingagent.risk.rules.volatility_sizing import (
    VolatilityPositionSizer,
    VolatilitySizingRule,
)
from tradingagent.strategies import create_strategy

logger = logging.getLogger(__name__)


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


def _account_equity(risk: RiskConfig, env: Mapping[str, str]) -> float:
    """The account balance the sizes are calculated from.

    The balance lives in a GitHub Secret (`ACCOUNT_EQUITY` by default); the configured
    fallback keeps the agent running before that secret is set.
    """
    raw = env.get(risk.equity_env)
    if raw is None or not raw.strip():
        return risk.equity_fallback
    try:
        equity = float(raw)
    except ValueError as exc:
        raise ConfigError(f"{risk.equity_env} must be a number, got {raw!r}") from exc
    if equity <= 0:
        raise ConfigError(f"{risk.equity_env} must be positive, got {equity}")
    return equity


def build_risk_chain(config: AppConfig) -> RiskChain:
    """The account rules. The ATR-bounded stop is not one of them: it needs market data,
    so it runs before the chain (see `risk/limits.py`)."""
    r = config.risk
    sizer = VolatilityPositionSizer(
        base_risk_pct=r.risk_per_trade_pct,
        min_risk_pct=r.risk_per_trade_pct * 0.5,
        max_risk_pct=r.risk_per_trade_pct * 2.0,
    )
    return RiskChain(
        [
            MinRiskReward(r.min_risk_reward),
            MaxOpenSignals(r.max_open_signals),
            DailyLossLimit(r.daily_loss_limit_r),
            ConsecutiveLossPause(r.consecutive_loss_pause),
            CooldownCandles(r.cooldown_candles),
            MaxCurrencyExposure(r.max_net_currency_exposure_pct),
            VolatilitySizingRule(sizer, max_risk_pct=r.risk_per_trade_pct * 2.0),
        ]
    )


def build_strategies(
    config: AppConfig, overrides: OverrideStore | None = None
) -> list[ActiveStrategy]:
    """Strategies from config; parameters approved by the learning layer take precedence.

    Mode can be overridden by /live command (stored in OverrideStore.modes). A
    /live "live" override enables a strategy even when the config switched it off;
    a "shadow" override never starts a config-off strategy, it only lowers a running
    one. The effective mode runs through OverrideStore.effective_mode so a
    learning-layer demotion lowers it from the start.
    """
    active: list[ActiveStrategy] = []
    for name, cfg in config.strategies.items():
        override_mode = overrides.get_mode_override(name) if overrides else None
        if override_mode == "live":
            # A /live on flips the strategy on even if the config switched it off.
            should_build = True
        elif override_mode == "shadow":
            # Shadow never starts a strategy the config switched off.
            should_build = cfg.enabled and cfg.mode != "off"
        elif override_mode is not None:
            raise ConfigError(
                f"strategy {name!r} has an unknown mode {override_mode!r}: "
                "expected 'live' or 'shadow'"
            )
        else:
            should_build = cfg.enabled and cfg.mode != "off"
        if not should_build:
            continue
        mode: Literal["live", "shadow"]
        if overrides is not None:
            mode = cast("Literal['live', 'shadow']", overrides.effective_mode(name, cfg.mode))
        else:
            mode = "live" if cfg.mode == "live" else "shadow"
        params = {**cfg.params, **(overrides.get_params(name) if overrides else {})}
        try:
            strategy = create_strategy(name, version=cfg.version, sessions=cfg.sessions, **params)
        except (KeyError, TypeError, ValueError) as exc:
            raise ConfigError(f"strategy {name!r} could not be created: {exc}") from exc
        active.append(ActiveStrategy(strategy, mode=mode))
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
            780,
            clock,
            sleep=sleep,  # free plan: 8/min, 800/day; daily=780 for 6 Tier A (120/day each)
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
    """Primary source + fallbacks (skipped when stale or failing) + a cache that saves requests.

    The primary source is required; a fallback that needs a key the account does not have is
    skipped - the optional sources (Twelve Data, OANDA) are upgrades, not requirements.
    """
    names = [market.provider, *market.fallback_providers]
    if len(set(names)) != len(names):
        raise ConfigError("a data provider is listed twice (provider / fallback_providers)")
    sources: list[tuple[str, DataProvider]] = []
    for position, name in enumerate(names):
        try:
            source = build_single_source(
                name, market, env, clock, http_get=http_get, state_dir=state_dir, sleep=sleep
            )
        except ConfigError as exc:
            if position == 0:
                raise  # the primary source is not optional
            logger.warning("Skipping fallback provider %s: %s", name, exc)
            continue
        sources.append((name, source))
    if not sources:
        raise ConfigError("no usable data provider")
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

    # Merge passed env with .env file (passed env takes precedence)
    loaded_env = load_env(config_dir)
    env = {**loaded_env, **env}
    logger.info("Environment loaded (%d variables)", len(env))

    data_dir = Path(db_path).parent
    before, after = -market.rollover_blackout_minutes[0], market.rollover_blackout_minutes[1]
    calendar = FxCalendar(rollover_before_minutes=before, rollover_after_minutes=after)

    overrides = OverrideStore(data_dir / "overrides.json")
    proposals = ProposalStore(data_dir / "proposals")
    registry = ModelRegistry(data_dir / "models")
    models = ModelManager(overrides, registry)

    # Journal and online model: additive learning infrastructure. Both live under data_dir
    # and never interfere with the existing signal flow.
    journal = TradeJournal(data_dir / "trade_journal.db")
    online_model_store = OnlineModelStore(data_dir / "online_model.json")
    online_model = online_model_store.load()

    # Configuration errors come first: a config that cannot trade must be reported before the
    # agent goes looking for candles (or for keys).
    strategies = build_strategies(config, overrides)
    if not strategies:
        raise ConfigError("no strategy is enabled (set enabled: true and mode: shadow|live)")

    if data is None:
        data = build_data_provider(
            market, env, clock, calendar=calendar, http_get=http_get, state_dir=data_dir
        )

    token, chat = env.get("TELEGRAM_BOT_TOKEN", ""), env.get("TELEGRAM_CHAT_ID", "")
    if notifier is None:
        notifier = (
            TelegramNotifier(token, chat, env.get("TELEGRAM_ADMIN_CHAT_ID") or None, post=http_post)
            if token and chat
            else ConsoleNotifier()
        )

    # Say plainly at startup when Telegram is off, once (not per poll). Name only the
    # variable(s) that are actually missing so the operator knows which secret to fix.
    missing = [
        name
        for name, value in (
            ("TELEGRAM_BOT_TOKEN", token),
            ("TELEGRAM_CHAT_ID", chat),
        )
        if not value
    ]
    if missing:
        logger.warning(
            "Telegram remote control is DISABLED: %s not set in the environment. "
            "Commands sent to the bot will not be answered and signals will not be sent.",
            " / ".join(missing),
        )
        if isinstance(notifier, ConsoleNotifier):
            logger.warning(
                "Telegram administrative alerts are going to the console instead of Telegram: "
                "%s not set in the environment.",
                " / ".join(missing),
            )

    filters = FilterChain(
        [
            RolloverFilter(calendar),
            HolidayFilter(calendar),
            NewsFilter(load_news_blackouts(config_dir / "news_blackout.csv")),
        ]
    )
    kill_flag = data_dir / "KILL_SWITCH"
    # The account the sizes are calculated for: the equity comes from the GitHub Secret
    # (ACCOUNT_EQUITY by default), and the configured fallback keeps the agent running
    # before that secret is set.
    account_equity = _account_equity(config.risk, env)
    account_currency = config.risk.account_currency

    archive = CandleArchive(data_dir / "candles")
    deps = Deps(
        data=data,
        clock=clock,
        store=store or SQLiteStore(db_path),
        notify=notifier,
        strategies=strategies,
        risk=build_risk_chain(config),
        kill_switch=KillSwitch(
            flag_file=kill_flag,
            max_consecutive_losses=config.risk.consecutive_loss_pause,
            state_path=data_dir / "kill_switch.json",
        ),
        filters=filters,
        calendar=calendar,
        max_gap_bars=market.max_bar_lag_bars,
        overrides=overrides,
        archive=archive,
        digest_state=DigestState(data_dir / "digest_state.json"),
        predictors=PredictorChain(models.predictors),
        account_equity=account_equity,
        account_currency=account_currency,
        risk_per_trade_pct=config.risk.risk_per_trade_pct,
        max_stop_distance_atr=config.risk.max_stop_distance_atr,
        lot_step_units=config.risk.lot_step_units,
        vol_sizer=VolatilityPositionSizer(
            base_risk_pct=config.risk.risk_per_trade_pct,
            min_risk_pct=config.risk.risk_per_trade_pct * 0.5,
            max_risk_pct=config.risk.risk_per_trade_pct * 2.0,
        ),
        market_regime=AtrAdxRegime(),
        config=config,
        config_dir=config_dir,
        data_dir=data_dir,
        proposals=proposals,
        registry=registry,
        journal=journal,
        online_model=online_model,
    )

    # One-shot health check: only when the listener exists (both secrets present), and before
    # the command handler is built so the /status reply can reflect the result.
    telegram_status: str | None = None
    if token and chat:
        try:
            status, body = http_get(f"https://api.telegram.org/bot{token}/getMe", {})
        except Exception as exc:  # best-effort: never block startup, never leak the URL
            logger.warning("Telegram health check failed: %s", type(exc).__name__)
            telegram_status = f"FAILED ({type(exc).__name__})"
        else:
            if status == 200:
                try:
                    payload = json.loads(body)
                    result = payload.get("result") if isinstance(payload, dict) else None
                    username = result.get("username", "?") if isinstance(result, dict) else "?"
                except Exception:  # any answer shape is still a successful token check
                    username = "?"
                logger.info("Telegram remote control is active (bot @%s)", username)
                telegram_status = f"OK (@{username})"
            else:
                logger.warning(
                    "Telegram health check failed: HTTP %s — the bot token looks wrong", status
                )
                telegram_status = f"FAILED (HTTP {status})"

    handler = CommandHandler(
        deps.store,
        overrides,
        proposals,
        kill_flag,
        clock,
        configured_modes={name: cfg.mode for name, cfg in config.strategies.items()},
        telegram_status=telegram_status,
    )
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
