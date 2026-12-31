"""Typed configuration. Unknown keys and invalid values stop the bot at startup."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from tradingagent.utils.timeutils import timeframe_to_timedelta


class Mode(StrEnum):
    SIGNAL_ONLY = "signal_only"
    PAPER = "paper"
    LIVE_MANUAL = "live_manual"
    LIVE_AUTO = "live_auto"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Settings(_Strict):
    mode: Mode = Mode.SIGNAL_ONLY
    timezone: Literal["UTC"] = "UTC"
    selftest_on_start: bool = True
    # When true, shadow signals are also sent to Telegram as "PAPER (shadow)" alerts,
    # capped at `shadow_alerts_per_day` per trading day. Default off: shadow signals
    # are stored and logged but never messaged, so a quiet bot isn't mistaken for a
    # broken one by a flood of paper alerts.
    shadow_alerts: bool = False
    shadow_alerts_per_day: int = Field(default=20, ge=1, le=500)


class RiskConfig(_Strict):
    risk_per_trade_pct: float = Field(gt=0, le=5)
    min_risk_reward: float = Field(ge=1)
    max_open_signals: int = Field(ge=1)
    max_net_currency_exposure_pct: float = Field(gt=0)
    daily_loss_limit_r: float = Field(gt=0)
    consecutive_loss_pause: int = Field(ge=1)
    cooldown_candles: int = Field(ge=0)
    max_stop_distance_atr: float = Field(gt=0)
    account_currency: str = "USD"  # the currency the equity is held in
    lot_step_units: int = Field(default=1000, ge=1)  # broker's minimum step (0.01 lot)
    equity_env: str = "ACCOUNT_EQUITY"  # the secret that carries the balance
    equity_fallback: float = Field(default=100.0, gt=0)  # used until the secret is set


class MarketConfig(_Strict):
    enabled: bool = False
    provider: str = "replay"
    symbols: list[str] = Field(default_factory=list)
    timeframes: list[str] = Field(default_factory=list)
    price_components: str = "BA"
    rollover_blackout_minutes: list[int] = Field(default_factory=lambda: [-15, 30])
    fallback_providers: list[str] = Field(default_factory=list)
    assumed_spread_pips: float = Field(default=1.0, ge=0)  # for mid-price-only sources
    symbol_map: dict[str, str] = Field(default_factory=dict)  # Yahoo ticker overrides
    max_bar_lag_bars: int = Field(default=2, ge=0)  # allow N bars lag before rejecting

    @field_validator("timeframes")
    @classmethod
    def _valid_timeframes(cls, value: list[str]) -> list[str]:
        for tf in value:
            timeframe_to_timedelta(tf)  # raises ValueError on bad input
        return value


class SymbolsConfig(_Strict):
    forex: MarketConfig = Field(default_factory=MarketConfig)
    crypto: MarketConfig = Field(default_factory=MarketConfig)


class StrategyConfig(_Strict):
    enabled: bool = False
    mode: Literal["shadow", "live", "off"] = "off"
    version: str = "0.0.0"
    sessions: list[str] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)

    @field_validator("mode", mode="before")
    @classmethod
    def _yaml_off_is_a_string(cls, value: Any) -> Any:
        # YAML 1.1 parses an unquoted `off` as boolean False; treat it as the string "off".
        return "off" if value is False else value


class AppConfig(_Strict):
    settings: Settings
    risk: RiskConfig
    symbols: SymbolsConfig
    strategies: dict[str, StrategyConfig]
