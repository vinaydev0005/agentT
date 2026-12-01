"""Configuration of the learning layer (config/learning.yaml, optional)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from tradingagent.domain.errors import ConfigError


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TunerConfig(_Strict):
    max_trials: int = Field(default=40, ge=5, le=1000)
    seed: int = 7
    min_trades: int = Field(default=30, ge=10)
    improvement_margin: float = Field(default=0.05, ge=0)
    stability_pct: float = Field(default=0.2, gt=0, lt=1)
    stability_min_share: float = Field(default=0.6, ge=0, le=1)
    cost_multiplier: float = Field(default=2.0, ge=1)
    min_dsr: float = Field(default=0.9, ge=0.5, le=1)
    bounds: dict[str, dict[str, tuple[float, float]]] = Field(default_factory=dict)
    integer_params: list[str] = Field(default_factory=list)


class MlConfig(_Strict):
    enabled: bool = True
    strategy: str | None = None
    min_samples: int = Field(default=300, ge=100)
    n_splits: int = Field(default=4, ge=2, le=10)
    l2: float = Field(default=1.0, gt=0)
    min_auc: float = Field(default=0.55, ge=0.5)
    max_ece: float = Field(default=0.10, gt=0)
    improvement_margin: float = Field(default=0.05, ge=0)
    min_kept_share: float = Field(default=0.3, gt=0, le=1)
    shadow_days: int = Field(default=28, ge=1)
    shadow_min_signals: int = Field(default=100, ge=20)


class WeeklyConfig(_Strict):
    """When the weekly L2/L3 cycle becomes due. Saturday is the forex week's quiet window."""

    day_of_week: int = Field(default=5, ge=0, le=6)  # 0=Monday .. 6=Sunday (Saturday=5)
    hour: int = Field(default=4, ge=0, le=23)  # UTC hour the cycle becomes due


class HistorySource(_Strict):
    path: str
    format: str = "generic"


class LearningConfig(_Strict):
    enabled: bool = True
    auto_apply_restrictions: bool = True
    min_trades_per_segment: int = Field(default=100, ge=30)
    alpha: float = Field(default=0.05, gt=0, lt=1)
    proposal_expiry_days: int = Field(default=14, ge=1)
    min_archive_days: int = Field(default=45, ge=1)
    train_fraction: float = Field(default=0.7, gt=0.3, lt=0.95)
    spread_pips: float = Field(default=1.0, ge=0)
    slippage_pips: float = Field(default=0.0, ge=0)
    history: dict[str, HistorySource] = Field(default_factory=dict)
    tune_symbol: str | None = None
    tuner: TunerConfig = Field(default_factory=TunerConfig)
    ml: MlConfig = Field(default_factory=MlConfig)
    weekly: WeeklyConfig = Field(default_factory=WeeklyConfig)


def load_learning_config(config_dir: Path) -> LearningConfig:
    path = config_dir / "learning.yaml"
    if not path.is_file():
        return LearningConfig()
    try:
        raw: Any = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return LearningConfig.model_validate(raw)
    except (yaml.YAMLError, ValidationError) as exc:
        raise ConfigError(f"invalid learning.yaml: {exc}") from exc
