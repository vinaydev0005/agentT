from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from tradingagent.config.schemas import AppConfig
from tradingagent.domain.errors import ConfigError


def _read_yaml(path: Path) -> Any:
    if not path.is_file():
        raise ConfigError(f"missing config file: {path}")
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {path}: {exc}") from exc


def load_config(config_dir: Path) -> AppConfig:
    """Load and validate settings.yaml, risk.yaml, symbols.yaml and strategies.yaml."""
    raw = {
        "settings": _read_yaml(config_dir / "settings.yaml"),
        "risk": _read_yaml(config_dir / "risk.yaml"),
        "symbols": _read_yaml(config_dir / "symbols.yaml"),
        "strategies": _read_yaml(config_dir / "strategies.yaml"),
    }
    try:
        return AppConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"invalid configuration: {exc}") from exc
