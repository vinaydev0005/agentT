"""Plugin registry: a new strategy is one file plus one config entry."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

from tradingagent.ports import Strategy

StrategyFactory = Callable[..., Strategy]
_REGISTRY: dict[str, StrategyFactory] = {}


def register_strategy(name: str) -> Callable[[StrategyFactory], StrategyFactory]:
    def decorator(factory: StrategyFactory) -> StrategyFactory:
        if name in _REGISTRY:
            raise ValueError(f"strategy {name!r} already registered")
        _REGISTRY[name] = factory
        return factory

    return decorator


def create_strategy(name: str, **params: Any) -> Strategy:
    try:
        factory = _REGISTRY[name]
    except KeyError as exc:
        raise KeyError(f"unknown strategy {name!r}; available: {sorted(_REGISTRY)}") from exc
    return factory(**params)


def available_strategies() -> list[str]:
    return sorted(_REGISTRY)


def strategy_defaults(name: str) -> dict[str, Any]:
    """Default value of every constructor parameter (the tuner's starting 'champion')."""
    try:
        factory = _REGISTRY[name]
    except KeyError as exc:
        raise KeyError(f"unknown strategy {name!r}") from exc
    return {
        p.name: p.default
        for p in inspect.signature(factory).parameters.values()
        if p.default is not inspect.Parameter.empty
    }
