"""Importing this package registers all built-in strategies."""

from tradingagent.strategies import bollinger_reversion as _bollinger_reversion  # noqa: F401
from tradingagent.strategies import dummy as _dummy  # noqa: F401
from tradingagent.strategies import ema_adx as _ema_adx  # noqa: F401
from tradingagent.strategies import trend_pullback as _trend_pullback  # noqa: F401
from tradingagent.strategies.registry import (
    available_strategies,
    create_strategy,
    register_strategy,
    strategy_defaults,
)

__all__ = ["available_strategies", "create_strategy", "register_strategy", "strategy_defaults"]
