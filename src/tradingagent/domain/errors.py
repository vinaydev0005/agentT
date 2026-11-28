"""Exception types used across the agent."""


class TradingAgentError(Exception):
    """Base class for all agent errors."""


class InvalidSignalError(TradingAgentError, ValueError):
    """A signal violates a domain invariant (e.g. BUY with stop above entry)."""


class DataValidationError(TradingAgentError):
    """Market data failed validation."""


class DataUnavailableError(TradingAgentError):
    """A data provider could not supply the requested data."""


class ConfigError(TradingAgentError):
    """Configuration is missing, malformed or inconsistent."""
