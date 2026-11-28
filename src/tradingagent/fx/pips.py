"""Pip arithmetic. Pip size follows OANDA's `pipLocation` (10 ** pipLocation)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class InstrumentSpec:
    symbol: str  # e.g. "EUR_USD"
    pip_location: int  # -4 for EUR_USD, -2 for USD_JPY, -1 for XAU_USD

    @property
    def pip_size(self) -> float:
        return float(10**self.pip_location)

    @property
    def base(self) -> str:
        return self.symbol.split("_")[0]

    @property
    def quote(self) -> str:
        return self.symbol.split("_")[1]


def default_spec(symbol: str) -> InstrumentSpec:
    """Fallback when instrument metadata from the broker API is not available yet."""
    if "_" not in symbol:
        raise ValueError(f"expected BASE_QUOTE symbol, got {symbol!r}")
    base, quote = symbol.split("_")
    if base in {"XAU", "XPT", "XPD"}:
        return InstrumentSpec(symbol, -1)
    if base == "XAG":
        return InstrumentSpec(symbol, -3)
    return InstrumentSpec(symbol, -2 if quote == "JPY" else -4)


def price_to_pips(spec: InstrumentSpec, price_distance: float) -> float:
    return price_distance / spec.pip_size


def pips_to_price(spec: InstrumentSpec, pips: float) -> float:
    return pips * spec.pip_size
