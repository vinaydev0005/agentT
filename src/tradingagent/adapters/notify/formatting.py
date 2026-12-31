"""Human-readable signal messages.

The layout follows spec §6.5: every number the trader needs to act, plus the two that
matter for honesty - the age of the bar that produced the signal, and whether the spread
is assumed or quoted.

    EUR_USD BUY  [trend_pullback]
    Entry 1.09350   SL 1.09280   TP 1.09490   (R:R 1.9)
    Bar closed 21:45 UTC · sent 22:03 (18 min old)
    Risk 0.50% of $100 = $0.50 · Size 1,000 units (0.010 lots)
    Spread 1.1 pips (assumed)

The account facts (balance, currency), the moment the message is sent and the spread of
the bar are not part of the signal itself, so the caller passes them in `SignalContext`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime

from tradingagent.domain.models import Outcome, Signal
from tradingagent.fx.pips import default_spec, price_to_pips
from tradingagent.utils.timeutils import ensure_utc

UNITS_PER_LOT = 100_000  # units per standard lot

DOT = "·"  # separates the facts on a line
DASH = "—"  # introduces a disclosure
WARNING = "⚠️"  # marks the signal-only notice

_CURRENCY_SYMBOLS = {
    "USD": "$",
    "EUR": "€",
    "GBP": "£",
    "JPY": "¥",
    "INR": "₹",
}


@dataclass(frozen=True, slots=True)
class SignalContext:
    """The account and market facts a message needs beyond the signal itself.

    `equity` and `currency` describe the account (the GitHub secret and the config),
    `now` is the moment the message goes out, `spread_pips` is the spread of the bar that
    triggered the signal and `target_units` is the size the broker's lot step replaced.
    """

    equity: float | None = None
    currency: str = "USD"
    now: datetime | None = None
    spread_pips: float | None = None
    spread_is_assumed: bool = False
    target_units: int | None = None
    lot_step_units: int = 1000


def _decimals(symbol: str) -> int:
    """Quote precision: 5 for EUR_USD, 3 for USD_JPY."""
    return -default_spec(symbol).pip_location + 1


def _price(value: float, decimals: int) -> str:
    return f"{value:.{decimals}f}"


def _money(amount: float, currency: str) -> str:
    code = currency.upper()
    symbol = _CURRENCY_SYMBOLS.get(code)
    if symbol is None:
        return f"{code} {amount:,.2f}"
    return f"{symbol}{amount:,.2f}"


def _balance(equity: float, currency: str) -> str:
    code = currency.upper()
    symbol = _CURRENCY_SYMBOLS.get(code, f"{code} ")
    if float(equity).is_integer():
        return f"{symbol}{equity:,.0f}"
    return f"{symbol}{equity:,.2f}"


def _age_minutes(bar: datetime, now: datetime) -> int:
    """Minutes between the bar's close and now; never negative."""
    return max(int((now - bar).total_seconds() // 60), 0)


def format_signal(signal: Signal, ctx: SignalContext | None = None) -> str:
    """The message the trader acts on.

    The risk that is reported is the real one - what the position risks after the broker's
    lot step has been applied - not the budget it was calculated from.
    """
    context = ctx if ctx is not None else SignalContext()
    spec = default_spec(signal.symbol)
    decimals = _decimals(signal.symbol)
    # Live callers pass the injected clock; the fallback only serves standalone formatting.
    now = ensure_utc(context.now if context.now is not None else datetime.now(UTC))
    bar = ensure_utc(signal.timestamp)

    lines = [
        f"{signal.symbol} {signal.side.value}  [{signal.strategy}]",
        f"Entry {_price(signal.entry, decimals)}   SL {_price(signal.stop_loss, decimals)}   "
        f"TP {_price(signal.take_profit, decimals)}   (R:R {signal.risk_reward:.1f})",
        f"Bar closed {bar:%H:%M} UTC {DOT} sent {now:%H:%M} ({_age_minutes(bar, now)} min old)",
    ]

    if signal.units > 0:
        size = f"{signal.units:,} units ({signal.units / UNITS_PER_LOT:.3f} lots)"
        risk = ""
        if context.equity is not None and context.equity > 0 and signal.risk_pct > 0:
            amount = context.equity * signal.risk_pct / 100.0
            risk = (
                f"Risk {signal.risk_pct:.2f}% of "
                f"{_balance(context.equity, context.currency)}"
                f" = {_money(amount, context.currency)} {DOT} "
            )
        line = f"{risk}Size {size}"
        if context.target_units is not None and context.target_units < signal.units:
            line += (
                f" {DASH} target was {context.target_units:,} units, raised to the "
                f"{context.lot_step_units:,}-unit minimum"
            )
        lines.append(line)

    pips = price_to_pips(spec, signal.risk_distance)
    lines.append(f"Stop distance {pips:.1f} pips ({_price(signal.risk_distance, decimals)})")

    if context.spread_pips is not None:
        qualifier = "assumed" if context.spread_is_assumed else "quoted"
        lines.append(f"Spread {context.spread_pips:.1f} pips ({qualifier})")
    if signal.confidence is not None:
        lines.append(f"Confidence: {signal.confidence:.0%}")
    lines.append(f"Reason: {signal.reason}")
    lines.append(f"{WARNING} Signal only {DASH} no auto-trade. You decide.")
    return "\n".join(lines)


def _day_label(day: date) -> str:
    return f"{day.day} {day.strftime('%b')}"


def _r(value: float, decimals: int) -> str:
    return f"{value:+.{decimals}f}R"


def format_shadow_digest(
    signals: Sequence[Signal],
    outcomes: Mapping[str, Outcome],
    day: date,
    suppressions: Mapping[tuple[str, str, str], int] | None = None,
) -> str:
    """The daily summary of what the shadow strategies found (spec §6.6).

    `suppressions` maps (symbol, timeframe, reason) -> count of SignalSuppressed
    events emitted for that trading day. It is rendered so the operator can see
    why shadow signals weren't produced even on days with none.

    Shadow summary (18 Nov) — 6 signals, win 58%, avg +0.24R, total +1.4R
    trend_pullback 4 signals +0.9R   ema_adx 2 signals +0.5R
    /live on trend_pullback   to start receiving actionable alerts.
    """
    if not signals:
        return f"Shadow summary ({_day_label(day)}) — no signals."

    resolved = [outcomes[s.id] for s in signals if s.id in outcomes]
    wins = sum(1 for outcome in resolved if outcome.r_multiple > 0)
    total_r = sum(outcome.r_multiple for outcome in resolved)
    parts = [f"{len(signals)} signals"]
    if resolved:
        parts.append(f"win {wins / len(resolved) * 100:.0f}%")
        parts.append(f"avg {_r(total_r / len(resolved), 2)}")
    parts.append(f"total {_r(total_r, 1)}")
    lines = [f"Shadow summary ({_day_label(day)}) — " + ", ".join(parts)]

    by_strategy: dict[str, list[Signal]] = {}
    for signal in signals:
        by_strategy.setdefault(signal.strategy, []).append(signal)
    rows = [
        (
            strategy,
            len(group),
            sum(outcomes[s.id].r_multiple for s in group if s.id in outcomes),
        )
        for strategy, group in by_strategy.items()
    ]
    rows.sort(key=lambda row: (-row[2], -row[1], row[0]))
    lines.append(
        "   ".join(f"{name} {count} signals {_r(total, 1)}" for name, count, total in rows)
    )

    if suppressions:
        lines.append("Suppressed:")
        suppressed_rows = sorted(suppressions.items(), key=lambda kv: (-kv[1], kv[0]))
        lines.append(
            "   ".join(
                f"{symbol} {timeframe} {reason} ×{count}"
                for (symbol, timeframe, reason), count in suppressed_rows
            )
        )

    if rows and rows[0][2] > 0:
        lines.append(f"/live on {rows[0][0]}   to start receiving actionable alerts.")
    return "\n".join(lines)
