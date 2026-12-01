"""The signal message: the numbers the trader acts on, and the ones that keep it honest."""

from datetime import UTC, datetime

from tests.unit.test_models import make
from tradingagent.adapters.notify.formatting import SignalContext, format_signal
from tradingagent.domain.models import Side

BAR = datetime(2024, 11, 18, 21, 45, tzinfo=UTC)
SENT = datetime(2024, 11, 18, 22, 3, tzinfo=UTC)


def spec_signal(**overrides: object):
    """The signal of spec §6.5: EUR_USD, a 7-pip stop, 1,000 units on a $100 account."""
    base: dict[str, object] = {
        "timestamp": BAR,
        "symbol": "EUR_USD",
        "market": "forex",
        "timeframe": "15m",
        "strategy": "trend_pullback",
        "strategy_version": "1.0.0",
        "side": Side.BUY,
        "entry": 1.09350,
        "stop_loss": 1.09280,
        "take_profit": 1.09490,
        "reason": "1h up-trend (EMA200); RSI14 38->42; ATR 0.00123",
        "units": 1000,
        "risk_pct": 0.70,
    }
    base.update(overrides)
    return make(**base)  # type: ignore[arg-type]


def spec_context(**overrides: object) -> SignalContext:
    base: dict[str, object] = {
        "equity": 100.0,
        "currency": "USD",
        "now": SENT,
        "spread_pips": 1.1,
        "spread_is_assumed": True,
        "target_units": 714,
        "lot_step_units": 1000,
    }
    base.update(overrides)
    return SignalContext(**base)  # type: ignore[arg-type]


def test_the_message_carries_every_number_the_trader_needs() -> None:
    text = format_signal(spec_signal(), spec_context())
    assert text == (
        "EUR_USD BUY  [trend_pullback]\n"
        "Entry 1.09350   SL 1.09280   TP 1.09490   (R:R 2.0)\n"
        "Bar closed 21:45 UTC · sent 22:03 (18 min old)\n"
        "Risk 0.70% of $100 = $0.70 · Size 1,000 units (0.010 lots) — "
        "target was 714 units, raised to the 1,000-unit minimum\n"
        "Stop distance 7.0 pips (0.00070)\n"
        "Spread 1.1 pips (assumed)\n"
        "Reason: 1h up-trend (EMA200); RSI14 38->42; ATR 0.00123\n"
        "⚠️ Signal only — no auto-trade. You decide."
    )


def test_the_reported_risk_is_the_real_one_after_the_lot_step() -> None:
    # 714 units was the target; the broker's minimum made it 1,000 units, which risks
    # $0.70 of a $100 account - not the $0.50 the target was calculated from.
    text = format_signal(spec_signal(), spec_context())
    assert "Risk 0.70% of $100 = $0.70" in text
    assert "target was 714 units, raised to the 1,000-unit minimum" in text


def test_a_size_that_was_not_raised_carries_no_disclosure() -> None:
    text = format_signal(spec_signal(), spec_context(target_units=1000))
    assert "target was" not in text
    assert "Size 1,000 units (0.010 lots)" in text


def test_a_signal_without_a_size_says_nothing_about_risk() -> None:
    text = format_signal(spec_signal(units=0, risk_pct=0.0), spec_context())
    assert "Size" not in text
    assert "Risk" not in text
    assert "Stop distance 7.0 pips (0.00070)" in text


def test_an_unknown_spread_is_not_invented() -> None:
    text = format_signal(spec_signal(), spec_context(spread_pips=None))
    assert "Spread" not in text


def test_a_quoted_spread_is_not_called_assumed() -> None:
    text = format_signal(spec_signal(), spec_context(spread_is_assumed=False))
    assert "Spread 1.1 pips (quoted)" in text


def at(hour: int, minute: int) -> datetime:
    return datetime(2024, 11, 18, hour, minute, tzinfo=UTC)


def test_the_age_comes_from_the_clock_not_the_wall_clock() -> None:
    text = format_signal(spec_signal(), spec_context(now=at(21, 45)))
    assert "(0 min old)" in text
    text = format_signal(spec_signal(), spec_context(now=at(21, 50)))
    assert "(5 min old)" in text


def test_a_clock_behind_the_bar_does_not_produce_a_negative_age() -> None:
    text = format_signal(spec_signal(), spec_context(now=at(21, 40)))
    assert "(0 min old)" in text


def test_the_account_currency_is_used_for_the_balance_and_the_risk() -> None:
    text = format_signal(
        spec_signal(units=10000, risk_pct=0.5),
        spec_context(equity=100_000.0, currency="INR", target_units=10_000),
    )
    assert "Risk 0.50% of ₹100,000 = ₹500.00" in text
    assert "Size 10,000 units (0.100 lots)" in text


def test_a_jpy_pair_is_quoted_with_three_decimals() -> None:
    text = format_signal(
        make(
            timestamp=BAR,
            symbol="USD_JPY",
            market="forex",
            timeframe="15m",
            strategy="trend_pullback",
            strategy_version="1.0.0",
            side=Side.BUY,
            entry=150.0,
            stop_loss=149.5,
            take_profit=151.0,
            reason="test",
        ),
        SignalContext(),
    )
    assert "Entry 150.000   SL 149.500   TP 151.000" in text
    assert "Stop distance 50.0 pips (0.500)" in text


def test_the_model_confidence_is_shown_when_there_is_one() -> None:
    text = format_signal(spec_signal(confidence=0.72), spec_context())
    assert "Confidence: 72%" in text
