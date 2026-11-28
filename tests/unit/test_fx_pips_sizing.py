import pytest

from tradingagent.fx.pips import InstrumentSpec, default_spec, pips_to_price, price_to_pips
from tradingagent.fx.sizing import quote_to_account_rate, units_for_risk


def test_default_specs() -> None:
    assert default_spec("EUR_USD").pip_size == pytest.approx(0.0001)
    assert default_spec("USD_JPY").pip_size == pytest.approx(0.01)
    assert default_spec("XAU_USD").pip_size == pytest.approx(0.1)
    with pytest.raises(ValueError):
        default_spec("EURUSD")


def test_pip_conversions_round_trip() -> None:
    spec = default_spec("EUR_USD")
    assert price_to_pips(spec, 0.0020) == pytest.approx(20)
    assert pips_to_price(spec, 20) == pytest.approx(0.0020)
    jpy = default_spec("USD_JPY")
    assert price_to_pips(jpy, 0.30) == pytest.approx(30)


def test_units_eurusd_usd_account_hand_computed() -> None:
    # 10,000 USD, risk 0.5% = 50 USD, stop 20 pips = 0.0020 -> 50 / 0.0020 = 25,000 units
    spec = default_spec("EUR_USD")
    rate = quote_to_account_rate(spec, "USD", {})
    assert rate == 1.0
    assert units_for_risk(10_000, 0.5, 0.0020, rate) == 25_000


def test_units_usdjpy_usd_account_hand_computed() -> None:
    # stop 30 pips = 0.30 JPY; at 150.00 one JPY = 1/150 USD -> loss/unit = 0.002 USD
    # risk 50 USD -> 25,000 units
    spec = default_spec("USD_JPY")
    rate = quote_to_account_rate(spec, "USD", {"USD_JPY": 150.0})
    assert rate == pytest.approx(1 / 150)
    assert units_for_risk(10_000, 0.5, 0.30, rate) == 25_000


def test_cross_pair_conversion() -> None:
    spec = default_spec("EUR_GBP")  # quote GBP, USD account
    direct = quote_to_account_rate(spec, "USD", {"GBP_USD": 1.25})
    inverse = quote_to_account_rate(spec, "USD", {"USD_GBP": 0.8})
    assert direct == pytest.approx(1.25) and inverse == pytest.approx(1.25)
    # stop 20 pips = 0.0020 GBP = 0.0025 USD per unit -> 50 / 0.0025 = 20,000 units
    assert units_for_risk(10_000, 0.5, 0.0020, direct) == 20_000
    with pytest.raises(KeyError):
        quote_to_account_rate(spec, "USD", {})


def test_units_truncate_and_validate() -> None:
    assert units_for_risk(1_000, 1.0, 0.0003, 1.0) == 33_333  # never rounds risk up
    for bad in [(0, 1, 1, 1), (1, 0, 1, 1), (1, 1, 0, 1), (1, 1, 1, 0)]:
        with pytest.raises(ValueError):
            units_for_risk(*bad)


def test_spec_parts() -> None:
    spec = InstrumentSpec("EUR_USD", -4)
    assert (spec.base, spec.quote) == ("EUR", "USD")
