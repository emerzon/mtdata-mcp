"""Volatility and Greeks as the provider sends them, with their time."""

import pytest

from mtdata.services.options_service import get_options_chain

from ._providers import contract

GREEKS = {"delta": 0.55, "gamma": 0.03, "theta": -0.04, "vega": 0.12, "rho": 0.02, "phi": 0.01}


def _row(market, **values):
    market.use("tradier", "key")
    market.chains["2026-12-18"] = [contract("call", 230.0, **values)]
    return get_options_chain("AAPL")["options"][0]


def test_tradier_values_come_with_their_age_and_units(market):
    row = _row(market, greeks=GREEKS)

    assert row["implied_volatility"] == 0.3
    # Tradier has them worked out about once an hour.
    assert row["implied_volatility_as_of"] == row["greeks_as_of"] == "2026-12-01T15:20:00Z"
    assert row["implied_volatility_source"] == row["greeks_source"] == "tradier"
    assert {name: row[name] for name in ("delta", "gamma", "theta_per_day", "vega_per_vol_point", "rho")} == {
        "delta": 0.55, "gamma": 0.03, "theta_per_day": -0.04, "vega_per_vol_point": 0.12, "rho": 0.02,
    }


@pytest.mark.parametrize("mid, smooth, shown", [
    (0.31, 0.38, 0.31), (0.0, 0.38, 0.38), (None, 0.38, 0.38), (0.00001, 0.38, 0.38), (0.0, 0.0, None),
    (float("inf"), 0.0, None),
])
def test_a_zero_volatility_is_a_missing_one(market, mid, smooth, shown):
    row = _row(market, iv=mid, greeks={"smv_vol": smooth})

    assert row["implied_volatility"] == shown
    assert ("implied_volatility_source" in row) is (shown is not None)


def test_greeks_that_are_all_zero_are_missing_ones(market):
    row = _row(market, greeks=dict.fromkeys(GREEKS, 0.0))

    assert "delta" not in row
    assert "greeks_source" not in row
    assert _row(market, greeks={**GREEKS, "rho": 0.0})["rho"] == 0.0


def test_yahoo_sends_a_placeholder_when_it_has_no_volatility(market):
    market.chains["2026-12-18"] = [contract("call", 230.0, iv=0.00001), contract("call", 240.0, iv=0.25)]

    first, second = get_options_chain("AAPL")["options"]

    assert first["implied_volatility"] is None
    assert (second["implied_volatility"], second["implied_volatility_source"]) == (0.25, "yahoo")
