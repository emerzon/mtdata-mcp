"""Barrier options under Heston's model, priced by the real QuantLib and compared with prices from elsewhere."""

from math import exp

import pytest

from mtdata.forecast.quantlib_tools import price_barrier_option_quantlib

from ._formulas import barrier_price, curvature, heston_price, slope

ql = pytest.importorskip("QuantLib")


def _price(params, **contract):
    contract = {"spot": 100.0, "strike": 100.0, "maturity_days": 30, "valuation_date": "2026-12-01", **contract}
    names = ("v0", "kappa", "theta", "sigma", "rho")
    return price_barrier_option_quantlib(
        model="heston", **{f"heston_{name}": value for name, value in zip(names, params)}, **contract,
    )


@pytest.mark.parametrize("contract", [
    {"barrier_type": "up_out", "option_type": "call", "barrier": 110.0, "rebate": 0.0},
    {"barrier_type": "down_out", "option_type": "call", "barrier": 92.0, "rebate": 2.0},
    {"barrier_type": "up_in", "option_type": "put", "barrier": 104.0, "rebate": 2.0},
    {"barrier_type": "down_in", "option_type": "put", "barrier": 85.0, "rebate": 0.0},
])
def test_almost_constant_variance_gives_the_black_scholes_price_and_greeks(contract):
    result = _price(
        (0.0625, 2.0, 0.0625, 0.01, 0.0), maturity_days=60, risk_free_rate=0.05, dividend_yield=0.02, **contract,
    )

    def exact(spot=100.0):
        barrier, terms = contract["barrier"], {k: v for k, v in contract.items() if k != "barrier"}
        return barrier_price(spot, 100.0, barrier, 60 / 365, 0.25, 0.05, 0.02, **terms)

    assert result["success"] is True, result
    assert result["price"] == pytest.approx(exact(), abs=0.004)
    assert result["delta"] == pytest.approx(slope(exact, 100.0, 0.05), abs=0.001)
    assert result["gamma"] == pytest.approx(curvature(exact, 100.0, 0.05), abs=0.0003)
    # Heston's model has five parameters and no single volatility.
    assert "vega_per_vol_point" not in result
    assert result["greeks_method"] == "heston_grid"


# Prices from 60,000 paths with exact steps of the variance, 400 a contract, each accurate to about 0.5%.
@pytest.mark.parametrize("params, days, option_type, barrier, expected", [
    ((0.06, 1.0, 0.06, 1.0, -0.6), 30, "call", 110.0, 1.894),
    ((0.0237, 3.0, 0.0182, 0.90, -0.77), 30, "call", 104.35, 1.053),
    # Variance is often close to zero here, too, but the grid still copes.
    ((0.0152, 3.0, 0.0121, 1.41, -0.73), 7, "call", 101.69, 0.3875),
    ((0.0152, 3.0, 0.0121, 1.41, -0.73), 7, "put", 98.34, 0.0514),
])
def test_prices_agree_with_simulated_ones(params, days, option_type, barrier, expected):
    kind = "up_out" if barrier > 100 else "down_out"
    result = _price(params, maturity_days=days, option_type=option_type, barrier=barrier, barrier_type=kind)

    assert result["price"] == pytest.approx(expected, rel=0.02)


@pytest.mark.parametrize("params", [
    (0.06, 0.1, 0.06, 1.0, -0.6),  # The simulated price is 1.91, that of the grid 0.50.
    (0.06, 0.1, 0.06, 1.5, -0.6),  # 1.90 and 0.003
    (0.06, 0.01, 0.06, 0.3, -0.6),  # 1.36 and 0.00002
])
@pytest.mark.parametrize("barrier_type", ["up_out", "up_in"])
def test_parameters_that_the_grid_cannot_handle_are_refused(params, barrier_type):
    result = _price(params, barrier=110.0, barrier_type=barrier_type)

    assert result["success"] is False
    assert result["error_code"] == "heston_parameters_outside_engine_range"
    assert "4 * kappa * theta / sigma^2" in result["error"]
    assert "options_heston_calibrate" in result["remediation"]
    assert "price" not in result


def test_a_refusal_does_not_blame_the_variance_alone():
    # Here it is far from zero, but after five years few of these options are left, and the grid is off by 0.02.
    result = _price((0.075, 3.0, 0.0685, 0.78, -0.6), maturity_days=1825, barrier=130.0)

    assert result["error_code"] == "heston_parameters_outside_engine_range"
    assert "by 0.019." in result["error"]
    assert "if the option lives for years" in result["error"]


@pytest.mark.parametrize("rho", [-1.0, 1.0])
@pytest.mark.parametrize("contract", [
    {"barrier": 110.0, "barrier_type": "up_out"},
    {"barrier": 90.0, "barrier_type": "down_in", "barrier_already_hit": True},
])
def test_variance_may_follow_the_price_exactly(rho, contract):
    at_the_end, before = (_price((0.075, 3.0, 0.0685, 0.78, r), **contract) for r in (rho, 0.9999 * rho))

    assert at_the_end["success"] is True, at_the_end
    assert at_the_end["price"] == pytest.approx(before["price"], rel=0.001)
    assert at_the_end["pricing_inputs"]["heston_rho"] == rho


@pytest.mark.parametrize("params, contract", [
    # Right at the strike and wrong at the barrier: the grid says 8.63, and a simulation 9.72.
    ((0.247, 0.5, 0.15, 2.6, -0.4), {"strike": 83.0, "barrier": 112.0, "barrier_type": "up_out"}),
    # A knock-in is as wrong as the knock-out from which it is calculated, though it costs four times as much.
    ((0.217, 0.7, 0.177, 2.51, -0.1), {"strike": 90.0, "barrier": 106.0, "barrier_type": "up_in"}),
])
def test_the_grid_is_checked_at_both_levels_and_against_the_knock_out(params, contract):
    result = _price(params, **contract)

    assert result.get("error_code") == "heston_parameters_outside_engine_range", result


@pytest.mark.parametrize("contract", [
    {"option_type": "call", "barrier_type": "down_out", "barrier": 46.7, "strike": 115.6},
    {"option_type": "put", "barrier_type": "up_out", "barrier": 126.3, "strike": 88.5},
])
def test_a_barrier_far_in_the_money_is_no_reason_to_refuse(contract):
    result = _price((0.08, 3.0, 0.08, 0.6, -0.5), maturity_days=60, **contract)

    assert result["success"] is True, result


def test_a_knocked_in_option_has_the_published_price_of_the_plain_one():
    # Fang and Oosterlee (2008), A Novel Pricing Method for European Options Based on Fourier-Cosine Series Expansions
    result = _price(
        (0.0175, 1.5768, 0.0398, 0.5751, -0.5711), maturity_days=365, risk_free_rate=0.0, barrier=90.0,
        barrier_type="down_in", barrier_already_hit=True,
    )

    assert result["price"] == pytest.approx(5.785155450, abs=1e-7)
    assert result["option_status"] == "knocked_in"


def test_a_plain_option_is_right_for_wild_parameters_too():
    params = dict(zip(("v0", "kappa", "theta", "sigma", "rho"), (0.0064, 6.9, 0.0053, 3.0, -0.73)))
    result = _price(params.values(), strike=100.36, barrier=90.0, barrier_type="down_in", barrier_already_hit=True)

    # The usual integration of QuantLib gives 0.2433.
    exact = heston_price(100.0 * exp(0.02 * 30 / 365), 100.36, 30 / 365, params, side="call", rate=0.02)
    assert result["price"] == pytest.approx(exact, abs=1e-4)


def test_a_knocked_in_option_has_the_greeks_of_the_plain_one():
    contract = {"maturity_days": 2, "barrier": 90.0, "barrier_type": "down_in", "barrier_already_hit": True}
    result = _price((0.0625, 2.0, 0.0625, 0.01, 0.0), **contract)
    plain = price_barrier_option_quantlib(
        spot=100.0, strike=100.0, volatility=0.25, valuation_date="2026-12-01", **contract,
    )

    assert result["delta"] == pytest.approx(plain["delta"], abs=1e-5)
    assert result["gamma"] == pytest.approx(plain["gamma"], rel=1e-4)
    assert result["greeks_method"] == "central_difference"


def test_a_cheap_option_is_not_refused_because_of_tiny_errors():
    # The grid misses a plain option by 0.0012. That is 3% of this price, but only 0.0012% of spot.
    result = _price((0.0479, 3.6915, 0.0579, 0.2187, -0.3855), barrier=103.0, barrier_type="up_out")

    assert result["success"] is True, result
    assert result["price"] == pytest.approx(0.0376, rel=0.1)  # simulated with 450,000 paths


def test_a_knock_in_that_is_worth_nothing_costs_zero():
    contract = {"strike": 105.2, "barrier": 86.2, "option_type": "call"}
    result = _price((0.0479, 3.6915, 0.0579, 0.2187, -0.3855), barrier_type="down_in", **contract)

    # The grid says -0.00009.
    assert result["price"] == 0.0
    assert any("less than the calculation can resolve" in warning for warning in result["warnings"])


@pytest.mark.parametrize("barrier_type, already_hit, price", [
    ("up_in", False, 0.0), ("up_in", True, 0.0), ("up_out", False, None),
])
def test_only_a_knock_in_or_plain_option_may_end_just_below_zero(monkeypatch, barrier_type, already_hit, price):
    for option in (ql.BarrierOption, ql.VanillaOption):
        monkeypatch.setattr(option, "NPV", lambda self: -1e-6)

    result = price_barrier_option_quantlib(
        spot=100.0, strike=100.0, barrier=110.0, maturity_days=30, volatility=0.2, barrier_type=barrier_type,
        barrier_already_hit=already_hit,
    )

    assert result.get("price") == price
    assert result.get("error_code") == (None if price == 0.0 else "pricing_failed")
