"""Prices and Greeks of barrier options from the real QuantLib, compared with closed formulas."""

import json

import pytest

from mtdata.forecast import quantlib_tools
from mtdata.forecast.quantlib_tools import price_barrier_option_quantlib

from ._formulas import BARRIER_TYPES, barrier_price, curvature, slope

ql = pytest.importorskip("QuantLib")

DAYS = 60
MARKET = {"vol": 0.3, "rate": 0.04, "dividend": 0.015}


def _price(spot, strike, barrier, *, vol, rate, dividend, days=DAYS, **contract):
    result = price_barrier_option_quantlib(
        spot=spot, strike=strike, barrier=barrier, maturity_days=days, volatility=vol,
        risk_free_rate=rate, dividend_yield=dividend, valuation_date="2026-12-01", **contract,
    )
    assert result["success"] is True, result
    return result


@pytest.mark.parametrize("rebate", [0.0, 2.0])
@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("barrier_type", BARRIER_TYPES)
def test_price_and_greeks_agree_with_the_closed_formula(barrier_type, option_type, rebate):
    barrier = 112.0 if barrier_type.startswith("up") else 89.0
    contract = {"barrier_type": barrier_type, "option_type": option_type, "rebate": rebate}
    # Another formula applies when the strike lies beyond the barrier.
    for strike in (85.0, 100.0, 115.0):
        def exact(spot=100.0, vol=MARKET["vol"], strike=strike):
            return barrier_price(spot, strike, barrier, DAYS / 365, **{**MARKET, "vol": vol}, **contract)

        result = _price(100.0, strike, barrier, **MARKET, **contract)

        assert result["price"] == pytest.approx(exact(), abs=1e-8)
        assert result["delta"] == pytest.approx(slope(lambda spot: exact(spot=spot), 100.0, 0.05), abs=1e-6)
        assert result["gamma"] == pytest.approx(curvature(lambda spot: exact(spot=spot), 100.0, 0.05), abs=1e-5)
        vega = slope(lambda vol: exact(vol=vol), MARKET["vol"], 0.002)
        assert result["vega_per_vol_point"] == pytest.approx(vega / 100, abs=0.0005)


@pytest.mark.parametrize("spot, barrier, vol", [
    (1.17, 1.1712, 0.06), (1.17, 1.17001, 0.06), (5000.0, 4990.0, 0.15), (0.6, 0.45, 0.9),
])
def test_results_hold_for_other_price_levels_and_near_barriers(spot, barrier, vol):
    contract = {"barrier_type": "up_out" if barrier > spot else "down_out", "option_type": "put", "rebate": 0.0}

    def exact(at):
        return barrier_price(at, spot, barrier, 7 / 365, vol, 0.03, 0.0, **contract)

    result = _price(spot, spot, barrier, vol=vol, rate=0.03, dividend=0.0, days=7, **contract)

    assert result["price"] == pytest.approx(exact(spot), abs=1e-9 * spot)
    step = min(abs(barrier - spot) / 10, spot / 1000)
    assert result["delta"] == pytest.approx(slope(exact, spot, step), abs=1e-5)


def test_vega_is_right_at_a_volatility_close_to_zero():
    contract = {"barrier_type": "up_out", "option_type": "call"}
    result = _price(100.0, 100.0, 101.0, vol=0.001, rate=0.0, dividend=0.0, days=30, **contract)

    def exact(vol):
        return barrier_price(100.0, 100.0, 101.0, 30 / 365, vol, **contract)

    assert result["vega_per_vol_point"] == pytest.approx(slope(exact, 0.001, 1e-5) / 100, rel=1e-3)


@pytest.mark.parametrize("already_hit", [False, True])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1.0])
def test_an_impossible_price_is_an_error(monkeypatch, already_hit, value):
    for option in (ql.BarrierOption, ql.VanillaOption):
        monkeypatch.setattr(option, "NPV", lambda self: value)

    result = price_barrier_option_quantlib(
        spot=100.0, strike=102.0, barrier=110.0, maturity_days=30, volatility=0.2, barrier_type="up_in",
        barrier_already_hit=already_hit,
    )

    assert result["error_code"] == "pricing_failed"
    assert "price" not in result


def test_a_knock_in_and_a_knock_out_make_up_the_plain_option():
    parts = [
        _price(100.0, 102.0, 110.0, **MARKET, barrier_type=kind, option_type="call") for kind in ("up_in", "up_out")
    ]
    plain = _price(
        100.0, 102.0, 110.0, **MARKET, barrier_type="up_in", option_type="call", barrier_already_hit=True,
    )

    for name in ("price", "delta", "gamma"):
        assert sum(part[name] for part in parts) == pytest.approx(plain[name], abs=1e-5)


def test_a_greek_that_is_not_finite_is_left_out(monkeypatch):
    monkeypatch.setattr(quantlib_tools, "_differences", lambda *args: (float("nan"), float("inf")))
    result = _price(100.0, 102.0, 110.0, **MARKET, barrier_type="up_in", option_type="call")

    assert result["price"] > 0
    assert result["delta"] is result["gamma"] is None
    json.dumps(result, allow_nan=False)
