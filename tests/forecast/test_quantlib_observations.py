import json
import sys

import pytest

from mtdata.forecast import quantlib_tools as qtools

from .test_quantlib_tools import (
    _make_fake_quantlib,
    _qualified_contract,
    _yahoo_chain_payload,
)


@pytest.fixture
def backend(monkeypatch):
    fake = _make_fake_quantlib()
    monkeypatch.setitem(sys.modules, "QuantLib", fake)
    return fake


@pytest.fixture
def chain(monkeypatch, backend):
    payload = _yahoo_chain_payload([_qualified_contract(strike) for strike in (90, 95, 100, 105, 110)])
    monkeypatch.setattr(qtools, "get_options_chain", lambda **kwargs: payload)
    return payload


def _calibrate():
    return qtools.calibrate_heston_quantlib_from_options(symbol="AAPL", expiration="2026-12-19")


@pytest.mark.parametrize("price", [None, float("inf"), "bad", True])
def test_heston_requires_observed_finite_spot(chain, backend, price):
    chain["underlying_price"] = price
    result = _calibrate()
    assert result["error_code"] == "underlying_price_unavailable"
    assert not result["usable_for_pricing"]
    assert not backend.HestonModelHelper.created


@pytest.mark.parametrize("bid, ask", [(0, 1), (2, 1), (None, 1), (1, float("inf")), (True, 2)])
def test_heston_verifies_two_sided_quotes_even_when_flags_are_positive(chain, backend, bid, ask):
    chain["options"][0].update(bid=bid, ask=ask)
    result = _calibrate()
    assert result["error_code"] == "heston_contract_inputs_rejected"
    assert result["contracts_usable"] == 4
    assert result["contract_quality_rejections"]["contract_quote_not_two_sided"] == 1
    assert not backend.HestonModelHelper.created


@pytest.mark.parametrize("update, reason", [
    ({"strike": 95}, "duplicate_contract"),
    ({"contract": "call-95"}, "duplicate_contract"),
    ({"side": "put"}, "contract_side_mismatch"),
    ({"expiration": "2027-01-15"}, "contract_expiration_mismatch"),
])
def test_heston_minimum_counts_distinct_contracts_in_the_requested_slice(chain, backend, update, reason):
    chain["options"][0].update(update)
    result = _calibrate()
    assert result["contracts_usable"] == 4
    assert result["contract_quality_rejections"][reason] == 1
    assert not backend.HestonModelHelper.created


def test_heston_rejects_provider_expiration_substitution(chain, backend):
    chain["expiration"] = "2027-01-15"
    assert _calibrate()["error_code"] == "chain_expiration_mismatch"
    assert not backend.HestonModelHelper.created


@pytest.mark.parametrize("key, value", [
    ("sigma", -1), ("theta", 0), ("v0", float("inf")), ("rho", float("nan")),
    ("kappa", None), ("sigma", 1e200),
])
def test_unpriceable_parameters_cannot_pass_a_good_heston_fit(chain, backend, monkeypatch, key, value):
    monkeypatch.setattr(backend.HestonModel, key, lambda self: value)
    result = _calibrate()
    assert result["calibration_error_rmse"] < 0.15
    assert result["calibration_status"] == "rejected"
    assert result["usable_for_pricing"] is False
    assert result["feller_satisfied"] is None
    json.dumps(result, allow_nan=False)


def test_heston_diagnostic_failure_restores_valuation_date(chain, backend, monkeypatch):
    def fail(self):
        raise ArithmeticError("invalid implied volatility")

    monkeypatch.setattr(backend.HestonModelHelper, "calibrationError", fail)
    before = backend.Settings.instance().evaluationDate
    result = _calibrate()
    assert result["error_code"] == "heston_calibration_failed"
    assert backend.Settings.instance().evaluationDate == before


def _price(**kwargs):
    return qtools.price_barrier_option_quantlib(
        spot=100, strike=105, barrier=120, maturity_days=30, valuation_date="2026-12-01", **kwargs,
    )


@pytest.mark.parametrize("knocked_in", [False, True])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1])
def test_invalid_premium_is_a_pricing_failure(backend, monkeypatch, knocked_in, value):
    option = backend.VanillaOption if knocked_in else backend.BarrierOption
    monkeypatch.setattr(option, "NPV", lambda self: value)
    result = _price(barrier_type="up_in", barrier_already_hit=knocked_in)
    assert result["error_code"] == "pricing_failed"
    assert "price" not in result


def test_nonfinite_vanilla_greek_preserves_valid_knock_in_price(backend, monkeypatch):
    monkeypatch.setattr(backend.VanillaOption, "gamma", lambda self: float("inf"))
    result = _price(barrier_type="up_in", barrier_already_hit=True)
    assert result["price"] > 0
    assert result["greeks_status"] == "partial"
    assert result["gamma"] is None
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("volatility", [1e-7, 1e-5, 0.2])
def test_low_volatility_vega_is_centered_on_requested_volatility(backend, monkeypatch, volatility):
    monkeypatch.setattr(backend.BarrierOption, "NPV", lambda self: self._engine.process.vol ** 2)
    result = _price(volatility=volatility)
    assert result["vega"] == pytest.approx(2 * volatility)
