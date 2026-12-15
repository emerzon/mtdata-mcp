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
