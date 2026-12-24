import pytest

from mtdata.forecast.quantlib_tools import price_barrier_option_quantlib

pytest.importorskip("QuantLib")


def _price(**contract):
    contract = {"maturity_days": 30, "valuation_date": "2026-09-04", "calendar": "NullCalendar", **contract}
    return price_barrier_option_quantlib(spot=100, strike=100, **contract)


@pytest.mark.parametrize("barrier_type,barrier", [("up_out", 110), ("down_out", 90)])
@pytest.mark.parametrize("valuation_date", ["2026-09-04", "2026-09-05"])
@pytest.mark.parametrize("rebate", [0.0, 2.0])
def test_prior_knockout_excludes_assumed_settled_rebate(barrier_type, barrier, valuation_date, rebate):
    result = _price(
        barrier=barrier, barrier_type=barrier_type, rebate=rebate, barrier_already_hit=True,
        valuation_date=valuation_date,
    )
    assert result["success"] is True
    assert result["price"] == 0.0
    assert result["barrier_state_source"] == "explicit_prior_hit"
    assert result["option_status"] == "knocked_out"
    assert result["rebate_cashflow"] == {
        "amount": rebate,
        "units": "per_underlying_unit",
        "settlement": "assumed_paid_before_valuation",
        "included_in_price": False,
    }
    assert result["delta"] == result["gamma"] == result["vega"] == 0.0


@pytest.mark.parametrize("barrier_type", ["up_out", "down_out"])
def test_knockout_at_valuation_includes_immediately_due_rebate(barrier_type):
    result = _price(barrier=100, barrier_type=barrier_type, rebate=2.0)
    assert result["success"] is True
    assert result["price"] == 2.0
    assert result["barrier_state_source"] == "spot_at_or_beyond_barrier"
    assert result["rebate_cashflow"]["settlement"] == "due_at_valuation"
    assert result["rebate_cashflow"]["included_in_price"] is True


@pytest.mark.parametrize("rebate", [-2.0, float("nan"), float("inf")])
def test_prior_knockout_still_rejects_invalid_rebate(rebate):
    result = _price(barrier=90, barrier_type="down_out", rebate=rebate, barrier_already_hit=True)
    assert result["error_code"] == "invalid_input"
    assert result["parameter"] == "rebate"
