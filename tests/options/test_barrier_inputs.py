"""What options_barrier_price assumes, refuses and warns about."""

import datetime as dt

import pytest

from mtdata.forecast import quantlib_tools
from mtdata.forecast.quantlib_tools import price_barrier_option_quantlib

from ._formulas import barrier_price, slope

ql = pytest.importorskip("QuantLib")

HESTON = {"heston_v0": 0.04, "heston_kappa": 3.0, "heston_theta": 0.04, "heston_sigma": 0.3, "heston_rho": -0.5}


def _price(spot=150.0, strike=155.0, barrier=140.0, maturity_days=30, **contract):
    contract = {"volatility": 0.2, "valuation_date": "2026-12-01", **contract}
    return price_barrier_option_quantlib(
        spot=spot, strike=strike, barrier=barrier, maturity_days=maturity_days, **contract,
    )


@pytest.mark.parametrize("barrier, kind", [(140.0, "down_out"), (170.0, "up_out")])
def test_without_a_type_the_option_ends_at_the_barrier(barrier, kind):
    result = _price(barrier=barrier)

    expected = barrier_price(150.0, 155.0, barrier, 30 / 365, 0.2, 0.02, barrier_type=kind, option_type="call")
    assert result["price"] == pytest.approx(expected, abs=1e-8)
    assert result["barrier_type"] == kind
    assert result["barrier_type_derived"] is True
    assert "warnings" not in result
    assert "barrier_type_derived" not in _price(barrier=barrier, barrier_type=kind)


@pytest.mark.parametrize("barrier, barrier_type, price, words", [
    (140.0, "up_out", 0.0, ["below spot", "knocked out", "down_out"]),
    (160.0, "down_out", 0.0, ["above spot", "knocked out", "up_out"]),
    (140.0, "up_in", 1.6140, ["below spot", "knocked in", "down_in"]),
    (150.0, "up_out", 0.0, ["equals spot", "knocked out"]),
])
def test_a_barrier_that_is_already_passed_is_pointed_out(barrier, barrier_type, price, words):
    result = _price(barrier=barrier, barrier_type=barrier_type)

    assert result["price"] == pytest.approx(price, abs=1e-4)
    warning, = result["warnings"]
    assert all(word in warning for word in words)


@pytest.mark.parametrize("contract, words", [
    ({"strike": 160.0, "barrier": 160.0, "barrier_type": "up_out"}, "never pay off"),
    ({"strike": 140.0, "barrier": 145.0, "option_type": "put", "barrier_type": "down_out"}, "never pay off"),
    ({"strike": 160.0, "barrier": 155.0, "barrier_type": "up_out", "rebate": 1.0}, "that of the rebate"),
])
def test_an_option_that_can_never_pay_is_pointed_out(contract, words):
    result = _price(**contract)

    assert (result["price"] > 0) is bool(contract.get("rebate"))
    warning, = result["warnings"]
    assert words in warning
    assert "warnings" not in _price(strike=150.0, barrier=160.0, barrier_type="up_out")
    # An option that has ended needs no such hint.
    assert "warnings" not in _price(**contract, barrier_already_hit=True)


def test_a_barrier_that_was_hit_needs_the_type():
    result = _price(barrier=160.0, barrier_already_hit=True)

    assert result["error_code"] == "invalid_input"
    assert result["parameter"] == "barrier_type"
    knocked_in = _price(barrier=160.0, barrier_already_hit=True, barrier_type="up_in")
    assert knocked_in["option_status"] == "knocked_in"
    assert knocked_in["barrier_state_source"] == "explicit_prior_hit"
    assert "warnings" not in knocked_in


def test_volatility_is_asked_for_instead_of_assumed():
    result = _price(volatility=None)

    assert result["success"] is False
    assert result["parameter"] == "volatility"
    assert "options_chain" in result["remediation"]
    assert "forecast_volatility_estimate" in result["remediation"]
    # An option that has ended needs none.
    assert _price(volatility=None, barrier_type="up_out")["price"] == 0.0


def test_volatility_is_refused_where_it_would_be_ignored():
    result = _price(model="heston", volatility=0.9, **HESTON)

    assert result["success"] is False
    assert result["parameter"] == "volatility"
    assert "heston_v0" in result["error"]


@pytest.mark.parametrize("days, warned", [(90, False), (91, True)])
def test_an_assumed_rate_is_mentioned_where_it_matters(days, warned):
    result = _price(maturity_days=days)

    assert result["pricing_inputs"]["risk_free_rate"] == 0.02
    assert any("risk_free_rate was not given" in warning for warning in result.get("warnings", [])) is warned
    assert "warnings" not in _price(maturity_days=days, risk_free_rate=0.02)
    # An option that has ended has no use for a rate.
    assert "warnings" not in _price(maturity_days=days, barrier_type="down_out", barrier_already_hit=True)


@pytest.mark.parametrize("parameter", ["risk_free_rate", "dividend_yield"])
def test_rates_in_percent_are_pointed_out(parameter):
    warning, = _price(**{parameter: 3.0})["warnings"]

    assert warning.startswith(f"{parameter}=3 means 300% a year")
    assert "warnings" not in _price(**{parameter: 0.99})


def test_volatility_in_percent_is_pointed_out():
    warning, = _price(volatility=20.0)["warnings"]

    assert "2000% a year" in warning


# Haug, The Complete Guide to Option Pricing Formulas: spot 100, half a year, 25% volatility, rate 8%, carry 4%, rebate 3
@pytest.mark.parametrize("barrier_type, barrier, option_type, prices", [
    ("down_out", 95.0, "call", (9.0246, 6.7924, 4.8759)), ("up_out", 105.0, "call", (2.6789, 2.3580, 2.3453)),
    ("down_in", 95.0, "call", (7.7627, 4.0109, 2.0576)), ("up_in", 105.0, "call", (14.1112, 8.4482, 4.5910)),
    ("down_out", 95.0, "put", (2.2798, 2.2947, 2.6252)), ("up_out", 105.0, "put", (3.7760, 5.4932, 7.5187)),
    ("down_in", 95.0, "put", (2.9586, 6.5677, 11.9752)), ("up_in", 105.0, "put", (1.4653, 3.3721, 7.0846)),
])
def test_half_a_day_counts(barrier_type, barrier, option_type, prices):
    for strike, price in zip((90.0, 100.0, 110.0), prices):
        result = _price(
            100.0, strike, barrier, 182.5, option_type=option_type, barrier_type=barrier_type, rebate=3.0,
            volatility=0.25, risk_free_rate=0.08, dividend_yield=0.04,
        )

        assert result["price"] == pytest.approx(price, abs=6e-5)
        assert result["time_to_maturity_years"] == 0.5
        assert result["maturity_days"] == 182.5
        assert "maturity_date" not in result


def test_parts_of_a_day_count_in_the_heston_model_too():
    result = _price(
        100.0, 101.0, 90.0, 1.25, barrier_type="down_in", barrier_already_hit=True, model="heston", volatility=None,
        heston_v0=0.09, heston_kappa=4.0, heston_theta=0.10, heston_sigma=1.2, heston_rho=-0.7,
        risk_free_rate=0.04, dividend_yield=0.01,
    )

    # From a separate integration of Heston's formula, which gives 0.4626 for two whole days.
    assert result["price"] == pytest.approx(0.3019144, abs=1e-6)


def test_vega_of_a_part_of_a_day_refers_to_the_volatility_that_was_given():
    contract = {"barrier_type": "down_out", "option_type": "call"}
    result = _price(100.0, 101.0, 98.0, 1.5, **contract)

    def exact(vol):
        return barrier_price(100.0, 101.0, 98.0, 1.5 / 365, vol, 0.02, **contract)

    assert result["vega_per_vol_point"] == pytest.approx(slope(exact, 0.2, 0.001) / 100, rel=1e-3)


def test_business_days_follow_the_calendar_and_are_whole():
    result = _price(maturity_days=20, maturity_basis="business_days", valuation_date="2026-12-01")

    assert result["maturity_date"] == "2026-12-30"  # Four weekends and Christmas lie between.
    assert result["time_to_maturity_years"] == 29 / 365
    refused = _price(maturity_days=1.5, maturity_basis="business_days")
    assert refused["parameter"] == "maturity_days"


@pytest.mark.parametrize("name, full_name", [
    ("NYSE", "UnitedStates.NYSE"), ("unitedstates", "UnitedStates.NYSE"), ("unitedstates.nyse", "UnitedStates.NYSE"),
    ("target", "TARGET"), ("UnitedKingdom.Metals", "UnitedKingdom.Metals"), ("Romania", "Romania"),
])
def test_calendars_are_found_by_their_usual_names(name, full_name):
    result = _price(calendar=name)

    assert result["pricing_assumptions"]["calendar"] == full_name


def test_every_calendar_that_is_offered_exists():
    for name in _price(calendar="Nowhere")["valid_values"]:
        assert _price(calendar=name)["success"] is True, name


@pytest.mark.parametrize("name", ["Date", "Period", "SimpleQuote", "Calendar", "JointCalendar", "UnitedStates.Moon"])
@pytest.mark.parametrize("barrier_type", ["down_out", "up_out"])
def test_other_names_from_quantlib_are_no_calendars(name, barrier_type):
    # With up_out the option has already ended, which must not hide the mistake.
    result = _price(calendar=name, barrier_type=barrier_type)

    assert result["success"] is False
    assert result["error_code"] == "invalid_calendar"
    assert "NullCalendar" in result["error"]


@pytest.mark.parametrize("now, calendar, day, zone", [
    ("2026-08-14T01:10Z", "UnitedStates.NYSE", "2026-08-13", "America/New_York"),
    ("2026-08-14T15:10Z", "Japan", "2026-08-15", "Asia/Tokyo"),
    ("2026-08-14T01:10Z", "UnitedKingdom", "2026-08-14", "Europe/London"),
    ("2026-08-14T01:10Z", "UnitedKingdom.Metals", "2026-08-14", "Europe/London"),
    ("2026-08-14T01:10Z", "NullCalendar", "2026-08-14", "UTC"),
])
def test_today_is_the_date_at_the_exchange(now, calendar, day, zone):
    found = quantlib_tools._default_valuation_date(calendar, now_utc=dt.datetime.fromisoformat(now))

    assert found == (dt.date.fromisoformat(day), zone, "default_calendar_local_date", None)


def test_a_calendar_without_a_known_time_zone_is_mentioned():
    result = _price(calendar="Romania", valuation_date=None)

    assert result["valuation_date_source"] == "utc_fallback"
    assert any("Romania" in warning for warning in result["warnings"])


@pytest.mark.parametrize("wrong", [
    {"spot": -150.0}, {"strike": 0.0}, {"barrier": float("inf")}, {"spot": "cheap"}, {"spot": True},
    {"maturity_days": 0}, {"maturity_days": -1}, {"maturity_days": float("nan")}, {"maturity_days": True},
    {"maturity_days": 100_000}, {"maturity_days": 1e15}, {"volatility": -0.5}, {"volatility": 0.0},
    {"risk_free_rate": float("inf")}, {"dividend_yield": True}, {"rebate": -1.0}, {"rebate": float("nan")},
    {"option_type": "straddle"}, {"barrier_type": "sideways"}, {"maturity_basis": "weeks"}, {"model": "sabr"},
    {"valuation_date": "1492-10-12"},
])
def test_wrong_input_is_named(wrong):
    (parameter, value), = wrong.items()
    result = _price(**wrong)

    assert result["success"] is False
    assert result["error_code"] == "invalid_input"
    assert result["parameter"] == parameter
    assert parameter in result["error"] or str(value) in result["error"]


def test_a_relative_valuation_date_is_refused():
    result = _price(valuation_date="yesterday")

    assert result["error_code"] == "invalid_valuation_date"
    assert result["expected_format"] == "YYYY-MM-DD"


def test_heston_parameters_must_be_complete_possible_and_wanted():
    missing = _price(model="heston", volatility=None, **{**HESTON, "heston_rho": None, "heston_v0": None})
    impossible = _price(model="heston", volatility=None, **{**HESTON, "heston_rho": 1.5})
    unwanted = _price(heston_v0=0.04)

    assert missing["missing_parameters"] == ["heston_v0", "heston_rho"]
    assert "options_heston_calibrate" in missing["remediation"]
    assert impossible["parameter"] == "heston_rho"
    assert unwanted["parameter"] == "model"
    assert "heston_v0" in unwanted["error"]


def test_the_date_of_quantlib_is_put_back():
    before = ql.Date(2, 1, 2025)
    ql.Settings.instance().evaluationDate = before

    _price()
    _price(spot=-1.0)

    assert ql.Settings.instance().evaluationDate == before
