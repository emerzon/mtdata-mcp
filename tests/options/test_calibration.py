"""Heston's model fitted to a chain: does it price like the market that made the quotes, and say so if it does not?"""

import datetime as dt
import json
import random
import sys
import threading
from inspect import unwrap
from math import log

import pytest

from mtdata.core.options import options_barrier_price, options_heston_calibrate

from ._formulas import black_price, heston_price
from ._providers import NEW_YORK, contract

ql = pytest.importorskip("QuantLib")

DAY, YEARS = "2027-01-15", 45.2084 / 365
TRUTH = {"v0": 0.075, "kappa": 2.2, "theta": 0.066, "sigma": 0.75, "rho": -0.6}
FORWARD = 231.2


def _calibrate(symbol="AAPL", **options):
    return unwrap(options_heston_calibrate)(symbol, **{"expiration": DAY, "detail": "full", **options})


def _heston(strike, side):
    return heston_price(FORWARD, strike, YEARS, TRUTH, side=side, rate=0.02)


def _flat(volatility):
    return lambda strike, side: black_price(FORWARD, strike, YEARS, volatility, side=side, rate=0.02)


def _quote(market, price=_heston, strikes=range(150, 305, 5), *, half_spread=0.03, **values):
    """Fill the chain with quotes around the prices of a model."""
    market.chains[DAY] = [
        contract(side, float(k), bid=round(price(k, side) - half_spread, 2), ask=round(price(k, side) + half_spread, 2),
                 **values)
        for k in strikes for side in ("call", "put")
    ]


def _noise(seed, points=0.08):
    """Volatilities without any shape."""
    chance = random.Random(seed)
    volatilities = {}

    def price(strike, side):
        volatility = volatilities.setdefault(strike, max(0.05, chance.gauss(0.27, points)))
        return black_price(FORWARD, strike, YEARS, volatility, side=side, rate=0.02)

    return price


@pytest.fixture
def market(market):
    market.use("tradier", "key")
    _quote(market)
    return market


def _barrier(params, **contract):
    return unwrap(options_barrier_price)(
        230.0, 230.0, maturity_days=45.2084, model="heston", risk_free_rate=0.02, dividend_yield=-0.0221,
        **{f"heston_{name}": value for name, value in params.items()}, **contract,
    )["price"]


def test_barrier_prices_from_the_fit_are_those_of_the_market(market):
    result = _calibrate()

    assert result["success"] is result["usable_for_pricing"] is True, result
    assert result["calibration_error_rmse"] < 0.002
    for terms in ({"barrier": 255.0, "option_type": "call"}, {"barrier": 207.0, "option_type": "put"},
                  {"barrier": 205.0, "option_type": "call"}):
        assert _barrier(result["params"], **terms) == pytest.approx(_barrier(TRUTH, **terms), rel=0.03)
    # At one volatility for all strikes the first one would cost 40% less.
    flat = unwrap(options_barrier_price)(
        230.0, 230.0, 255.0, 45.2084, volatility=result["atm_volatility"], risk_free_rate=0.02, dividend_yield=-0.0221,
    )["price"]
    assert flat < 0.65 * _barrier(TRUTH, barrier=255.0, option_type="call")


def test_what_one_expiration_cannot_show_is_set_and_said(market):
    result = _calibrate()

    assert result["fixed_parameters"] == ["kappa", "theta"]
    assert "in about 45 days" in result["note"]
    assert result["params"]["kappa"] == 3.0
    assert result["params"]["theta"] == pytest.approx(result["atm_volatility"] ** 2, rel=1e-3)
    assert result["days_to_expiry"] == 45.2084


def test_the_whole_smile_is_used_and_only_the_side_out_of_the_money(market):
    # An index with 5 points between strikes: the 25 nearest ones would reach a quarter of a standard deviation.
    market.symbol, market.spot, market.kind = "SPX", 6900.0, "index"
    market.chains[DAY] = [
        contract(side, float(k), root="SPXW", bid=price - 0.2, ask=price + 0.2)
        for k in range(5400, 8000, 5) for side in ("call", "put")
        for price in [black_price(6930.0, k, YEARS, 0.17 - 0.25 * log(k / 6930.0), side=side, rate=0.02)] if price > 0.3
    ]

    result = _calibrate("SPX")

    assert result["success"] is True, result
    assert result["contracts_used"] == 25
    assert result["strike_range_in_deviations"] == [-2.5, 2.0]
    assert all((row["side"] == "call") == (row["strike"] >= 6930.0) for row in result["contracts"])
    assert "warnings" not in result
    steps = [b["strike"] - a["strike"] for a, b in zip(result["contracts"], result["contracts"][1:])]
    assert min(steps) >= 60


@pytest.mark.parametrize("option_type, sides, warned", [
    ("call", {"call"}, True), ("put", {"put"}, True), ("both", {"call", "put"}, True), ("otm", {"call", "put"}, False),
])
def test_other_sides_can_be_chosen(market, option_type, sides, warned):
    result = _calibrate(option_type=option_type, max_contracts=12)

    assert result["success"] is True, result
    assert {row["side"] for row in result["contracts"]} == sides
    assert result["contracts_used"] <= 12
    assert result["strike_range_in_deviations"][0] < -1.5 < 1.5 < result["strike_range_in_deviations"][1]
    assert any("can be exercised early" in warning for warning in result.get("warnings", [])) is warned


@pytest.mark.parametrize("option_type", ["otm", "call", "put", "both"])
@pytest.mark.parametrize("count", [5, 11])
def test_as_many_contracts_are_fitted_as_wanted(market, option_type, count):
    # All 33 strikes lie within one standard deviation.
    _quote(market, strikes=range(215, 248))

    result = _calibrate(option_type=option_type, max_contracts=count)

    assert result.get("contracts_used") == count, result
    assert result["strike_range"] == [215.0, 247.0]
    strikes = [row["strike"] for row in result["contracts"] if option_type != "both" or row["side"] == "call"]
    steps = [b - a for a, b in zip(strikes, strikes[1:])]
    assert max(steps) - min(steps) <= 2


def test_index_options_cannot_be_exercised_early(market):
    _quote(market, root="SPXW")
    market.symbol, market.kind = "SPX", "index"

    result = _calibrate("SPX", option_type="call")

    assert result["exercise_style"] == "european"
    assert "warnings" not in result


@pytest.mark.parametrize("seed", range(6))
def test_noise_is_not_usable(market, seed):
    _quote(market, _noise(seed))

    result = _calibrate()

    assert result["success"] is result["usable_for_pricing"] is False
    assert result["error_code"] == "heston_calibration_rejected"
    assert result["calibration_error_rmse"] > result["calibration_error_limit"]
    assert result["calibration_error_max"] > result["calibration_error_rmse"]
    # The numbers are still there for a look.
    assert set(result["params"]) == {"v0", "kappa", "theta", "sigma", "rho"}
    assert "note" not in result


def test_the_errors_are_those_of_the_model_with_these_parameters(market):
    _quote(market, _noise(10))

    result = _calibrate()

    misses = []
    for row in result["contracts"]:
        terms = {"strike": row["strike"], "years": YEARS, "side": row["side"], "rate": 0.02}
        expected = heston_price(result["forward_price"], params=result["params"], **terms)
        assert black_price(result["forward_price"], vol=row["fitted_volatility"], **terms) == pytest.approx(
            expected, abs=0.01,
        )
        misses.append(row["fitted_volatility"] - row["volatility"])
    assert result["calibration_error_max"] == pytest.approx(max(map(abs, misses)), abs=2e-4)
    # Three parameters fit a part of any noise.
    spread = sum(miss**2 for miss in misses) / (len(misses) - 3)
    assert result["calibration_error_rmse"] == pytest.approx(spread**0.5, abs=2e-4)


def test_the_better_of_two_fits_counts(market):
    _quote(market, _noise(3, points=0.02))

    # From the first start alone the error is 0.0248.
    assert _calibrate()["calibration_error_rmse"] < 0.0235


@pytest.mark.parametrize("half_spread, limit", [(0.01, 0.01), (0.25, None), (2.0, 0.03)])
def test_the_error_may_be_as_large_as_half_of_the_spread(market, half_spread, limit):
    _quote(market, half_spread=half_spread)

    result = _calibrate()

    if limit is None:
        assert 0.01 < result["calibration_error_limit"] < 0.03
    else:
        assert result["calibration_error_limit"] == limit


def test_half_of_the_spread_is_told_in_volatility(market):
    _quote(market, _flat(0.25), half_spread=0.5, strikes=[225, 228, 231, 234, 237])

    result = _calibrate()

    # At the money 0.5 is 0.5 / vega of volatility.
    vega = (_flat(0.251)(231, "call") - _flat(0.249)(231, "call")) / 0.002
    assert result["calibration_error_limit"] == pytest.approx(0.5 / vega, rel=0.03)


@pytest.mark.parametrize("size, style", [(100, "american"), (None, "unknown")])
def test_an_unknown_exercise_style_is_not_called_european(market, size, style):
    _quote(market, size=size)

    assert _calibrate()["exercise_style"] == style


def test_quotes_with_one_side_do_not_count(market):
    for row in market.chains[DAY][8:]:
        row["bid"] = 0.0

    result = _calibrate()

    assert result["error_code"] == "heston_contract_inputs_rejected"
    assert "bid and an ask" in result["error"]
    assert "9:30" not in result["remediation"]


def test_quotes_of_the_day_before_do_not_count(market):
    # Yesterday the forward was 3% lower, and every second strike has not been quoted since.
    for row in market.chains[DAY]:
        if row["strike"] % 10:
            price = heston_price(0.97 * FORWARD, row["strike"], YEARS, TRUTH, side=row["side"], rate=0.02)
            row.update(bid=price - 0.03, ask=price + 0.03, quote_age=19 * 3600.0)

    result = _calibrate()

    assert result["success"] is True, result
    assert result["forward_price"] == pytest.approx(FORWARD, abs=0.03)
    assert result["calibration_error_rmse"] < 0.002
    assert all(row["strike"] % 10 == 0 for row in result["contracts"])


def test_liquidity_filters_apply(market):
    for row in market.chains[DAY]:
        row.update(open_interest=int(row["strike"]), volume=500 - int(row["strike"]))

    result = _calibrate(min_open_interest=200, min_volume=250)

    assert result["strike_range"] == [200.0, 250.0]
    assert _calibrate(min_open_interest=5000)["error_code"] == "heston_contract_inputs_rejected"


@pytest.mark.parametrize("strikes", [range(222, 243, 3), range(150, 243, 3), range(222, 300, 3)])
def test_a_narrow_range_is_pointed_out(market, strikes):
    _quote(market, strikes=strikes)

    warning, = _calibrate()["warnings"]

    assert "standard deviations around the forward price" in warning
    assert "guess" in warning


def test_delayed_quotes_of_yahoo_are_accepted_and_labelled(market):
    market.use("yahoo")
    _quote(market, trade_age=905.0, iv=0.9)

    result = _calibrate()

    assert result["success"] is True, result
    assert result["calibration_data_status"] == "delayed"
    assert result["newest_trade_age_seconds"] == 905
    assert "The newest trade in this chain is 15m 5s old." in result["warnings"][0]
    # The volatilities come from bid and ask, not from Yahoo.
    assert result["atm_volatility"] == pytest.approx(0.27, abs=0.01)
    # The price of the stock is newer than the options, so the forward says nothing about dividends.
    assert "dividend_yield" not in result and "dividend_yield_source" not in result


@pytest.mark.parametrize("quote_age, status", [(2.0, "current"), (59.0, "current"), (61.0, "delayed")])
def test_the_age_of_tradier_quotes_is_told(market, quote_age, status):
    _quote(market, quote_age=quote_age)

    result = _calibrate()

    assert result["success"] is True
    assert result["calibration_data_status"] == status
    assert result["newest_quote_age_seconds"] == quote_age
    assert ("warnings" in result) is (status == "delayed")


def test_after_the_close_the_quotes_of_the_session_are_used_if_there_are_any(market):
    market.now = dt.datetime(2026, 12, 1, 19, 0, tzinfo=NEW_YORK)
    _quote(market, quote_age=3 * 3600.0, trade_age=4 * 3600.0)
    result = _calibrate()
    assert result["success"] is True
    assert result["calibration_data_status"] == "last_session"
    assert result["days_to_expiry"] == 45.0

    # Yahoo sends empty quotes at night.
    market.use("yahoo")
    _quote(market)
    for row in market.chains[DAY]:
        row.update(bid=0.0, ask=0.0, iv=0.00001)
    result = _calibrate()
    assert result["error_code"] == "heston_contract_inputs_rejected"
    assert "9:30 to 16:00 New York time" in result["remediation"]


def test_the_forward_and_the_dividend_come_from_the_quotes(market):
    result = _calibrate()

    assert result["forward_price"] == pytest.approx(FORWARD, abs=0.03)
    assert result["forward_source"] == "put_call_parity"
    # 230 grows to 231.2 in 45 days, which is more than 2% a year.
    assert result["dividend_yield"] == pytest.approx(0.02 - log(FORWARD / 230.0) / YEARS, abs=0.001)


def test_a_dividend_can_be_given(market):
    result = _calibrate(dividend_yield=0.01, risk_free_rate=0.03)

    assert result["forward_source"] == "dividend_yield"
    assert result["forward_price"] == pytest.approx(230.0 * 2.718281828 ** (0.02 * YEARS), abs=0.01)
    assert (result["dividend_yield"], result["risk_free_rate"]) == (0.01, 0.03)


def test_the_price_of_the_underlying_is_not_needed(market):
    market.spot = None

    result = _calibrate()

    assert result["success"] is True
    assert result["forward_price"] == pytest.approx(FORWARD, abs=0.03)
    assert "dividend_yield" not in result


def test_without_pairs_the_volatilities_of_the_provider_are_used(market):
    market.chains[DAY] = [row for row in market.chains[DAY] if row["side"] == "call"]
    for row in market.chains[DAY]:
        row["iv"] = 0.31

    result = _calibrate(option_type="call")

    assert result["forward_source"] == "price_and_rate"
    assert {row["volatility"] for row in result["contracts"]} == {0.31}
    # That forward is a guess, so it says nothing about dividends.
    assert "dividend_yield" not in result


@pytest.mark.parametrize("parameter", ["risk_free_rate", "dividend_yield"])
def test_rates_in_percent_are_pointed_out(market, parameter):
    assert any(f"{parameter}=3 means 300%" in warning for warning in _calibrate(**{parameter: 3.0})["warnings"])


def test_the_default_expiration_is_a_week_away(market):
    market.chains = {day: market.chains[DAY] for day in ("2026-12-04", "2026-12-07", "2026-12-08", DAY)}

    assert _calibrate(expiration=None)["expiration"] == "2026-12-08"
    assert _calibrate(expiration="40d")["expiration"] == DAY
    refused = _calibrate(expiration="2026-12-04")
    assert refused["error_code"] == "heston_maturity_too_short"
    assert "3.2 more days" in refused["error"]


def test_the_expiration_that_is_chosen_is_never_refused_as_too_near(market):
    # Late in the evening, a monthly index option a week away lives for 6.4 days: it is settled at the open.
    market.symbol, market.kind = "SPX", "index"
    market.now = dt.datetime(2026, 12, 11, 23, 59, tzinfo=NEW_YORK)
    market.chains = {"2026-12-18": [{**row, "root": "SPX"} for row in market.chains[DAY]]}

    result = _calibrate("SPX", expiration=None)

    assert result["days_to_expiry"] == pytest.approx(6.4, abs=0.01)
    assert result.get("error_code") != "heston_maturity_too_short"


def test_a_wrong_date_comes_with_the_right_ones(market):
    refused = _calibrate(expiration="2027-01-16", detail="compact")

    assert refused["error_code"] == "options_expiration_not_listed"
    assert refused["expirations"] == ["2026-12-18", DAY]


def test_without_quantlib_nobody_is_asked(market, monkeypatch):
    monkeypatch.setitem(sys.modules, "QuantLib", None)

    refused = _calibrate()

    assert refused["error_code"] == "dependency_missing"
    assert "pip install QuantLib" in refused["error"]
    assert not market.requests


def test_weekly_and_monthly_options_are_not_mixed(market):
    weekly = [{**row, "root": "SPXW"} for row in market.chains[DAY]]
    monthly = [{**row, "root": "SPX", "bid": row["bid"] + 3, "ask": row["ask"] + 3} for row in weekly[10:50]]
    market.symbol, market.chains[DAY] = "SPX", monthly + weekly

    result = _calibrate("SPX")

    assert result["success"] is True, result
    assert all(row["contract"].startswith("SPXW") for row in result["contracts"])


def test_other_prices_do_not_wait_for_the_download(market):
    finished = []

    def price():
        finished.append(unwrap(options_barrier_price)(100, 100, 120, 30, volatility=0.2)["price"])

    def slow(request):
        other = threading.Thread(target=price)
        other.start()
        other.join(timeout=10)

    market.fails["tradier"] = slow

    assert _calibrate()["success"] is True
    assert len(finished) == 3  # one for each request


def test_the_date_of_quantlib_is_put_back(market):
    before = ql.Date(2, 1, 2025)
    ql.Settings.instance().evaluationDate = before

    _calibrate()

    assert ql.Settings.instance().evaluationDate == before


def test_the_short_answer_has_no_details_also_when_it_fails(market):
    good, full = _calibrate(detail="compact"), _calibrate()
    _quote(market, _noise(1))
    bad = _calibrate(detail="compact")
    market.chains[DAY] = market.chains[DAY][:4]
    refused = _calibrate(detail="compact")

    assert {name: full[name] for name in good} == good
    assert "contracts" in full
    for answer in (good, bad, refused):
        assert "contracts" not in answer
        assert "expirations" not in answer
        assert len(json.dumps(answer)) < 1300
    assert refused["error_code"] == "heston_contract_inputs_rejected"
    assert refused["symbol"] == "AAPL"
