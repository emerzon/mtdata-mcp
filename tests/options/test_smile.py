"""Forward price, volatilities and Greeks that follow from the quotes of a chain."""

import sys
from inspect import unwrap
from math import exp

import pytest

from mtdata.core.options import options_chain
from mtdata.forecast.option_smile import read_smile

from ._formulas import black_price, curvature, slope
from ._providers import contract

ql = pytest.importorskip("QuantLib")

YEARS = 17.2083 / 365
FORWARD = 231.4


def _volatility(strike):
    return 0.30 - 0.0008 * (strike - 230.0)


def _quoted(side, strike, *, forward=FORWARD, half_spread=0.01, **values):
    price = black_price(forward, strike, YEARS, _volatility(strike), side=side, rate=0.02)
    return contract(side, strike, bid=price - half_spread, ask=price + half_spread, **values)


def _chain(market, strikes=range(200, 265, 5), **options):
    if strikes:
        market.chains["2026-12-18"] = [_quoted(side, float(k)) for k in strikes for side in ("call", "put")]
    return unwrap(options_chain)("AAPL", limit=60, detail="full", **options)


def test_each_strike_has_the_volatility_of_its_quotes(market):
    chain = _chain(market)

    assert len(chain["options"]) == 26
    for row in chain["options"]:
        assert row["implied_volatility"] == pytest.approx(_volatility(row["strike"]), abs=0.0006)
        assert row["implied_volatility_source"] == "mid_of_bid_and_ask"
        assert "implied_volatility_as_of" not in row


def test_the_forward_comes_from_the_quotes_and_not_from_a_newer_price(market):
    # The stock has moved by 1% since the options were quoted.
    market.spot = 232.7

    assert _chain(market)["options"][0]["implied_volatility"] == pytest.approx(_volatility(235.0), abs=0.0006)


def test_the_noise_of_options_in_the_money_does_no_harm(market):
    rows = [_quoted(side, float(k)) for k in range(200, 265, 5) for side in ("call", "put")]
    for row in rows:
        if (row["side"] == "call") == (row["strike"] < FORWARD) and abs(row["strike"] - FORWARD) > 10:
            row["bid"] += 0.4
            row["ask"] += 0.9
    market.chains["2026-12-18"] = rows

    for row in _chain(market, strikes=None)["options"]:
        assert row["implied_volatility"] == pytest.approx(_volatility(row["strike"]), abs=0.001)


def test_only_strikes_near_the_forward_decide_about_it(market):
    rows = [_quoted(side, k / 2) for k in range(460, 545, 5) for side in ("call", "put")]
    for row in rows:
        if row["side"] == "put" and row["strike"] > 240:
            row["ask"] += 2.0  # Puts in the money are quoted loosely.
    market.chains["2026-12-18"] = rows

    for row in _chain(market, strikes=None)["options"]:
        assert row["implied_volatility"] == pytest.approx(_volatility(row["strike"]), abs=0.001)


def test_filters_do_not_take_the_other_side_away_from_the_calculation(market):
    complete = {row["contract"]: row for row in _chain(market)["options"]}

    filtered = _chain(market, option_type="call", max_strike=220)["options"]

    assert [row["strike"] for row in filtered] == [220.0, 215.0, 210.0, 205.0, 200.0]
    assert all(row == complete[row["contract"]] for row in filtered)


def test_american_options_with_a_dividend_give_the_volatility_that_made_them():
    today = ql.Date(1, 12, 2026)
    ql.Settings.instance().evaluationDate = today
    days, spot, rate, dividend = 45, 100.0, 0.045, 0.03
    curves = [ql.YieldTermStructureHandle(ql.FlatForward(today, r, ql.Actual365Fixed())) for r in (dividend, rate)]
    rows = []
    for strike in range(84, 118, 2):
        vols = ql.BlackConstantVol(today, ql.NullCalendar(), 0.25, ql.Actual365Fixed())
        process = ql.BlackScholesMertonProcess(
            ql.QuoteHandle(ql.SimpleQuote(spot)), *curves, ql.BlackVolTermStructureHandle(vols),
        )
        for side, kind in (("call", ql.Option.Call), ("put", ql.Option.Put)):
            option = ql.VanillaOption(ql.PlainVanillaPayoff(kind, strike), ql.AmericanExercise(today, today + days))
            option.setPricingEngine(ql.QdFpAmericanEngine(process))
            price = option.NPV()
            rows.append({
                "side": side, "strike": float(strike), "bid": price - 0.01, "ask": price + 0.01, "days_to_expiry": days,
            })

    smile = read_smile(rows, spot)

    assert smile.forward == pytest.approx(spot * exp((rate - dividend) * days / 365), rel=0.0005)
    for strike in range(84, 118, 2):
        assert smile.volatility(float(strike)) == pytest.approx(0.25, abs=0.0025)


def test_greeks_are_filled_in_with_their_usual_units(market):
    # The price of the shares that fits the quotes
    now = FORWARD * exp(-0.02 * YEARS)

    def price(spot=now, vol=None, years=YEARS, *, side, strike):
        return black_price(spot * exp(0.02 * years), strike, years, vol or _volatility(strike), side=side, rate=0.02)

    for row in _chain(market)["options"]:
        option = {"side": row["side"], "strike": row["strike"]}
        assert row["greeks_source"] == "quantlib"
        assert row["delta"] == pytest.approx(slope(lambda spot: price(spot, **option), now, 0.1), abs=0.002)
        assert row["gamma"] == pytest.approx(curvature(lambda spot: price(spot, **option), now, 0.5), rel=0.02)
        vega = slope(lambda vol: price(vol=vol, **option), _volatility(row["strike"]), 0.001)
        assert row["vega_per_vol_point"] == pytest.approx(vega / 100, rel=0.02)
        decay = -slope(lambda years: price(years=years, **option), YEARS, 1e-4)
        assert row["theta_per_day"] == pytest.approx(decay / 365, rel=0.02)


def test_the_greeks_of_tradier_stay_with_their_time(market):
    market.use("tradier", "key")
    greeks = {"delta": 0.5, "gamma": 0.02, "theta": -0.1, "vega": 0.2, "rho": 0.05}
    market.chains["2026-12-18"] = [_quoted(side, 230.0, greeks=greeks, iv=0.44) for side in ("call", "put")]

    row = _chain(market, strikes=None)["options"][0]

    assert (row["delta"], row["greeks_source"], row["greeks_as_of"]) == (0.5, "tradier", "2026-12-01T15:20:00Z")
    # Its volatility is 40 minutes old, the quotes are not.
    assert row["implied_volatility"] == pytest.approx(0.30, abs=0.001)


@pytest.mark.parametrize("provider", ["yahoo", "tradier"])
def test_without_a_quote_the_volatility_of_the_provider_stays(market, provider):
    market.use(provider, "key")
    market.chains["2026-12-18"] = [
        *(_quoted(side, strike) for strike in (225.0, 230.0) for side in ("call", "put")),
        contract("call", 260.0, bid=0.0, ask=0.05, iv=0.41), contract("put", 180.0, bid=0.0, ask=0.05, iv=0.0),
        # Its own quote is good, but in the money the volatility drowns.
        contract("call", 180.0, bid=51.0, ask=52.0, iv=0.0),
    ]

    chain = _chain(market, strikes=None)["options"]
    rows = {row["strike"]: row for row in chain}

    assert (rows[260.0]["implied_volatility"], rows[260.0]["implied_volatility_source"]) == (0.41, provider)
    assert rows[260.0].get("implied_volatility_as_of") == (None if provider == "yahoo" else "2026-12-01T15:20:00Z")
    assert 0 < rows[260.0]["delta"] < 0.15
    unknown = [row for row in chain if row["strike"] == 180.0]
    assert [row["implied_volatility"] for row in unknown] == [None, None]
    assert {row["implied_volatility_unavailable_reason"] for row in unknown} == {"no_two_sided_quote_out_of_the_money"}
    assert all("delta" not in row for row in unknown)


def test_quotes_of_the_day_before_do_not_mix_with_those_of_today(market):
    market.use("tradier", "key")
    # Yesterday the forward was 3% lower.
    old = {"forward": 0.97 * FORWARD, "quote_age": 19 * 3600.0, "iv": 0.5}
    market.chains["2026-12-18"] = [
        _quoted(side, float(k), **(old if k % 10 else {})) for k in range(200, 265, 5) for side in ("call", "put")
    ]

    for row in _chain(market, strikes=None)["options"]:
        if row["strike"] % 10:
            assert (row["implied_volatility"], row["implied_volatility_source"]) == (0.5, "tradier")
        else:
            assert row["implied_volatility"] == pytest.approx(_volatility(row["strike"]), abs=0.001)


def test_contracts_with_other_terms_have_their_own_forward(market):
    market.chains["2026-12-18"] = [
        *(_quoted(side, strike) for strike in (225.0, 230.0, 235.0) for side in ("call", "put")),
        # After a merger: the same strikes, but something else is delivered.
        *(_quoted(side, strike, forward=260.0, root="AAPL1") for strike in (225.0, 230.0, 235.0)
          for side in ("call", "put")),
    ]

    for row in _chain(market, strikes=None)["options"]:
        assert row["implied_volatility"] == pytest.approx(_volatility(row["strike"]), abs=0.001)


def test_without_quantlib_the_chain_still_works(market, monkeypatch):
    monkeypatch.setitem(sys.modules, "QuantLib", None)

    row = _chain(market)["options"][0]

    assert (row["implied_volatility"], row["implied_volatility_source"]) == (0.3, "yahoo")
    assert row["greeks_unavailable_reason"] == "quantlib_not_installed"


def test_an_option_that_expires_now_has_no_volatility():
    rows = [{"side": side, "strike": 100.0, "bid": 1.0, "ask": 1.1, "days_to_expiry": 0.0} for side in ("call", "put")]

    assert read_smile(rows, 100.0) is None
    assert read_smile([], 100.0) is None


@pytest.mark.parametrize("sides, dividend, carry", [(["call"], None, 0.03), (["call", "put"], 0.05, -0.02)])
def test_without_pairs_or_with_a_dividend_the_forward_follows_from_the_price(sides, dividend, carry):
    rows = [{"side": side, "strike": 101.0, "bid": 1.0, "ask": 1.1, "days_to_expiry": 50.0} for side in sides]

    smile = read_smile(rows, 100.0, rate=0.03, dividend=dividend)

    assert smile.forward_source == ("price_and_rate" if dividend is None else "dividend_yield")
    assert smile.forward == pytest.approx(100.0 * exp(carry * 50 / 365))
    assert read_smile(rows[:1], None) is None
