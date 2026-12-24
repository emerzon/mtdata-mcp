"""The price of the underlying: how old it is, and what the provider says about its delay."""

import pytest

from mtdata.services.options_service import get_options_expirations


def test_a_tradier_stock_is_no_market_state_and_no_venue(market):
    market.use("tradier", "key")

    # Tradier sends type "stock" and description "Apple Inc".
    assert get_options_expirations("AAPL")["underlying_quote"] == {"exchange": "Q"}


def test_yahoo_tells_where_the_price_comes_from(market):
    result = get_options_expirations("AAPL")

    assert result["underlying_price_source"] == "yahoo_regular_market_price"
    assert result["underlying_quote"] == {
        "exchange": "NMS", "venue": "NasdaqGS", "exchange_timezone": "America/New_York", "market_state": "REGULAR",
        "quote_source": "Nasdaq Real Time Price", "is_delayed": False, "delay_seconds": 0,
    }


@pytest.mark.parametrize("spot", [None, True, float("inf"), -1.0, 0.0])
@pytest.mark.parametrize("provider", ["yahoo", "tradier"])
def test_an_impossible_price_is_a_missing_one(market, provider, spot):
    market.use(provider, "key")
    market.spot = spot

    assert get_options_expirations("AAPL")["underlying_price"] is None


@pytest.mark.parametrize("age, stale, told", [
    (1.0, False, 1), (0.25, False, 0.25), (900.0, False, 900), (18_756.0, True, 18_756),
])
@pytest.mark.parametrize("provider", ["yahoo", "tradier"])
def test_the_age_of_the_price_is_told(market, provider, age, stale, told):
    market.use(provider, "key")
    market.spot_age = age

    result = get_options_expirations("AAPL")

    assert result["underlying_price"] == 230.0
    # Yahoo sends whole seconds.
    assert result["underlying_data_age_seconds"] == pytest.approx(told, abs=0.0 if provider == "tradier" else 1.0)
    assert result["underlying_data_stale"] is stale


@pytest.mark.parametrize("ahead, warned", [(12.0, False), (31.0, True)])
def test_a_price_from_the_future_points_to_the_clock(market, ahead, warned):
    market.spot_age = -ahead

    result = get_options_expirations("AAPL")

    assert result["underlying_data_stale"] is warned
    assert any("clock is probably slow" in str(warning) for warning in result.get("warnings", [])) is warned


@pytest.mark.parametrize("clock", [True, 10**30, float("inf"), "unknown", None, 0])
def test_an_impossible_time_is_an_unknown_one(market, clock):
    market.yahoo_quote = {"regularMarketTime": clock}

    result = get_options_expirations("AAPL")

    assert result["underlying_as_of"] is None
    assert result["underlying_data_stale"] is None


def test_the_close_does_not_borrow_the_time_of_the_last_trade(market):
    market.use("tradier", "key")
    market.tradier_quote = {"last": None, "close": 228.5}

    result = get_options_expirations("AAPL")

    assert result["underlying_price"] == 228.5
    assert result["underlying_price_source"] == "tradier_close"
    assert result["underlying_as_of"] is None


@pytest.mark.parametrize("minutes, source, delayed, seconds", [
    (0, "Nasdaq Real Time Price", False, 0), (15, "Delayed Quote", True, 900), (20, "Unknown", True, 1200),
    (None, "Unknown", None, None), ("garbage", "Unknown", None, None), (-1, "Unknown", None, None),
])
def test_yahoo_tells_its_delay_in_minutes(market, minutes, source, delayed, seconds):
    market.yahoo_quote = {"exchangeDataDelayedBy": minutes, "quoteSourceName": source}

    about = get_options_expirations("AAPL")["underlying_quote"]

    assert (about.get("is_delayed"), about.get("delay_seconds")) == (delayed, seconds)


@pytest.mark.parametrize("minutes, source", [(0, "Delayed Quote"), (15, "Nasdaq Real Time Price")])
def test_contradicting_signs_of_a_delay_claim_nothing(market, minutes, source):
    market.yahoo_quote = {"exchangeDataDelayedBy": minutes, "quoteSourceName": source}

    result = get_options_expirations("AAPL")

    assert result["underlying_quote"]["delay_status"] == "conflicting"
    assert "is_delayed" not in result["underlying_quote"]
    assert result["warnings"][0]["code"] == "underlying_quote_delay_conflict"
    assert result["warnings"][0]["details"] == {"exchangeDataDelayedBy": minutes, "quoteSourceName": source}
