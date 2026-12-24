"""When a quote counts as current. Tradier says when an option was quoted, Yahoo only when it was traded."""

import datetime as dt
from inspect import unwrap

import pytest
import requests

from mtdata.core.options import options_chain

from ._providers import NEW_YORK, contract

HOUR = 3600.0


def _chain(symbol="AAPL", **options):
    return unwrap(options_chain)(symbol, detail="full", **options)


@pytest.fixture
def tradier(market):
    market.use("tradier", "key")
    return market


def test_a_fresh_quote_is_usable_however_old_the_last_trade(tradier):
    tradier.chains["2026-12-18"] = [contract("call", 230.0, trade_age=48 * HOUR), contract("put", 230.0)]

    chain = _chain()

    assert chain["option_chain_quality"] == "live_usable"
    assert "warnings" not in chain
    assert chain["quotes_as_of"] == "2026-12-01T15:59:58Z"
    call = chain["options"][0]
    assert call["quote_usable_for_live_analysis"] is True
    assert call["quote_as_of"] == "2026-12-01T15:59:58Z"
    assert call["quote_age_seconds"] == 2
    assert call["last_trade_at"] == "2026-11-29T16:00:00Z"


@pytest.mark.parametrize("quiet_for, usable", [(1.4 * HOUR, True), (1.6 * HOUR, False), (20 * HOUR, False)])
def test_a_quote_that_stands_since_this_morning_is_current(tradier, quiet_for, usable):
    # It is 11:00, 90 minutes after the open. The other contract shows that the feed is alive.
    tradier.chains["2026-12-18"] = [contract("call", 230.0), contract("call", 250.0, quote_age=quiet_for)]

    chain = _chain()

    assert chain["options"][1]["quote_usable_for_live_analysis"] is usable
    assert chain["options"][1].get("quote_usability_reason") == (None if usable else "quote_timestamp_stale")
    assert chain["option_chain_quality"] == ("live_usable" if usable else "partially_usable")


def test_a_delayed_feed_is_not_current(tradier):
    tradier.chains["2026-12-18"] = [contract("call", 230.0, quote_age=901.0), contract("call", 240.0, quote_age=950.0)]

    chain = _chain()

    assert chain["option_chain_quality"] == "unusable"
    assert "2 of 2 contracts have no current quote" in chain["warnings"][0]


def test_quotes_of_the_last_session_are_not_current(tradier):
    tradier.now = dt.datetime(2026, 12, 1, 18, 0, tzinfo=NEW_YORK)
    tradier.chains["2026-12-18"] = [contract("call", 230.0, quote_age=2 * HOUR)]

    chain = _chain()

    assert chain["option_chain_quality"] == "unusable"
    assert "9:30 to 16:00 New York time" in chain["warnings"][0]


def test_a_missing_time_is_not_taken_for_now(tradier):
    tradier.chains["2026-12-18"] = [contract("call", 230.0), contract("call", 240.0, quote_age=None)]

    row = _chain()["options"][1]

    assert row["quote_usability_reason"] == "quote_timestamp_unavailable"
    assert row["quote_as_of"] is None


@pytest.mark.parametrize("bid, ask, reason", [
    (0.0, 0.05, "quote_one_sided"), (0.0, 0.0, "quote_zero_sided"), (None, 1.0, "quote_unavailable"),
    (2.0, 1.0, "quote_crossed"), (True, 2.0, "quote_unavailable"), (1.0, float("inf"), "quote_unavailable"),
])
@pytest.mark.parametrize("provider", ["yahoo", "tradier"])
def test_a_quote_needs_two_sides(market, provider, bid, ask, reason):
    market.use(provider, "key")
    market.chains["2026-12-18"] = [contract("put", 230.0, bid=bid, ask=ask)]

    chain = _chain()

    assert chain["options"][0]["quote_usability_reason"] == reason
    assert chain["option_chain_quality"] == "unusable"
    assert chain["contracts_without_two_sided_quote"] == 1


def test_filters_by_quote_work_with_tradier(tradier):
    tradier.chains["2026-12-18"] = [
        contract("call", 220.0, bid=0.0), contract("call", 230.0, quote_age=60.0), contract("call", 240.0),
    ]

    assert [row["strike"] for row in _chain(quote_usable_only=True)["options"]] == [230.0, 240.0]
    assert [row["strike"] for row in _chain(max_quote_age_seconds=30)["options"]] == [220.0, 240.0]
    nothing = _chain(max_quote_age_seconds=1)
    assert nothing["options"] == []
    assert "The newest quote is 2 seconds old" in nothing["warnings"][0]


@pytest.mark.parametrize("wanted", [{"quote_usable_only": True}, {"max_quote_age_seconds": 900}])
def test_filters_by_quote_are_refused_where_the_time_is_unknown(market, wanted):
    refused = _chain(**wanted)
    assert refused["error_code"] == "capability_unavailable"
    assert not market.requests

    # Yahoo steps in for Tradier.
    market.use("tradier", "key")
    market.fails["tradier"] = requests.exceptions.Timeout()
    refused = _chain(**wanted)
    assert refused["success"] is False
    assert refused["error_code"] == "capability_unavailable"
    assert "Tradier did not answer" in refused["error"]
