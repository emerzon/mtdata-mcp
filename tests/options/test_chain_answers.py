"""Which contracts options_chain shows, and what it says about them."""

import datetime as dt
import json
from inspect import unwrap

import pytest

from mtdata.core.options import options_chain, options_expirations

from ._providers import NEW_YORK, contract


def _chain(symbol="AAPL", **options):
    return unwrap(options_chain)(symbol, **options)


def _codes(chain):
    return [f"{row['side'][0]}{row['strike']:g}" for row in chain["options"]]


def test_one_contract_without_a_bid_changes_neither_verdict_nor_advice(market):
    rows = [contract(side, strike) for strike in range(200, 250, 5) for side in ("call", "put")]
    market.chains["2026-12-18"] = rows
    before = _chain()
    rows[0]["bid"] = 0.0
    after = _chain(limit=30)

    assert before["option_chain_quality"] == after["option_chain_quality"] == "quote_freshness_unavailable"
    assert before["warnings"] == after["warnings"] == [
        "Yahoo does not say how old its quotes are. The newest trade in this chain is 20s old. "
        "Check prices with your broker before you trade."
    ]
    assert "contracts_without_two_sided_quote" not in before
    assert after["contracts_without_two_sided_quote"] == 1


def test_a_closed_market_is_named_as_the_cause(market):
    market.now = dt.datetime(2026, 12, 1, 8, 0, tzinfo=NEW_YORK)
    market.chains["2026-12-18"] = [contract("call", 230.0, bid=0.0, ask=0.0, iv=0.00001)]

    chain = _chain()

    assert chain["option_chain_quality"] == "unusable"
    assert "9:30 to 16:00 New York time" in chain["warnings"][0]
    # That volatility stands for "none".
    assert "implied_volatility" not in chain["options"][0]


@pytest.mark.parametrize("filters, words", [
    ({"min_open_interest": 1_000_000}, "The largest open interest is 400"),
    ({"min_volume": 51}, "The largest volume is 50"),
    ({"min_strike": 300}, "They go from 210 to 250, -8.7% to 8.7% from the price"),
    ({"max_moneyness_pct": -20}, "They go from 210 to 250"),
    ({"min_strike": 225, "max_moneyness_pct": -5}, "They go from 230 to 250"),
])
def test_a_filter_that_leaves_nothing_is_named_with_what_is_there(market, filters, words):
    chain = _chain(**filters)

    assert chain["success"] is True
    assert chain["options"] == []
    assert chain["option_chain_quality"] == "no_contracts"
    assert words in chain["warnings"][0]
    assert chain["pagination"]["total"] == 0


def test_a_missing_side_is_named(market):
    market.chains["2026-12-18"] = [contract("call", 230.0)]

    assert "no puts" in _chain(option_type="put")["warnings"][0]


def test_moneyness_filters_need_a_price(market):
    market.spot = None

    chain = _chain(min_moneyness_pct=-50)

    assert chain["underlying_price"] is None
    assert "price of the underlying is missing" in chain["warnings"][0]
    assert all("moneyness_pct" not in row for row in _chain()["options"])


def test_the_ends_of_a_moneyness_range_belong_to_it(market):
    market.spot = 1.0
    market.chains["2026-12-18"] = [contract("call", strike) for strike in (0.899999999, 0.9, 1.1, 1.100000001)]

    chain = _chain(min_moneyness_pct=-10, max_moneyness_pct=10)

    assert _codes(chain) == ["c0.9", "c1.1"]
    assert [row["moneyness_pct"] for row in chain["options"]] == [-10.0, 10.0]


@pytest.mark.parametrize("sort_by, order", [
    ("nearest_strike", ["c230", "p230", "c220", "p220", "c240", "p240"]),
    ("strike", ["c210", "p210", "c220", "p220", "c230", "p230"]),
    ("moneyness_pct", ["c210", "p210", "c220", "p220", "c230", "p230"]),
    ("open_interest", ["p240", "c250", "c210", "p210", "c220", "p220"]),
    ("volume", ["c250", "p240", "c210", "p210", "c220", "p220"]),
])
def test_order_and_pages(market, sort_by, order):
    rows = {(row["side"], row["strike"]): row for row in market.chains["2026-12-18"]}
    rows["put", 240.0].update(open_interest=900, volume=60)
    rows["call", 250.0].update(open_interest=800, volume=70)

    first, second = (_chain(sort_by=sort_by, limit=4, offset=offset) for offset in (0, 4))

    assert (_codes(first) + _codes(second))[:6] == order
    assert first["pagination"]["has_more"] is True
    assert len({*_codes(first), *_codes(second)}) == 8
    assert "Each page is a new request, so prices can have moved since the last one." in second["warnings"]


def test_a_page_behind_the_end_is_empty_but_no_failure(market):
    chain = _chain(offset=40)

    assert chain["success"] is True
    assert chain["options"] == []
    assert chain["pagination"]["page_beyond_total"] is True


def test_the_short_answer_tells_common_facts_once(market):
    market.chains["2026-12-18"] = [
        contract(side, strike) for strike in range(180, 280, 5) for side in ("call", "put")
    ]
    short, full = _chain(limit=20), _chain(limit=20, detail="full")

    assert len(json.dumps(short)) < 0.4 * len(json.dumps(full))
    shared = short["shared_contract_status"]
    assert shared["contract_multiplier"] == 100
    assert shared["quote_usability_reason"] == "quote_timestamp_unavailable"
    for row, complete in zip(short["options"], full["options"], strict=True):
        assert not shared.keys() & row.keys()
        assert {**shared, **row}.items() <= complete.items()
    assert "shared_contract_status" not in full
    assert full["expirations"] == ["2026-12-18", "2027-01-15"]
    assert full["units"]["vega_per_vol_point"]


def test_a_single_contract_keeps_its_facts_to_itself(market):
    chain = _chain(limit=1)

    assert "shared_contract_status" not in chain
    assert chain["options"][0]["exercise_style"] == "american"


def test_the_verdict_is_about_the_contracts_that_are_shown(market):
    market.use("tradier", "key")
    market.chains["2026-12-18"] = [contract("call", 230.0), contract("call", 240.0, bid=0.0)]

    assert [_chain(limit=1, offset=offset)["option_chain_quality"] for offset in (0, 1)] == ["live_usable", "unusable"]


def test_the_short_answer_leaves_out_where_the_data_come_from(market):
    market.use("tradier", None)
    short, full = _chain(), _chain(detail="full")

    assert full["provider_attempts"]
    assert not {"provider_attempts", "retrieved_at", "underlying_price_source"} & short.keys()
    assert set(short["underlying_quote"]) == {"market_state", "is_delayed", "delay_seconds"}


def test_the_default_page_is_short_unless_details_are_wanted(market):
    market.chains["2026-12-18"] = [contract(side, float(k)) for k in range(100, 350) for side in ("call", "put")]

    assert len(_chain()["options"]) == 20
    assert len(_chain(detail="full")["options"]) == 200


def test_the_call_is_logged(market, caplog):
    with caplog.at_level("DEBUG", logger="mtdata.core.options"):
        _chain(expiration="2026-12-18")
        _chain("EURUSD")

    ends = [record.getMessage() for record in caplog.records if "event=finish" in record.getMessage()]
    assert "operation=options_chain success=True" in ends[0]
    assert "error_code=options_unsupported_symbol" in ends[1]


def test_what_the_provider_layer_warns_about_reaches_the_answer(market):
    market.use("tradier", None)
    market.yahoo_quote = {"exchangeDataDelayedBy": 0, "quoteSourceName": "Delayed Quote"}

    told = str(_chain()["warnings"])

    assert "Yahoo does not say how old its quotes are" in told
    assert "These data come from Yahoo. Tradier needs an API key" in told
    assert "underlying_quote_delay_conflict" in told


def test_what_differs_stays_with_its_contract(market):
    market.chains["2026-12-18"] = [contract("call", 230.0), contract("call", 240.0, bid=0.0)]

    chain = _chain()

    assert "quote_usability_reason" not in chain["shared_contract_status"]
    assert [row["quote_usability_reason"] for row in chain["options"]] == [
        "quote_timestamp_unavailable", "quote_one_sided",
    ]


@pytest.mark.parametrize("provider", ["yahoo", "tradier"])
def test_impossible_contracts_and_those_of_another_expiration_are_left_out(market, provider):
    market.use(provider, "key")
    market.chains["2026-12-18"] = [
        contract("call", 230.0), contract("call", 0.0), contract("put", -5.0),
        contract("put", 240.0, expiration="2027-01-15"),
    ]

    assert _codes(_chain()) == ["c230"]


@pytest.mark.parametrize("provider", ["yahoo", "tradier"])
def test_a_contract_that_is_sent_twice_is_shown_once(market, provider):
    market.use(provider, "key")
    # The others are contracts of their own, also if mtdata does not know the form of the code.
    roots = ("AAPL", "AAPL", "AAPL1", "1AAPL", "2AAPL")
    market.chains["2026-12-18"] = [contract("call", 230.0, root=root) for root in roots]

    assert {row["contract"].removesuffix("261218C00230000") for row in _chain()["options"]} == set(roots)
    assert len(_chain()["options"]) == 4


@pytest.mark.parametrize("provider", ["yahoo", "tradier"])
def test_an_empty_chain_is_a_failure(market, provider):
    market.use(provider, "key")
    market.chains["2026-12-18"] = []

    assert _chain()["error_code"] == "options_data_not_found"


def test_expirations_come_in_pages(market):
    market.chains = {f"2027-{month:02d}-15": [contract("call", 230.0)] for month in range(1, 13)}
    market.chains.update({f"2028-{month:02d}-15": [contract("call", 230.0)] for month in range(1, 13)})
    ask = unwrap(options_expirations)

    assert ask("AAPL")["expirations"][-1] == "2027-12-15"
    page = ask("AAPL", limit=3, offset=2)
    assert page["expirations"] == ["2027-03-15", "2027-04-15", "2027-05-15"]
    assert page["pagination"]["total"] == 24
    assert len(ask("AAPL", detail="full")["expirations"]) == 24
