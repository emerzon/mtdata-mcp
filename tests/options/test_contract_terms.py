"""What one contract stands for: how many units, shares or cash, and when it can be exercised."""

import pytest

from mtdata.services.options_service import get_options_chain

from ._providers import contract


def _terms(market, provider, symbol, **values):
    market.use(*(("tradier", "key") if provider == "tradier" else ("yahoo", None)))
    market.symbol = symbol.removeprefix("^")
    market.chains = {"2026-12-18": [contract("call", 230.0, **values)]}
    row, = get_options_chain(symbol)["options"]
    return row["contract_multiplier"], row["settlement_type"], row["exercise_style"], row["deliverable"]


SHARES = (100, "physical", "american", "100 underlying shares")


@pytest.mark.parametrize("provider", ["yahoo", "tradier"])
@pytest.mark.parametrize("symbol, root, terms", [
    ("AAPL", "AAPL", SHARES),
    # Funds and shares whose names begin like an index
    ("SPXL", "SPXL", SHARES), ("SPXC", "SPXC", SHARES), ("VIXY", "VIXY", SHARES),
    ("SPX", "SPX", (100, "cash", "european", None)), ("SPX", "SPXW", (100, "cash", "european", None)),
    ("XSP", "XSP", (100, "cash", "european", None)), ("XND", "XND", (100, "cash", "european", None)),
    ("VIX", "VIXW", (100, "cash", "european", None)),
    ("OEX", "OEX", (100, "cash", "american", None)), ("XEO", "XEO", (100, "cash", "european", None)),
])
def test_the_root_of_the_code_decides(market, provider, symbol, root, terms):
    assert _terms(market, provider, symbol, root=root) == terms


@pytest.mark.parametrize("provider", ["yahoo", "tradier"])
def test_an_unknown_index_never_promises_shares(market, provider):
    market.kind = "index"

    assert _terms(market, provider, "^BKX", root="BKX") == (100, None, None, None)


def test_the_spelling_of_an_index_is_enough(market):
    market.yahoo_quote = {"quoteType": None}

    assert _terms(market, "yahoo", "^BKX", root="BKX") == (100, None, None, None)


@pytest.mark.parametrize("size, root, multiplier, status", [
    (100, None, 100, "standard"),
    (10, None, 10, "from_provider"),
    (100, "AAPL1", 100, "from_provider"),  # After a split or merger: 100 units of something else
    (None, None, None, "unavailable_provider_metadata_missing"),
    ("MINI", None, None, "unavailable_nonstandard_or_adjusted"),
    (0, None, None, "unavailable_provider_metadata_missing"),
])
def test_only_a_standard_contract_delivers_100_shares(market, size, root, multiplier, status):
    market.use("tradier", "key")
    market.chains["2026-12-18"] = [contract("put", 230.0, size=size, root=root)]

    row, = get_options_chain("AAPL")["options"]

    assert (row["contract_multiplier"], row["multiplier_status"]) == (multiplier, status)
    assert (row["deliverable"] is not None) is (status == "standard")
