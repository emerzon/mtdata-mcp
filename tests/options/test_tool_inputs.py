"""What the options tools accept, and what they refuse before they ask a provider."""

from inspect import unwrap

import pytest

from mtdata.core import options

SYMBOL_TOOLS = ("options_expirations", "options_chain", "options_heston_calibrate")


def _call(tool, *args, **kwargs):
    return unwrap(getattr(options, tool))(*args, **kwargs)


@pytest.mark.parametrize("typed, asked", [
    ("aapl", "AAPL"), (" AAPL.NAS ", "AAPL"), ("AAPL.NAS-24", "AAPL"), ("MSFT_US", "MSFT"), ("BRK.B", "BRK-B"),
    ("BRK.B.NYSE", "BRK-B"), ("SPX", "^SPX"), ("^SPX", "^SPX"),
])
def test_the_additions_of_a_broker_are_removed(market, typed, asked):
    _call("options_expirations", typed)

    assert market.requests[0].path.endswith(f"/{asked}")


@pytest.mark.parametrize("tool", SYMBOL_TOOLS)
@pytest.mark.parametrize("symbol, code, words", [
    ("VOD.L", "options_unsupported_symbol", "does not look like a US listing"),
    ("SHOP.TO", "options_unsupported_symbol", "does not look like a US listing"),
    # An ending that mtdata does not know: this one is a listing at Nasdaq, so the answer must not deny it.
    ("AAPL.XNAS", "options_unsupported_symbol", "does not look like a US listing"),
    ("EURUSD", "options_unsupported_symbol", "has no options here"),
    ("BTCUSD", "options_unsupported_symbol", "has no options here"),
    ("", "invalid_symbol", "must be a ticker"), ("A B", "invalid_symbol", "must be a ticker"),
    ("$(rm)", "invalid_symbol", "must be a ticker"), ("AAPL?query=1", "invalid_symbol", "must be a ticker"),
])
def test_other_symbols_are_refused(market, tool, symbol, code, words):
    result = _call(tool, symbol)

    assert result["success"] is False
    assert result["error_code"] == code
    assert result["parameter"] == "symbol"
    assert words in result["error"]
    assert not market.requests


@pytest.mark.parametrize("tool, parameter, value", [
    ("options_expirations", "offset", -1), ("options_expirations", "limit", 0),
    ("options_chain", "limit", True), ("options_chain", "offset", 1.5), ("options_chain", "min_volume", float("inf")),
    ("options_chain", "min_open_interest", -1), ("options_chain", "max_strike", float("inf")),
    ("options_chain", "min_moneyness_pct", float("-inf")), ("options_chain", "max_quote_age_seconds", float("nan")),
    ("options_chain", "sort_by", "delta"), ("options_chain", "option_type", "straddle"),
    ("options_heston_calibrate", "max_contracts", 5.2), ("options_heston_calibrate", "max_contracts", 4),
    ("options_heston_calibrate", "risk_free_rate", float("nan")), ("options_heston_calibrate", "dividend_yield", True),
])
def test_wrong_settings_are_named(market, tool, parameter, value):
    result = _call(tool, "AAPL", **{parameter: value})

    assert result["success"] is False
    assert result["error_code"] == "invalid_input"
    assert result["parameter"] == parameter
    assert not market.requests


@pytest.mark.parametrize("name", ["strike", "moneyness_pct"])
def test_a_range_must_not_be_upside_down(market, name):
    low, high = (f"min_{name}", f"max_{name}")

    assert _call("options_chain", "AAPL", **{low: 5, high: 5})["success"] is True
    market.requests.clear()
    result = _call("options_chain", "AAPL", **{low: 6, high: 5})
    assert result["error_code"] == "invalid_input"
    assert result["error"] == f"{low} is larger than {high}."
    assert not market.requests


@pytest.mark.parametrize("tool", ["options_chain", "options_heston_calibrate"])
@pytest.mark.parametrize("value", ["GTC", "2026-02-30", "2026/12/18", "20261218", "0d", "3w"])
def test_an_expiration_is_a_date_or_a_distance(market, tool, value):
    result = _call(tool, "AAPL", expiration=value)

    assert result["error_code"] == "invalid_expiration"
    assert "30d" in result["error"]
    assert not market.requests


def test_a_distance_may_be_written_in_capitals(market):
    assert _call("options_chain", "AAPL", expiration="45D")["expiration"] == "2027-01-15"


def test_help_texts_name_the_defaults_and_conventions():
    from mtdata.core.param_help import COMMAND_PARAM_HELP_OVERRIDES as HELP

    assert "nearest 12" in HELP["options_expirations", "limit"]
    assert "20" in HELP["options_chain", "limit"]
    assert "risk-free rate r" in HELP["options_barrier_price", "risk_free_rate"]
    assert "foreign/base" in HELP["options_barrier_price", "dividend_yield"]
    assert "Tradier" in HELP["options_chain", "quote_usable_only"]


def test_help_texts_reach_assistants_whole():
    from mtdata.core.param_help import COMMAND_PARAM_HELP_OVERRIDES as HELP
    from mtdata.core.schema_attach import _concise_schema_description as shorten

    # The public schema leaves out the sentences at the end of a long text.
    assert [key for key, text in HELP.items() if key[0].startswith("options_") and shorten(text) != text] == []
