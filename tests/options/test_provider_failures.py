"""What users are told when Yahoo or Tradier does not answer as hoped."""

import json

import pytest
import requests

from mtdata.services.options_service import get_options_chain, get_options_expirations

from ._providers import answer


@pytest.fixture(params=[get_options_expirations, get_options_chain])
def ask(request):
    return request.param


@pytest.mark.parametrize("failure, code, words", [
    (requests.exceptions.ReadTimeout("url: https://x"), "options_provider_timeout", "did not answer within 15 seconds"),
    (requests.exceptions.ConnectionError("url: https://x"), "options_provider_unreachable", "could not be reached"),
    (answer("denied", 403), "options_provider_auth", "refused the request (HTTP 403)"),
    (answer("nothing here", 404), "options_data_not_found", "does not know this symbol"),
    (answer("slow down", 429), "options_provider_rate_limit", "too many requests"),
    (answer("broken", 502), "options_provider_unavailable", "HTTP 502"),
    (answer("bad", 400), "options_provider_error", "HTTP 400"),
    (answer("<html>"), "options_provider_error", "not JSON"),
    (answer([1, 2]), "options_provider_error", "unknown form"),
])
def test_each_kind_of_failure_has_its_code_and_plain_words(market, ask, failure, code, words):
    market.fails["yahoo"] = failure

    result = ask("AAPL")

    assert result["success"] is False
    assert result["error_code"] == code
    assert words in result["error"]
    assert result["remediation"]
    assert "provider_attempts" not in result
    # The address holds a session value of Yahoo.
    assert "http" not in json.dumps(result).replace("(HTTP", "").lower()
    assert "crumb" not in json.dumps(result)


def test_the_last_provider_decides_the_code_when_both_fail(market, ask):
    market.use("tradier", "key")
    market.fails = {"tradier": requests.exceptions.Timeout(), "yahoo": answer("slow down", 429, Retry_After="29.5")}

    result = ask("AAPL")

    assert result["error_code"] == "options_provider_rate_limit"
    assert result["retry_after_seconds"] == 30
    assert "Try again in 30 seconds" in result["remediation"]
    assert "Tradier did not answer" in result["error"]
    assert [(item["provider"], item["error_code"]) for item in result["provider_attempts"]] == [
        ("tradier", "options_provider_timeout"), ("yahoo", "options_provider_rate_limit"),
    ]
    # The key is set already.
    assert "MTDATA_OPTIONS_API_KEY" not in result["remediation"]


def test_a_refused_key_is_named_whether_yahoo_steps_in_or_not(market, ask):
    market.use("auto", "key")
    market.fails = {"tradier": answer("denied", 401), "yahoo": answer("broken", 500)}

    result = ask("AAPL")
    assert "Tradier refused the API key (HTTP 401)" in result["error"]
    assert result["remediation"].startswith("Check MTDATA_OPTIONS_API_KEY")

    del market.fails["yahoo"]
    assert "Tradier refused the API key (HTTP 401)" in ask("AAPL")["warnings"][0]


def test_yahoo_steps_in_and_the_answer_says_why(market, ask):
    market.use("tradier", None)

    result = ask("AAPL")

    assert result["success"] is True
    assert result["provider"] == "yahoo"
    assert result["configured_provider"] == "tradier"
    assert result["warnings"][0] == (
        "These data come from Yahoo. Tradier needs an API key, and MTDATA_OPTIONS_API_KEY is not set."
    )
    assert result["provider_attempts"][0]["error_code"] == "options_provider_auth"
    assert result["provider_attempts"][1] == {"provider": "yahoo", "success": True}


def test_an_answer_that_cannot_be_read_is_no_crash(market, ask):
    market.use("auto", "key")
    market.fails["tradier"] = answer({"expirations": "null"})
    assert ask("AAPL")["provider"] == "yahoo"

    market.fails["yahoo"] = answer("broken", 500)
    assert ask("AAPL")["provider_attempts"][0]["error"] == (
        "Tradier sent an answer that could not be read (AttributeError)."
    )


def test_warnings_keep_their_form_after_a_fallback(market, ask):
    market.use("tradier", None)
    market.yahoo_quote = {"exchangeDataDelayedBy": 0, "quoteSourceName": "Delayed Quote"}

    codes = [warning["code"] for warning in ask("AAPL")["warnings"] if isinstance(warning, dict)]

    assert "underlying_quote_delay_conflict" in codes


@pytest.mark.parametrize("name, meant", [("US500", "SPX"), ("USTEC", "NDX"), ("US30", "DJX"), ("SPXW", "SPX")])
def test_the_index_behind_a_broker_name_is_suggested(market, ask, name, meant):
    market.chains = {}

    result = ask(name)

    assert result["error_code"] == "options_data_not_found"
    assert result["did_you_mean"] == [meant]
    assert result["symbol"] == name


@pytest.mark.parametrize("provider, body", [
    ("yahoo", {"optionChain": {"result": [{"expirationDates": [], "quote": {"regularMarketPrice": 9.0}}]}}),
    ("tradier", {"expirations": None}),
])
def test_a_symbol_without_options_is_no_success(market, ask, provider, body):
    market.use("auto", "key" if provider == "tradier" else None)
    market.chains = {}
    market.fails[provider] = answer(body)

    result = ask("NOOPT")

    assert result["error_code"] == "options_data_not_found"
    assert f"{provider.title()} has no options for NOOPT." in result["error"]


def test_a_misspelled_provider_is_pointed_out(market, ask):
    market.use("yahho")

    result = ask("AAPL")

    assert result["provider"] == "yahoo"
    assert result["configured_provider"] == "yahho"
    assert "MTDATA_OPTIONS_PROVIDER='yahho' is no provider" in result["warnings"][0]


def test_another_symbol_is_suggested_only_if_the_symbol_is_the_problem(market, ask):
    market.fails["yahoo"] = answer("broken", 500)
    assert "did_you_mean" not in ask("US500")

    market.fails, market.chains = {}, {}
    result = ask("NOTAREAL")
    assert "did_you_mean" not in result
    assert "Check the symbol" in result["remediation"]


def test_an_expiration_that_is_not_listed_comes_with_those_that_are(market):
    market.use("auto", "key")

    result = get_options_chain("AAPL", expiration="2026-12-19")

    assert result["error_code"] == "options_expiration_not_listed"
    assert result["expirations"] == ["2026-12-18", "2027-01-15"]
    assert "2026-12-19" in result["error"]
    # Yahoo would list the same dates.
    assert not market.asked("yahoo")
