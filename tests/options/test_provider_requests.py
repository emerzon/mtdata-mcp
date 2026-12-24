"""Which requests go to Yahoo and Tradier, how often, and with which pauses."""

import datetime as dt

import pytest

from mtdata.services.options_service import get_options_chain, get_options_expirations

from ._providers import answer


def _dates(market):
    return [
        dt.datetime.fromtimestamp(int(request.params["date"]), dt.timezone.utc).date().isoformat()
        if "date" in request.params else None for request in market.asked("yahoo")
    ]


def test_the_nearest_chain_takes_one_request(market):
    assert get_options_chain("AAPL", expiration="2026-12-18")["expiration"] == "2026-12-18"
    assert _dates(market) == [None]


def test_another_expiration_is_asked_for(market):
    assert get_options_chain("AAPL", expiration="2027-01-15")["expiration"] == "2027-01-15"
    assert _dates(market) == [None, "2027-01-15"]


@pytest.mark.parametrize("undated_first", [False, True])
def test_a_chain_of_another_expiration_is_never_shown(market, undated_first):
    reply = market._yahoo

    def wrong_date(request):
        body = reply(request)
        chain, = body["optionChain"]["result"][0]["options"]
        chain["expirationDate"] += 7 * 86400
        if undated_first and "date" not in request.params:
            del chain["expirationDate"]
        return answer(body)

    market.fails["yahoo"] = wrong_date

    assert get_options_chain("AAPL", expiration="2026-12-18")["error_code"] == "chain_expiration_mismatch"
    assert len(market.asked("yahoo")) == 2


@pytest.mark.parametrize("symbol, yahoo, tradier", [
    ("SPX", "^SPX", "SPX"), ("^SPX", "^SPX", "SPX"), ("VIX", "^VIX", "VIX"), ("NDX", "^NDX", "NDX"),
    ("BRK.B", "BRK-B", "BRK/B"), ("BRK/B", "BRK-B", "BRK/B"), ("AAPL", "AAPL", "AAPL"), ("^GSPC", "^GSPC", "GSPC"),
])
def test_each_provider_gets_its_own_spelling(market, symbol, yahoo, tradier):
    market.use("tradier", "key")
    result = get_options_expirations(symbol)
    asked = {request.params.get("symbol") or request.params["symbols"] for request in market.asked("tradier")}
    assert asked == {tradier}
    assert result["symbol"] == symbol
    assert result.get("provider_symbol") == (tradier if tradier != symbol else None)

    # The spelling also changes when Yahoo steps in.
    market.fails["tradier"] = answer("broken", 500)
    result = get_options_expirations(symbol)
    assert market.asked("yahoo")[-1].path.endswith(f"/{yahoo}")
    assert result["symbol"] == symbol
    assert result.get("provider_symbol") == (yahoo if yahoo != symbol else None)


def _busy(market, times, status=429, **headers):
    replies = iter([answer("slow down", status, **headers)] * times)
    market.fails["yahoo"] = lambda request: next(replies, None)


@pytest.mark.parametrize("headers, pauses", [({}, [0.5, 1.0]), ({"Retry_After": "2"}, [2.0, 2.0])])
@pytest.mark.parametrize("status", [429, 503])
def test_a_busy_yahoo_is_asked_again_after_a_short_pause(market, monkeypatch, headers, pauses, status):
    monkeypatch.setattr("mtdata.services.options_service._YAHOO_MIN_REQUEST_INTERVAL_SECONDS", 0.0)
    _busy(market, 2, status, **headers)

    assert get_options_expirations("AAPL")["success"] is True
    assert market.pauses == pauses


@pytest.mark.parametrize("wait, told", [
    ("3600", 3600), ("86400", 86400), ("6", 6), ("inf", None), ("-inf", None), ("nan", None), ("soon", None),
    ("Tue, 01 Dec 2026 17:00:00 GMT", 3600),
])
def test_nobody_waits_longer_than_five_seconds(market, monkeypatch, wait, told):
    monkeypatch.setattr("mtdata.services.options_service._YAHOO_MIN_REQUEST_INTERVAL_SECONDS", 0.0)
    _busy(market, 9, Retry_After=wait)

    result = get_options_expirations("AAPL")

    assert result["error_code"] == "options_provider_rate_limit"
    assert result.get("retry_after_seconds") == told
    assert sum(market.pauses) <= 5.0


def test_a_provider_that_is_down_can_say_for_how_long(market):
    _busy(market, 9, 503, Retry_After="120")

    result = get_options_expirations("AAPL")

    assert (result["error_code"], result["retry_after_seconds"]) == ("options_provider_unavailable", 120)


def test_yahoo_requests_are_a_second_apart(market, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("mtdata.services.options_service._time.monotonic", lambda: clock[0])

    get_options_expirations("AAPL")
    clock[0] += 0.25
    get_options_expirations("AAPL")

    assert market.pauses == [0.75]


def test_a_new_crumb_is_fetched_once_when_yahoo_wants_one(market):
    refused = []

    def reply(request):
        if request.path == "/v1/test/getcrumb":
            return answer("fresh")
        if request.path == "/":
            return answer("", 404)
        if request.params.get("crumb") != "fresh":
            refused.append(request)
            return answer("unauthorized", 401)

    market.fails["yahoo"] = reply

    assert get_options_expirations("AAPL")["success"] is True
    assert get_options_expirations("AAPL")["success"] is True
    assert len(refused) == 1


def test_a_refusal_in_spite_of_a_new_crumb_is_final(market):
    market.fails["yahoo"] = lambda request: (
        answer("fresh") if request.path == "/v1/test/getcrumb" else answer("unauthorized", 401)
    )

    assert get_options_expirations("AAPL")["error_code"] == "options_provider_auth"
    assert [request.path for request in market.requests].count("/v1/test/getcrumb") == 1


@pytest.mark.parametrize("crumb", ["", "<html>consent</html>", "x" * 300])
def test_without_a_crumb_the_request_ends_as_refused(market, crumb):
    market.fails["yahoo"] = lambda request: (
        answer(crumb) if request.path == "/v1/test/getcrumb" else answer("unauthorized", 401)
    )

    result = get_options_expirations("AAPL")

    assert result["error_code"] == "options_provider_auth"
    assert "Tradier" in result["remediation"]
    # What Yahoo sent instead of a crumb is not sent back.
    get_options_expirations("AAPL")
    assert all("crumb" not in request.params for request in market.requests)
