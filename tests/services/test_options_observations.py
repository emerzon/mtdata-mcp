import pytest

from mtdata.services import options_service as options


@pytest.mark.parametrize("clock", [
    1700000000125, "1700000000125", 1700000000.125, "2023-11-14T22:13:20.125Z",
])
def test_tradier_quote_clocks_preserve_subsecond_age(monkeypatch, clock):
    monkeypatch.setattr(options._time, "time", lambda: 1700000001)
    quote = options._options_quote_metadata("tradier", {"last": 100, "trade_date": clock})
    contract = options._option_contract_market_metadata(last_trade_epoch=clock, bid=1, ask=2)
    assert quote["as_of"] == contract["contract_as_of"] == "2023-11-14T22:13:20.125000Z"
    assert quote["data_age_seconds"] == contract["contract_data_age_seconds"] == 0.875


@pytest.mark.parametrize("clock", [True, 10**30, float("inf"), "unknown"])
def test_malformed_provider_clocks_do_not_establish_freshness(clock):
    result = options._options_quote_metadata("tradier", {"last": 100, "trade_date": clock})
    assert result["freshness"] == "unknown"
    assert result["as_of"] is None
