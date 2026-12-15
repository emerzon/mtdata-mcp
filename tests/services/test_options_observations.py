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


def test_yahoo_expiration_calendar_counts_distinct_representable_dates(monkeypatch):
    monkeypatch.setattr(options, "_fetch_yahoo_options_payload", lambda *_: {
        "expirationDates": [True, 0, -1, 1e100, float("nan"), 1.5, 1700000001, 1700000000],
    })
    result = options._get_yahoo_options_expirations("AAPL")
    assert result["expirations"] == ["2023-11-14"]
    assert result["expiration_count"] == 1


def test_tradier_expiration_calendar_omits_invalid_dates_and_duplicates():
    dates = ["2026-02-29", None, "2026-01-16", " 2026-01-16 ", "20260220", "2026-02-20"]
    assert options._extract_tradier_expiration_dates({"expirations": {"date": dates}}) == [
        "2026-01-16", "2026-02-20",
    ]
