import json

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


def _yahoo_chain(monkeypatch, slices, spot=100):
    monkeypatch.setattr(options, "_fetch_yahoo_options_payload", lambda *_: {
        "expirationDates": [1700000000], "quote": {"regularMarketPrice": spot}, "options": slices,
    })
    return options._get_yahoo_options_chain(
        symbol="AAPL", expiration="2023-11-14", option_type="call",
        min_open_interest=0, min_volume=0, limit=10, offset=0,
    )


def test_provider_slice_and_individual_contracts_must_match_selected_expiration(monkeypatch):
    other = {"expirationDate": 1700100000, "calls": [{"strike": 80}]}
    assert _yahoo_chain(monkeypatch, [other])["error_code"] == "chain_expiration_mismatch"
    wanted = {"expirationDate": 1700000000, "calls": [
        {"strike": 90, "expiration": 1700100000}, {"strike": 100, "expiration": 1700000000},
    ]}
    result = _yahoo_chain(monkeypatch, [other, wanted])
    assert [row["strike"] for row in result["options"]] == [100]
    contracts = options._normalize_tradier_options(
        [{"option_type": "call", "strike": 90, "expiration_date": "2023-11-15"}],
        option_type="call", min_open_interest=0, min_volume=0, underlying_price=100, expiration="2023-11-14",
    )
    assert contracts == []


def test_tradier_close_does_not_borrow_last_trade_timestamp(monkeypatch):
    monkeypatch.setattr(options, "_fetch_tradier_expirations_payload", lambda *_: {
        "expirations": {"date": "2026-12-18"},
    })
    monkeypatch.setattr(options, "_fetch_tradier_quote_payload", lambda *_: {
        "quotes": {"quote": {"last": float("inf"), "close": 104, "trade_date": 1700000000}},
    })
    result = options._get_tradier_options_expirations("AAPL")
    assert result["underlying_price"] == 104
    assert result["underlying_price_source"] == "tradier_close"
    assert result["underlying_as_of"] is None
    assert result["underlying_data_stale"] is None


@pytest.mark.parametrize("spot", [True, float("inf"), -1, None])
def test_missing_underlying_cannot_imply_moneyness(monkeypatch, spot):
    result = _yahoo_chain(monkeypatch, [{"calls": [{"strike": 90}]}], spot=spot)
    assert result["underlying_price"] is None
    assert "moneyness_pct" not in result["options"][0]
    assert result["options"][0]["in_the_money"] is None
    row, = options._normalize_tradier_options(
        [{"option_type": "call", "strike": 90}],
        option_type="call", min_open_interest=0, min_volume=0, underlying_price=spot,
    )
    assert row["in_the_money"] is None


def test_option_normalizers_keep_invalid_observations_out_of_quote_quality(monkeypatch):
    rows = [
        {"strike": float("inf")}, {"strike": True},
        {"strike": 100, "bid": True, "ask": 2, "impliedVolatility": True, "greeks": {"delta": float("inf")}},
    ]
    yahoo = _yahoo_chain(monkeypatch, [{"calls": rows}])
    tradier = options._normalize_tradier_options(
        [dict(row, option_type="call") for row in rows],
        option_type="call", min_open_interest=0, min_volume=0, underlying_price=99,
    )
    for contracts in (yahoo["options"], tradier):
        row, = contracts
        assert row["quote_quality"] == "unavailable"
        assert row["bid"] is None
        assert row["implied_volatility"] is None
        json.dumps(row, allow_nan=False)


def test_moneyness_filters_include_decimal_endpoints_without_rounding_outsiders_in():
    strikes = [0.899999999, 0.9, 1.1, 1.100000001]
    available, page, _ = options._select_option_page(
        [{"strike": strike, "side": "call"} for strike in strikes],
        option_type="call", underlying_price=1, min_moneyness_pct=-10, max_moneyness_pct=10,
        limit=1, offset=1, sort_by="moneyness_pct",
    )
    assert [row["strike"] for row in available] == [0.9, 1.1]
    assert page[0]["strike"] == 1.1
    assert page[0]["moneyness_pct"] == 10
