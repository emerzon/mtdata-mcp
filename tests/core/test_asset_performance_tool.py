from __future__ import annotations

import pytest

from mtdata.core.asset_performance import asset_performance
from mtdata.services.finviz.api import _drop_duplicate_day_week_performance
from mtdata.services.finviz.utils import finviz_percent_value, to_float_or_none


def _unwrap(fn):
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__
    return fn


def test_asset_performance_forex_stamps_research_quote_role(monkeypatch) -> None:
    monkeypatch.setattr(
        "mtdata.core.finviz.finviz_forex",
        lambda **kwargs: {"success": True, "pairs": [{"symbol": "EURUSD"}]},
    )

    result = _unwrap(asset_performance)(universe="forex")

    assert result["success"] is True
    assert result["providers_used"] == ["finviz"]
    assert result["universe"] == "forex"
    assert result["quote_role"] == "research_context_not_live_broker_quote"


def test_asset_performance_rejects_inapplicable_universe_selectors(monkeypatch) -> None:
    monkeypatch.setattr(
        "mtdata.core.finviz.finviz_insider_activity",
        lambda **_kwargs: pytest.fail("insider must not fetch with a symbol"),
    )

    result = _unwrap(asset_performance)(universe="insider", symbol="AAPL")

    assert result["success"] is False
    assert result["error_code"] == "incompatible_parameters"
    assert result["details"]["invalid"] == ["symbol"]


def test_asset_performance_infers_crypto_universe_from_btcusd(monkeypatch) -> None:
    captured = {}

    def _fake_crypto(**kwargs):
        captured.update(kwargs)
        return {
            "success": True,
            "items": [{"symbol": "BTC", "name": "Bitcoin"}],
            "requested_symbol": kwargs.get("symbol"),
            "provider_symbol": "BTC",
        }

    monkeypatch.setattr("mtdata.core.finviz.finviz_crypto", _fake_crypto)
    monkeypatch.setattr(
        "mtdata.core.finviz.finviz_forex",
        lambda **_kwargs: pytest.fail("BTCUSD must not use the forex adapter"),
    )

    result = _unwrap(asset_performance)(symbol="BTCUSD")

    assert captured["symbol"] == "BTCUSD"
    assert result["success"] is True
    assert result["universe"] == "crypto"


def test_asset_performance_names_universe_for_metal_symbol() -> None:
    result = _unwrap(asset_performance)(symbol="XAUUSD")

    assert result["success"] is False
    assert result["error_code"] == "asset_performance_universe_mismatch"
    assert "--universe futures" in result["remediation"]
    assert "GOLD" in result["remediation"]


@pytest.mark.parametrize("universe", ["forex", "futures"])
@pytest.mark.parametrize(
    "symbol,provider_symbol",
    [("XAUUSD", "GOLD"), ("XAU", "GOLD"), ("XAGUSD", "SILVER"), ("XAG", "SILVER")],
)
def test_metal_recovery_names_the_required_symbol(monkeypatch, universe, symbol, provider_symbol):
    calls = []

    def fake_futures(**kwargs):
        calls.append(kwargs["symbol"])
        assert kwargs["symbol"] == provider_symbol
        return {"success": True, "items": [{"name": provider_symbol}]}

    monkeypatch.setattr("mtdata.core.finviz.finviz_futures", fake_futures)
    rejected = _unwrap(asset_performance)(symbol=symbol, universe=universe)

    assert rejected["success"] is False
    assert calls == []
    assert f"mtdata-cli asset_performance {provider_symbol} --universe futures" in rejected["remediation"]
    assert "spot metal" in rejected["remediation"]
    recovered = _unwrap(asset_performance)(symbol=provider_symbol, universe="futures")
    assert recovered["success"] is True
    assert recovered["items"] == [{"name": provider_symbol}]


def test_futures_contract_ticker_passes_through(monkeypatch):
    monkeypatch.setattr(
        "mtdata.core.finviz.finviz_futures",
        lambda **kwargs: {"success": True, "items": [{"symbol": kwargs["symbol"]}]},
    )
    result = _unwrap(asset_performance)(symbol="GC", universe="futures")
    assert result["items"][0]["symbol"] == "GC"


def test_asset_performance_forwards_crypto_symbol_filter(monkeypatch) -> None:
    captured = {}

    def _fake_crypto(**kwargs):
        captured.update(kwargs)
        return {
            "success": True,
            "items": [{"symbol": "BTC", "name": "Bitcoin"}],
            "requested_symbol": kwargs.get("symbol"),
            "provider_symbol": "BTC",
        }

    monkeypatch.setattr("mtdata.core.finviz.finviz_crypto", _fake_crypto)

    result = _unwrap(asset_performance)(universe="crypto", symbol="BTCUSD")

    assert captured["symbol"] == "BTCUSD"
    assert result["success"] is True
    assert result["requested_symbol"] == "BTCUSD"
    assert result["provider_symbol"] == "BTC"


def test_asset_performance_rank_by_is_applied_before_paging(monkeypatch) -> None:
    captured = {}

    def _fake_forex(**kwargs):
        captured.update(kwargs)
        return {
            "success": True,
            "items": [{"symbol": "GBPUSD", "perf_day_pct": 1.2}],
            "rank_by": kwargs.get("rank_by"),
            "order": kwargs.get("order") or "desc",
            "selection_order": "perf_day_pct_descending",
        }

    monkeypatch.setattr("mtdata.core.finviz.finviz_forex", _fake_forex)

    result = _unwrap(asset_performance)(
        universe="forex",
        rank_by="day",
        limit=1,
    )

    assert captured["rank_by"] == "day"
    assert captured["limit"] == 1
    assert result["rank_by"] == "day"
    assert result["order"] == "desc"
    assert result["selection_order"] == "perf_day_pct_descending"


def test_asset_performance_rejects_non_day_futures_rank(monkeypatch) -> None:
    def _boom():
        raise AssertionError("unsupported futures rank must fail before fetch")

    monkeypatch.setattr(
        "mtdata.core.finviz.markets.get_futures_performance",
        _boom,
    )

    result = _unwrap(asset_performance)(universe="futures", rank_by="week")

    assert result["success"] is False
    assert result["error_code"] == "finviz_futures_unsupported_rank_by"
    assert result["valid_values"]["rank_by"] == ["day"]


def test_asset_performance_order_requires_rank_by() -> None:
    result = _unwrap(asset_performance)(universe="forex", order="asc")

    assert result["success"] is False
    assert result["error_code"] == "parameter_dependency_missing"
    assert result["details"] == {"parameter": "order", "requires": ["rank_by"]}


def test_asset_performance_normalizes_provider_error_operation(monkeypatch) -> None:
    monkeypatch.setattr(
        "mtdata.core.finviz.finviz_crypto",
        lambda **_kwargs: {
            "success": False,
            "error": "unsupported quote",
            "operation": "finviz_crypto",
        },
    )

    result = _unwrap(asset_performance)(universe="crypto", symbol="BTC/EUR")

    assert result["operation"] == "asset_performance"
    assert result["provider_operation"] == "finviz_crypto"


def test_asset_performance_rejects_rank_by_for_insider(monkeypatch) -> None:
    monkeypatch.setattr(
        "mtdata.core.finviz.finviz_insider_activity",
        lambda **_kwargs: pytest.fail("insider must not fetch with rank_by"),
    )

    result = _unwrap(asset_performance)(universe="insider", rank_by="day")

    assert result["success"] is False
    assert result["error_code"] == "incompatible_parameters"
    assert "rank_by" in result["details"]["invalid"]


def test_asset_performance_rejects_insider_offset(monkeypatch) -> None:
    monkeypatch.setattr(
        "mtdata.core.finviz.finviz_insider_activity",
        lambda **_kwargs: pytest.fail("insider must not fetch with offset"),
    )

    result = _unwrap(asset_performance)(universe="insider", offset=999)

    assert result["success"] is False
    assert result["error_code"] == "incompatible_parameters"
    assert result["details"]["invalid"] == ["offset"]


@pytest.mark.parametrize("value", [float("inf"), "-inf", "1e400%", float("nan"), True])
def test_nonfinite_provider_inputs_never_create_price_metadata(monkeypatch, value):
    assert to_float_or_none(value) is None
    monkeypatch.setattr(
        "mtdata.core.finviz.markets.get_crypto_performance",
        lambda: {"success": True, "coins": [{"Ticker": "BTC", "Price": value, "Perf Day": value}]},
    )
    result = _unwrap(asset_performance)(universe="crypto")
    assert result["items"] == [{"symbol": "BTC"}]
    assert "price_currency" not in result
    assert "price_source" not in result
    monkeypatch.setattr(
        "mtdata.core.finviz.markets.get_forex_performance",
        lambda: {"success": True, "pairs": [{"Pair": "GBP/USD", "Price": value}]},
    )
    forex = _unwrap(asset_performance)(universe="forex")
    assert "price_currency" not in forex["items"][0]


def test_percentage_conversion_overflow_and_subpenny_price_display(monkeypatch):
    assert finviz_percent_value(1e308) is None
    monkeypatch.setattr(
        "mtdata.core.finviz.markets.get_crypto_performance",
        lambda: {"success": True, "coins": [{"Ticker": "COIN", "Price": "1.25e-10"}]},
    )
    result = _unwrap(asset_performance)(universe="crypto")
    assert result["items"][0]["price"] == 1.25e-10


@pytest.mark.parametrize("order", ["asc", "desc"])
def test_ranked_pages_count_only_real_observations(monkeypatch, order):
    rows = [
        {"Ticker": "A", "perf_day_pct": "NaN"}, {"Ticker": "B", "perf_day_pct": "inf"},
        {"Ticker": "C", "Perf Day": "-"}, {"Ticker": "D", "perf_day_pct": False},
    ]
    monkeypatch.setattr(
        "mtdata.core.finviz.markets.get_crypto_performance",
        lambda: {"success": True, "coins": rows},
    )
    run = _unwrap(asset_performance)
    unavailable = run(universe="crypto", rank_by="day", order=order)
    assert unavailable["error_code"] == "finviz_crypto_rank_by_unavailable"
    assert unavailable["details"]["available"] == []
    rows.append({"Ticker": "E", "Perf Day": 0})
    ranked = run(universe="crypto", rank_by="day", order=order)
    assert ranked["items"] == [{"symbol": "E", "perf_day_pct": 0.0}]
    assert ranked["pagination"]["total"] == 1
    assert ranked["unranked_count"] == 4
    unranked = run(universe="crypto")
    assert unranked["count"] == 5
    assert all("perf_day_pct" not in row for row in unranked["items"][:4])


@pytest.mark.parametrize("detail", ["compact", "full"])
@pytest.mark.parametrize("order, first", [("asc", "A"), ("desc", "C")])
def test_horizon_ranking_uses_unrounded_percentages_across_provider_formats(monkeypatch, detail, order, first):
    rows = [
        {"Ticker": "B", "Perf Day": 0.010000002},
        {"Ticker": "A", "Perf Day": "1.0000001%"},
        {"Ticker": "C", "perf_day_pct": 1.0000003},
    ]
    monkeypatch.setattr(
        "mtdata.core.finviz.markets.get_crypto_performance",
        lambda: {"success": True, "coins": rows},
    )
    run = _unwrap(asset_performance)
    args = dict(universe="crypto", rank_by="day", order=order, limit=1, detail=detail)
    best = run(**args)["items"][0]
    assert best["symbol"] == first
    assert best["perf_day_pct"] == 1.0
    assert run(**args, offset=1)["items"][0]["symbol"] == "B"


@pytest.mark.parametrize("universe, key, requested, provider", [
    ("crypto", "coins", "BTCUSD", "BTC"), ("forex", "pairs", "EUR/USD", "EURUSD"),
    ("futures", "futures", "GOLD", "GC"),
])
def test_page_beyond_symbol_matches_still_reports_provider_identity(monkeypatch, universe, key, requested, provider):
    rows = [{"Ticker": provider, "Name": requested, "Perf Day": "1%"}]
    monkeypatch.setattr(
        f"mtdata.core.finviz.markets.get_{universe}_performance",
        lambda: {"success": True, key: rows},
    )
    run = _unwrap(asset_performance)
    result = run(universe=universe, symbol=requested, offset=1, rank_by="day")
    assert result["pagination"]["total"] == 1
    assert result["items"] == []
    assert result["symbol"] == provider
    assert "row matched" not in str(result.get("warnings"))
    rows.clear()
    missing = run(universe=universe, symbol=requested, rank_by="day")
    assert "row matched" in str(missing["warnings"])


def test_non_forex_count_excludes_other_pairs_and_unranked_rows(monkeypatch):
    monkeypatch.setattr(
        "mtdata.core.finviz.markets.get_forex_performance",
        lambda: {"success": True, "pairs": [
            {"Pair": "EUR/USD", "Perf Day": "1%"}, {"Pair": "GBP/USD"}, {"Pair": "GOLD"},
        ]},
    )
    result = _unwrap(asset_performance)(symbol="EURUSD", rank_by="day", detail="full")
    assert result["meta"]["stats"]["filtered_non_forex"] == 1


def test_explicit_percentage_fields_override_fraction_aliases_without_rescaling(monkeypatch):
    monkeypatch.setattr(
        "mtdata.core.finviz.markets.get_crypto_performance",
        lambda: {"success": True, "coins": [
            {"Ticker": "A", "Perf %": "1.2%"},
            {"Ticker": "B", "Perf": 0.015},
            {"Ticker": "C", "Perf Day": 0.02, "perf_day_pct": 0.5, "perf_week_pct": 0.8, "Perf WTD": 0.5},
        ]},
    )
    result = _unwrap(asset_performance)(universe="crypto", rank_by="day")
    assert [(row["symbol"], row["perf_day_pct"]) for row in result["items"]] == [
        ("B", 1.5), ("A", 1.2), ("C", 0.5),
    ]
    assert result["items"][-1]["perf_week_pct"] == 0.8
    assert "perf_week_basis" not in result["items"][-1]


def test_duplicate_week_detection_respects_units_and_independent_week_to_date():
    rows = [{"Perf Day": 0.012, "Perf Week": "1.2%", "Perf WTD": "2%"}]
    assert _drop_duplicate_day_week_performance(rows)
    assert rows == [{"Perf Day": 0.012, "Perf WTD": "2%"}]


@pytest.mark.parametrize("other", [
    {"Perf Week": "0.5%"}, {"Perf Week": 0.01, "Perf Day": "0.01%"},
    {"Perf Week": 0.0100000001, "Perf Day": 0.01},
])
def test_weekly_column_survives_partial_or_unequal_day_observations(other):
    rows = [{"Perf Week": None, "Perf Day": None}, {"Perf Week": 0, "Perf Day": 0}, other]
    assert not _drop_duplicate_day_week_performance(rows)
    assert "Perf Week" in rows[-1]
