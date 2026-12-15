from inspect import unwrap

import pytest

from mtdata.core import denoise, forecast, indicators, tools
from mtdata.core.symbols import catalog, scan


@pytest.mark.parametrize("field, value", [
    ("offset", False), ("limit", True), ("limit", 2.5), ("offset", -0.5),
    ("limit", "1.00000000000000001"), ("offset", float("inf")),
])
def test_catalog_pages_reject_inexact_controls(monkeypatch, field, value):
    monkeypatch.setattr(denoise, "_denoise_methods", lambda **kwargs: [])
    monkeypatch.setattr(indicators, "_list_ta_indicators", lambda **kwargs: [])
    monkeypatch.setattr(forecast, "_get_forecast_methods_snapshot", lambda: {})
    for list_page in (
        unwrap(tools.tools_list), unwrap(denoise.denoise_list_methods), unwrap(indicators.indicators_list),
        forecast._forecast_list_methods_impl, lambda **kw: forecast._forecast_list_library_models_impl("native", **kw),
    ):
        result = list_page(**{field: value})
        assert field in result["error"], list_page


def test_indicator_page_preserves_exact_large_offsets(monkeypatch):
    monkeypatch.setattr(indicators, "_list_ta_indicators", lambda **kwargs: [{"name": "rsi"}])
    offset = 2**53 + 1
    result = unwrap(indicators.indicators_list)(offset=str(offset), limit="2.0")
    assert result["pagination"]["offset"] == offset
    assert result["pagination"]["returned"] == 0


@pytest.mark.parametrize("detail", ["compact", "standard", "full"])
def test_indicator_discovery_counts_only_named_records_and_parameters(monkeypatch, detail):
    rows = [
        None, {}, {"name": 3}, {"name": "  "}, {"name": "z", "category": 42, "params": True},
        {"name": " rsi ", "category": " momentum ", "params": [False, {}, {"name": " length ", "default": 14}]},
    ]
    monkeypatch.setattr(indicators, "_list_ta_indicators", lambda **kwargs: rows)
    page = unwrap(indicators.indicators_list)(search_term="  ", detail=detail)
    assert page["pagination"]["total"] == 2
    assert [(row["name"], row["params_count"]) for row in page["data"]] == [("rsi", 1), ("z", 0)]
    match = unwrap(indicators.indicators_list)(category="momentum", detail=detail)
    assert match["pagination"]["total"] == 1
    described = unwrap(indicators.indicators_describe)(" RSI ", detail=detail)["indicator"]
    assert described["params"] == [{"name": "length", "default": 14}]


@pytest.mark.parametrize("detail", ["compact", "standard", "full"])
def test_denoise_pages_require_declared_causality_and_availability(monkeypatch, detail):
    rows = [
        None, {}, {"method": "  ", "available": True},
        {"method": "first", "available": "false", "supports": {"causality": ["causal"]}},
        {"method": "second", "available": True, "supports": {"causality": "noncausal"}},
        {"method": "third", "available": True, "supports": {"causality": None}},
        {"method": " ema ", "available": True, "supports": {"causality": ["causal", "causal"]}},
    ]
    monkeypatch.setattr(denoise, "get_denoise_methods_data", lambda: {"methods": rows})
    result = unwrap(denoise.denoise_list_methods)(available_only=True, causality="causal", detail=detail)
    assert result["pagination"]["total"] == 1
    row = result["methods"][0]
    assert row["method"] == "ema" and row["causality"] == ["causal"]
    assert set(result["columns"]) <= row.keys()
    described = unwrap(denoise.denoise_describe)("EMA")["method"]
    assert described["supports"]["causality"] == row["causality"]
    assert "causality_note" not in unwrap(denoise.denoise_describe)("second")["method"]
    assert unwrap(denoise.denoise_describe)("")["success"] is False


def test_denoise_catalog_outage_is_distinct_from_an_empty_catalog(monkeypatch):
    monkeypatch.setattr(denoise, "get_denoise_methods_data", lambda: {"success": False, "methods": []})
    assert unwrap(denoise.denoise_list_methods)()["error_code"] == "denoise_catalog_error"
    assert unwrap(denoise.denoise_describe)("ema")["error_code"] == "denoise_catalog_error"


@pytest.mark.parametrize("tool, field", [
    (catalog.symbols_list, "limit"), (catalog.symbols_list, "offset"),
    (scan.symbols_top_markets, "candidate_offset"), (scan.symbols_top_markets, "candidate_limit"),
    (scan.symbols_top_markets, "limit"), (scan.market_scan, "limit"), (scan.market_scan, "offset"),
])
def test_invalid_symbol_pages_fail_before_broker_access(monkeypatch, tool, field):
    for module in (catalog, scan):
        monkeypatch.setattr(module, "create_mt5_gateway", lambda **kw: pytest.fail("unexpected terminal call"))
    assert field in unwrap(tool)(**{field: 1.5})["error"]


@pytest.mark.parametrize("field, value", [
    ("min_tick_volume", 9.9), ("rsi_length", True), ("sma_period", 2.4),
    ("lookback", 50.5), ("rsi_above", False), ("min_price_change_pct", True),
])
def test_market_scans_reject_ambiguous_filters_before_loading_prices(monkeypatch, field, value):
    monkeypatch.setattr(scan, "create_mt5_gateway", lambda **kw: pytest.fail("unexpected terminal call"))
    assert field in unwrap(scan.market_scan)(**{field: value})["error"]


def test_library_continuation_refers_to_rows_after_the_global_page(monkeypatch):
    def capabilities(name, **kwargs):
        return [{"method": str(i), "available": True} for i in range({"native": 3, "sktime": 2}.get(name, 0))]

    monkeypatch.setattr(forecast, "_get_library_forecast_capabilities", capabilities)
    monkeypatch.setattr(forecast, "import_module", lambda _: None)
    for offset, remaining in [(2, {"native"}), (4, set()), (9, set())]:
        page = forecast._forecast_list_library_models_impl("all", limit=2, offset=offset)
        assert {row["library"] for row in page["libraries"] if row["has_more"]} == remaining
        assert page["pagination"]["has_more"] is bool(remaining)


def test_malformed_capabilities_cannot_shift_pages_or_discard_sibling_libraries(monkeypatch):
    def capabilities(name, **kwargs):
        if name == "sktime":
            raise RuntimeError("provider unavailable")
        if name == "native":
            return [None, {"method": "a"}, {}, {"method": " "}, {"method": "b", "available": True}]
        return []

    monkeypatch.setattr(forecast, "_get_library_forecast_capabilities", capabilities)
    monkeypatch.setattr(forecast, "import_module", lambda _: None)
    page = forecast._forecast_list_library_models_impl("all", offset=1, limit=1, detail="full")
    rows = {row["library"]: row for row in page["libraries"]}
    assert page["total"] == page["pagination"]["total"] == 2
    assert rows["native"]["models"][0]["method"] == rows["native"]["capabilities"][0]["method"] == "b"
    assert "provider unavailable" in rows["sktime"]["error"]


def test_forecast_method_selection_is_independent_of_detail(monkeypatch):
    rows = [
        {"method": "zeta", "category": "other", "available": True},
        {"method": "alpha", "category": "classical", "available": False},
        {"method": "  "},
        {"method": "theta", "category": "classical", "available": True},
    ]
    monkeypatch.setattr(forecast, "_get_forecast_methods_snapshot", lambda: {"methods": rows, "methods_valid": True})
    for detail in ("compact", "standard", "full"):
        page = forecast._forecast_list_methods_impl(detail=detail, offset=1, limit=1, show_unavailable=False)
        assert page["methods"][0]["method"] == "zeta"
        assert page["pagination"]["total"] == page["available"] == 2
        assert page["catalog_total"] == page["filtered_total"] == 3
