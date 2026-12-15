from inspect import unwrap

import pytest

from mtdata.core import denoise, forecast, indicators, tools


@pytest.mark.parametrize("field, value", [
    ("offset", False), ("limit", True), ("limit", 2.5), ("offset", -0.5),
    ("limit", "1.00000000000000001"), ("offset", float("inf")),
])
def test_catalog_pages_reject_inexact_controls(monkeypatch, field, value):
    monkeypatch.setattr(denoise, "_denoise_methods", lambda **kwargs: [])
    monkeypatch.setattr(indicators, "_list_ta_indicators", lambda **kwargs: [])
    monkeypatch.setattr(forecast, "_get_forecast_methods_snapshot", lambda: {})
    for catalog in (
        unwrap(tools.tools_list), unwrap(denoise.denoise_list_methods), unwrap(indicators.indicators_list),
        forecast._forecast_list_methods_impl, lambda **kw: forecast._forecast_list_library_models_impl("native", **kw),
    ):
        result = catalog(**{field: value})
        assert field in result["error"], catalog


def test_indicator_page_preserves_exact_large_offsets(monkeypatch):
    monkeypatch.setattr(indicators, "_list_ta_indicators", lambda **kwargs: [{"name": "rsi"}])
    offset = 2**53 + 1
    result = unwrap(indicators.indicators_list)(offset=str(offset), limit="2.0")
    assert result["pagination"]["offset"] == offset
    assert result["pagination"]["returned"] == 0
