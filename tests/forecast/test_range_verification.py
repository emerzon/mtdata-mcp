"""Ranges that do not fit the forecast must not reach any form of the answer."""

import pytest

from mtdata.forecast.requests import ForecastGenerateRequest
from mtdata.forecast.use_cases.compact import _apply_forecast_generate_detail


@pytest.mark.parametrize("detail", ["summary", "compact", "standard", "full"])
@pytest.mark.parametrize("bad", [
    {"lower_price": [99]}, {"upper_price": [100.9999, 104]}, {"lower_price": [True, 102]},
    {"lower": [98, 102], "upper": [102, 104]}, {"ci_available": False}, {"calibration_complete": False},
    {"forecast": [{"value": 101, "lower_price": 98, "upper_price": 102}, {"value": 103}]},
])
def test_unverified_bands_cannot_survive_rounding_or_detail_selection(detail, bad):
    payload = {
        "forecast_price": [101, 103], "last_price": 100, "digits": 2,
        "lower_price": [99, 102], "upper_price": [102, 104], "ci_status": "available",
        "forecast_time": [1, 2], "horizon": 2, **bad,
    }
    out = _apply_forecast_generate_detail(payload, ForecastGenerateRequest(symbol="TEST", horizon=2, detail=detail))
    assert out["ci_status"] == "unavailable"
    assert out["forecast_vs_last_price"]["direction_actionable"] is False
    for row in [out, *out.get("forecast", []), *out.get("series", [])]:
        assert not {"lower", "upper", "lower_price", "upper_price"}.intersection(row)


def test_available_flag_without_observed_bounds_is_not_an_interval():
    out = _apply_forecast_generate_detail(
        {"forecast_price": [1.0], "forecast_time": [1], "ci_status": "available"},
        ForecastGenerateRequest(symbol="TEST", horizon=1),
    )
    assert out["ci_status"] == "unavailable"
    assert "forecast_uncertainty_not_available" in out["trust_blockers"]
