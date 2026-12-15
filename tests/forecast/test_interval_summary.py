import pytest

from mtdata.forecast.requests import ForecastGenerateRequest
from mtdata.forecast.use_cases.compact import (
    _apply_forecast_generate_detail,
    _forecast_compact_ci,
    _forecast_interval_summary,
)


@pytest.mark.parametrize(("widths", "expected"), [([2.0, 4.0], 3.0), ([5.0, 1.0, 3.0], 3.0), ([2.0], 2.0)])
def test_interval_summary_uses_statistical_median(widths, expected):
    result = _forecast_interval_summary({"lower": [0.0] * len(widths), "upper": widths})
    assert result["median_width"] == expected


def test_interval_summary_without_intervals_is_unavailable():
    assert _forecast_interval_summary({"lower": [], "upper": []}) is None


@pytest.mark.parametrize("low,high", [
    ([1, 2], [3]), ([1], [0]), ([True], [2]), ([1], [float("inf")]), ([-1e308], [1e308]),
])
def test_interval_statistics_do_not_summarize_invalid_widths(low, high):
    assert _forecast_interval_summary({"lower": low, "upper": high}) is None


def test_interval_median_avoids_overflow_in_the_sum_of_two_finite_widths():
    assert _forecast_interval_summary({"lower": [0, 0], "upper": [1e308, 1e308]})["median_width"] == 1e308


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
    assert out["forecast_mode"] == "point_only"
    assert out["ci_status"] == out["uncertainty"]["status"] == "unavailable"
    assert out["forecast_vs_last_price"]["direction_actionable"] is False
    assert "summary" not in out["uncertainty"]
    for row in [out, *out.get("forecast", []), *out.get("series", [])]:
        assert not {"lower", "upper", "lower_price", "upper_price"}.intersection(row)


def test_return_uncertainty_uses_signed_return_units_even_when_price_bands_are_available():
    payload = {
        "quantity": "return", "forecast_time": [1, 2], "forecast_return": [-0.01, 0.01],
        "lower_return": [-0.02, 0], "upper_return": [0, 0.02], "ci_status": "available",
        "forecast_price": [99, 100], "lower_price": [98, 98], "upper_price": [100, 102],
    }
    ci = _forecast_compact_ci(payload)
    assert ci["summary"]["median_width"] == 0.02
    assert ci["intervals"][0] == {"time": 1, "forecast": -0.01, "low": -0.02, "high": 0}
    assert _forecast_interval_summary({**payload, "upper_return": [0.0]}) is None


def test_available_flag_without_observed_bounds_is_not_an_interval():
    out = _apply_forecast_generate_detail(
        {"forecast_price": [1.0], "forecast_time": [1], "ci_status": "available"},
        ForecastGenerateRequest(symbol="TEST", horizon=1),
    )
    assert out["ci_status"] == "unavailable"
    assert "forecast_uncertainty_not_available" in out["trust_blockers"]
