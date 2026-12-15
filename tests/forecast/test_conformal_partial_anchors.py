from __future__ import annotations

import pytest

from mtdata.forecast.exceptions import ForecastError
from mtdata.forecast.requests import ForecastConformalIntervalsRequest
from mtdata.forecast.use_cases.generate import run_forecast_conformal_intervals


@pytest.mark.parametrize("detail", ["compact", "full"])
def test_conformal_intervals_reject_partial_anchor_calibration(detail: str) -> None:
    successful_details = [
        {
            "success": True,
            "forecast": [10.0 + index],
            "actual": [9.0 + index],
        }
        for index in range(30)
    ]

    result = run_forecast_conformal_intervals(
        ForecastConformalIntervalsRequest(
            symbol="EURUSD",
            method="theta",
            horizon=1,
            steps=31,
            spacing=1,
            ci_alpha=0.1,
            detail=detail,
        ),
        backtest_impl=lambda **kwargs: {
            "success": True,
            "complete_success": False,
            "status": "partial",
            "results": {
                "theta": {
                    "success": True,
                    "complete_success": False,
                    "status": "partial",
                    "successful_tests": 30,
                    "failed_tests": 1,
                    "num_tests": 31,
                    "details": successful_details
                    + [{"success": False, "error": "fit failed"}],
                }
            },
        },
        forecast_impl=lambda **kwargs: {
            "success": True,
            "method": "theta",
            "forecast_price": [100.0],
        },
    )

    assert result["ci_status"] == "incomplete_anchor_coverage"
    assert result["coverage_status"] == "incomplete_anchor_coverage"
    assert result["ci_available"] is False
    assert result["calibration_sufficient"] is False
    assert result["calibration_complete"] is False
    assert result["calibration_anchor_tests_planned"] == 31
    assert result["calibration_anchor_tests_succeeded"] == 30
    assert result["calibration_anchor_tests_failed"] == 1
    assert result["interval_usage"] == "diagnostic_only"
    assert "lower_price" not in result
    assert "upper_price" not in result
    assert result["diagnostic_bounds"] == {
        "lower_price": [99.0],
        "upper_price": [101.0],
        "usage": "diagnostic_only",
    }
    assert "incomplete_interval_anchor_coverage" in result["trust_blockers"]
    assert any("1 of 31 anchor tests" in warning for warning in result["warnings"])
    conformal = result["conformal"]
    assert conformal["calibration_anchor_tests_planned"] == 31
    assert conformal["calibration_anchor_tests_succeeded"] == 30
    assert conformal["calibration_anchor_tests_failed"] == 1
    assert conformal["calibration_complete"] is False


def _intervals(details, output, **options):
    return run_forecast_conformal_intervals(
        ForecastConformalIntervalsRequest(
            symbol="EURUSD", steps=len(details), horizon=1, detail="full", **options,
        ),
        backtest_impl=lambda **kwargs: {"results": {"theta": {"details": details}}},
        forecast_impl=lambda **kwargs: output,
    )


@pytest.mark.parametrize("detail", [
    {"success": False}, {"forecast": [], "actual": [1.0]},
    {"forecast": [1e308], "actual": [-1e308]},
])
def test_missing_residuals_cannot_create_zero_width_bands(detail):
    with pytest.raises(ForecastError, match="no complete finite residual"):
        _intervals([detail], {"forecast_price": [100]})


@pytest.mark.parametrize("prices", [[], [1, 2], [float("nan")], [[100]], ["bad"]])
def test_invalid_point_forecast_cannot_get_calibrated_bounds(prices):
    with pytest.raises(ForecastError, match="point forecast"):
        _intervals([{"forecast": [1], "actual": [2]}] * 30, {"forecast_price": prices})


@pytest.mark.parametrize("steps", [1, 30])
def test_only_residual_bands_are_exposed_in_full_output(steps):
    output = {
        "forecast_price": [100], "forecast_time": ["2026-01-01T00:00Z"],
        "forecast": [{"value": 100, "lower": 1, "upper": 200}],
        "lower_price": [1], "upper_price": [200], "lower": [1], "upper": [200],
        "lower_return": [-1], "upper_return": [1], "ci_available": True,
    }
    result = _intervals([{"forecast": [1], "actual": [2]}] * steps, output)
    assert not {"lower", "upper", "lower_return", "upper_return"}.intersection(result)
    row = result["forecast"][0]
    if steps == 30:
        assert result["lower_price"] == [99]
        assert (row["lower"], row["upper"]) == (99, 101)
    else:
        assert "lower_price" not in result and "upper_price" not in result
        assert "lower" not in row and "upper" not in row
        assert result["diagnostic_bounds"]["lower_price"] == [99]
