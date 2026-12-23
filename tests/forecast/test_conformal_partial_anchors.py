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
    {"forecast": [True], "actual": [1]}, {"forecast": [1], "actual": [False]},
    {"forecast": [1, 2], "actual": [1]}, {"forecast": [1], "actual": [1, 2]},
    {"forecast": [1], "actual": [1], "error": "anchor rejected"},
    {"forecast": [1], "actual": [1], "horizon": 2},
])
def test_missing_residuals_cannot_create_zero_width_bands(detail):
    with pytest.raises(ForecastError, match="no complete finite residual"):
        _intervals([detail], {"forecast_price": [100]})


@pytest.mark.parametrize("prices", [[], [1, 2], [float("nan")], [[100]], ["bad"], [True], [0], [-1]])
def test_invalid_point_forecast_cannot_get_calibrated_bounds(prices):
    with pytest.raises(ForecastError, match="point forecast"):
        _intervals([{"forecast": [1], "actual": [2]}] * 30, {"forecast_price": prices})


@pytest.mark.parametrize("metadata", [{"horizon": 2}, {"horizon": True}, {"truncated": True}])
def test_calibration_requires_the_requested_forecast_horizon(metadata):
    with pytest.raises(ForecastError, match="point forecast"):
        _intervals([{"forecast": [1], "actual": [2]}] * 30, {"forecast_price": [100], **metadata})


@pytest.mark.parametrize("metadata", [
    {"forecast": [{"value": 101}]}, {"forecast_series": [{"price": False}]},
    {"predictions": [102]}, {"quantity": "return", "forecast_return": [0.01]},
])
def test_calibration_rejects_disputed_point_prices(metadata):
    with pytest.raises(ForecastError, match="point forecast"):
        _intervals([{"forecast": [1], "actual": [2]}] * 30, {"forecast_price": [100], **metadata})


@pytest.mark.parametrize("steps", [1, 30])
def test_only_residual_bands_are_exposed_in_full_output(steps):
    output = {
        "forecast_price": [100], "forecast_time": ["2026-01-01T00:00Z"],
        "forecast": [{"value": 100, "lower": 1, "upper": 200}],
        "forecast_series": [{"price": 100, "lower_price": 1, "upper_price": 200}],
        "lower_price": [1], "upper_price": [200], "lower": [1], "upper": [200],
        "lower_return": [-1], "upper_return": [1], "ci_available": True,
    }
    result = _intervals([{"forecast": [1], "actual": [2]}] * steps, output)
    assert not {"lower", "upper", "lower_return", "upper_return", "forecast_series"}.intersection(result)
    row = result["forecast"][0]
    if steps == 30:
        assert result["lower_price"] == [99]
        assert (row["lower"], row["upper"]) == (99, 101)
    else:
        assert "lower_price" not in result and "upper_price" not in result
        assert "lower" not in row and "upper" not in row
        assert result["diagnostic_bounds"]["lower_price"] == [99]


@pytest.mark.parametrize("steps", [98, 99])
def test_extreme_coverage_needs_an_observable_quantile(steps):
    result = _intervals(
        [{"forecast": [1], "actual": [2]}] * steps, {"forecast_price": [100]}, ci_alpha=0.01,
    )
    assert result["required_calibration_points"] == 99
    assert result["ci_available"] == (steps == 99)
    assert result["conformal"]["calibration_sufficient"] == result["ci_available"]


def test_unreachable_tail_explains_how_to_adjust_coverage():
    result = _intervals(
        [{"forecast": [1], "actual": [2]}] * 50, {"forecast_price": [100]}, ci_alpha=0.001,
    )
    assert result["ci_available"] is False
    assert "--ci-alpha" in result["calibration_remediation"]


def test_leave_one_out_includes_every_residual_tied_at_the_cutoff():
    result = _intervals(
        [{"forecast": [0], "actual": [v]} for v in (1, 3, 3, 3, 6, 8)],
        {"forecast_price": [100]}, ci_alpha=0.5,
    )
    assert result["empirical_coverage"] == pytest.approx(4 / 6)


def test_mixed_case_method_uses_the_catalog_key_for_both_fits():
    def backtest(**kwargs):
        assert kwargs["methods"] == ["theta"]
        assert kwargs["params_per_method"] == {"theta": {"seasonality": 24}}
        return {"results": {"theta": {"details": [{"forecast": [2], "actual": [1]}]}}}

    result = run_forecast_conformal_intervals(
        ForecastConformalIntervalsRequest(
            symbol="EURUSD", method=" ThEtA ", horizon=1, steps=1, params={"seasonality": 24},
        ),
        backtest_impl=backtest,
        forecast_impl=lambda **kwargs: {"method": kwargs["method"], "forecast_price": [100]},
    )
    assert result["method"] == "theta"


def test_confirmed_interval_does_not_override_failed_history_policy():
    result = _intervals(
        [{"forecast": [1], "actual": [2]}] * 30,
        {"forecast_price": [105], "last_price": 100, "history_policy_ok": False},
    )
    context = result["forecast_vs_last_price"]
    assert context["direction_interval_excludes_last_price"]
    assert context["direction_actionable"] is False
    assert context["direction_suppressed_reason"] == "forecast_history_policy_not_met"
    assert result["signal_status"] == "not_actionable"


@pytest.mark.parametrize("top, method", [
    ({"status": "partial"}, {}), ({}, {"num_tests": 29}),
    ({}, {"failed_tests": 1}), ({}, {"successful_tests": 29}), ({}, {"complete_success": False}),
])
def test_complete_looking_paths_cannot_override_failed_anchor_evidence(top, method):
    details = [{"forecast": [100], "actual": [102]}] * 30
    result = run_forecast_conformal_intervals(
        ForecastConformalIntervalsRequest(symbol="EURUSD", horizon=1, steps=30),
        backtest_impl=lambda **kw: {**top, "results": {"theta": {**method, "details": details}}},
        forecast_impl=lambda **kw: {"forecast_price": [105], "last_price": 100},
    )
    assert result["calibration_complete"] is False
    assert result["ci_available"] is False
    assert result["forecast_vs_last_price"]["direction_actionable"] is False
    assert "0 of 30" not in str(result["warnings"])


@pytest.mark.parametrize("settings, used", [
    # Test points that are closer together than the horizon would share bars.
    ({"horizon": 24}, {"spacing": 24, "end": None}),
    ({"horizon": 2, "spacing": 10}, {"spacing": 10, "end": None}),
    ({"horizon": 2, "as_of": "2026-08-01T12:00:00Z"}, {"spacing": 2, "end": "2026-08-01T12:00:00Z"}),
])
def test_calibration_tests_the_forecasts_that_ended_before_the_requested_one(settings, used):
    asked = {}

    def backtest(**kwargs):
        asked.update(kwargs)
        path = [100.0] * settings["horizon"]
        return {"results": {"theta": {"details": [{"forecast": path, "actual": path}]}}}

    result = run_forecast_conformal_intervals(
        ForecastConformalIntervalsRequest(symbol="EURUSD", steps=1, **settings),
        backtest_impl=backtest,
        forecast_impl=lambda **kwargs: {"forecast_price": [100.0] * settings["horizon"]},
    )
    assert {"spacing": asked["spacing"], "end": asked.get("end")} == used
    assert result["conformal"]["calibration_spacing"] == used["spacing"]
    # Only the errors are needed, not the trades.
    assert asked["simulate_trades"] is False


@pytest.mark.parametrize("count", [True, 30.1, "30.000000000000001", -1])
def test_invalid_anchor_totals_are_not_rounded_to_observed_coverage(count):
    details = [{"forecast": [100], "actual": [102]}] * 30
    with pytest.raises(ForecastError, match="num_tests"):
        run_forecast_conformal_intervals(
            ForecastConformalIntervalsRequest(symbol="EURUSD", horizon=1, steps=30),
            backtest_impl=lambda **kw: {"results": {"theta": {"num_tests": count, "details": details}}},
            forecast_impl=lambda **kw: {"forecast_price": [105]},
        )


@pytest.mark.parametrize("clock", [
    {"anchor": "1970-01-01T01:00:01+01:00"}, {"anchor": True}, {},
    {"anchor": 31, "actual_timestamps": [31]},
])
def test_duplicate_or_unverified_anchor_cannot_supply_calibration_evidence(clock):
    rows = [{"anchor": i, "forecast": [100], "actual": [101]} for i in range(1, 31)]
    rows.append({"forecast": [100], "actual": [101], **clock})
    result = _intervals(rows, {"forecast_price": [105]})
    assert result["calibration_anchor_tests_succeeded"] == 30
    assert result["ci_status"] == "incomplete_anchor_coverage"


@pytest.mark.parametrize("clock", [
    {"forecast_time": [False]}, {"forecast_time": ["n/a"]}, {"forecast_time": [1], "forecast_epoch": [2]},
])
def test_malformed_target_clocks_cannot_be_calibrated(clock):
    with pytest.raises(ForecastError, match="timestamps"):
        _intervals([{"forecast": [1], "actual": [2]}] * 30, {"forecast_price": [100], **clock})
