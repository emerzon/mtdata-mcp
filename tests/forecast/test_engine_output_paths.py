import numpy as np
import pandas as pd
import pytest

from mtdata.forecast import forecast_engine as engine
from mtdata.forecast.use_cases.compact import _annotate_forecast_generate_quality


def _generate(monkeypatch, path, bounds=None, metadata=None, method="naive", own_range=False, bars=80, **kwargs):
    frame = pd.DataFrame({
        "time": 1700100000 + np.arange(bars) * 3600,
        "close": np.linspace(100, 105, bars),
    })
    monkeypatch.setattr(engine, "_has_own_range", lambda method, params: own_range)
    monkeypatch.setattr(engine, "_get_available_methods", lambda: ("naive", "ensemble"))
    monkeypatch.setattr(engine, "get_symbol_info_cached", lambda symbol: None)
    monkeypatch.setattr(engine, "_run_registered_forecast_method", lambda *a, **kw: (path, bounds, metadata or {}))
    return engine.forecast_engine(
        symbol="EURUSD", method=method, timeframe="H1", horizon=2, ci_alpha=0.1,
        prefetched_df=frame, **kwargs,
    )


def test_model_metadata_cannot_replace_validated_observations_or_hide_interval_failures(monkeypatch):
    result = _generate(monkeypatch, [101, 102], bars=10, metadata={
        "quantity": "return", "horizon": 1, "method": "other", "forecast_price": [900],
        "forecast": [900], "forecast_epoch": [1], "last_price": 1000, "digits": 0,
        "lower_price": [100, 101], "upper_price": [102, 103], "ci_status": "available", "ci_available": True,
        "warnings": ["model warning"], "diagnostics": {"fit": "ok"},
    })
    assert result["method"] == "naive" and result["quantity"] == "price"
    assert result["forecast_price"] == [101, 102] and result["last_price"] == 105
    assert len(result["forecast_epoch"]) == result["horizon"] == 2
    assert result["ci_status"] == "unavailable" and result["ci_available"] is False
    assert not {"forecast", "lower_price", "upper_price", "digits"}.intersection(result)
    assert "model warning" in result["warnings"]
    assert any("at least 20 bars" in warning for warning in result["warnings"])
    assert result["diagnostics"]["fit"] == "ok"


def test_ensemble_metadata_is_routed_without_removing_engine_observations(monkeypatch):
    result = _generate(monkeypatch, [101, 102], method="ensemble", metadata={
        "mode_used": "average", "forecast_price": [1], "horizon": 1, "success": False,
        "warnings": "adapter warning", "symbol": "other", "quantity": "return",
    })
    assert result["success"] and result["symbol"] == "EURUSD"
    assert result["quantity"] == "price" and result["horizon"] == 2
    assert result["forecast_price"] == [101, 102]
    assert result["ensemble"] == {"mode_used": "average"}
    assert "adapter warning" in result["warnings"]
    assert "mode_used" not in result


@pytest.mark.parametrize("path", [
    [1], [1, np.inf], [[1], [2]], [True, 102], [np.bool_(False), 102],
    ["bad", 102], np.array([101 + 2j, 102]), np.ma.array([101, 102], mask=[False, True]),
])
def test_incomplete_or_nonfinite_method_result_is_not_published(monkeypatch, path):
    result = _generate(monkeypatch, path)
    assert result["error_code"] == "invalid_forecast_path"


@pytest.mark.parametrize("bounds", [
    ([100], [102]), ([100, 101], [102]), ([100, 101], [102, np.nan]),
    ([100, 110], [102, 103]), ([True, 101], [102, 103]),
    (np.array([False, True]), np.array([102, 103])),
    (np.ma.array([100, 101], mask=[True, False]), [102, 103]),
    ([102, 101], [103, 103]), ([99, 100], [101, 101]),
])
def test_unusable_ranges_of_a_method_are_replaced(monkeypatch, bounds):
    result = _generate(monkeypatch, [101, 102], bounds, own_range=True)
    assert result["forecast_price"] == [101, 102]
    assert (result["ci_status"], result["interval_method"]) == ("available", "recent_volatility")
    assert np.all(np.array(result["lower_price"]) < [101, 102]) and np.all(np.array(result["upper_price"]) > [101, 102])


@pytest.mark.parametrize("own_range", [True, False])
def test_the_range_of_a_method_counts_only_if_it_is_made_for_that(monkeypatch, own_range):
    result = _generate(monkeypatch, [101, 102], ([100, 101], [102, 103]), own_range=own_range)
    assert (result["upper_price"] == [102, 103]) is own_range
    assert result["interval_method"] == ("method" if own_range else "recent_volatility")


def test_returns_that_lead_to_an_infinite_price_are_not_published(monkeypatch):
    result = _generate(monkeypatch, [0.01, 1000.0], quantity="return")
    assert "did not return a possible price for every bar" in result["error"]


@pytest.mark.parametrize("quantity,path", [
    ("price", [0, 101]), ("price", [101, -1]), ("return", [-1000, 0.1]),
])
def test_nonpositive_native_and_reconstructed_prices_fail_at_the_engine(monkeypatch, quantity, path):
    result = _generate(monkeypatch, path, quantity=quantity)
    assert result["error_code"] == "invalid_forecast_path"
    assert "forecast_price" not in result


def test_signed_forecasts_are_valid_in_return_and_custom_units(monkeypatch):
    path = [-0.01, 0]
    returns = _generate(monkeypatch, path, quantity="return")
    assert returns["forecast_return"] == path
    assert all(price > 0 for price in returns["forecast_price"])
    custom = _generate(monkeypatch, path, target_spec={"base": "close", "transform": "diff"})
    assert custom["forecast_target"] == path
    assert "forecast_price" not in custom


def test_the_range_of_returns_becomes_a_range_of_prices(monkeypatch):
    result = _generate(monkeypatch, [0.01, 0.02], ([-0.1, -0.2], [0.1, 0.2]), quantity="return", own_range=True)
    assert result["lower_return"] == [-0.1, -0.2]
    np.testing.assert_allclose(result["forecast_price"], 105 * np.exp([0.01, 0.03]))
    np.testing.assert_allclose(result["upper_price"], 105 * np.exp([0.1, 0.03 + np.hypot(0.09, 0.18)]))


def test_a_range_of_returns_that_misses_the_forecast_is_replaced(monkeypatch):
    result = _generate(monkeypatch, [0.01, 0.02], ([0.015, 0], [0.03, 0.04]), quantity="return", own_range=True)
    assert result["forecast_return"] == [0.01, 0.02]
    assert result["interval_method"] == "recent_volatility"
    assert result["lower_return"][0] < 0.01


@pytest.mark.parametrize("bad", [True, np.bool_(False), 1 + 2j, float("inf"), float("nan")])
def test_prediction_frames_do_not_coerce_model_flags_or_complex_values(bad):
    from mtdata.forecast.common import _extract_forecast_values

    frame = pd.DataFrame({"pred": pd.Series([1, bad], dtype=object)})
    with pytest.raises(ValueError, match="finite real"):
        _extract_forecast_values(frame, 2)


def test_forecast_length_validation_preserves_masks_and_exact_horizons():
    from mtdata.forecast.common import edge_pad_to_length

    with pytest.raises(ValueError, match="finite real"):
        edge_pad_to_length(np.ma.array([1, 2], mask=[False, True]), 2)
    with pytest.raises(ValueError):
        edge_pad_to_length([1, 2], 2.9)


@pytest.mark.parametrize("extra", [
    {"model-lo-95": [1, 2]}, {"residual": [1, 2]},
    {"pred": [None, None], "model-hi-95": [1, 2]}, {"forecast": ["bad", "bad"], "other": [1, 2]},
])
def test_provider_metadata_or_actuals_cannot_replace_missing_predictions(extra):
    from mtdata.forecast.common import _extract_forecast_values

    with pytest.raises((RuntimeError, ValueError)):
        _extract_forecast_values(pd.DataFrame({"y": [10, 11], **extra}), 2, allow_actual_fallback=True)


@pytest.mark.parametrize("override", [
    {"target_name": ["other", "other", "rsi", "rsi"]}, {"timestamp": [1, 1, 1, 2]},
    {"timestamp": [1, 2, 2, 3]}, {"timestamp": [1, None, 1, 2]},
    {"predictions": [True, 2, 3, 4]}, {"0.5": [1, 2, False, 4]},
])
def test_chronos_requires_the_requested_target_and_aligned_multivariate_observations(override):
    from mtdata.forecast.methods.pretrained import _extract_chronos2_predict_df_output

    frame = pd.DataFrame({
        "target_name": ["close", "close", "rsi", "rsi"], "timestamp": [1, 2, 1, 2],
        "predictions": [1, 2, 3, 4], "0.5": [1, 2, 3, 4], **override,
    })
    with pytest.raises((RuntimeError, ValueError)):
        _extract_chronos2_predict_df_output(frame, primary_target="close", quantile_levels=[0.5], horizon=2)


@pytest.mark.parametrize("values", [
    [True, 2], [[1, 2], [3, 4]], [[[1, 2]]], [1 + 0j, 2], np.ma.array([[1, 2]], mask=[[False, True]]),
])
def test_timesfm_cannot_discard_extra_series_or_coerce_flags(values):
    from mtdata.forecast.methods.pretrained import _timesfm3_point_forecast

    with pytest.raises(ValueError):
        _timesfm3_point_forecast({"forecast": values}, 2)


def test_timesfm_quantiles_require_exact_deciles_and_a_known_complete_layout():
    from mtdata.forecast.methods.pretrained import _timesfm_quantile_map

    deciles = np.arange(1, 19).reshape(2, 9)
    full = np.column_stack(([100, 200], deciles))
    expected = {"0.1": [1, 10], "0.5": [5, 14], "0.9": [9, 18]}
    levels = [0.1, 0.5, 0.9]
    assert _timesfm_quantile_map(full[None, :, :], levels, 2, allow_mean_column=True) == expected
    assert _timesfm_quantile_map(deciles, levels, 2) == expected
    assert _timesfm_quantile_map(deciles, [0.14, 0.46], 2) == {}
    assert _timesfm_quantile_map(deciles[:, :3], levels, 2) == {}
    assert _timesfm_quantile_map(deciles, levels, 3) == {}
    assert _timesfm_quantile_map({"0.125": [1, 2]}, [0.125], 2) == {"0.125": [1, 2]}


@pytest.mark.parametrize("digits", [True, -1, 1.5, 16, "1.00000000000000001"])
def test_unverified_display_precision_cannot_erase_fractional_forecasts(digits):
    from mtdata.forecast.use_cases.compact import _round_forecast_generate_payload

    raw = {"forecast_price": [1.012345, 1.023456], "digits": digits}
    assert _round_forecast_generate_payload(raw)["forecast_price"] == raw["forecast_price"]
    assert _round_forecast_generate_payload({**raw, "price_precision": 2})["forecast_price"] == [1.01, 1.02]
    tiny = _annotate_forecast_generate_quality({"forecast_price": [1e-13, 2e-13], "digits": digits})
    assert not tiny.get("path_flat")


def test_zero_precision_is_not_the_default_for_barrier_price_projection():
    from mtdata.forecast.use_cases.compact import (
        _round_barrier_optimize_payload,
        _round_barrier_prob_payload,
    )

    for project in (_round_barrier_optimize_payload, _round_barrier_prob_payload):
        assert project({"digits": 0, "tp_price": 100.9})["tp_price"] == 101


@pytest.mark.parametrize("detail", ["compact", "standard", "full"])
def test_display_precision_does_not_erase_positive_prices_or_their_intervals(detail):
    from mtdata.forecast.observations import (
        forecast_price_interval,
        forecast_price_path,
    )
    from mtdata.forecast.requests import ForecastGenerateRequest
    from mtdata.forecast.use_cases.compact import _apply_forecast_generate_detail

    result = _apply_forecast_generate_detail({
        "forecast_time": [1], "last_price": 0.002, "forecast_price": [0.003], "digits": 2,
        "ci_status": "available", "lower_price": [0.0025], "upper_price": [0.004],
    }, ForecastGenerateRequest(symbol="TEST", horizon=1, detail=detail))
    path = forecast_price_path(result)
    assert path == [0.003]
    assert forecast_price_interval(result, path) == (0.0025, 0.004)
    assert result["last_price"] == 0.002


@pytest.mark.parametrize("times", [
    [1.125, 1.125001], ["1970-01-01T01:00:01.125+01:00", "1970-01-01T00:00:01.125001Z"],
])
def test_forecast_projection_preserves_distinct_target_instants(times):
    from mtdata.forecast.observations import forecast_price_path
    from mtdata.forecast.requests import ForecastGenerateRequest
    from mtdata.forecast.use_cases.compact import _apply_forecast_generate_detail

    output = _apply_forecast_generate_detail(
        {"forecast_time": times, "forecast_epoch": [1.125, 1.125001], "forecast_price": [100, 101]},
        ForecastGenerateRequest(symbol="TEST", horizon=2, detail="full"),
    )
    assert [row["time"] for row in output["forecast"]] == [
        "1970-01-01T00:00:01.125Z", "1970-01-01T00:00:01.125001Z",
    ]
    assert forecast_price_path(output) == [100, 101]


@pytest.mark.parametrize("detail", ["summary", "compact", "standard", "full"])
@pytest.mark.parametrize("override", [
    {"forecast_time": [1]}, {"forecast_epoch": [2, 3]}, {"forecast_price": [101]},
    {"forecast_price": [True, 103]}, {"forecast_price": [0, 103]}, {"horizon": 1},
    {"series": [{"forecast_price": 101}, {"forecast_price": 102.99999}]},
    {"forecast": [{"value": 101}, {"value": 104}]}, {"quantity": "return"},
])
def test_no_detail_can_hide_disputed_or_missing_forecast_steps(override, detail):
    from mtdata.forecast.requests import ForecastGenerateRequest
    from mtdata.forecast.use_cases.compact import _apply_forecast_generate_detail

    payload = {"forecast_time": [1, 2], "forecast_price": [101, 103], "digits": 2, **override}
    result = _apply_forecast_generate_detail(payload, ForecastGenerateRequest(symbol="TEST", horizon=2, detail=detail))
    assert result["error_code"] == "invalid_forecast_path"
    assert "forecast" not in result and "series" not in result and "forecast_endpoints" not in result


@pytest.mark.parametrize("quantity,field", [("return", "return"), ("custom", "target")])
def test_full_series_reconciles_with_canonical_rows_in_target_units(quantity, field):
    from mtdata.forecast.observations import (
        forecast_observation_bounds,
        forecast_observation_path,
    )
    from mtdata.forecast.requests import ForecastGenerateRequest
    from mtdata.forecast.use_cases.compact import _apply_forecast_generate_detail

    payload = {
        "quantity": quantity, "forecast_time": [1, 2], f"forecast_{field}": [-0.1, 0.2],
        f"lower_{field}": [-0.2, 0.1], f"upper_{field}": [0, 0.3], "ci_status": "available",
    }
    if quantity == "return":
        payload.update(forecast_price=[90, 110], lower_price=[80, 100], upper_price=[100, 120])
    result = _apply_forecast_generate_detail(payload, ForecastGenerateRequest(symbol="TEST", horizon=2, detail="full"))
    assert result["series"][0][f"forecast_{field}"] == -0.1
    assert result["series"][1][f"lower_{field}"] == 0.1
    points = forecast_observation_path(result, quantity=quantity)
    assert points == [-0.1, 0.2]
    assert forecast_observation_bounds(result, points, quantity=quantity) == ([-0.2, 0.1], [0, 0.3])
    if quantity == "return":
        assert result["forecast"][1]["lower_price"] == result["series"][1]["lower_price"] == 100


@pytest.mark.parametrize("lower, upper", [
    ([102], [104]), ([99, 105], [101, 104]), ([True, 102], [101, 104]),
])
def test_direction_cannot_be_confirmed_by_truncated_or_inverted_intervals(lower, upper):
    result = _annotate_forecast_generate_quality({
        "last_price": 100, "forecast_price": [101, 103], "ci_status": "available",
        "lower_price": lower, "upper_price": upper,
    })
    context = result["forecast_vs_last_price"]
    assert context["direction_actionable"] is False
    assert context["direction_interval_basis"] == "not_comparable"


@pytest.mark.parametrize("override", [
    {"forecast_price": [101, None, 103]}, {"forecast_price": [101, True, 103]},
    {"forecast_price": [101, 0, 103]}, {"last_price": True}, {"last_price": 1e-310},
    {"forecast_time": [1, 1, 3]}, {"forecast_epoch": [3, 2, 1]}, {"forecast_time": ["invalid"] * 3},
    {"horizon": 4}, {"direction_threshold_pct": False}, {"truncated": True},
    {"direction_threshold_pct": np.inf}, {"direction_threshold_pct": -1}, {"direction_threshold_pct": "bad"},
])
def test_unverified_forecast_path_cannot_retain_actionable_metadata(override):
    result = _annotate_forecast_generate_quality({
        "last_price": 100, "forecast_price": [101, 102, 103], "ci_status": "available",
        "lower_price": [100, 101, 102], "upper_price": [102, 103, 104],
        "forecast_vs_last_price": {"direction_actionable": True, "direction": "bullish"},
        **override,
    })
    assert "forecast_vs_last_price" not in result
    assert result["signal_status"] == "not_actionable"


@pytest.mark.parametrize("last,point,digits,expected", [
    (10, 10.005, 3, "neutral"), (10, 9.995, 3, "neutral"),
    (100, 100.05001, 2, "bullish"), (100, 99.94999, 2, "bearish"),
    (100.049, 100.051, 1, "neutral"),
])
def test_direction_uses_raw_prices_at_an_inclusive_effect_threshold(last, point, digits, expected):
    from mtdata.forecast.requests import ForecastGenerateRequest
    from mtdata.forecast.use_cases.compact import _apply_forecast_generate_detail

    result = _apply_forecast_generate_detail({
        "forecast_time": [1], "last_price": last, "forecast_price": [point], "digits": digits,
        "ci_status": "available", "lower_price": [point - 0.001], "upper_price": [point + 0.001],
    }, ForecastGenerateRequest(symbol="TEST", horizon=1, detail="full"))
    context = result["forecast_vs_last_price"]
    assert context["direction"] == expected
    assert context["direction_actionable"] == (expected != "neutral")
    assert (abs(context["horizon_delta_pct"]) > context["direction_threshold_pct"]) == (expected != "neutral")


def test_band_that_misses_an_earlier_point_does_not_confirm_direction():
    result = _annotate_forecast_generate_quality({
        "last_price": 100, "forecast_price": [101, 103], "ci_status": "available",
        "lower_price": [102, 102], "upper_price": [103, 104],
    })
    assert result["forecast_vs_last_price"]["direction_actionable"] is False


@pytest.mark.parametrize("block", [
    {"signal_status": "not_actionable"}, {"ci_available": 0}, {"calibration_complete": 0},
    {"calibration_anchor_tests_failed": True}, {"conformal": {"ci_status": "unavailable"}},
    {"conformal": {"min_calibration_points": 40}, "required_calibration_points": 99},
])
def test_interval_confirmation_cannot_override_failed_calibration_or_signal_flags(block):
    result = _annotate_forecast_generate_quality({
        "last_price": 100, "forecast_price": [101, 103], "ci_status": "available",
        "lower_price": [100, 102], "upper_price": [103, 104], **block,
    })
    assert result["forecast_vs_last_price"]["direction_actionable"] is False
    assert result["signal_status"] == "not_actionable"


@pytest.mark.parametrize("detail", ["compact", "standard", "full", "summary"])
def test_scalar_volatility_survives_every_detail_and_report_projection(detail):
    from mtdata.core.report.utils import extract_report_forecast_values
    from mtdata.forecast.requests import ForecastGenerateRequest
    from mtdata.forecast.use_cases.compact import _apply_forecast_generate_detail

    request = ForecastGenerateRequest(symbol="TEST", horizon=2, quantity="volatility", detail=detail)
    result = _apply_forecast_generate_detail({
        "volatility_per_bar": 1e-9, "volatility_horizon": 2e-9, "volatility_unit": "return_fraction",
        "forecast_window": {"bars": 2, "start": 1, "end": 2},
    }, request)
    assert result["forecast_summary_mode"] == "scalar_volatility_estimate"
    assert result["volatility_horizon"] == 2e-9
    assert extract_report_forecast_values(result) == [1e-9]
    if detail == "full":
        assert result["forecast"] == result["series"]
        assert result["forecast"][0]["end_time"] == "1970-01-01T00:00:02Z"
        result["series"] = [{"horizon_steps": 2, "volatility_per_bar": 1e-8}]
        assert not extract_report_forecast_values(result)


@pytest.mark.parametrize("override", [
    {"horizon": 3}, {"forecast_time": [1]}, {"forecast_epoch": [1, 1]}, {"times": [1, 3]},
    {"volatility_per_bar": True}, {"volatility_horizon": -1e-12}, {"volatility_annualized": np.inf},
    {"series": [{"volatility_per_bar": 0.01000001}]}, {"forecast": [{"horizon_steps": 1, "volatility_per_bar": 0.01}]},
    {"forecast_window": {"bars": 2, "start": 1, "end": 3}}, {"forecast_price": [10, 11]},
    {"forecast_volatility": [1]}, {"forecast_summary_mode": "scalar_volatility_estimate", "forecast": []},
])
def test_scalar_volatility_rejects_conflicts_before_rounding(override):
    from mtdata.forecast.requests import ForecastGenerateRequest
    from mtdata.forecast.use_cases.compact import _apply_forecast_generate_detail

    request = ForecastGenerateRequest(symbol="TEST", horizon=2, quantity="volatility")
    result = _apply_forecast_generate_detail({"volatility_per_bar": 0.01, "forecast_time": [1, 2], **override}, request)
    assert result["error_code"] == "invalid_forecast_path"
