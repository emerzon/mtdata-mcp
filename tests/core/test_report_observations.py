import pytest

from mtdata.core.report.requests import ReportGenerateRequest
from mtdata.core.report.use_cases import (
    _build_sections_status,
    _derive_report_timestamp_contract,
    _resolve_report_section_plan,
)
from mtdata.core.report.utils import (
    adapt_forecast_payload_for_report,
    extract_report_forecast_values,
    has_complete_forecast_backtest_coverage,
    pick_best_forecast_method,
    report_forecast_direction_context,
)
from mtdata.core.report_templates import advanced
from mtdata.core.report_templates.basic import (
    _complete_backtest_ranking,
    template_basic,
)


@pytest.mark.parametrize("override", [
    {"history_policy_ok": False}, {"last_observation_stale": True}, {"data_stale": True},
    {"signal_status": "not_actionable"}, {"forecast_status": "non_informative"},
    {"data_window": {"last_observation_stale": True}}, {"denoise_usage": "research_only"},
    {"path_flat": True}, {"calibration_complete": False},
    {"forecast_vs_last_price": {"direction": "up", "direction_actionable": False}},
    {"forecast_vs_last_price": {"direction": "up", "direction_suppressed_reason": "flat_path"}},
])
def test_report_does_not_promote_a_suppressed_direction(override):
    payload = {"forecast_price": [101, 102], "forecast_vs_last_price": {
        "direction": "up", "direction_actionable": True, "horizon_delta": 2,
    }, **override}
    adapted = adapt_forecast_payload_for_report(payload)
    assert adapted["forecast_price"] == [101, 102]
    for result in (adapted["forecast_vs_last_price"], report_forecast_direction_context(payload)):
        assert result["direction_actionable"] is False
        assert "direction" not in result
    assert payload["forecast_vs_last_price"]["direction"] == "up"


@pytest.mark.parametrize("invalid", [
    {"failed_tests": float("nan")}, {"successful_tests": float("inf")},
    {"successful_tests": 1.5}, {"successful_tests": True}, {"successful_tests": 0},
    {"num_tests": None}, {"num_tests": -1}, {"status": "error"}, {"error": "missing anchors"},
    {"num_tests": 2**53, "successful_tests": 2**53 + 1},
])
def test_malformed_coverage_is_not_legacy_missing_coverage(invalid):
    bad = {"success": True, "avg_rmse": 0.01, **invalid}
    good = {"success": True, "avg_rmse": 0.1}
    assert not has_complete_forecast_backtest_coverage(bad)
    results = {"bad": bad, "good": good}
    assert pick_best_forecast_method({"results": results}) == ("good", good)
    assert _complete_backtest_ranking(results)[1] == ["bad"]


def test_report_ranks_exact_decimal_coverage_by_observed_count():
    first = {"success": True, "avg_rmse": 0.1, "successful_tests": "3.0"}
    second = {**first, "successful_tests": 2}
    rows = {"second": second, "first": first}
    assert pick_best_forecast_method({"results": rows})[0] == "first"
    assert _complete_backtest_ranking(rows)[0][0]["successful_tests"] == 3


@pytest.mark.parametrize("rmse", [None, -0.01, float("inf"), float("-inf"), "nan", False, "broken"])
def test_invalid_rmse_never_ranks_even_as_the_only_candidate(rmse):
    results = {"bad": {"success": True, "avg_rmse": rmse}}
    assert pick_best_forecast_method({"results": results}) is None
    assert _complete_backtest_ranking(results) == ([], ["bad"])


@pytest.mark.parametrize("accuracy", [1.1, -0.1, float("inf"), True, float("nan")])
def test_unobserved_directional_accuracy_cannot_win_a_tie_or_meet_a_threshold(accuracy):
    invalid = {"success": True, "avg_rmse": 1.0, "avg_directional_accuracy": accuracy}
    valid = {"success": True, "avg_rmse": 1.01, "avg_directional_accuracy": 0.0}
    results = {"invalid": invalid, "valid": valid}
    assert pick_best_forecast_method({"results": results}) == ("valid", valid)
    assert pick_best_forecast_method({"results": results}, min_directional_accuracy=0.6) is None
    ranking, _ = _complete_backtest_ranking(results)
    assert ranking[0]["avg_directional_accuracy"] is None


def _basic_report(monkeypatch, methods, results):
    def fake_call(func, **kwargs):
        if func.__name__ == "forecast_backtest_run":
            return {"results": results}
        if func.__name__ == "forecast_generate":
            return {"forecast_price": [1, 2], "method": kwargs["method"]}
        return {}

    monkeypatch.setattr("mtdata.core.report_templates.basic._get_raw_result", fake_call)
    return template_basic("EURUSD", 2, None, {
        "_report_execution_sections": ["backtest", "forecast"], "methods": methods,
        "backtest_min_directional_accuracy": 0.6,
    }, include_default_timeframes=False)["sections"]


@pytest.mark.parametrize("params", [
    {"vol_horizons": [1, 2.7]}, {"vol_horizons": [True]}, {"vol_horizons": "12,24"},
    {"vol_horizons": []}, {"vol_horizons": [501]}, {"backtest_steps": 3.9},
    {"backtest_spacing": False}, {"backtest_steps": 201}, {"backtest_spacing": 0},
])
def test_report_rejects_malformed_sampling_budgets(params):
    with pytest.raises(ValueError, match="params"):
        ReportGenerateRequest(symbol="EURUSD", template="basic", params=params)


def test_report_normalizes_distinct_horizons_in_request_order():
    params = {"vol_horizons": ["12", 2, 12], "backtest_steps": "20"}
    request = ReportGenerateRequest(symbol="EURUSD", template="basic", params=params)
    assert request.params == {"vol_horizons": [12, 2], "backtest_steps": 20}
    assert params["vol_horizons"] == ["12", 2, 12]


@pytest.mark.parametrize("bad", [
    {"volatility_horizon": value} for value in [float("inf"), float("nan"), True, -1]
] + [{"success": False, "volatility_horizon": 1}, {"horizon": 1, "volatility_horizon": 1}])
def test_report_sigma_requires_a_valid_estimate_for_the_requested_horizon(monkeypatch, bad):
    def estimator(func, **kwargs):
        return {"volatility_horizon": 0} if kwargs["method"] == "adaptive" else bad

    monkeypatch.setattr("mtdata.core.report_templates.basic._get_raw_result", estimator)
    sections = template_basic("EURUSD", 2, None, {
        "_report_execution_sections": ["volatility"], "vol_method": "garch",
    }, include_default_timeframes=False)["sections"]
    row = sections["volatility"]["matrix"][0]
    assert row["avg"] == 0 and row["avg_method"] == "adaptive_fallback"
    monkeypatch.setattr(advanced, "template_basic", lambda *args: {"sections": {}})
    monkeypatch.setattr(advanced, "_get_raw_result", estimator)
    har = advanced.template_advanced("EURUSD", 2, None, {
        "_report_execution_sections": ["volatility_har_rv"],
    })["sections"]["volatility_har_rv"]
    assert "error" in har


@pytest.mark.parametrize("methods", [["theta"], ["theta", "naive"]])
def test_no_direct_forecast_bypass_for_unmet_accuracy_gate(monkeypatch, methods):
    sections = _basic_report(monkeypatch, methods, {
        "theta": {"success": True, "avg_rmse": 1, "avg_directional_accuracy": 0.59},
    })
    assert sections["forecast"]["selection_mode"] == "blocked_min_directional_accuracy"
    assert "forecast_price" not in sections["forecast"]
    assert "best_method" not in sections["backtest"]


def test_rmse_tolerance_uses_the_best_eligible_reference(monkeypatch):
    sections = _basic_report(monkeypatch, ["theta", "naive"], {
        "theta": {"success": True, "avg_rmse": 1, "avg_directional_accuracy": 0.59},
        "naive": {"success": True, "avg_rmse": 2, "avg_directional_accuracy": 0.6},
    })
    basis = sections["backtest"]["best_method"]["selection_basis"]
    assert basis["best_rmse"] == 2
    assert basis["within_rmse_tolerance"] is True


@pytest.mark.parametrize("value", [True, 1.9, float("inf"), "3.1"])
def test_report_horizon_override_requires_a_whole_bar_count(value):
    with pytest.raises(ValueError, match="horizon"):
        ReportGenerateRequest(symbol="EURUSD", params={"horizon": value})


def test_string_horizon_override_is_normalized_before_template_dispatch():
    params = {"horizon": "42"}
    request = ReportGenerateRequest(symbol="EURUSD", params=params)
    assert request.params["horizon"] == 42
    assert params["horizon"] == "42"


@pytest.mark.parametrize("options", [
    {"backtest_min_directional_accuracy": 70}, {"backtest_min_accuracy": float("nan")},
    {"backtest_min_directional_accuracy": True}, {"backtest_rmse_tolerance": -1},
    {"backtest_rmse_tolerance": float("inf")},
    {"backtest_min_directional_accuracy": 0.65, "backtest_min_accuracy": 0.4},
])
def test_invalid_report_selection_criteria_do_not_silently_relax(options):
    with pytest.raises(ValueError):
        ReportGenerateRequest(symbol="EURUSD", template="basic", params=options)


def test_forecast_only_plan_can_execute_a_required_accuracy_check():
    request = ReportGenerateRequest(symbol="EURUSD", template="basic", params={"backtest_min_accuracy": "0.6"})
    assert request.params["backtest_min_directional_accuracy"] == 0.6
    plan = _resolve_report_section_plan("basic", include_sections="forecast", require_forecast_backtest=True)
    assert plan["execution"] == ["backtest", "forecast"]
    assert plan["selected"] == ["forecast"]


@pytest.mark.parametrize("bad", [
    {"forecast_price": [1, None, 3]}, {"forecast": [{"value": 1}, {"value": float("nan")}]},
    {"forecast_series": [1, True]}, {"forecast": [1, 2], "horizon": 3},
    {"forecast_price": [1, 2], "success": False}, {"forecast_price": [1, 2], "status": "partial"},
])
def test_reports_do_not_compress_missing_steps_or_recover_failed_paths_from_summaries(bad):
    payload = {**bad, "forecast_summary": {"first": 1, "last": 3}, "forecast_vs_last_price": {"direction": "up"}}
    assert extract_report_forecast_values(payload) == []
    assert _build_sections_status({"forecast": payload})["sections"]["forecast"] == "error"
    adapted = adapt_forecast_payload_for_report(payload)
    assert "error" in adapted
    assert "forecast_vs_last_price" not in adapted


def test_report_uses_the_requested_return_quantity_and_preserves_scalar_volatility():
    rows = [{"return": 0.2, "price": 101}, {"return": -0.1, "price": 100}]
    assert extract_report_forecast_values({"quantity": "return", "forecast": rows}) == [0.2, -0.1]
    assert extract_report_forecast_values({
        "forecast_summary_mode": "scalar_volatility_estimate", "horizon": 12,
        "forecast": [{"volatility_per_bar": 0.01, "horizon_steps": 12}],
    }) == [0.01]


@pytest.mark.parametrize("extra", [
    {"forecast": [1, 3]}, {"forecast_series": [1]}, {"predictions": [1, False]},
    {"forecast": [{"price": 1, "value": 2}, {"value": 2}]},
    {"forecast": [{"price": 1, "time": 1}, {"price": 2, "time": 2}],
     "forecast_series": [{"price": 1, "time": 2}, {"price": 2, "time": 3}]},
    {"forecast_price": [1, 0]}, {"forecast_price": [-1, 2]}, {"truncated": True},
])
def test_reports_reject_conflicting_or_nonpositive_prices_across_all_copies(extra):
    result = adapt_forecast_payload_for_report({"forecast_price": [1, 2], "horizon": 2, **extra})
    assert "error" in result
    assert "forecast_price" not in result


def test_report_quantity_does_not_substitute_reconstructed_prices_for_returns():
    payload = {"quantity": "return", "forecast_price": [100, 101], "horizon": 2}
    assert extract_report_forecast_values(payload) == []
    payload.update(forecast_return=[0, -0.1], forecast=[{"return": 0, "price": 100}, {"return": -0.1, "price": 101}])
    assert extract_report_forecast_values(payload) == [0, -0.1]
    payload["forecast_return"][1] = 0.1
    assert not extract_report_forecast_values(payload)


def test_custom_forecast_keeps_signed_target_and_units_after_report_adaptation():
    payload = {
        "quantity": "custom", "forecast_target": [-0.2, 0], "forecast": [{"value": -0.2}, {"value": 0}],
        "target_units": "percent_change", "horizon": 2,
    }
    adapted = adapt_forecast_payload_for_report(payload)
    assert adapted["target_units"] == "percent_change"
    assert extract_report_forecast_values(adapted) == [-0.2, 0]


@pytest.mark.parametrize("override", [
    {"horizon": 1}, {"horizon": 2.5}, {"forecast": []}, {"forecast_time": [1, 3]},
    {"volatility_per_bar": False}, {"volatility_per_bar": 0.1}, {"volatility_horizon": -0.1},
    {"forecast_price": [1, 2]}, {"quantity": "return"},
    {"forecast": [{"volatility_per_bar": 0}, {"volatility_per_bar": 0}]},
])
def test_scalar_volatility_reconciles_horizon_clocks_and_repeated_estimates(override):
    payload = {
        "quantity": "volatility", "forecast_summary_mode": "scalar_volatility_estimate",
        "horizon": 2, "volatility_per_bar": 0, "forecast_time": [1, 2],
        "forecast": [{"horizon_steps": 2, "volatility_per_bar": 0, "start_time": 1, "end_time": 2}],
    }
    assert extract_report_forecast_values(payload) == [0]
    assert extract_report_forecast_values({**payload, **override}) == []


def _advanced_intervals(monkeypatch, params, forecast=None):
    sections = {"backtest": {"best_method": {"method": "theta"}}, "forecast": forecast}
    monkeypatch.setattr(advanced, "template_basic", lambda *args: {"sections": sections})
    calls = []

    def call(func, **kwargs):
        calls.append(kwargs)
        return {"error": "mocked calibration"}

    monkeypatch.setattr(advanced, "_get_raw_result", call)
    report = advanced.template_advanced("EURUSD", 2, None, {
        "_report_execution_sections": ["forecast_conformal"], **params,
    })
    return report["sections"]["forecast_conformal"], calls


@pytest.mark.parametrize(("options", "steps"), [({}, 50), ({"conformal_alpha": 0.01}, 99),
                                               ({"conformal_steps": 30}, 30)])
def test_advanced_calibration_budget_can_attain_requested_quantile(monkeypatch, options, steps):
    _, calls = _advanced_intervals(monkeypatch, options)
    assert calls[0]["steps"] == steps


@pytest.mark.parametrize("options", [
    {"conformal_steps": 25}, {"conformal_alpha": 0.001}, {"conformal_alpha": False},
    {"conformal_spacing": 1.1}, {"conformal_alpha": 0.01, "conformal_steps": 98},
])
def test_impossible_calibration_is_a_section_error_before_backtesting(monkeypatch, options):
    section, calls = _advanced_intervals(monkeypatch, options)
    assert not calls
    assert section["error"]


@pytest.mark.parametrize("times", [
    [1, 1], [2, 1], [True, 2], [1, 1e200], ["bad", "worse"], [1],
    ["2026-01-01T01:00Z", "2026-01-01T02:00+01:00"],
])
def test_forecast_dates_must_identify_one_distinct_instant_per_step(times):
    assert not extract_report_forecast_values({"forecast_time": times, "forecast_price": [1, 2]})
    rows = [{"value": 1, "time": time} for time in times]
    assert not extract_report_forecast_values({"horizon": 2, "forecast": rows})


@pytest.mark.parametrize("metadata", [
    {"forecast_epoch": [1, 3]}, {"forecast": [{"time": 2}, {"time": 3}]},
    {"forecast": [{"time": 1}, {"time": 2, "step": "2.0000000000000001"}]},
    {"forecast": [{"time": 1}, {"time_epoch": 2}]}, {"horizon": "2.0000000000000001"},
])
def test_parallel_forecast_cannot_conceal_misaligned_rows(metadata):
    payload = {"forecast_price": [10, 11], "forecast_time": [1, 2], **metadata}
    assert not extract_report_forecast_values(payload)


def test_forecast_clocks_compare_instants_across_offsets():
    payload = {
        "forecast_price": [10, 11], "forecast_epoch": [1, 2],
        "forecast": [{"value": 10, "time": "1970-01-01T01:00:01+01:00"}, {"value": 11, "time": 2}],
    }
    assert extract_report_forecast_values(payload) == [10, 11]


def test_report_preserves_valid_generic_price_bands_and_rejects_conflicting_aliases():
    payload = {"forecast_price": [10, 11], "lower": [9, 10], "upper": [11, 12]}
    adapted = adapt_forecast_payload_for_report(payload)
    assert adapted["lower_price"] == [9, 10] and adapted["upper_price"] == [11, 12]
    payload.update(lower_price=[8, 10], upper_price=[11, 12])
    assert adapt_forecast_payload_for_report(payload)["forecast_mode"] == "point_only"


def test_invalid_epochs_do_not_break_the_report_clock_or_create_fake_history():
    contract = _derive_report_timestamp_contract({
        "forecast": {"last_observation_epoch": 1e200},
        "context": {"last_snapshot": {"time": True, "time_epoch": 1704067200}},
    }, base_timeframe="H1")
    assert contract["as_of"] == "2024-01-01T01:00:00Z"


@pytest.mark.parametrize("override", [
    {"forecast_time": [2, 1]}, {"forecast_time": [1, True]}, {"forecast_time": ["bad", 2]},
    {"conformal": {"per_step_q": [0.1, -0.1]}}, {"lower_price": [True, 1.9]},
    {"conformal": {"per_step_q": [0.1, 0.1], "calibration_complete": False}},
    {"calibration_sufficient": False}, {"ci_available": False}, {"interval_usage": "diagnostic_only"},
    {"calibration_anchor_tests_failed": 1}, {"success": False}, {"horizon": 3},
])
def test_diagnostic_or_unaligned_conformal_bounds_never_become_a_healthy_section(override):
    data = {
        "forecast_price": [1, 2], "lower_price": [0.9, 1.9], "upper_price": [1.1, 2.1],
        "forecast_time": [1, 2], "conformal": {"per_step_q": [0.1, 0.1]}, **override,
    }
    section = advanced._conformal_report_section(data, method="theta", horizon=2)
    assert section["error"]
    assert "intervals" not in section
    assert _build_sections_status({"forecast_conformal": section})["sections"]["forecast_conformal"] == "error"


def test_compact_native_forecast_rows_avoid_redundant_calibration(monkeypatch):
    payload = {"ci_status": "available", "forecast": [
        {"time": 1, "value": 1, "lower_price": 0.9, "upper_price": 1.1},
        {"time": 2, "value": 2, "lower_price": 1.9, "upper_price": 2.1},
    ]}
    section, calls = _advanced_intervals(monkeypatch, {}, adapt_forecast_payload_for_report(payload))
    assert section["reason"] == "native_forecast_interval_available"
    assert not calls
    del payload["forecast"][0]["upper_price"]
    del payload["ci_status"]
    adapted = adapt_forecast_payload_for_report(payload)
    assert adapted["forecast"] == [{"time": 1, "value": 1}, {"time": 2, "value": 2}]
    assert "lower_price" in payload["forecast"][0]


@pytest.mark.parametrize("override", [
    {"lower_price": [0]}, {"upper_price": [2, 1.9]}, {"upper_price": [True, 2]},
    {"forecast": [{"value": 1, "lower_price": 0, "upper_price": 2, "lower": True, "upper": 2},
                  {"value": 2, "lower_price": 1, "upper_price": 3, "lower": 1, "upper": 3}]},
    {"calibration_sufficient": False}, {"ci_available": False}, {"interval_usage": "diagnostic_only"},
])
def test_invalid_native_bounds_preserve_only_points_and_do_not_skip_calibration(monkeypatch, override):
    payload = {
        "forecast_price": [1, 2], "lower_price": [0, 1], "upper_price": [2, 3],
        "ci_status": "available", "forecast_vs_last_price": {"direction": "up"}, **override,
    }
    adapted = adapt_forecast_payload_for_report(payload)
    assert adapted["forecast_price"] == [1, 2]
    assert "lower_price" not in adapted and "forecast_vs_last_price" not in adapted
    assert adapted["forecast_mode"] == "point_only"
    _, calls = _advanced_intervals(monkeypatch, {}, adapted)
    assert len(calls) == 1
