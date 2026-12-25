"""Backtests with extra inputs make sure that the methods really used them."""

from copy import deepcopy
from unittest.mock import patch

import pytest

from mtdata.forecast import backtest_engine
from mtdata.forecast.methods.classical import NaiveMethod
from mtdata.forecast.methods.mlforecast import MLFLightGBM

from ._market import hourly

FEATURES = {"include": ["tick_volume"], "future_covariates": ["hour"]}
FORECAST = {
    "forecast_price": [100.0, 100.5, 101.0],
    "params_used": {"lags": [1, 2, 24], "n_estimators": 25},
    "diagnostics": {
        "target_points_used": 61,
        "feature_preparation": {
            "include_columns": ["tick_volume"], "indicator_columns": [], "calendar_columns": ["hr_sin"],
            "selected_columns": ["tick_volume", "hr_sin"], "n_features": 2, "observed_feature_lag_bars": 1,
            "observed_future_policy": "carry_forward",
        },
        "feature_consumption": {
            "status": "consumed", "historical_consumed": True, "future_consumed": True, "historical_rows": 61,
            "future_rows": 3, "n_features": 2, "adapter_columns": ["x0", "x1"],
        },
    },
}


def _changed(section, field, value):
    changed = deepcopy(FORECAST)
    changed["diagnostics"][section][field] = value
    return changed


def _run(monkeypatch, *forecasts):
    market = hourly(monkeypatch, 300)
    with patch.object(backtest_engine, "forecast", side_effect=forecasts):
        answer = market.test(
            methods=["mlf_lightgbm"], horizon=3, steps=len(forecasts), features=FEATURES, simulate_trades=False,
            detail="full",
        )
    return answer["results"]["mlf_lightgbm"]


def test_a_real_model_learns_from_the_features(monkeypatch):
    pytest.importorskip("mlforecast")
    pytest.importorskip("lightgbm")
    answer = hourly(monkeypatch, 600).test(methods=["mlf_lightgbm"], steps=2, features=FEATURES, detail="full")
    result = answer["results"]["mlf_lightgbm"]
    assert result["status"] == "complete"
    usage = result["feature_usage"]
    assert usage["anchors_verified"] == 2
    assert "tick_volume" in usage["selected_columns"]
    assert usage["historical_rows_max"] <= result["training_bars"]


def test_the_used_features_are_shown(monkeypatch):
    more_history = _changed("feature_consumption", "historical_rows", 71)
    more_history["diagnostics"]["target_points_used"] = 71
    result = _run(monkeypatch, FORECAST, more_history)
    row = result["details"][0]
    assert row["params_used"]["n_estimators"] == 25
    assert row["feature_usage"] == {
        "status": "consumed", "historical_consumed": True, "future_consumed": True, "historical_rows": 61,
        "future_rows": 3, "n_features": 2, "adapter_columns": ["x0", "x1"],
        "selected_columns": ["tick_volume", "hr_sin"], "include_columns": ["tick_volume"], "indicator_columns": [],
        "calendar_columns": ["hr_sin"], "observed_feature_lag_bars": 1, "observed_future_policy": "carry_forward",
    }
    usage = result["feature_usage"]
    assert (usage["anchors_verified"], usage["historical_rows_min"], usage["historical_rows_max"]) == (2, 61, 71)
    assert usage["selected_columns"] == ["tick_volume", "hr_sin"]


@pytest.mark.parametrize("forecast, problem", [
    (_changed("feature_consumption", "historical_rows", 60), "historical exogenous row count"),
    (_changed("feature_consumption", "adapter_columns", ["tick_volume", "hr_sin"]), "generic feature identity"),
    (_changed("feature_preparation", "observed_feature_lag_bars", True), "lag policy"),
    (_changed("feature_preparation", "observed_future_policy", "unknown"), "future feature policy"),
    (_changed("feature_preparation", "selected_columns", ["tick_volume", None]), "selected feature columns"),
    (_changed("feature_preparation", "selected_columns", ["hr_sin", "hr_sin"]), "selected feature columns"),
    (_changed("feature_preparation", "n_features", "2.00000000000000001"), "counts are invalid"),
    ({**FORECAST, "diagnostics": {"feature_preparation": {}}}, "attestation is missing"),
    ({**FORECAST, "diagnostics": None}, "diagnostics are missing"),
])
def test_a_forecast_that_may_have_ignored_the_features_fails(monkeypatch, forecast, problem):
    result = _run(monkeypatch, forecast)
    assert result["status"] == "failed"
    assert result["details"][0]["error_code"] == "feature_consumption_unverified"
    assert problem in result["details"][0]["error"]


def test_all_test_points_have_to_use_the_same_features(monkeypatch):
    other = _changed("feature_preparation", "selected_columns", ["tick_volume", "hr_cos"])
    other["diagnostics"]["feature_preparation"]["calendar_columns"] = ["hr_cos"]
    result = _run(monkeypatch, FORECAST, other)
    assert (result["status"], result["successful_tests"], result["failed_tests"]) == ("partial", 1, 1)
    assert result["feature_usage"]["anchors_verified"] == 1
    assert "identity changed across anchors" in result["details"][1]["error"]


def test_a_reduction_may_keep_other_features_at_each_test_point(monkeypatch):
    """The share of the movement that pca keeps takes another number of features here and there."""
    first, second = _changed("feature_preparation", "dimred_method", "selectkbest"), deepcopy(FORECAST)
    second["diagnostics"]["feature_preparation"].update(
        dimred_method="selectkbest", selected_columns=["hr_sin"], n_features=1, dimred_n_features=1,
    )
    second["diagnostics"]["feature_consumption"].update(n_features=1, adapter_columns=["x0"])
    result = _run(monkeypatch, first, second)
    assert (result["status"], result["feature_usage"]["anchors_verified"]) == ("complete", 2)


def test_methods_say_whether_they_can_use_features():
    assert (NaiveMethod().supports_historical_exog, NaiveMethod().supports_future_exog) == (False, False)
    assert (MLFLightGBM().supports_historical_exog, MLFLightGBM().supports_future_exog) == (True, True)


def test_methods_that_cannot_use_features_are_refused_before_prices_are_loaded(monkeypatch):
    market = hourly(monkeypatch, 300)
    answer = market.test(methods=["mlf_lightgbm", "naive"], features={"future_covariates": ["hour"]})
    assert answer["error_code"] == "feature_consumption_unsupported"
    assert answer["incompatible_methods"] == [
        {"method": "naive", "supports_historical_exog": False, "supports_future_exog": False}
    ]
    assert "remove --features" in answer["remediation"]
    assert market.requests == []
