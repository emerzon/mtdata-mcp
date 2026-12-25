from __future__ import annotations

import importlib
import logging
import sys
from inspect import signature
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from pydantic import ValidationError

from mtdata.core import forecast as cf
from mtdata.core._mcp_tools import _select_output_fields
from mtdata.forecast import barriers_shared
from mtdata.forecast import use_cases as forecast_use_cases
from mtdata.forecast.exceptions import ForecastError, StoredModelError
from mtdata.forecast.requests import (
    ForecastBacktestRequest,
    ForecastBarrierOptimizeRequest,
    ForecastBarrierProbRequest,
    ForecastConformalIntervalsRequest,
    ForecastGenerateRequest,
    ForecastOptimizeHintsRequest,
    ForecastTuneGeneticRequest,
    ForecastTuneOptunaRequest,
    ForecastVolatilityEstimateRequest,
)
from mtdata.forecast.use_cases import compact as forecast_compact
from mtdata.forecast.use_cases import sktime_index as forecast_sktime_index
from mtdata.shared.constants import DEFAULT_FORECAST_METHOD, DEFAULT_TARGET_METHOD
from mtdata.utils.mt5 import MT5ConnectionError


def _unwrap(fn):
    current = fn
    while hasattr(current, "__wrapped__"):
        current = current.__wrapped__
    return current


@pytest.fixture(autouse=True)
def _skip_mt5_connection(monkeypatch):
    monkeypatch.setattr(cf, "ensure_mt5_connection_or_raise", lambda: None)


def test_attach_timezone_removes_legacy_timestamp_timezone() -> None:
    result = cf._attach_timezone(
        {"success": True, "timestamp_timezone": "America/New_York"},
        operation="forecast_generate",
    )

    assert result["timezone"] == "UTC"
    assert "timestamp_timezone" not in result


def test_forecast_future_as_of_error_has_date_specific_guidance() -> None:
    result = cf._forecast_error_payload(
        "as_of must not be in the future.",
        operation="forecast_generate",
    )

    assert result["error_code"] == "forecast_as_of_in_future"
    assert "forecast_list_methods" not in result["remediation"]
    assert "ISO 8601" in result["remediation"]


def test_unusable_stored_model_says_what_to_do_instead_of_listing_methods() -> None:
    error = StoredModelError("The stored model has expired.", remediation="Leave out model_id.")

    result = cf._forecast_error_payload(error, operation="forecast_generate")

    assert result["error"] == "The stored model has expired."
    assert result["error_code"] == "forecast_model_unusable"
    assert result["remediation"] == "Leave out model_id."
    assert "forecast_list_methods" not in result["related_tools"]


def test_normalize_forecaster_name_and_resolve_variants(monkeypatch):
    monkeypatch.setattr(
        forecast_sktime_index,
        "_registered_sktime_forecasters",
        lambda: {},
    )
    monkeypatch.setattr(
        forecast_sktime_index,
        "_load_sktime_forecaster_index",
        lambda: {},
    )
    monkeypatch.setattr(
        forecast_sktime_index,
        "_discover_sktime_forecasters",
        lambda: {
            "thetaforecaster": ("ThetaForecaster", "sktime.forecasting.theta.ThetaForecaster"),
            "naiveforecaster": ("NaiveForecaster", "sktime.forecasting.naive.NaiveForecaster"),
        },
    )

    assert forecast_use_cases._normalize_forecaster_name("Theta-Forecaster v2") == "thetaforecasterv2"
    assert cf._resolve_sktime_forecaster("theta") == (
        "ThetaForecaster",
        "sktime.forecasting.theta.ThetaForecaster",
    )
    assert cf._resolve_sktime_forecaster("naive_fore") == (
        "NaiveForecaster",
        "sktime.forecasting.naive.NaiveForecaster",
    )
    assert cf._resolve_sktime_forecaster("") is None


def test_resolve_registered_sktime_class_skips_recursive_discovery(monkeypatch):
    monkeypatch.setattr(
        forecast_sktime_index,
        "_registered_sktime_forecasters",
        lambda: {
            "naiveforecaster": (
                "NaiveForecaster",
                "sktime.forecasting.naive.NaiveForecaster",
            ),
        },
    )
    monkeypatch.setattr(
        forecast_sktime_index,
        "_load_sktime_forecaster_index",
        lambda: {},
    )
    monkeypatch.setattr(
        forecast_sktime_index,
        "_discover_sktime_forecasters",
        lambda: pytest.fail("recursive discovery must not run for an exact class"),
    )

    assert cf._resolve_sktime_forecaster("NaiveForecaster") == (
        "NaiveForecaster",
        "sktime.forecasting.naive.NaiveForecaster",
    )


def test_resolve_sktime_class_reuses_persistent_index(monkeypatch):
    monkeypatch.setattr(
        forecast_sktime_index,
        "_registered_sktime_forecasters",
        lambda: {},
    )
    monkeypatch.setattr(
        forecast_sktime_index,
        "_load_sktime_forecaster_index",
        lambda: {
            "ararforecaster": (
                "ARARForecaster",
                "sktime.forecasting.trend.ARARForecaster",
            ),
        },
    )
    monkeypatch.setattr(
        forecast_sktime_index,
        "_discover_sktime_forecasters",
        lambda: pytest.fail("persistent exact lookup must not rediscover sktime"),
    )

    assert cf._resolve_sktime_forecaster("ARARForecaster") == (
        "ARARForecaster",
        "sktime.forecasting.trend.ARARForecaster",
    )


def test_sktime_forecaster_index_round_trip(tmp_path, monkeypatch):
    index_path = tmp_path / "sktime-index.json"
    monkeypatch.setattr(
        forecast_sktime_index,
        "_sktime_forecaster_index_path",
        lambda: index_path,
    )
    mapping = {
        "naiveforecaster": (
            "NaiveForecaster",
            "sktime.forecasting.naive.NaiveForecaster",
        ),
    }

    forecast_use_cases._store_sktime_forecaster_index(mapping)

    assert forecast_use_cases._load_sktime_forecaster_index() == mapping


def test_discover_sktime_forecasters_uses_registry_and_skips_required_ctors(monkeypatch):
    forecast_sktime_index._discover_sktime_forecasters.cache_clear()
    monkeypatch.setattr(
        forecast_sktime_index,
        "_store_sktime_forecaster_index",
        lambda _mapping: None,
    )

    class ThetaForecaster:
        def __init__(self, sp=1):
            self.sp = sp

    class NeedsArgForecaster:
        def __init__(self, required):
            self.required = required

    class BaseDeepNetworkPyTorch:
        def __init__(self):
            pass

    fake_registry = ModuleType("sktime.registry")

    def fake_all_estimators(*, estimator_types, return_names):
        assert estimator_types == "forecaster"
        assert return_names is True
        return [
            ("ThetaForecaster", ThetaForecaster),
            ("NeedsArgForecaster", NeedsArgForecaster),
            ("_PrivateForecaster", ThetaForecaster),
        ]

    fake_registry.all_estimators = fake_all_estimators
    monkeypatch.setitem(sys.modules, "sktime.registry", fake_registry)

    mapping = cf._discover_sktime_forecasters()

    assert mapping == {
        "thetaforecaster": ("ThetaForecaster", f"{ThetaForecaster.__module__}.ThetaForecaster"),
    }
    assert "basedeepnetworkpytorch" not in mapping
    forecast_sktime_index._discover_sktime_forecasters.cache_clear()


def test_forecast_generate_routes_by_library_and_validates_inputs(monkeypatch):
    raw = _unwrap(cf.forecast_generate)
    captured = {}

    def fake_forecast_impl(**kwargs):
        captured.update(kwargs)
        return {"ok": True, "method": kwargs["method"], "params": kwargs["params"]}

    monkeypatch.setattr(cf, "_forecast_impl", fake_forecast_impl)
    monkeypatch.setattr(
        cf,
        "_resolve_sktime_forecaster",
        lambda q: ("ThetaForecaster", "sktime.forecasting.theta.ThetaForecaster") if q == "theta" else None,
    )

    with pytest.raises(Exception):
        ForecastGenerateRequest(symbol="EURUSD", horizon=0)

    # The default method belongs to this project, not to the library.
    out = raw(request=ForecastGenerateRequest(symbol="EURUSD", library="statsforecast"))
    assert out["error"] == "method is required for library=statsforecast"

    out = raw(request=ForecastGenerateRequest(symbol="EURUSD", library="sktime", method="unknown"))
    assert "Unknown sktime forecaster" in out["error"]

    captured.clear()
    out = raw(
        request=ForecastGenerateRequest(
            symbol="EURUSD",
            library="native",
            method="naive",
            params={"bogus": 1},
        )
    )
    assert out["success"] is False
    assert out["error_code"] == "unknown_parameter"
    assert out["unknown_keys"] == ["bogus"]
    assert out["valid_keys"] == []
    assert captured == {}

    out = raw(request=ForecastGenerateRequest(symbol="EURUSD", library="native", method=""))
    assert out["ok"] is True
    assert captured["method"] == "ensemble"
    assert captured["params"] == {}

    out = raw(request=ForecastGenerateRequest(symbol="EURUSD", library="statsforecast", method="AutoARIMA", params={}))
    assert out["ok"] is True
    assert captured["method"] == "statsforecast"
    assert captured["params"]["model_name"] == "AutoARIMA"
    assert out["method"] == "AutoARIMA"
    assert out["library"] == "statsforecast"

    out = raw(request=ForecastGenerateRequest(symbol="EURUSD", library="statsforecast", method="sf_autoarima", params={}))
    assert out["ok"] is True
    assert captured["method"] == "sf_autoarima"
    assert captured["params"] == {}
    assert out["method"] == "sf_autoarima"
    assert out["library"] == "statsforecast"

    stored_model_id = "sf_autoarima/EURUSD_H1/abc123"
    out = raw(
        request=ForecastGenerateRequest(
            symbol="EURUSD",
            library="statsforecast",
            method="sf_autoarima",
            model_id=stored_model_id,
            model_cache="require_existing",
        )
    )
    assert out["ok"] is True
    assert captured["method"] == "sf_autoarima"
    assert "model_name" not in captured["params"]
    assert captured["model_id"] == stored_model_id

    out = raw(
        request=ForecastGenerateRequest(
            symbol="EURUSD",
            library="statsforecast",
            method="AutoARIMA",
            model_id=stored_model_id,
            model_cache="require_existing",
        )
    )
    assert out["ok"] is True
    assert captured["method"] == "sf_autoarima"
    assert "model_name" not in captured["params"]

    out = raw(request=ForecastGenerateRequest(symbol="EURUSD", library="native", method="statsforecast:autoarima", params={}))
    assert out["success"] is False
    assert "belongs to library 'statsforecast'" in out["error"]

    out = raw(
        request=ForecastGenerateRequest(
            symbol="EURUSD",
            library="native",
            method="sf_theta",
        )
    )
    assert out["success"] is False
    assert "belongs to library 'statsforecast'" in out["error"]

    out = raw(
        request=ForecastGenerateRequest(
            symbol="EURUSD",
            model_id=stored_model_id,
            model_cache="require_existing",
        )
    )
    assert out["ok"] is True
    assert captured["method"] == "sf_autoarima"
    assert captured["model_id"] == stored_model_id

    out = raw(request=ForecastGenerateRequest(symbol="EURUSD", library="sktime", method="theta", params={}))
    assert out["ok"] is True
    assert captured["method"] == "sktime"
    assert captured["params"]["estimator"] == "sktime.forecasting.theta.ThetaForecaster"

    out = raw(request=ForecastGenerateRequest(symbol="EURUSD", library="sktime", method="skt_theta", params={}))
    assert out["ok"] is True
    assert captured["method"] == "skt_theta"
    assert captured["params"] == {}
    assert out["method"] == "skt_theta"
    assert out["library"] == "sktime"

    stored_sktime_model_id = "skt_naive/EURUSD_H1/abc123"
    out = raw(
        request=ForecastGenerateRequest(
            symbol="EURUSD",
            model_id=stored_sktime_model_id,
            model_cache="require_existing",
        )
    )
    assert out["ok"] is True
    assert captured["method"] == "skt_naive"
    assert "estimator" not in captured["params"]
    assert captured["model_id"] == stored_sktime_model_id

    out = raw(request=ForecastGenerateRequest(symbol="EURUSD", library="native", method="sktime:theta", params={}))
    assert out["success"] is False
    assert "belongs to library 'sktime'" in out["error"]

    out = raw(
        request=ForecastGenerateRequest(
            symbol="EURUSD",
            library="sktime",
            method="sktime.forecasting.naive.NaiveForecaster",
            params={},
        )
    )
    assert out["ok"] is True
    assert captured["params"]["estimator"] == "sktime.forecasting.naive.NaiveForecaster"

    out = raw(
        request=ForecastGenerateRequest(
            symbol="EURUSD",
            library="mlforecast",
            method="sklearn.linear_model.LinearRegression",
            params={},
        )
    )
    assert out["ok"] is True
    assert captured["method"] == "mlforecast"
    assert captured["params"]["model"] == "sklearn.linear_model.LinearRegression"
    assert out["method"] == "sklearn.linear_model.LinearRegression"
    assert out["library"] == "mlforecast"

    out = raw(request=ForecastGenerateRequest(symbol="EURUSD", library="native", method="mlforecast:rf", params={"lags": [1, 2, 3]}))
    assert out["success"] is False
    assert "belongs to library 'mlforecast'" in out["error"]

    out = raw(request=ForecastGenerateRequest(symbol="EURUSD", library="native", method="native:theta"))
    assert out["ok"] is True
    assert captured["method"] == "theta"
    assert captured["params"] == {}

    with pytest.raises(Exception):
        ForecastGenerateRequest(symbol="EURUSD", library="unsupported", method="x")


def test_forecast_generate_native_theta_preserves_actual_interval_guidance(monkeypatch):
    raw = _unwrap(cf.forecast_generate)

    def fake_forecast_impl(**kwargs):
        return {
            "ok": True,
            "method": kwargs["method"],
            "warnings": [
                "Point forecast only for method 'theta'; confidence intervals are unavailable. "
                "Use forecast_conformal_intervals for uncertainty bands."
            ],
        }

    monkeypatch.setattr(cf, "_forecast_impl", fake_forecast_impl)

    out = raw(request=ForecastGenerateRequest(symbol="BTCUSD", timeframe="H1", library="native", method="theta", horizon=12))

    assert out["ok"] is True
    assert out["success"] is True
    assert len(out["warnings"]) == 1
    assert "forecast_conformal_intervals" in out["warnings"][0]
    assert all("StatsForecast theta is available" not in str(w) for w in out["warnings"])


def test_run_forecast_generate_adds_available_methods_to_invalid_error(monkeypatch):
    monkeypatch.setattr(
        forecast_compact,
        "get_forecast_methods_snapshot",
        lambda: {
            "methods": [
                {"method": "theta", "available": True},
                {"method": "drift", "available": True},
                {"method": "missing_dependency", "available": False},
            ]
        },
    )

    result = forecast_use_cases.run_forecast_generate(
        ForecastGenerateRequest(symbol="EURUSD", method="nope"),
        forecast_impl=lambda **kwargs: {
            "error": "Invalid method: nope. Run forecast_list_methods for the full catalog."
        },
    )

    assert result["valid_values"] == {"method": ["drift", "theta"]}
    assert result["related_tools"] == ["forecast_list_methods"]


def test_forecast_generate_compact_uses_canonical_payload_symbol():
    out = forecast_use_cases._apply_forecast_generate_detail(
        {
            "success": True,
            "symbol": "EURUSD",
            "symbol_requested": "EUR/USD",
            "method": "theta",
            "horizon": 1,
            "quantity": "price",
            "forecast_time": ["t1"],
            "forecast_price": [1.1],
        },
        ForecastGenerateRequest(symbol="EUR/USD", timeframe="H1", method="theta", horizon=1),
    )

    assert out["symbol"] == "EURUSD"
    assert out["symbol_requested"] == "EUR/USD"
    assert out["forecast"][0]["time"] == "t1"


def test_run_forecast_generate_logs_finish_event(caplog):
    with caplog.at_level("DEBUG", logger="mtdata.forecast.use_cases"):
        result = forecast_use_cases.run_forecast_generate(
            ForecastGenerateRequest(symbol="EURUSD", timeframe="H1", library="native", method="theta"),
            forecast_impl=lambda **kwargs: {"ok": True, "method": kwargs["method"]},
            resolve_sktime_forecaster=lambda query: None,
        )
    assert result["ok"] is True
    assert any(
        "event=finish operation=forecast_generate success=True" in record.message
        for record in caplog.records
    )


def test_run_forecast_generate_routes_date_range_to_impl(monkeypatch):
    captured = {}

    def fake_forecast_impl(**kwargs):
        captured.update(kwargs)
        return {
            "success": True,
            "volatility_per_bar": 0.01,
            "quantity": "volatility",
        }

    result = forecast_use_cases.run_forecast_generate(
        ForecastGenerateRequest(
            symbol="EURUSD",
            start="2023-01-01",
            end="2023-03-31",
            quantity="volatility",
        ),
        forecast_impl=fake_forecast_impl,
        resolve_sktime_forecaster=lambda _query: None,
    )

    assert result["success"] is True
    assert result["forecast"] == [{"volatility_per_bar_pct": 1.0}]
    assert captured["start"] == "2023-01-01"
    assert captured["end"] == "2023-03-31"


def test_run_forecast_generate_routes_volatility_proxy_to_impl():
    captured = {}

    def fake_forecast_impl(**kwargs):
        captured.update(kwargs)
        return {"success": True, "method": kwargs["method"], "proxy": kwargs.get("proxy"), "volatility_per_bar": 0.01}

    result = forecast_use_cases.run_forecast_generate(
        ForecastGenerateRequest(
            symbol="EURUSD",
            method="theta",
            quantity="volatility",
            proxy="abs_return",
        ),
        forecast_impl=fake_forecast_impl,
        resolve_sktime_forecaster=lambda _query: None,
    )

    assert result["success"] is True
    assert captured["quantity"] == "volatility"
    assert captured["proxy"] == "abs_return"


def test_run_forecast_generate_defaults_general_volatility_proxy():
    captured = {}

    def fake_forecast_impl(**kwargs):
        captured.update(kwargs)
        return {"success": True, "method": kwargs["method"], "proxy": kwargs.get("proxy"), "volatility_per_bar": 0.01}

    result = forecast_use_cases.run_forecast_generate(
        ForecastGenerateRequest(
            symbol="EURUSD",
            method="theta",
            quantity="volatility",
        ),
        forecast_impl=fake_forecast_impl,
        resolve_sktime_forecaster=lambda _query: None,
    )

    assert result["success"] is True
    assert captured["proxy"] == "abs_return"
    assert any("defaulted proxy=abs_return" in item for item in result["warnings"])


def test_run_forecast_volatility_routes_date_range_to_impl():
    captured = {}

    def fake_volatility_impl(**kwargs):
        captured.update(kwargs)
        return {"success": True, "volatility_per_bar": 0.01}

    result = forecast_use_cases.run_forecast_volatility_estimate(
        ForecastVolatilityEstimateRequest(
            symbol="EURUSD",
            start="2023-01-01",
            end="2023-03-31",
        ),
        forecast_volatility_impl=fake_volatility_impl,
    )

    assert result["success"] is True
    assert captured["start"] == "2023-01-01"
    assert captured["end"] == "2023-03-31"


def test_forecast_generate_converts_typed_forecast_errors(monkeypatch):
    raw = _unwrap(cf.forecast_generate)

    monkeypatch.setattr(cf, "_forecast_impl", lambda **kwargs: (_ for _ in ()).throw(ForecastError("engine exploded")))

    out = raw(request=ForecastGenerateRequest(symbol="EURUSD", library="native", method="theta"))

    assert out["success"] is False
    assert out["error"] == "engine exploded"
    assert out["error_code"] == "forecast_generate_error"
    assert out["operation"] == "forecast_generate"
    assert isinstance(out.get("request_id"), str)


def test_forecast_generate_logs_finish_event(caplog, monkeypatch):
    raw = _unwrap(cf.forecast_generate)
    monkeypatch.setattr(cf, "_forecast_impl", lambda **kwargs: {"success": True, "method": kwargs["method"]})

    with caplog.at_level(logging.DEBUG, logger=cf.logger.name):
        out = raw(request=ForecastGenerateRequest(symbol="EURUSD", library="native", method="theta"))

    assert out["success"] is True
    assert any(
        "event=finish operation=forecast_generate success=True" in record.message
        for record in caplog.records
    )


def test_forecast_generate_wrapper_emits_single_finish_event(caplog, monkeypatch):
    raw = _unwrap(cf.forecast_generate)
    monkeypatch.setattr(cf, "_forecast_impl", lambda **kwargs: {"success": True, "method": kwargs["method"]})

    with caplog.at_level(logging.DEBUG):
        out = raw(request=ForecastGenerateRequest(symbol="EURUSD", library="native", method="theta"))

    assert out["success"] is True
    finish_records = [
        record
        for record in caplog.records
        if "event=finish operation=forecast_generate success=True" in record.message
    ]
    assert len(finish_records) == 1
    assert finish_records[0].name == cf.logger.name


def test_forecast_generate_returns_connection_error_payload(monkeypatch):
    raw = _unwrap(cf.forecast_generate)

    def fail_connection():
        raise MT5ConnectionError("Failed to connect to MetaTrader5. Ensure MT5 terminal is running.")

    monkeypatch.setattr(cf, "ensure_mt5_connection_or_raise", fail_connection)
    monkeypatch.setattr(cf, "_forecast_impl", lambda **kwargs: pytest.fail("forecast implementation should not run"))

    out = raw(request=ForecastGenerateRequest(symbol="EURUSD", library="native", method="theta"))

    assert out["success"] is False
    assert out["error"] == "Failed to connect to MetaTrader5. Ensure MT5 terminal is running."
    assert out["error_code"] == "mt5_connection_error"
    assert out["operation"] == "mt5_ensure_connection"
    assert isinstance(out.get("request_id"), str)


@pytest.mark.parametrize(("tool", "request_type"), [
    (cf.forecast_tune_optuna, ForecastTuneOptunaRequest),
    (cf.forecast_tune_genetic, ForecastTuneGeneticRequest),
    (cf.forecast_optimize_hints, ForecastOptimizeHintsRequest),
])
def test_all_tuning_tools_run_the_same_search(caplog, monkeypatch, tool, request_type):
    name, request = tool.__name__, request_type(symbol="EURUSD", methods=["theta"])
    search = Mock(return_value={"success": True, "recommendation": {}})
    monkeypatch.setattr(cf, "run_forecast_tuning", search)
    with caplog.at_level(logging.DEBUG, logger=cf.logger.name):
        out = _unwrap(tool)(request=request)
    search.assert_called_once_with(request)
    assert out["success"] is True
    assert any(f"event=finish operation={name} success=True" in record.message for record in caplog.records)

    search.side_effect = RuntimeError("engine exploded")
    out = _unwrap(tool)(request=request)
    assert out["success"] is False
    assert out["error"] == "Error in the search for better settings: engine exploded"


def test_a_separate_process_searches_with_the_same_request(monkeypatch):
    search = Mock(return_value={"success": True})
    monkeypatch.setattr(cf, "run_forecast_tuning", search)
    request = ForecastTuneOptunaRequest(symbol="EURUSD", methods=["ses"], n_trials=3, search_space={"alpha": [0.1, 0.5]})
    cf._run_forecast_payload_direct("forecast_tune_optuna", cf._model_payload(request))
    search.assert_called_once_with(request)


@pytest.mark.parametrize(("methods", "gpu"), [(None, False), (["theta"], False), (["ses", "nhits"], True)])
def test_a_search_with_neural_networks_gets_its_own_process(monkeypatch, methods, gpu):
    monkeypatch.setattr("mtdata.forecast.gpu_runtime.forecast_methods_may_use_gpu", lambda names: "nhits" in names)
    assert cf._forecast_payload_may_use_gpu("forecast_tune_optuna", {"methods": methods}) is gpu


def test_forecast_barrier_optimize_logs_finish_event(caplog, monkeypatch):
    raw = _unwrap(cf.forecast_barrier_optimize)
    monkeypatch.setattr(cf, "run_forecast_barrier_optimize", lambda request, parse_kv_or_json, barrier_optimize_impl: {"success": True, "best": {}})

    with caplog.at_level(logging.DEBUG, logger=cf.logger.name):
        out = raw(request=ForecastBarrierOptimizeRequest(symbol="EURUSD"))

    assert out["success"] is True
    assert any(
        "event=finish operation=forecast_barrier_optimize success=True" in record.message
        for record in caplog.records
    )


def test_forecast_barrier_optimize_request_defaults_to_summary_output():
    request = ForecastBarrierOptimizeRequest(symbol="EURUSD")
    assert request.search_profile == "medium"
    assert set(ForecastBarrierOptimizeRequest.model_fields) >= {
        "symbol",
        "timeframe",
        "horizon",
        "method",
        "direction",
        "mode",
        "params",
        "objective",
        "top_k",
        "candidate_filter",
        "min_ev",
        "min_edge",
        "min_kelly",
        "grid_style",
        "preset",
        "search_profile",
        "detail",
    }
    assert "output_mode" not in ForecastBarrierOptimizeRequest.model_fields
    assert "tp_min" not in ForecastBarrierOptimizeRequest.model_fields
    assert "statistical_robustness" not in ForecastBarrierOptimizeRequest.model_fields
    assert "format" not in ForecastBarrierOptimizeRequest.model_fields


def test_forecast_barrier_requests_normalize_known_direction_aliases_only():
    barrier = {"kind": "tp_sl", "unit": "pct", "take_profit": 0.5, "stop_loss": 0.3}
    assert ForecastBarrierProbRequest(symbol="EURUSD", barrier=barrier, direction="buy").direction == "long"
    assert ForecastBarrierOptimizeRequest(symbol="EURUSD", direction="DOWN").direction == "short"
    with pytest.raises(ValidationError, match="direction"):
        ForecastBarrierProbRequest(symbol="EURUSD", barrier=barrier, direction="weird")


def test_forecast_barrier_optimize_request_rejects_removed_output_field():
    with pytest.raises(ValidationError, match="output was removed; use detail"):
        ForecastBarrierOptimizeRequest(symbol="EURUSD", output="summary")


def test_forecast_barrier_optimize_request_rejects_removed_format_field():
    with pytest.raises(ValidationError, match="format was removed; use json"):
        ForecastBarrierOptimizeRequest(symbol="EURUSD", format="full")


def test_forecast_barrier_optimize_request_rejects_top_level_advanced_params():
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ForecastBarrierOptimizeRequest(symbol="EURUSD", tp_min=0.5)


@pytest.mark.parametrize("profile", ["quickstart", "core"])
def test_the_short_list_of_methods_has_those_that_are_used_by_default(profile):
    listed = {row["method"] for row in _unwrap(cf.forecast_list_methods)(profile=profile)["methods"]}
    assert {DEFAULT_FORECAST_METHOD, DEFAULT_TARGET_METHOD} <= listed


def test_forecast_list_library_models_and_list_methods(monkeypatch):
    stats_mod = ModuleType("statsforecast")
    models_mod = ModuleType("statsforecast.models")
    models_mod.__name__ = "statsforecast.models"
    models_mod.AutoARIMA = type(
        "AutoARIMA",
        (),
        {
            "__module__": "statsforecast.models",
            "fit": lambda self: None,
        },
    )
    models_mod.OtherHelper = 123
    stats_mod.models = models_mod

    monkeypatch.setitem(sys.modules, "statsforecast", stats_mod)
    monkeypatch.setattr(
        cf,
        "_discover_sktime_forecasters",
        lambda: {
            "thetaforecaster": ("ThetaForecaster", "sktime.forecasting.theta.ThetaForecaster"),
            "naiveforecaster": ("NaiveForecaster", "sktime.forecasting.naive.NaiveForecaster"),
        },
    )

    raw_list_models = _unwrap(cf.forecast_list_library_models)
    out_native = raw_list_models("native", detail="full")
    assert out_native["library"] == "native"
    assert out_native["catalog_source"] == "rebuilt"
    assert isinstance(out_native["models"], list)
    assert out_native["models"][0]["method"]
    assert out_native["models"][0]["available"] is True
    assert isinstance(out_native["capabilities"], list)
    assert out_native["capabilities"][0]["execution"]["library"] == "native"

    out_stats = raw_list_models("statsforecast", detail="full")
    assert out_stats["library"] == "statsforecast"
    assert any(
        row["method"] == "AutoARIMA" and row["model"] == "AutoARIMA"
        for row in out_stats["models"]
    )
    assert isinstance(out_stats["usage"], list)
    assert out_stats["capabilities"][0]["execution"]["library"] == "statsforecast"
    assert out_stats["capabilities"][0]["selector"]["key"] == "model_name"

    out_sktime = raw_list_models("sktime", detail="full")
    assert [row["model"] for row in out_sktime["models"]] == [
        "NaiveForecaster",
        "ThetaForecaster",
    ]
    assert out_sktime["capabilities"][0]["selector"]["key"] == "estimator"
    assert out_sktime["capabilities"][0]["execution"]["method"] == "sktime"

    out_ml = raw_list_models("mlforecast", detail="full")
    assert out_ml["library"] == "mlforecast"
    assert out_ml["models"][0]["method"] == "mlforecast"
    assert "note" in out_ml
    assert out_ml["capabilities"][0]["selector"]["key"] == "model"

    out_bad = raw_list_models("other")
    assert "Unsupported library" in out_bad["error"]

    class FalseLike:
        def __bool__(self):
            return False

    monkeypatch.setattr(
        cf,
        "_get_library_forecast_capabilities",
        lambda lib, **_kwargs: [
            {
                "method": "theta",
                "namespace": "native",
                "available": True,
                "execution": {"library": "native", "method": "theta"},
            },
            {
                "method": "unavailable_model",
                "namespace": "native",
                "available": FalseLike(),
                "execution": {"library": "native", "method": "unavailable_model"},
            },
        ]
        if lib == "native"
        else [],
    )
    out_native_available = raw_list_models("native", show_unavailable=False)
    assert out_native_available["models"] == [
        {"method": "theta", "available": True}
    ]
    assert out_native_available["total"] == 2
    assert out_native_available["total_filtered"] == 1
    assert out_native_available["available"] == 1
    assert out_native_available["filters"]["show_unavailable"] is False
    out_native_all = raw_list_models("native")
    assert out_native_all["models"] == [
        {"method": "theta", "available": True},
        {"method": "unavailable_model", "available": False},
    ]
    assert out_native_all["total"] == 2
    assert out_native_all["total_filtered"] == 2
    assert out_native_all["available"] == 1
    assert out_native_all["filters"]["show_unavailable"] is True

    monkeypatch.setattr(
        cf,
        "_get_registered_forecast_capabilities",
        lambda: [
            {
                "method": "theta",
                "supports": {"ci": True},
            },
            {
                "method": "mlf_rf",
                "supports": {"ci": False},
            },
            {
                "method": "sf_autoarima",
                "namespace": "statsforecast",
                "supports": {"ci": True},
            },
            {
                "method": "sf_theta",
                "namespace": "statsforecast",
                "supports": {"ci": True},
            },
            {
                "method": "sf_ets",
                "namespace": "statsforecast",
                "supports": {"ci": True},
            },
            {
                "method": "sf_naive",
                "namespace": "statsforecast",
                "supports": {"ci": True},
            },
        ],
    )

    monkeypatch.setattr(
        cf,
        "_get_forecast_methods_data",
        lambda: {
            "total": 2,
            "categories": {"classical": ["theta"], "ml": ["mlf_rf"]},
            "methods": [
                {
                    "method": "theta",
                    "available": True,
                    "description": "Theta model.",
                    "params": [{"name": "window"}],
                    "requires": [],
                    "supports": {"ci": True},
                    "supports_training": False,
                },
                {
                    "method": "mlf_rf",
                    "available": False,
                    "description": "RF model.",
                    "params": [{"name": "n_estimators"}, {"name": "max_depth"}],
                    "requires": ["mlforecast", "sklearn"],
                    "supports_training": False,
                },
            ],
        },
    )
    compact = _unwrap(cf.forecast_list_methods)(profile="quickstart")
    assert compact["catalog_source"] == "rebuilt"
    assert "detail" not in compact
    assert compact["catalog_total"] == 2
    assert compact["available"] == 1
    assert compact["unavailable"] == 0
    assert compact["methods"][0]["method"] == "theta"
    assert "category_summary" not in compact
    assert "categories" not in compact
    assert "params_count" not in compact["methods"][0]
    assert "description" not in compact["methods"][0]
    assert compact["methods"][0]["range_for_custom_targets"] is True
    assert compact["methods"][0]["supports_training"] is False
    assert "namespace" not in compact["methods"][0]
    assert "method_id" not in compact["methods"][0]
    assert "concept" not in compact["methods"][0]
    assert "capability_id" not in compact["methods"][0]
    assert "adapter_method" not in compact["methods"][0]
    assert "selector" not in compact["methods"][0]
    assert "params" not in compact["methods"][0]
    assert all("requires" not in row for row in compact["methods"])
    assert compact["pagination"]["returned"] == 1
    assert compact["count"] == 1
    assert compact["pagination"]["more_available"] == 0
    assert compact["profile"] == "quickstart"
    assert compact["profile_methods_hidden"] == 1
    assert compact["profile_hint"] == "Use profile=all to list all registered methods."
    assert "filters" not in compact
    assert "barrier_methods" not in compact
    assert "Full view" not in compact["note"]
    assert "volatility_methods" not in compact

    standard = _unwrap(cf.forecast_list_methods)(detail="standard", profile="quickstart")
    assert standard["detail"] == "standard"
    assert standard["methods"][0]["description"] == "Theta model."
    assert standard["methods"][0]["params_count"] == 1
    assert "volatility_methods" not in standard
    assert "barrier_methods" not in standard

    volatility_filtered = _unwrap(cf.forecast_list_methods)(
        detail="full",
        profile="all",
        search_term="ewma",
        show_unavailable=True,
    )
    assert "volatility_methods" not in volatility_filtered
    assert "barrier_methods" not in volatility_filtered
    ewma_row = next(
        row
        for row in volatility_filtered["methods"]
        if row["method"] == "ewma"
    )
    assert ewma_row["tool"] == "forecast_volatility_estimate"
    assert any(param.get("name") == "lambda_" for param in ewma_row.get("params") or [])

    barrier_filtered = _unwrap(cf.forecast_list_methods)(
        detail="full",
        profile="all",
        search_term="bootstrap",
        show_unavailable=True,
    )
    bootstrap_row = next(
        row
        for row in barrier_filtered["methods"]
        if row["method"] == "bootstrap"
    )
    assert bootstrap_row["tool"] == "forecast_barrier_prob"
    assert any(param.get("name") == "block_size" for param in bootstrap_row.get("params") or [])

    compact_all = _unwrap(cf.forecast_list_methods)(show_unavailable=True, profile="all")
    unavailable_method = next(row for row in compact_all["methods"] if row["available"] is False)
    assert unavailable_method["unavailable_reason"] == "Requires: mlforecast, sklearn"

    compact_available = _unwrap(cf.forecast_list_methods)(
        profile="all",
        show_unavailable=False,
    )
    assert compact_available["catalog_total"] == 2
    assert compact_available["filtered_total"] == 2
    assert compact_available["available"] == 1
    assert compact_available["unavailable"] == 1
    assert compact_available["unavailable_hidden"] == 1
    assert len(compact_available["methods"]) == 1
    assert compact_available["pagination"]["total"] == 1

    full = _unwrap(cf.forecast_list_methods)(detail="full", show_unavailable=True, profile="all")
    assert full["detail"] == "full"
    assert full["catalog_total"] == 2
    assert full["filtered_total"] == 2
    assert full["available"] == 1
    assert full["unavailable"] == 1
    assert full["pagination"]["total"] == 2
    assert full["pagination"]["returned"] == 2
    assert isinstance(full.get("methods"), list)
    assert "params" in full["methods"][0]
    assert full["methods"][0]["params"] == [{"name": "window"}]
    assert "method_id" not in full["methods"][0]
    assert "capability_id" not in full["methods"][0]
    assert "concept" not in full["methods"][0]
    assert "adapter_method" not in full["methods"][0]
    assert "execution" not in full["methods"][0]
    assert "selector" not in full["methods"][0]
    assert full["methods"][0]["range_for_custom_targets"] is True
    assert full["methods"][0]["supports_training"] is False
    assert full["methods"][1]["range_for_custom_targets"] is False
    assert full["methods"][1]["supports_training"] is False
    assert full["methods"][1]["library"] == "native"
    assert "barrier_methods" not in full
    assert "volatility_methods" not in full
    assert full["count"] == 2

    monkeypatch.setattr(
        cf,
        "_get_forecast_methods_data",
        lambda: {
            "total": 1,
            "categories": {"classical": ["naive"]},
            "methods": [
                {
                    "method": "naive",
                    "available": True,
                    "description": "naive",
                    "params": [],
                    "requires": [],
                },
            ],
        },
    )
    compact_repeated_description = _unwrap(cf.forecast_list_methods)()
    assert "profile" not in compact_repeated_description
    assert "description" not in compact_repeated_description["methods"][0]

    monkeypatch.setattr(
        cf,
        "_get_forecast_methods_data",
        lambda: {
            "total": 5,
            "categories": {
                "classical": ["theta"],
                "statsforecast": ["sf_autoarima", "sf_theta", "sf_ets", "sf_naive"],
            },
            "methods": [
                {"method": "theta", "available": True, "description": "Theta.", "params": [], "requires": [], "supports_training": False},
                {"method": "sf_autoarima", "available": True, "description": "A", "params": [], "requires": [], "supports_training": True},
                {"method": "sf_theta", "available": True, "description": "B", "params": [], "requires": [], "supports_training": True},
                {"method": "sf_ets", "available": False, "description": "C", "params": [], "requires": [], "supports_training": True},
                {"method": "sf_naive", "available": True, "description": "D", "params": [], "requires": [], "supports_training": True},
            ],
        },
    )
    grouped = _unwrap(cf.forecast_list_methods)(profile="all")
    params = signature(_unwrap(cf.forecast_list_methods)).parameters
    assert "search_term" in params
    assert "search" not in params
    assert "category" in params
    assert "library" in params
    assert "supports_ci" in params
    assert "show_unavailable" in params
    assert "all" not in params
    sf_rows = [r for r in grouped["methods"] if r.get("category") == "statsforecast"]
    assert len(sf_rows) == 4
    assert all(str(r.get("category")) == "statsforecast" for r in sf_rows)
    assert grouped["pagination"]["more_available"] == 0
    filtered = _unwrap(cf.forecast_list_methods)(search_term="theta", limit=1, profile="all")
    assert "filters" not in filtered
    assert len(filtered["methods"]) == 1
    assert filtered["pagination"]["more_available"] >= 1
    assert "theta" in str(filtered["methods"][0]["method"]).lower()
    sf_only = _unwrap(cf.forecast_list_methods)(library="statsforecast", profile="all")
    assert "filters" not in sf_only
    assert all(
        row.get("category") == "statsforecast" for row in sf_only["methods"]
    )
    category_only = _unwrap(cf.forecast_list_methods)(category="statsforecast", profile="all")
    assert category_only["row_key"] == "methods"
    assert "filters" not in category_only
    assert all(row.get("category") == "statsforecast" for row in category_only["methods"])
    invalid_category = _unwrap(cf.forecast_list_methods)(
        category="statsforecast_typo", profile="all"
    )
    assert "Invalid category filter" in invalid_category["error"]
    assert "statsforecast" in invalid_category["error"]
    ci_only = _unwrap(cf.forecast_list_methods)(supports_ci=True, profile="all")
    assert "filters" not in ci_only
    assert ci_only["methods"]
    assert all(row.get("range_for_custom_targets") is True for row in ci_only["methods"])
    trainable_auto = _unwrap(cf.forecast_list_methods)(supports_training=True)
    assert [row["method"] for row in trainable_auto["methods"]] == [
        "sf_autoarima",
        "sf_naive",
        "sf_theta",
        "sf_ets",
    ]
    assert "profile" not in trainable_auto
    assert "profile_auto_expanded" not in trainable_auto
    no_ci = _unwrap(cf.forecast_list_methods)(supports_ci=False, show_unavailable=True, profile="all")
    assert "filters" not in no_ci
    assert all(row.get("range_for_custom_targets") is False for row in no_ci["methods"])
    with_unavailable = _unwrap(cf.forecast_list_methods)(show_unavailable=True, profile="all")
    assert with_unavailable["unavailable"] == 1
    assert any(row["available"] is False for row in with_unavailable["methods"])
    unavailable_row = next(row for row in with_unavailable["methods"] if row["available"] is False)
    assert unavailable_row["unavailable_reason"] == "Unavailable in the current environment."

    monkeypatch.setattr(
        cf,
        "_get_forecast_methods_data",
        lambda: {
            "total": 25,
            "categories": {"classical": [f"m{i:02d}" for i in range(25)]},
            "methods": [
                {
                    "method": f"m{i:02d}",
                    "available": True,
                    "description": f"Method {i:02d}.",
                    "params": [],
                    "requires": [],
                }
                for i in range(25)
            ],
        },
    )
    default_out = _unwrap(cf.forecast_list_methods)(profile="all")
    assert "filters" not in default_out
    assert default_out["pagination"] == {
        "total": 25,
        "returned": 20,
        "offset": 0,
        "limit": 20,
        "has_more": True,
        "more_available": 5,
    }
    assert default_out["count_by_category"] == {"classical": 25}
    assert default_out["truncation_reason"] == (
        "Limit 20; set limit=25 for all filtered methods."
    )

    page = _unwrap(cf.forecast_list_methods)(limit=5, offset=5, profile="all")
    assert [row["method"] for row in page["methods"]] == [
        "m05",
        "m06",
        "m07",
        "m08",
        "m09",
    ]
    assert page["pagination"] == {
        "total": 25,
        "returned": 5,
        "offset": 5,
        "limit": 5,
        "has_more": True,
        "more_available": 15,
    }
    assert not {
        "total_filtered",
        "methods_shown",
        "methods_hidden",
        "methods_before",
        "offset",
        "has_more",
    } & page.keys()
    assert page["truncation_reason"] == (
        "Limit 5 at offset 5; set offset=10 for more filtered methods."
    )

    filtered_uncapped = _unwrap(cf.forecast_list_methods)(
        category="classical", limit=25, profile="all"
    )
    assert "filters" not in filtered_uncapped
    assert filtered_uncapped["pagination"]["returned"] == 25
    assert filtered_uncapped["pagination"]["more_available"] == 0
    assert "truncation_reason" not in filtered_uncapped

    monkeypatch.setattr(cf, "_get_forecast_methods_data", lambda: {"methods": [1]})
    assert _unwrap(cf.forecast_list_methods)() == {
        "methods": [1],
        "success": True,
        "catalog_source": "rebuilt",
    }
    monkeypatch.setattr(cf, "_get_forecast_methods_data", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    assert "Error listing forecast methods" in _unwrap(cf.forecast_list_methods)()["error"]


def test_forecast_generate_standard_preserves_requested_volatility_quantity():
    out = forecast_use_cases._apply_forecast_generate_detail(
        {
            "success": True,
            "method": "ewma",
            "horizon": 3,
            "volatility_per_bar": 0.01,
        },
        ForecastGenerateRequest(
            symbol="EURUSD",
            timeframe="H1",
            method="ewma",
            quantity="volatility",
            horizon=3,
            detail="standard",
        ),
    )

    assert out["quantity"] == "volatility"


def test_forecast_list_methods_can_show_only_methods_with_a_range_for_custom_targets(monkeypatch):
    monkeypatch.setattr(
        cf,
        "_get_forecast_methods_data",
        lambda: {
            "total": 3,
            "categories": {"ets_arima": ["arima"], "monte_carlo": ["mc_gbm"]},
            "methods": [
                {
                    "method": "arima",
                    "available": True,
                    "category": "ets_arima",
                    "description": "ARIMA model.",
                    "params": [],
                    "requires": [],
                    "supports": {"ci": True},
                },
                {
                    "method": "mc_gbm",
                    "available": True,
                    "category": "monte_carlo",
                    "description": "Monte Carlo GBM.",
                    "params": [],
                    "requires": [],
                    "supports": {"ci": True},
                },
                {
                    "method": "naive",
                    "available": True,
                    "category": "classical",
                    "description": "Naive model.",
                    "params": [],
                    "requires": [],
                    "supports": {"ci": False},
                },
            ],
        },
    )

    for detail in ("compact", "standard", "full"):
        listed = _unwrap(cf.forecast_list_methods)(detail=detail, supports_ci=True, profile="all")
        assert {row["method"]: row["range_for_custom_targets"] for row in listed["methods"]} == {"arima": True, "mc_gbm": True}
        # Otherwise somebody who wants a range avoids the methods that suit prices best.
        assert listed["note"].startswith("Every forecast of prices or returns has a range.")


def test_forecast_list_library_models_defaults_to_compact_page(monkeypatch):
    rows = [
        {
            "method": f"model_{idx}",
            "namespace": "native",
            "available": True,
            "execution": {"library": "native", "method": f"model_{idx}"},
        }
        for idx in range(25)
    ]
    monkeypatch.setattr(
        cf,
        "_get_library_forecast_capabilities",
        lambda lib, **_kwargs: rows if lib == "native" else [],
    )

    compact_page = cf._forecast_list_library_models_impl("native")
    assert "models_shown" not in compact_page
    assert compact_page["total_filtered"] == 25
    assert compact_page["pagination"] == {
        "total": 25,
        "returned": 20,
        "offset": 0,
        "limit": 20,
        "has_more": True,
        "more_available": 5,
    }
    assert "has_more" not in compact_page
    assert compact_page["filters"]["limit"] == 20

    full_page = cf._forecast_list_library_models_impl("native", detail="full")
    assert full_page["models_shown"] == 25
    assert full_page["filters"]["limit"] is None
    assert full_page["pagination"]["has_more"] is False


def test_forecast_list_single_library_does_not_discover_siblings(monkeypatch):
    requested_libraries = []

    def capabilities(library, **_kwargs):
        requested_libraries.append(library)
        return []

    monkeypatch.setattr(cf, "_get_library_forecast_capabilities", capabilities)

    result = cf._forecast_list_library_models_impl("sktime")

    assert result["library"] == "sktime"
    assert requested_libraries == ["sktime"]


def test_forecast_list_all_library_models_uses_one_global_page(monkeypatch):
    def capabilities(library, **_kwargs):
        return [
            {
                "method": f"{library}_{index}",
                "namespace": library,
                "available": True,
                "execution": {"library": library},
            }
            for index in range(3)
        ]

    monkeypatch.setattr(cf, "_get_library_forecast_capabilities", capabilities)

    page = cf._forecast_list_library_models_impl("all", limit=4, offset=2)

    shown = [model for section in page["libraries"] for model in section["models"]]
    assert len(shown) == 4
    assert page["pagination"]["offset"] == 2
    assert page["pagination"]["returned"] == 4
    assert page["page_order"] == "round_robin_by_library"

    default_page = cf._forecast_list_library_models_impl("all")
    assert default_page["pagination"]["returned"] == 15
    assert all(section["models"] for section in default_page["libraries"])
    assert all(section["has_more"] is False for section in default_page["libraries"])


def test_forecast_list_library_models_compact_deduplicates_model_rows(monkeypatch):
    rows = [
        {
            "method": "ARIMA",
            "display_name": "ARIMA",
            "available": True,
            "execution": {"library": "statsforecast"},
        },
        {
            "method": "theta",
            "display_name": "ThetaForecaster",
            "available": True,
            "execution": {"library": "sktime"},
        },
    ]
    monkeypatch.setattr(
        cf,
        "_get_library_forecast_capabilities",
        lambda *_args, **_kwargs: rows,
    )
    monkeypatch.setattr(cf, "import_module", lambda _name: ModuleType("statsforecast"))

    compact = cf._forecast_list_library_models_impl(
        "statsforecast",
        show_unavailable=True,
    )

    assert compact["models"] == [
        {"method": "ARIMA", "available": True},
        {
            "method": "theta",
            "available": True,
            "model": "ThetaForecaster",
            "library": "sktime",
        },
    ]
    assert "unavailable" not in compact
    assert "unavailable_hidden" not in compact
    assert "models_shown" not in compact


def test_forecast_list_library_models_standard_keeps_requirements(monkeypatch):
    rows = [
        {
            "method": "ARIMA",
            "display_name": "ARIMA",
            "available": True,
            "selector": {"key": "model_name", "value": "ARIMA"},
            "execution": {"library": "statsforecast"},
            "requires": ["statsforecast"],
            "notes": "Supports seasonal configuration.",
        }
    ]
    monkeypatch.setattr(
        cf,
        "_get_library_forecast_capabilities",
        lambda *_args, **_kwargs: rows,
    )

    standard = cf._forecast_list_library_models_impl(
        "statsforecast",
        detail="standard",
        limit=5,
        offset=0,
    )

    assert standard["detail"] == "standard"
    assert standard["models"] == [
        {
            "method": "ARIMA",
            "available": True,
            "model": "ARIMA",
            "selector_value": "ARIMA",
            "selector_key": "model_name",
            "library": "statsforecast",
            "requires": ["statsforecast"],
            "notes": "Supports seasonal configuration.",
        }
    ]
    assert "capabilities" not in standard


def test_forecast_list_library_models_reports_missing_statsforecast(monkeypatch):
    raw_list_models = _unwrap(cf.forecast_list_library_models)

    monkeypatch.setattr(
        cf,
        "_get_library_forecast_capabilities",
        lambda *_args, **_kwargs: [],
    )

    def fake_import_module(name):
        if name == "statsforecast":
            raise ModuleNotFoundError("No module named 'statsforecast'")
        return ModuleType(name)

    monkeypatch.setattr(cf, "import_module", fake_import_module)

    out = raw_list_models("statsforecast")

    assert out == {
        "library": "statsforecast",
        "error": "statsforecast import failed: No module named 'statsforecast'",
    }


def test_forecast_list_methods_standard_describes_builtin_methods():
    standard = _unwrap(cf.forecast_list_methods)(
        detail="standard",
        show_unavailable=True,
    )
    missing = [
        row["method"]
        for row in standard["methods"]
        if not row.get("description")
    ]

    assert missing == []


def test_forecast_list_methods_uses_shared_snapshot(monkeypatch):
    monkeypatch.setattr(
        cf,
        "_get_forecast_methods_snapshot",
        lambda: {
            "data": {
                "total": 1,
                "categories": {"statsforecast": ["sf_theta"]},
                "methods": [{"method": "sf_theta", "available": True}],
            },
            "method_to_category": {"sf_theta": "statsforecast"},
            "methods_valid": True,
            "methods": [
                {
                    "method": "sf_theta",
                    "available": True,
                    "category": "statsforecast",
                    "namespace": "statsforecast",
                    "description": "StatsForecast theta.",
                    "params": [{"name": "window"}],
                    "supports": {"ci": True},
                    "supports_training": True,
                    "supports_historical_exog": True,
                    "supports_future_exog": True,
                    "training_category": "moderate",
                    "method_id": "statsforecast:theta",
                    "capability_id": "statsforecast:theta",
                    "adapter_method": "statsforecast",
                    "selector": {"mode": "class_name", "key": "model_name", "value": "Theta"},
                    "execution": {
                        "library": "statsforecast",
                        "method": "statsforecast",
                        "params": {"model_name": "Theta"},
                    },
                }
            ],
        },
    )

    compact = _unwrap(cf.forecast_list_methods)(profile="all")
    standard = _unwrap(cf.forecast_list_methods)(detail="standard", profile="all")
    full = _unwrap(cf.forecast_list_methods)(detail="full", profile="all")

    assert "namespace" not in compact["methods"][0]
    assert compact["methods"][0]["range_for_custom_targets"] is True
    assert compact["methods"][0]["supports_training"] is True
    assert compact["methods"][0]["supports_historical_exog"] is True
    assert compact["methods"][0]["supports_future_exog"] is True
    assert standard["methods"][0]["namespace"] == "statsforecast"
    assert standard["methods"][0]["supports_historical_exog"] is True
    assert standard["methods"][0]["supports_future_exog"] is True
    assert standard["methods"][0]["description"] == "StatsForecast theta."
    assert full["methods"][0]["method_id"] == "statsforecast:theta"
    assert full["methods"][0]["training_category"] == "moderate"
    assert full["methods"][0]["supports_historical_exog"] is True
    assert full["methods"][0]["supports_future_exog"] is True
    assert full["methods"][0]["selector"]["key"] == "model_name"
    assert full["methods"][0]["execution"]["method"] == "statsforecast"


def test_forecast_list_methods_says_what_a_method_declares(monkeypatch):
    monkeypatch.setattr(
        cf,
        "_get_registered_forecast_capabilities",
        lambda: [
            {"method": "theta", "supports": {"ci": False}},
            {"method": "drift", "supports": {"ci": False}},
        ],
    )
    monkeypatch.setattr(
        cf,
        "_get_forecast_methods_data",
        lambda: {
            "total": 2,
            "categories": {"classical": ["theta", "drift"]},
            "methods": [
                {
                    "method": "theta",
                    "available": True,
                    "description": "Theta model.",
                    "params": [],
                    "requires": [],
                    "supports": {"ci": False},
                    "supports_training": False,
                },
                {
                    "method": "drift",
                    "available": True,
                    "description": "Drift model.",
                    "params": [],
                    "requires": [],
                    "supports": {"ci": False},
                    "supports_training": False,
                },
            ],
        },
    )

    compact = _unwrap(cf.forecast_list_methods)(profile="all")
    full = _unwrap(cf.forecast_list_methods)(detail="full", profile="all")
    by_compact = {row["method"]: row for row in compact["methods"]}
    by_full = {row["method"]: row for row in full["methods"]}

    assert [by_compact[name]["range_for_custom_targets"] for name in ("theta", "drift")] == [False, False]
    assert [by_full[name]["range_for_custom_targets"] for name in ("theta", "drift")] == [False, False]


def test_forecast_generate_full_has_the_range_in_its_rows(monkeypatch):
    raw = _unwrap(cf.forecast_generate)
    monkeypatch.setattr(
        cf,
        "_forecast_impl",
        lambda **kwargs: {
            "success": True,
            "method": kwargs["method"],
            "horizon": kwargs["horizon"],
            "quantity": kwargs["quantity"],
            "forecast_time": ["t1", "t2"],
            "forecast_price": [100.0, 101.0],
            "lower_price": [99.0, 99.5],
            "upper_price": [101.0, 102.5],
            "ci_status": "available",
            "ci_alpha": 0.05,
            "last_price": 100.0,
        },
    )

    out = raw(
        request=ForecastGenerateRequest(
            symbol="BTCUSD",
            timeframe="H1",
            method="arima",
            horizon=2,
            detail="full",
        )
    )

    assert [(row["lower_price"], row["upper_price"]) for row in out["forecast"]] == [(99.0, 101.0), (99.5, 102.5)]


def test_forecast_list_library_models_derives_pretrained_models_from_capabilities(monkeypatch):
    raw_list_models = _unwrap(cf.forecast_list_library_models)
    pretrained_caps = [
        {
            "method": "custom_pretrained",
            "requires": ["pkg-a", "pkg-b"],
            "params": [{"name": "model_name", "type": "str"}],
            "notes": "registry-backed note",
        }
    ]

    def fake_get_library_capabilities(library, **kwargs):
        if library == "pretrained":
            return pretrained_caps
        return []

    monkeypatch.setattr(cf, "_get_library_forecast_capabilities", fake_get_library_capabilities)

    out = raw_list_models("pretrained", detail="full")

    assert out["library"] == "pretrained"
    assert out["capabilities"] == pretrained_caps
    assert out["models"] == [
        {
            "method": "custom_pretrained",
            "available": True,
            "requires": ["pkg-a", "pkg-b"],
            "notes": "registry-backed note",
        }
    ]


def test_forecast_list_methods_does_not_require_mt5_connection(monkeypatch):
    def fail_connection():
        raise MT5ConnectionError("should not be called")

    monkeypatch.setattr(cf, "ensure_mt5_connection_or_raise", fail_connection)
    monkeypatch.setattr(
        cf,
        "_get_forecast_methods_data",
        lambda: {"total": 1, "categories": {}, "methods": [{"method": "theta", "available": True}]},
    )

    out = _unwrap(cf.forecast_list_methods)()

    assert out["methods"][0]["method"] == "theta"


def test_registered_forecast_capabilities_are_cached(monkeypatch):
    calls = {"count": 0}

    class _FakeCapabilitiesModule:
        @staticmethod
        def get_registered_capabilities():
            calls["count"] += 1
            return [{"method": "theta"}]

    cf._get_registered_forecast_capabilities.cache_clear()
    monkeypatch.setattr(cf, "_forecast_capabilities_module", lambda: _FakeCapabilitiesModule())

    assert cf._get_registered_forecast_capabilities() == [{"method": "theta"}]
    assert cf._get_registered_forecast_capabilities() == [{"method": "theta"}]
    assert calls["count"] == 1

    cf._get_registered_forecast_capabilities.cache_clear()


def test_forecast_list_library_models_logs_finish_event(caplog):
    raw_list_models = _unwrap(cf.forecast_list_library_models)

    with caplog.at_level(logging.DEBUG, logger=cf.logger.name):
        out = raw_list_models("mlforecast")

    assert out["library"] == "mlforecast"
    assert any(
        "event=finish operation=forecast_list_library_models success=True" in record.message
        for record in caplog.records
    )


def test_forecast_conformal_intervals_errors_are_answers(monkeypatch):
    raw = _unwrap(cf.forecast_conformal_intervals)

    invalid = raw(
        request=ForecastConformalIntervalsRequest(
            symbol="EURUSD",
            method="not_a_method",
            horizon=2,
        )
    )
    assert invalid["success"] is False
    assert invalid["error_code"] == "invalid_method"
    assert invalid["operation"] == "forecast_conformal_intervals"
    assert invalid["details"] == {"method": "not_a_method"}
    assert invalid["related_tools"] == ["forecast_list_methods"]

    def explode(*args, **kwargs):
        raise ForecastError("engine exploded")

    monkeypatch.setattr(cf, "run_forecast_conformal_intervals", explode)
    out = raw(request=ForecastConformalIntervalsRequest(symbol="EURUSD", method="theta", horizon=2))
    assert out["success"] is False
    assert out["error"] == "engine exploded"
    assert out["error_code"] == "forecast_conformal_intervals_error"
    assert out["operation"] == "forecast_conformal_intervals"
    assert isinstance(out.get("request_id"), str)


def test_forecast_conformal_intervals_request_defaults_and_spacing_validation():
    request = ForecastConformalIntervalsRequest(symbol="EURUSD")

    assert request.horizon == 12
    # Omitted, there are as many as the speed of the method and the history allow.
    assert request.steps is None
    # Omitted, it follows the horizon, so that no horizon is refused by default.
    assert request.spacing is None
    assert ForecastConformalIntervalsRequest(symbol="EURUSD", horizon=48).spacing is None
    assert request.ci_alpha == 0.1
    assert request.detail == "compact"

    assert ForecastConformalIntervalsRequest(
        symbol="EURUSD", ci_alpha=0.10
    ).ci_alpha == 0.10
    with pytest.raises(ValidationError, match="less than or equal to 0.5"):
        ForecastConformalIntervalsRequest(symbol="EURUSD", ci_alpha=0.95)

    with pytest.raises(ValidationError, match="spacing must be greater than or equal to horizon when steps > 1"):
        ForecastConformalIntervalsRequest(
            symbol="EURUSD",
            horizon=12,
            steps=2,
            spacing=10,
        )


def test_forecast_time_normalization_recurses_through_nested_payloads() -> None:
    payload = forecast_use_cases._normalize_forecast_time_fields(
        {
            "timezone": "America/New_York",
            "last_observation_time": "2026-07-15T16:00:00-04:00",
            "forecast_from": {
                "time": "2026-07-15T16:00:00-04:00",
                "anchor": "last_observation",
            },
            "forecast_time": ["2026-07-15T17:00:00-04:00"],
            "diagnostics": {
                "timezone": "America/New_York",
                "history_start_time": "2026-01-15T09:30:00-05:00",
                "history_end_time": "2026-07-15T16:00:00-04:00",
            },
        }
    )

    assert payload["timezone"] == "UTC"
    assert payload["last_observation_time"] == "2026-07-15T20:00Z"
    assert payload["forecast_from"]["time"] == "2026-07-15T20:00Z"
    assert payload["forecast_from"]["anchor"] == "last_observation"
    assert payload["forecast_time"] == ["2026-07-15T21:00Z"]
    assert payload["diagnostics"] == {
        "timezone": "UTC",
        "history_start_time": "2026-01-15T14:30Z",
        "history_end_time": "2026-07-15T20:00Z",
    }


@pytest.fixture
def barrier_calls(monkeypatch):
    """Arguments with which the barrier tools call the functions behind them."""
    from mtdata.forecast import barriers_optimization, barriers_probabilities

    calls = []

    def record(name):
        return lambda **arguments: calls.append((name, arguments)) or {"success": True, "method": name}

    monkeypatch.setattr(cf, "_forecast_connection_error", lambda: None)
    monkeypatch.setattr(barriers_probabilities, "forecast_barrier_hit_probabilities", record("pair"))
    monkeypatch.setattr(barriers_probabilities, "forecast_barrier_closed_form", record("level"))
    monkeypatch.setattr(barriers_optimization, "forecast_barrier_optimize", record("search"))
    return calls


@pytest.mark.parametrize(("method", "barrier", "called", "used"), [
    ("auto", {"unit": "price", "take_profit": 1.2, "stop_loss": 1.1}, "pair", "auto"),
    (None, {"unit": "price", "take_profit": 1.2, "stop_loss": 1.1}, "pair", "mc_gbm_bb"),
    ("heston", {"unit": "price", "take_profit": 1.2, "stop_loss": 1.1}, "pair", "heston"),
    (None, {"kind": "single_price", "level": 1.2}, "level", None),
    ("auto", {"kind": "single_price", "level": 1.2}, "level", None),
])
def test_forecast_barrier_prob_routing(barrier_calls, caplog, method, barrier, called, used):
    raw = _unwrap(cf.forecast_barrier_prob)
    with caplog.at_level(logging.DEBUG):
        out = raw(request=ForecastBarrierProbRequest(symbol="EURUSD", method=method, direction="down", barrier=barrier))
    name, arguments = barrier_calls[0]
    assert (name, arguments.get("method"), arguments["direction"]) == (called, used, "short")
    assert ("auto_reason" in out) == (called == "level" and method == "auto")
    if called == "pair":
        assert (arguments["tp_abs"], arguments["sl_abs"]) == (1.2, 1.1)
    finished = [r for r in caplog.records if "event=finish operation=forecast_barrier_prob success=True" in r.message]
    assert len(finished) == 1


@pytest.mark.parametrize(("field", "value"), [("direction", "weird"), ("method", "mystery")])
def test_forecast_barrier_prob_rejects_unknown_choices(field, value):
    with pytest.raises(ValidationError, match=field):
        ForecastBarrierProbRequest(symbol="EURUSD", barrier={"kind": "single_price", "level": 1.2}, **{field: value})


def test_forecast_barrier_optimize_passes_settings_on(barrier_calls):
    raw = _unwrap(cf.forecast_barrier_optimize)
    params = {"fast_defaults": True, "vol_sl_multiplier": 2.1, "optimizer": "optuna", "seed": 17}
    raw(request=ForecastBarrierOptimizeRequest(symbol="EURUSD", search_profile="long", min_ev=0.1, params=params))
    raw(request=ForecastBarrierOptimizeRequest(symbol="BTCUSD"))
    (_, given), (_, plain) = barrier_calls
    # Defaults live in the optimizer; a copy here could drift from them.
    assert given["params"] == params and plain["params"] == {}
    assert (given["search_profile"], given["min_ev"]) == ("long", 0.1)
    assert (plain["method"], plain["search_profile"], plain["viable_only"], plain["grid_style"]) == ("mc_gbm_bb", "medium", True, "auto")


def test_forecast_barrier_methods_reject_legacy_aliases():
    barrier = {"kind": "tp_sl", "unit": "pct", "take_profit": 0.5, "stop_loss": 0.3}
    with pytest.raises(ValidationError, match="method"):
        ForecastBarrierProbRequest(symbol="EURUSD", method="monte_carlo", barrier=barrier)
    with pytest.raises(ValidationError, match="method"):
        ForecastBarrierOptimizeRequest(symbol="EURUSD", method="monte_carlo_bb")


def test_forecast_barrier_prob_requires_explicit_barriers(monkeypatch):
    with pytest.raises(ValidationError, match="barrier"):
        ForecastBarrierProbRequest(symbol="EURUSD")


def test_forecast_barrier_prob_kind_string_includes_json_example():
    with pytest.raises(ValidationError, match=r'kind":"tp_sl"'):
        ForecastBarrierProbRequest(symbol="EURUSD", barrier="tp_sl")


def test_forecast_barrier_prob_keeps_partial_barrier_inputs_strict():
    with pytest.raises(ValidationError, match="stop_loss"):
        ForecastBarrierProbRequest(
            symbol="EURUSD",
            barrier={"kind": "tp_sl", "unit": "pct", "take_profit": 0.5},
        )


def test_forecast_barrier_optimize_rejects_unknown_method_without_traceback():
    called = False

    def fake_optimize(**_kwargs):
        nonlocal called
        called = True
        return {"success": True}

    with pytest.raises(ValidationError, match="method"):
        ForecastBarrierOptimizeRequest(symbol="EURUSD", method="mystery")
    assert called is False


def test_forecast_barrier_prob_closed_form_rejects_tp_sl_inputs_before_generic_error():
    with pytest.raises(ValidationError, match="single_price"):
        ForecastBarrierProbRequest(
            symbol="EURUSD",
            method="closed_form",
            barrier={
                "kind": "tp_sl",
                "unit": "pct",
                "take_profit": 0.5,
                "stop_loss": 0.5,
            },
        )


def test_forecast_barrier_prob_closed_form_rejects_barrier_with_tp_sl_inputs():
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ForecastBarrierProbRequest(
            symbol="EURUSD",
            method="closed_form",
            barrier={"kind": "single_price", "level": 1.18},
            tp_pct=0.5,
            sl_pct=0.3,
        )


def test_forecast_operation_attaches_mt5_source_when_connection_is_required(
    monkeypatch,
):
    monkeypatch.setattr(cf, "_forecast_connection_error", lambda: None)

    result = cf._run_forecast_operation(
        "forecast_test",
        func=lambda: {"success": True, "symbol": "EURUSD"},
        require_connection=True,
    )

    assert result["source"]["provider"] == "mt5"
    assert "login" not in result["source"]


def test_barrier_method_catalog_matches_request_schema(monkeypatch):
    from mtdata.forecast.barrier_constants import (
        BARRIER_PROB_METHODS,
        barrier_method_catalog_rows,
    )

    monkeypatch.setattr(
        cf,
        "_get_forecast_methods_data",
        lambda: {"total": 0, "categories": {}, "methods": []},
    )

    schema = ForecastBarrierProbRequest.model_json_schema()
    method_prop = schema["properties"]["method"]
    enums = set()
    if "enum" in method_prop:
        enums.update(value for value in method_prop["enum"] if value is not None)
    for option in method_prop.get("anyOf", method_prop.get("oneOf", [])):
        if isinstance(option, dict) and "enum" in option:
            enums.update(value for value in option["enum"] if value is not None)

    catalog_rows = barrier_method_catalog_rows()
    catalog_names = {row["method"] for row in catalog_rows}
    assert set(BARRIER_PROB_METHODS) == catalog_names
    assert enums == catalog_names

    rows = {row["method"]: row for row in catalog_rows}
    assert rows["auto"]["barrier_kinds"] == ["single_price", "tp_sl"]
    assert rows["closed_form"]["barrier_kinds"] == ["single_price"]

    listed = _unwrap(cf.forecast_list_methods)(
        category="barrier",
        profile="all",
        detail="full",
        show_unavailable=True,
        limit=50,
    )
    listed_names = {row["method"] for row in listed["methods"]}
    assert catalog_names <= listed_names
    listed_rows = {row["method"]: row for row in listed["methods"]}
    assert listed_rows["auto"]["barrier_kinds"] == ["single_price", "tp_sl"]
    assert "calculated exactly" in listed_rows["mc_gbm_bb"]["description"]


def test_forecast_barrier_optimize_returns_connection_error_payload(monkeypatch):
    raw_opt = _unwrap(cf.forecast_barrier_optimize)

    def fail_connection():
        raise MT5ConnectionError("Failed to connect to MetaTrader5. Ensure MT5 terminal is running.")

    monkeypatch.setattr(cf, "ensure_mt5_connection_or_raise", fail_connection)

    out = raw_opt(request=ForecastBarrierOptimizeRequest(symbol="EURUSD"))

    assert out["success"] is False
    assert out["error"] == "Failed to connect to MetaTrader5. Ensure MT5 terminal is running."
    assert out["error_code"] == "mt5_connection_error"
    assert out["operation"] == "mt5_ensure_connection"
    assert isinstance(out.get("request_id"), str)
