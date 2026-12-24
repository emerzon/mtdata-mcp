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
from mtdata.core import options as opt
from mtdata.core._mcp_tools import _select_output_fields
from mtdata.forecast import barriers_shared
from mtdata.forecast import use_cases as forecast_use_cases
from mtdata.forecast.exceptions import ForecastError, ModelCompatibilityError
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
from mtdata.utils.mt5 import MT5ConnectionError


def _unwrap(fn):
    current = fn
    while hasattr(current, "__wrapped__"):
        current = current.__wrapped__
    return current


def test_stored_alias_rejects_conflicting_selector():
    with pytest.raises(ForecastError, match="conflicting selector"):
        forecast_use_cases._resolve_stored_model_execution_alias(
            library="statsforecast",
            requested_method="sf_naive",
            resolved_method="statsforecast",
            params={"model_name": "Theta"},
            original_params={"model_name": "Theta"},
            model_id="sf_naive/EURUSD_H1/hash",
        )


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


def test_forecast_model_mismatch_has_structured_identity_details() -> None:
    error = ModelCompatibilityError(
        "stored model is incompatible",
        model_id="nhits/EURUSD_H1/abc",
        stored_fingerprint={"horizon": 12},
        requested_fingerprint={"horizon": 24},
        mismatches={"horizon": {"stored": 12, "requested": 24}},
    )

    result = cf._forecast_error_payload(error, operation="forecast_generate")

    assert result["error_code"] == "forecast_model_incompatible"
    assert result["details"]["model_id"] == "nhits/EURUSD_H1/abc"
    assert result["details"]["mismatches"]["horizon"] == {
        "stored": 12,
        "requested": 24,
    }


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
    assert captured["method"] == "statsforecast"
    assert captured["params"]["model_name"] == "AutoARIMA"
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
    assert captured["method"] == "sktime"
    assert captured["params"]["estimator"] == "sktime.forecasting.theta.ThetaForecaster"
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
    assert result["volatility_per_bar"] == pytest.approx(0.01)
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
    assert compact["methods"][0]["supports_ci"] is True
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
    assert "note" not in compact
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
    assert full["methods"][0]["supports_ci"] is True
    assert full["methods"][0]["supports_training"] is False
    assert full["methods"][1]["supports_ci"] is False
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
    assert all(row.get("supports_ci") is True for row in ci_only["methods"])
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
    assert all(row.get("supports_ci") is False for row in no_ci["methods"])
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


def test_forecast_list_methods_standard_exposes_ci_method(monkeypatch):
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

    compact = _unwrap(cf.forecast_list_methods)(supports_ci=True, profile="all")
    assert all("ci_method" not in row for row in compact["methods"])

    standard = _unwrap(cf.forecast_list_methods)(
        detail="standard",
        supports_ci=True,
        profile="all",
    )
    methods = {row["method"]: row for row in standard["methods"]}

    assert set(methods) == {"arima", "mc_gbm"}
    assert methods["arima"]["ci_method"] == "statsmodels_prediction_interval"
    assert methods["mc_gbm"]["ci_method"] == "simulation_quantile"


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
    assert compact["methods"][0]["supports_ci"] is True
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


def test_forecast_list_methods_theta_supports_ci_from_interval_resolver(monkeypatch):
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

    assert cf._forecast_ci_method({"method": "theta"}) is None
    assert by_compact["theta"]["supports_ci"] is False
    assert "ci_method" not in by_compact["theta"]
    assert by_compact["drift"]["supports_ci"] is False
    assert by_full["theta"]["supports_ci"] is False
    assert "ci_method" not in by_full["theta"]
    assert by_full["drift"]["supports_ci"] is False


def test_forecast_generate_full_retains_interval_series(monkeypatch):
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

    assert out["lower_price"] == [99.0, 99.5]
    assert out["upper_price"] == [101.0, 102.5]
    assert out["forecast"][0]["lower_price"] == 99.0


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
    assert request.steps == 50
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
    # Simulated methods state a standard error instead of an interval.
    assert not any(row["supports_ci"] for row in catalog_rows)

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


def _ready_options_provider():
    return {
        "configured_provider": "tradier",
        "effective_provider": "tradier",
        "api_key_configured": True,
        "chain_data_ready": True,
        "chain_request_supported": True,
        "action_required": None,
        "remediation": None,
    }


def test_options_and_quantlib_tool_routing(monkeypatch):
    raw_exp = _unwrap(opt.options_expirations)
    raw_chain = _unwrap(opt.options_chain)
    raw_price = _unwrap(opt.options_barrier_price)
    raw_cal = _unwrap(opt.options_heston_calibrate)

    import mtdata.forecast.quantlib_tools as quantlib_tools
    import mtdata.services.options_service as options_service

    monkeypatch.setattr(options_service, "get_options_expirations", lambda **kwargs: {"kind": "exp", **kwargs})
    monkeypatch.setattr(options_service, "get_options_chain", lambda **kwargs: {"kind": "chain", **kwargs})
    monkeypatch.setattr(quantlib_tools, "price_barrier_option_quantlib", lambda **kwargs: {"kind": "price", **kwargs})
    monkeypatch.setattr(quantlib_tools, "calibrate_heston_quantlib_from_options", lambda **kwargs: {"kind": "cal", **kwargs})
    monkeypatch.setattr(opt, "_options_provider_readiness", _ready_options_provider)

    out = raw_exp(symbol="AAPL")
    assert out["kind"] == "exp"
    assert out["symbol"] == "AAPL"

    out = raw_exp(symbol="AAPL.NAS-24")
    assert out["kind"] == "exp"
    assert out["symbol"] == "AAPL.NAS-24"
    assert out["requested_symbol"] == "AAPL.NAS-24"
    assert out["provider_symbol"] == "AAPL"

    out = raw_chain(symbol="AAPL", expiration="2026-06-19", option_type="call", min_open_interest=10, min_volume=5, limit=20)
    assert out["kind"] == "chain"
    assert out["symbol"] == "AAPL"
    assert out["option_type"] == "call"
    assert out["limit"] == 20

    out = raw_chain(symbol="AAPL.NAS", limit=20)
    assert out["symbol"] == "AAPL.NAS"
    assert out["requested_symbol"] == "AAPL.NAS"
    assert out["provider_symbol"] == "AAPL"

    out = raw_price(
        spot=100.0,
        strike=105.0,
        barrier=120.0,
        maturity_days=30,
        option_type="call",
        barrier_type="up_out",
        risk_free_rate=0.03,
        dividend_yield=0.01,
        volatility=0.25,
        rebate=0.0,
        valuation_date="2026-07-03",
        barrier_already_hit=True,
    )
    assert out["kind"] == "price"
    assert out["spot"] == 100.0
    assert out["valuation_date"] == "2026-07-03"
    assert out["barrier_already_hit"] is True

    rejected = raw_price(
        spot=100.0,
        strike=105.0,
        barrier=120.0,
        maturity_days=0,
    )
    assert rejected["error_code"] == "invalid_parameter"
    assert rejected["details"]["required_minimum"] == 1
    assert rejected["valid_values"] == {"maturity_days": "integer >= 1"}

    rejected_vol = raw_price(
        spot=150.0,
        strike=155.0,
        barrier=140.0,
        maturity_days=30,
        volatility=-0.5,
    )
    assert rejected_vol["error_code"] == "invalid_parameter"
    assert rejected_vol["details"]["parameter"] == "volatility"
    assert rejected_vol["details"]["received"] == -0.5
    assert "options_provider_status" not in str(rejected_vol)

    rejected_strike = raw_price(
        spot=150.0,
        strike=0.0,
        barrier=140.0,
        maturity_days=30,
    )
    assert rejected_strike["error_code"] == "invalid_parameter"
    assert rejected_strike["details"]["parameter"] == "strike"
    assert "options_provider_status" not in str(rejected_strike)

    out = raw_cal(
        symbol="AAPL",
        expiration="2026-06-19",
        option_type="put",
        risk_free_rate=0.03,
        dividend_yield=0.01,
        min_open_interest=10,
        min_volume=2,
        max_contracts=15,
    )
    assert out["kind"] == "cal"
    assert out["symbol"] == "AAPL"
    assert out["option_type"] == "put"


def test_options_tools_resolve_spx_for_default_yahoo_provider(monkeypatch):
    raw_exp = _unwrap(opt.options_expirations)
    raw_chain = _unwrap(opt.options_chain)
    raw_cal = _unwrap(opt.options_heston_calibrate)

    import mtdata.forecast.quantlib_tools as quantlib_tools
    import mtdata.services.options_service as options_service

    monkeypatch.setattr(
        opt,
        "_options_provider_readiness",
        lambda: {
            "configured_provider": "yahoo",
            "effective_provider": "yahoo",
            "chain_request_supported": True,
        },
    )
    monkeypatch.setattr(
        options_service,
        "get_options_expirations",
        lambda **kwargs: {"success": True, **kwargs},
    )
    monkeypatch.setattr(
        options_service,
        "get_options_chain",
        lambda **kwargs: {"success": True, **kwargs},
    )
    monkeypatch.setattr(
        quantlib_tools,
        "calibrate_heston_quantlib_from_options",
        lambda **kwargs: {"success": True, **kwargs},
    )

    for result in (
        raw_exp(symbol="SPX"),
        raw_chain(symbol="SPX"),
        raw_cal(symbol="SPX"),
    ):
        assert result["symbol"] == "SPX"
        assert result["requested_symbol"] == "SPX"
        assert result["provider_symbol"] == "^SPX"


def test_options_heston_compact_preserves_rejected_fit_diagnostics(monkeypatch):
    raw_cal = _unwrap(opt.options_heston_calibrate)

    import mtdata.forecast.quantlib_tools as quantlib_tools

    monkeypatch.setattr(opt, "_options_provider_readiness", _ready_options_provider)
    monkeypatch.setattr(
        quantlib_tools,
        "calibrate_heston_quantlib_from_options",
        lambda **_kwargs: {
            "success": False,
            "error": "Heston calibration is not usable for pricing.",
            "error_code": "heston_calibration_rejected",
            "calibration_status": "rejected",
            "usable_for_pricing": False,
            "pricing_usability_failures": ["kappa_near_zero"],
            "params": {"kappa": 0.00001, "theta": 0.04},
        },
    )

    result = raw_cal(symbol="AAPL", detail="compact")

    assert result["success"] is False
    assert result["error_code"] == "heston_calibration_rejected"
    assert result["params"] == {"kappa": 0.00001, "theta": 0.04}
    assert result["pricing_usability_failures"] == ["kappa_near_zero"]


def test_options_tools_validate_and_normalize_symbols(monkeypatch):
    raw_exp = _unwrap(opt.options_expirations)
    raw_chain = _unwrap(opt.options_chain)
    raw_cal = _unwrap(opt.options_heston_calibrate)

    import mtdata.services.options_service as options_service

    monkeypatch.setattr(opt, "_options_provider_readiness", _ready_options_provider)
    monkeypatch.setattr(
        options_service,
        "get_options_expirations",
        lambda **kwargs: {"success": True, **kwargs},
    )

    for tool in (raw_exp, raw_chain, raw_cal):
        out = tool(symbol="  ")
        assert out["success"] is False
        assert out["error_code"] == "invalid_symbol"
        assert out["error"] == "symbol is required"

        out = tool(symbol="AAPL?query=1")
        assert out["success"] is False
        assert out["error_code"] == "invalid_symbol"

    out = raw_exp(symbol=" brk.b ")
    assert out["success"] is True
    assert out["symbol"] == "BRK.B"
    assert out.get("provider_symbol") == "BRK-B"

    out = raw_exp(symbol="AAPL.NAS")
    assert out["success"] is True
    assert out["symbol"] == "AAPL.NAS"
    assert out.get("provider_symbol") == "AAPL"


def test_options_tools_reject_venue_qualified_non_us_symbols(monkeypatch):
    raw_exp = _unwrap(opt.options_expirations)
    raw_chain = _unwrap(opt.options_chain)
    raw_cal = _unwrap(opt.options_heston_calibrate)

    import mtdata.forecast.quantlib_tools as quantlib_tools
    import mtdata.services.options_service as options_service

    def fail_call(**_kwargs):
        raise AssertionError("venue-qualified symbols must not hit the provider")

    monkeypatch.setattr(options_service, "get_options_expirations", fail_call)
    monkeypatch.setattr(options_service, "get_options_chain", fail_call)
    monkeypatch.setattr(
        quantlib_tools,
        "calibrate_heston_quantlib_from_options",
        fail_call,
    )
    monkeypatch.setattr(opt, "_options_provider_readiness", _ready_options_provider)

    for tool, symbol in (
        (raw_exp, "VOD.L"),
        (raw_chain, "SHOP.TO"),
        (raw_cal, "VOD.L"),
    ):
        out = tool(symbol=symbol)
        assert out["success"] is False
        assert out["error_code"] == "options_unsupported_symbol"
        assert "venue-qualified" in out["error"]
        assert out["symbol"] == symbol


def test_options_tools_reject_fx_symbols_before_provider_calls(monkeypatch):
    raw_exp = _unwrap(opt.options_expirations)
    raw_chain = _unwrap(opt.options_chain)
    raw_cal = _unwrap(opt.options_heston_calibrate)

    import mtdata.forecast.quantlib_tools as quantlib_tools
    import mtdata.services.options_service as options_service

    def fail_call(**_kwargs):
        raise AssertionError("options provider should not be queried for FX")

    monkeypatch.setattr(options_service, "get_options_expirations", fail_call)
    monkeypatch.setattr(options_service, "get_options_chain", fail_call)
    monkeypatch.setattr(
        quantlib_tools,
        "calibrate_heston_quantlib_from_options",
        fail_call,
    )
    monkeypatch.setattr(opt, "_options_provider_readiness", _ready_options_provider)

    for tool in (raw_exp, raw_chain, raw_cal):
        out = tool(symbol="EURUSD")
        assert out["success"] is False
        assert out["error_code"] == "options_unsupported_symbol"
        assert "US-listed" in out["error"]
        assert "options_provider_status" in out["related_tools"]


def test_options_tools_validate_expiration_before_provider_calls(monkeypatch):
    raw_chain = _unwrap(opt.options_chain)
    raw_cal = _unwrap(opt.options_heston_calibrate)

    import mtdata.forecast.quantlib_tools as quantlib_tools
    import mtdata.services.options_service as options_service

    def fail_call(**kwargs):
        raise AssertionError("options provider should not be queried")

    monkeypatch.setattr(options_service, "get_options_chain", fail_call)
    monkeypatch.setattr(
        quantlib_tools,
        "calibrate_heston_quantlib_from_options",
        fail_call,
    )
    monkeypatch.setattr(opt, "_options_provider_readiness", _ready_options_provider)

    for expiration in ("GTC", "2026/07/17", "2026-02-30"):
        for tool in (raw_chain, raw_cal):
            out = tool(symbol="AAPL", expiration=expiration)
            assert out["success"] is False
            assert out["error_code"] == "invalid_expiration"
            assert out["parameter"] == "expiration"
            assert out["value"] == expiration
            assert out["expected_format"] == "YYYY-MM-DD"


def test_options_chain_preserves_unlisted_expiration_contract(monkeypatch):
    raw_chain = _unwrap(opt.options_chain)

    import mtdata.services.options_service as options_service

    monkeypatch.setattr(opt, "_options_provider_readiness", _ready_options_provider)
    monkeypatch.setattr(
        options_service,
        "get_options_chain",
        lambda **_kwargs: {
            "success": False,
            "error": "Requested expiration is not listed.",
            "error_code": "options_expiration_not_listed",
            "expiration": "2000-01-21",
            "expiration_status": "expired",
            "expirations": ["2099-01-16"],
            "remediation": "Choose a listed expiration.",
        },
    )

    out = raw_chain(symbol="AAPL", expiration="2000-01-21")

    assert out["success"] is False
    assert out["error_code"] == "options_expiration_not_listed"
    assert out["expiration_status"] == "expired"
    assert out["expirations"] == ["2099-01-16"]


@pytest.mark.parametrize(
    ("tool_name", "kwargs", "parameter", "error_code"),
    [
        ("chain", {"min_open_interest": -1}, "min_open_interest", "invalid_input"),
        ("chain", {"min_volume": -1}, "min_volume", "invalid_input"),
        ("chain", {"limit": 0}, "limit", "invalid_input"),
        ("calibrate", {"min_open_interest": -1}, "min_open_interest", "invalid_input"),
        ("calibrate", {"min_volume": -1}, "min_volume", "invalid_input"),
        ("calibrate", {"max_contracts": 4}, "max_contracts", "invalid_input"),
        (
            "calibrate",
            {"valuation_date": "2026/07/17"},
            "valuation_date",
            "invalid_valuation_date",
        ),
    ],
)
def test_options_tools_validate_controls_before_provider_gate(
    monkeypatch,
    tool_name,
    kwargs,
    parameter,
    error_code,
):
    raw = _unwrap(
        opt.options_chain
        if tool_name == "chain"
        else opt.options_heston_calibrate
    )

    def fail_readiness():
        raise AssertionError("provider readiness should not be checked")

    monkeypatch.setattr(opt, "_options_provider_readiness", fail_readiness)

    result = raw(symbol="AAPL", **kwargs)

    assert result["success"] is False
    assert result["error_code"] == error_code
    assert result["parameter"] == parameter


def test_options_barrier_price_rejects_relative_valuation_date():
    raw_price = _unwrap(opt.options_barrier_price)

    result = raw_price(
        spot=100.0,
        strike=105.0,
        barrier=90.0,
        maturity_days=30,
        valuation_date="yesterday",
    )

    assert result["success"] is False
    assert result["error_code"] == "invalid_valuation_date"
    assert result["parameter"] == "valuation_date"


def test_options_chain_tools_short_circuit_when_provider_not_ready(monkeypatch):
    raw_exp = _unwrap(opt.options_expirations)
    raw_chain = _unwrap(opt.options_chain)
    raw_cal = _unwrap(opt.options_heston_calibrate)

    import mtdata.forecast.quantlib_tools as quantlib_tools
    import mtdata.services.options_service as options_service

    def fail_call(**kwargs):
        raise AssertionError("options provider should not be queried")

    monkeypatch.setattr(options_service, "get_options_expirations", fail_call)
    monkeypatch.setattr(options_service, "get_options_chain", fail_call)
    monkeypatch.setattr(quantlib_tools, "calibrate_heston_quantlib_from_options", fail_call)
    monkeypatch.setattr(
        opt,
        "_options_provider_readiness",
        lambda: {
            "configured_provider": "tradier",
            "effective_provider": "tradier",
            "api_key_configured": False,
            "chain_data_ready": False,
            "action_required": "configure_options_provider",
            "remediation": "configure Tradier",
        },
    )

    for result in (
        raw_exp(symbol="AAPL"),
        raw_chain(symbol="AAPL"),
        raw_cal(symbol="AAPL"),
    ):
        assert result["success"] is False
        assert result["error_code"] == "options_provider_auth"
        assert result["provider"] == "tradier"
        assert result["next_tool"] == "options_provider_status"
        assert result["chain_data_ready"] is False
        assert result["action_required"] == "configure_options_provider"


def test_options_chain_tools_allow_yahoo_best_effort_provider(monkeypatch):
    raw_exp = _unwrap(opt.options_expirations)

    import mtdata.services.options_service as options_service

    monkeypatch.setattr(
        options_service,
        "get_options_expirations",
        lambda **kwargs: {"success": True, "provider": "yahoo", **kwargs},
    )
    monkeypatch.setattr(
        opt,
        "_options_provider_readiness",
        lambda: {
            "configured_provider": "yahoo",
            "effective_provider": "yahoo",
            "api_key_configured": False,
            "chain_data_ready": False,
            "chain_request_supported": True,
            "provider_mode": "best_effort",
            "action_required": None,
        },
    )

    result = raw_exp(symbol="AAPL")

    assert result["success"] is True
    assert result["provider"] == "yahoo"


def test_options_chain_logs_finish_event(caplog, monkeypatch):
    raw_chain = _unwrap(opt.options_chain)

    import mtdata.services.options_service as options_service

    monkeypatch.setattr(options_service, "get_options_chain", lambda **kwargs: {"success": True, **kwargs})
    monkeypatch.setattr(opt, "_options_provider_readiness", _ready_options_provider)

    with caplog.at_level(logging.DEBUG, logger=opt.logger.name):
        out = raw_chain(symbol="AAPL", expiration="2026-06-19", option_type="call", limit=25)

    assert out["success"] is True
    assert any(
        "event=finish operation=options_chain success=True" in record.message
        for record in caplog.records
    )


def test_options_barrier_compact_keeps_numeric_pricing_inputs():
    payload = {
        "success": True,
        "option_status": "knocked_out",
        "status": "expired",
        "barrier_already_hit": True,
        "barrier_state_source": "explicit_prior_hit",
        "price": 1.23,
        "delta": 0.4,
        "params_used": {
            "risk_free_rate": 0.05,
            "dividend_yield": 0.01,
            "volatility": 0.2,
            "rebate": 0.0,
        },
    }

    result = opt._apply_options_detail(
        payload,
        detail="compact",
        kind="barrier_price",
    )

    assert result["pricing_inputs"] == {
        "risk_free_rate": 0.05,
        "dividend_yield": 0.01,
        "volatility": 0.2,
        "rebate": 0.0,
        "rate_unit": "decimal_fraction",
        "volatility_unit": "decimal_fraction",
    }
    assert result["option_status"] == "knocked_out"
    assert result["status"] == "expired"
    assert result["barrier_already_hit"] is True
    assert result["barrier_state_source"] == "explicit_prior_hit"


def test_options_tools_support_compact_and_full_detail(monkeypatch):
    raw_exp = _unwrap(opt.options_expirations)
    raw_chain = _unwrap(opt.options_chain)
    raw_price = _unwrap(opt.options_barrier_price)
    raw_cal = _unwrap(opt.options_heston_calibrate)

    import mtdata.forecast.quantlib_tools as quantlib_tools
    import mtdata.services.options_service as options_service

    monkeypatch.setattr(opt, "_options_provider_readiness", _ready_options_provider)
    monkeypatch.setattr(
        options_service,
        "get_options_expirations",
        lambda **kwargs: {
            "success": True,
            "symbol": kwargs["symbol"],
            "underlying_price": 100.0,
            "currency": "USD",
            "expirations": ["2026-06-19"],
            "expiration_count": 1,
        },
    )
    monkeypatch.setattr(
        options_service,
        "get_options_chain",
        lambda **kwargs: {
            "success": True,
            "symbol": kwargs["symbol"],
            "expiration": "2026-06-19",
            "underlying_price": 100.0,
            "underlying_as_of": "2026-06-01T20:00:00Z",
            "underlying_data_stale": False,
            "underlying_freshness": "provider_timestamped",
            "option_chain_freshness": "current",
            "option_chain_quality": "live_usable",
            "option_chain_live_usable": True,
            "option_contract_count": 1,
            "option_contract_timestamped_count": 1,
            "option_contract_current_count": 1,
            "option_contract_stale_count": 0,
            "option_contract_quote_usable_count": 1,
            "currency": "USD",
            "option_type": kwargs["option_type"],
            "count": 1,
            "calls_count": 1,
            "puts_count": 0,
            "available_count": 25,
            "available_count_basis": "after_side_and_liquidity_filters",
            "available_calls_count": 13,
            "available_puts_count": 12,
            "pagination": {
                "total": 25,
                "returned": 1,
                "offset": kwargs["offset"],
                "limit": kwargs["limit"],
                "has_more": True,
                "more_available": 24,
            },
            "selection_order": "nearest_strike_to_underlying_balanced_by_side",
            "contract_terms_summary": {
                "provider_classifications": ["REGULAR"],
                "multiplier_statuses": [
                    "standard_from_provider_classification"
                ],
                "uniform_contract_multiplier": 100,
                "uniform_settlement_type": "physical",
                "uniform_terms": {
                    "contract_size": "REGULAR",
                    "contract_multiplier": 100,
                    "multiplier_status": (
                        "standard_from_provider_classification"
                    ),
                    "settlement_type": "physical",
                    "asset_class": "equity_option",
                    "exercise_style": "american",
                    "deliverable": "100 underlying units",
                    "deliverable_status": "standard",
                    "premium_quote_unit": "currency_per_underlying_unit",
                },
                "mixed_fields": [],
                "unresolved_fields": [],
                "mixed_or_unresolved_terms": False,
            },
            "contract_premium_formula": (
                "cash premium = quoted bid/ask/last * contract_multiplier"
            ),
            "units": {
                "option_premium": "currency_per_underlying_unit",
                "contract_multiplier": "underlying_units_per_contract",
            },
            "expirations": ["2026-06-19"],
            "options": [
                {
                    "side": "call",
                    "contract": "AAPL260619C00100000",
                    "strike": 100.0,
                    "last": 2.0,
                    "bid": 1.9,
                    "ask": 2.1,
                    "implied_volatility": 0.2,
                    "in_the_money": True,
                    "last_trade_epoch": 1700000000,
                    "contract_as_of": "2026-06-01T20:00:00Z",
                    "contract_data_age_seconds": 30.0,
                    "contract_data_stale": False,
                    "contract_freshness": "provider_timestamped",
                    "quote_quality": "two_sided",
                    "quote_usable_for_live_analysis": True,
                    "quote_usability_reason": "two_sided_current_quote",
                    "volume": 10,
                    "open_interest": 20,
                    "contract_size": "REGULAR",
                    "contract_multiplier": 100,
                    "multiplier_status": (
                        "standard_from_provider_classification"
                    ),
                    "settlement_type": "physical",
                    "asset_class": "equity_option",
                    "exercise_style": "american",
                    "deliverable": "100 underlying units",
                    "deliverable_status": "standard",
                    "premium_quote_unit": "currency_per_underlying_unit",
                }
            ],
        },
    )
    monkeypatch.setattr(
        quantlib_tools,
        "price_barrier_option_quantlib",
        lambda **kwargs: {
            "success": True,
            "price": 1.23,
            "delta": 0.4,
            "gamma": 0.01,
            "vega": 0.2,
            "valuation_date": kwargs.get("valuation_date") or "2026-07-03",
            "maturity_date": "2026-08-02",
            "time_to_maturity_years": 30 / 365,
            "params_used": {
                "spot": kwargs["spot"],
                "strike": kwargs["strike"],
                "barrier": kwargs["barrier"],
                "option_type": kwargs["option_type"],
                "barrier_type": kwargs["barrier_type"],
                "maturity_days": kwargs["maturity_days"],
                "risk_free_rate": kwargs["risk_free_rate"],
                "dividend_yield": kwargs["dividend_yield"],
                "volatility": kwargs["volatility"],
                "rebate": kwargs["rebate"],
            },
        },
    )
    monkeypatch.setattr(
        quantlib_tools,
        "calibrate_heston_quantlib_from_options",
        lambda **kwargs: {
            "success": True,
            "symbol": kwargs["symbol"],
            "expiration": "2026-06-19",
            "days_to_expiry": 30,
            "contracts_used": 5,
            "spot": 100.0,
            "spot_as_of": "2026-06-01T20:00:00Z",
            "spot_data_age_seconds": 30.0,
            "spot_data_stale": True,
            "spot_freshness": "stale",
            "spot_freshness_reason": "provider_quote_age_exceeds_live_threshold",
            "spot_source": "tradier_last",
            "spot_session": "provider_reported_last",
            "calibration_data_status": "stale",
            "warnings": [
                "Heston calibration used stale options-provider market data."
            ],
            "calibration_error_rmse": 0.01,
            "params": {"kappa": 1.0},
            "sample_contracts": [{"strike": 100.0, "iv": 0.2}],
        },
    )

    assert "underlying_price" not in raw_exp("AAPL", detail="compact")
    assert raw_exp("AAPL", detail="full")["underlying_price"] == 100.0

    compact_chain = raw_chain("AAPL", detail="compact")
    assert compact_chain["detail"] == "compact"
    assert compact_chain["available_count"] == 25
    assert compact_chain["pagination"] == {
        "total": 25,
        "returned": 1,
        "offset": 0,
        "limit": 20,
        "has_more": True,
        "more_available": 24,
    }
    assert "has_more" not in compact_chain
    assert "limit" not in compact_chain
    assert "contract_size" not in compact_chain
    assert compact_chain["contract_terms_summary"][
        "uniform_contract_multiplier"
    ] == 100
    assert compact_chain["contract_terms_summary"][
        "mixed_or_unresolved_terms"
    ] is False
    compact_option = compact_chain["options"][0]
    assert not (
        set(compact_option) & set(opt._OPTIONS_CHAIN_UNIFORM_TERM_FIELDS)
    )
    full_option = raw_chain("AAPL", detail="full")["options"][0]
    assert full_option["contract_size"] == "REGULAR"
    assert full_option["contract_multiplier"] == 100
    assert full_option["premium_quote_unit"] == (
        "currency_per_underlying_unit"
    )
    assert compact_chain["underlying_as_of"] == "2026-06-01T20:00:00Z"
    assert compact_chain["option_chain_quality"] == "live_usable"
    assert compact_chain["option_contract_quote_usable_count"] == 1
    assert compact_chain["options"][0]["contract_as_of"] == (
        "2026-06-01T20:00:00Z"
    )
    assert compact_chain["options"][0]["quote_usable_for_live_analysis"] is True
    assert compact_chain["options"][0]["contract_data_stale"] is False
    assert compact_chain["options"][0]["implied_volatility"] == 0.2
    assert compact_chain["options"][0]["in_the_money"] is True
    assert raw_chain("AAPL", detail="full")["options"][0]["implied_volatility"] == 0.2

    compact_price = raw_price(
        100,
        105,
        120,
        30,
        valuation_date="2026-07-03",
        detail="compact",
    )
    assert compact_price["price"] == 1.23
    assert compact_price["delta"] == 0.4
    assert compact_price["gamma"] == 0.01
    assert compact_price["vega"] == 0.2
    assert compact_price["detail"] == "compact"
    assert compact_price["valuation_date"] == "2026-07-03"
    assert compact_price["maturity_date"] == "2026-08-02"
    assert compact_price["time_to_maturity_years"] == 30 / 365
    assert compact_price["units"] == {
        "price": "premium_per_underlying_unit",
        "delta": "premium_change_per_underlying_price_unit",
        "gamma": "premium_change_per_squared_underlying_price_unit",
        "vega": "premium_change_per_1.0_decimal_volatility",
    }
    assert compact_price["pricing_inputs"] == {
        "risk_free_rate": 0.02,
        "dividend_yield": 0.0,
        "volatility": 0.2,
        "rebate": 0.0,
        "rate_unit": "decimal_fraction",
        "volatility_unit": "decimal_fraction",
    }
    full_price = raw_price(100, 105, 120, 30, detail="full")
    assert full_price["delta"] == 0.4
    assert full_price["units"]["price"] == "premium_per_underlying_unit"
    assert full_price["units"]["gamma"] == (
        "premium_change_per_squared_underlying_price_unit"
    )
    assert full_price["units"]["vega"] == (
        "premium_change_per_1.0_decimal_volatility"
    )
    assert full_price["params_used"]["spot"] == 100

    compact_cal = raw_cal("AAPL", detail="compact")
    assert compact_cal["params"] == {"kappa": 1.0}
    assert compact_cal["spot_as_of"] == "2026-06-01T20:00:00Z"
    assert compact_cal["spot_data_stale"] is True
    assert compact_cal["spot_freshness_reason"] == (
        "provider_quote_age_exceeds_live_threshold"
    )
    assert compact_cal["spot_source"] == "tradier_last"
    assert compact_cal["calibration_data_status"] == "stale"
    assert compact_cal["warnings"] == [
        "Heston calibration used stale options-provider market data."
    ]
    assert "sample_contracts" not in compact_cal
    assert raw_cal("AAPL", detail="full")["sample_contracts"] == [
        {"strike": 100.0, "iv": 0.2}
    ]


def test_options_chain_compact_keeps_terms_when_contracts_are_mixed() -> None:
    payload = {
        "success": True,
        "contract_terms_summary": {
            "uniform_terms": {},
            "mixed_fields": ["contract_size", "contract_multiplier"],
            "unresolved_fields": [],
            "mixed_or_unresolved_terms": True,
        },
        "options": [
            {
                "side": "call",
                "contract": "AAPL-REGULAR",
                "strike": 100.0,
                "contract_size": "REGULAR",
                "contract_multiplier": 100,
            },
            {
                "side": "call",
                "contract": "AAPL-MINI",
                "strike": 100.0,
                "contract_size": "MINI",
                "contract_multiplier": 10,
            },
        ],
    }

    result = opt._apply_options_detail(payload, detail="compact", kind="chain")

    assert [row["contract_size"] for row in result["options"]] == [
        "REGULAR",
        "MINI",
    ]
    assert [row["contract_multiplier"] for row in result["options"]] == [100, 10]


def test_options_chain_uses_detail_aware_default_limits(monkeypatch):
    raw_chain = _unwrap(opt.options_chain)
    captured = []

    import mtdata.services.options_service as options_service

    def fake_chain(**kwargs):
        captured.append((kwargs["limit"], kwargs["offset"]))
        return {
            "success": True,
            "options": [],
            "count": 0,
            "pagination": {
                "total": 0,
                "returned": 0,
                "offset": kwargs["offset"],
                "limit": kwargs["limit"],
                "has_more": False,
                "more_available": 0,
            },
        }

    monkeypatch.setattr(options_service, "get_options_chain", fake_chain)
    monkeypatch.setattr(opt, "_options_provider_readiness", _ready_options_provider)

    compact = raw_chain(symbol="AAPL")
    full = raw_chain(symbol="AAPL", detail="full")

    page = raw_chain(symbol="AAPL", limit=5, offset=10)

    assert captured == [(20, 0), (200, 0), (5, 10)]
    assert compact["pagination"]["limit"] == 20
    assert full["pagination"]["limit"] == 200
    assert page["pagination"]["offset"] == 10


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
