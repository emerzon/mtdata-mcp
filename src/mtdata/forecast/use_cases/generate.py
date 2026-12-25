from __future__ import annotations

import logging
import math
import time
from typing import Any, Dict, List, Optional, Tuple

from mtdata.forecast.backtest_engine import (
    automatic_steps_warnings,
    past_forecasts,
    read_setup,
)
from mtdata.forecast.backtest_runs import MethodRun
from mtdata.forecast.capabilities import (
    registered_method_name,
    resolve_capability_request,
)
from mtdata.forecast.exceptions import (
    BacktestRefused,
    ForecastError,
    raise_if_error_result,
)
from mtdata.forecast.forecast import execute_forecast as _forecast_impl
from mtdata.forecast.forecast_registry import PRETRAINED_METHODS
from mtdata.forecast.forecast_validation import (
    find_forecast_method_row,
    forecast_method_resolution_error,
    forecast_parameter_error,
)
from mtdata.forecast.range_check import (
    FEWEST_TESTS,
    check_range,
    corrected_range,
    how_many_tests,
)
from mtdata.forecast.requests import (
    DEFAULT_VOLATILITY_PROXY,
    MAX_BACKTEST_STEPS,
    VOLATILITY_PROXY_METHODS,
    VOLATILITY_PROXY_VALUES,
    ForecastConformalIntervalsRequest,
    ForecastGenerateRequest,
    ForecastVolatilityEstimateRequest,
)
from mtdata.forecast.use_cases.compact import (
    _annotate_forecast_generate_method,
    _annotate_price_currency,
    _apply_forecast_generate_detail,
    _attach_invalid_method_guidance,
    _library_method_error,
)
from mtdata.forecast.use_cases.sktime_index import (
    _discover_sktime_forecasters,
    _resolve_sktime_forecaster,
)
from mtdata.forecast.volatility_catalog import (
    unknown_params_error as unknown_volatility_params_error,
)
from mtdata.shared.constants import (
    DEFAULT_FORECAST_METHOD,
    DEFAULT_VOLATILITY_METHOD,
)
from mtdata.shared.error_envelope import build_error_payload
from mtdata.shared.execution_logging import (
    infer_result_success,
    log_operation_exception,
    log_operation_finish,
    log_operation_start,
)

logger = logging.getLogger("mtdata.forecast.use_cases")


def _forecast_method_dependency_or_unknown_error(
    method: str,
    *,
    operation: str,
) -> Optional[Dict[str, Any]]:
    resolution_error = forecast_method_resolution_error(method)
    if resolution_error is None:
        return None
    details: Dict[str, Any] = {"method": method}
    if resolution_error.get("unavailable_reason") not in (None, ""):
        details["unavailable_reason"] = resolution_error["unavailable_reason"]
    if resolution_error.get("required_packages"):
        details["required_packages"] = list(resolution_error["required_packages"])
    return build_error_payload(
        resolution_error["error"],
        code=str(resolution_error.get("error_code") or "invalid_method"),
        operation=operation,
        details=details,
        related_tools=["forecast_list_methods"],
    )


def run_forecast_generate(  # noqa: C901
    request: ForecastGenerateRequest,
    *,
    forecast_impl: Any = _forecast_impl,
    resolve_sktime_forecaster: Any = _resolve_sktime_forecaster,
    log_events: bool = True,
) -> Dict[str, Any]:
    started_at = time.perf_counter()
    requested_library = request.library
    lib = str(requested_library or "").strip().lower()
    method = str(request.method or "").strip()
    volatility = request.quantity == "volatility"
    params = dict(request.params or {})
    if log_events:
        log_operation_start(
            logger,
            operation="forecast_generate",
            symbol=request.symbol,
            timeframe=request.timeframe,
            library=lib or None,
            method=method or None,
        )

    def _finish(result: Dict[str, Any], *, resolved_method: Optional[str] = None) -> Dict[str, Any]:
        if log_events:
            log_operation_finish(
                logger,
                operation="forecast_generate",
                started_at=started_at,
                success=infer_result_success(result),
                symbol=request.symbol,
                timeframe=request.timeframe,
                library=lib or "native",
                method=method or None,
                resolved_method=resolved_method,
            )
        return result

    try:
        requested_method = method
        lib, method, params = resolve_capability_request(
            library=requested_library,
            method=method,
            params=params,
            discover_sktime_forecasters=_discover_sktime_forecasters,
        )
        lib = str(lib or "native").strip().lower() or "native"
        own_name = registered_method_name(requested_library, requested_method)
        if own_name:
            resolved_method, params = own_name, dict(request.params or {})
        elif ":" in requested_method:
            resolved_method = method
        elif lib in ("", "native"):
            resolved_method = method or (DEFAULT_VOLATILITY_METHOD if volatility else DEFAULT_FORECAST_METHOD)
        elif lib == "statsforecast":
            if not method:
                raise ForecastError("method is required for library=statsforecast")
            resolved_method = "statsforecast"
            params.setdefault("model_name", method)
        elif lib == "sktime":
            query = method.strip() if method else "ThetaForecaster"
            if "." in query:
                resolved_method = "sktime"
                params.setdefault("estimator", query)
            else:
                found = resolve_sktime_forecaster(query)
                if not found:
                    raise ForecastError(f"Unknown sktime forecaster '{query}'")
                _, dotted = found
                resolved_method = "sktime"
                params.setdefault("estimator", dotted)
        elif lib == "pretrained":
            if method and method.strip().lower() not in PRETRAINED_METHODS:
                raise ForecastError(
                    _library_method_error(
                        library="pretrained",
                        method=method,
                        valid_methods=PRETRAINED_METHODS,
                    )
                )
            resolved_method = method or PRETRAINED_METHODS[0]
        elif lib == "mlforecast":
            if not method:
                raise ForecastError("method is required for library=mlforecast")
            if "." not in method:
                raise ForecastError(
                    _library_method_error(
                        library="mlforecast",
                        method=method,
                        valid_methods=(
                            "mlf_lightgbm",
                            "mlf_rf",
                            "mlforecast with params.model=<approved dotted class>",
                        ),
                    )
                )
            resolved_method = "mlforecast"
            params.setdefault("model", method)
        else:
            raise ForecastError(f"Unsupported library: {request.library}")

        proxy_value = request.proxy
        proxy_defaulted = False
        if volatility:
            if proxy_value is None and isinstance(params, dict):
                proxy_candidate = params.get("proxy")
                if proxy_candidate not in (None, ""):
                    proxy_value = str(proxy_candidate).strip().lower()
                    params.pop("proxy", None)
            if (
                proxy_value is None
                and str(resolved_method).strip().lower() in VOLATILITY_PROXY_METHODS
            ):
                proxy_value = DEFAULT_VOLATILITY_PROXY
                proxy_defaulted = True

        # Some methods for prices and for volatility have the same name, but not the same settings.
        check = unknown_volatility_params_error if volatility else forecast_parameter_error
        parameter_error = check(str(resolved_method), params)
        if parameter_error is not None:
            parameter_error["operation"] = "forecast_generate"
            parameter_error.setdefault("details", {}).update({"library": lib or "native", "method": str(resolved_method)})
            return _finish(parameter_error, resolved_method=str(resolved_method))

        def shape(out: Any) -> Any:
            """Give an answer of the engine the form that the request asks for."""
            if not isinstance(out, dict) or out.get("task_id"):
                return out
            out = _attach_invalid_method_guidance(out)
            out.setdefault("success", infer_result_success(out))
            if proxy_defaulted and not out.get("error"):
                others = " or ".join(name for name in VOLATILITY_PROXY_VALUES if name != DEFAULT_VOLATILITY_PROXY)
                default_warning = (
                    f"quantity=volatility defaulted proxy={DEFAULT_VOLATILITY_PROXY}; set proxy "
                    f"explicitly to use {others}."
                )
                warnings_out = out.get("warnings") if isinstance(out.get("warnings"), list) else []
                if default_warning not in warnings_out:
                    warnings_out.append(default_warning)
                out["warnings"] = warnings_out
            out = _annotate_price_currency(out, request.symbol)
            _annotate_forecast_generate_method(
                out,
                requested_method=requested_method,
                resolved_method=str(resolved_method),
                resolved_library=lib,
                params=params,
            )
            return _apply_forecast_generate_detail(out, request)

        extra: Dict[str, Any] = {"async_mode": True, "shape_answer": shape} if request.async_mode else {}
        if volatility:
            extra["detail"] = "full" if request.detail == "full" else "standard"
        out = shape(forecast_impl(
            symbol=request.symbol,
            timeframe=request.timeframe,
            method=str(resolved_method),
            horizon=request.horizon,
            lookback=request.lookback,
            as_of=request.as_of,
            start=request.start,
            end=request.end,
            params=params,
            ci_alpha=request.effective_ci_alpha,
            quantity=request.quantity,
            proxy=proxy_value,
            denoise=request.denoise,
            features=request.features or {},
            dimred_method=request.dimred_method,
            dimred_params=request.dimred_params,
            target_spec=request.target_spec,
            model_id=request.model_id,
            model_cache=request.model_cache,
            **extra,
        ))
        return _finish(out, resolved_method=str(resolved_method))
    except Exception as exc:
        if log_events:
            log_operation_exception(
                logger,
                operation="forecast_generate",
                started_at=started_at,
                exc=exc,
                symbol=request.symbol,
                timeframe=request.timeframe,
                library=lib or "native",
                method=method or None,
            )
        raise


def _automatic_steps(request: ForecastConformalIntervalsRequest, method: str) -> int:
    return how_many_tests(method, request.params, request.spacing or request.horizon)


def _test_past_ranges(request: ForecastConformalIntervalsRequest, method: str) -> Tuple[MethodRun, List[str]]:
    """Forecast with a range from many past points in time. Also says why there are fewer than usual."""
    setup = read_setup(
        request.symbol, request.timeframe, request.horizon, "price", [method],
        params_per_method={method: dict(request.params or {})}, denoise=request.denoise,
        lookback=request.lookback, steps=request.steps, spacing=request.spacing,
        start=request.start, end=request.end or request.as_of,
        features=None, dimred_method=None, dimred_params=None, ci_alpha=request.ci_alpha,
        automatic_steps=_automatic_steps(request, method),
    )
    with past_forecasts(setup, setup.params.items()) as past:
        return past.run(method, setup.params[method]), automatic_steps_warnings(setup, past.history)


def _too_few_tests(request: ForecastConformalIntervalsRequest, method: str, tests: int) -> str:
    """Why the range could not be corrected, and what helps."""
    problem = f"{tests} past forecasts are too few to correct the range, so it is the usual one."
    needed = max(FEWEST_TESTS, math.ceil((1 / request.ci_alpha - 1) / request.horizon))
    if needed > MAX_BACKTEST_STEPS:
        possible = math.ceil(1e4 / (MAX_BACKTEST_STEPS * request.horizon + 1)) / 1e4
        return f"{problem} For ci_alpha={request.ci_alpha:g}, {needed} would be needed. Set it to {possible:g} or more."
    wanted = request.steps or _automatic_steps(request, method)
    return f"{problem} Set steps to {needed} or more." if wanted < needed else problem


def run_forecast_conformal_intervals(
    request: ForecastConformalIntervalsRequest,
    *,
    test_past_ranges: Any = _test_past_ranges,
    forecast_impl: Any = _forecast_impl,
) -> Dict[str, Any]:
    """Forecast with a range whose width is corrected by the errors of past forecasts."""
    method_error = _forecast_method_dependency_or_unknown_error(
        str(request.method or "").strip(), operation="forecast_conformal_intervals",
    )
    if method_error is not None:
        return method_error
    method = (find_forecast_method_row(request.method) or {}).get("method", request.method)
    try:
        run, warnings = test_past_ranges(request, method)
    except BacktestRefused as refused:
        return refused.payload
    tests = [row for row in run.rows.values() if row["success"] and "lower_price" in row and "horizon_used" not in row]
    if not tests:
        reason = run.failures[0]["error"] if run.failures else "none of them had a range"
        raise ForecastError(f"The range could not be tested on past forecasts: {reason}")
    check = check_range(tests, request.ci_alpha)
    if len(tests) < len(run.rows):
        why = f": {run.failures[0]['error']}" if run.failures else ", because their prices are not complete."
        warnings.append(f"{len(run.rows) - len(tests)} of {len(run.rows)} past forecasts could not be used{why}")
    if "width_factor" not in check:
        warnings.append(_too_few_tests(request, method, len(tests)))

    def forecast_with_checked_range(**kwargs: Any) -> Dict[str, Any]:
        payload = raise_if_error_result(forecast_impl(**kwargs))
        if payload.get("ci_status") == "available" and "width_factor" in check:
            payload = corrected_range(payload, check["width_factor"])
        return {**payload, "range_check": check, "warnings": [*(payload.get("warnings") or []), *warnings]}

    # Like the past forecasts, the new one learns from the bars before it, so start is not its first bar to learn from.
    shared = {name: getattr(request, name) for name in (
        "symbol", "timeframe", "horizon", "lookback", "as_of", "end", "params", "ci_alpha", "denoise", "detail",
    )}
    return run_forecast_generate(
        ForecastGenerateRequest(method=method, **shared), forecast_impl=forecast_with_checked_range, log_events=False,
    )


def run_forecast_volatility_estimate(
    request: ForecastVolatilityEstimateRequest,
    *,
    forecast_volatility_impl: Any,
) -> Dict[str, Any]:
    started_at = time.perf_counter()
    log_operation_start(
        logger,
        operation="forecast_volatility_estimate",
        symbol=request.symbol,
        timeframe=request.timeframe,
        method=request.method,
        horizon=request.horizon,
    )
    try:
        result = forecast_volatility_impl(
            symbol=request.symbol,
            timeframe=request.timeframe,
            horizon=request.horizon,
            method=request.method,
            proxy=request.proxy,
            params=request.params,
            lookback=request.lookback,
            as_of=request.as_of,
            start=request.start,
            end=request.end,
            denoise=request.denoise,
            detail=request.detail,
        )
    except Exception as exc:
        log_operation_exception(
            logger,
            operation="forecast_volatility_estimate",
            started_at=started_at,
            exc=exc,
            symbol=request.symbol,
            timeframe=request.timeframe,
            method=request.method,
            horizon=request.horizon,
        )
        raise
    log_operation_finish(
        logger,
        operation="forecast_volatility_estimate",
        started_at=started_at,
        success=infer_result_success(result),
        symbol=request.symbol,
        timeframe=request.timeframe,
        method=request.method,
        horizon=request.horizon,
    )
    return result
