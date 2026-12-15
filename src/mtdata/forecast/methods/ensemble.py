from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..common import _normalize_weights
from ..ensemble_dispatch import (
    append_failure as _append_failure,
)
from ..ensemble_dispatch import (
    dispatch_registered_forecast,
)
from ..forecast_registry import (
    ForecastRegistry,
    get_available_forecast_methods,
)
from ..forecast_validation import ensemble_cv_window, finite_forecast_array
from ..interface import ForecastMethod, ForecastResult

ComponentDispatchFn = Callable[
    [str, pd.Series, int, Optional[int], Optional[Dict[str, Any]]],
    Tuple[Optional[np.ndarray], Optional[Dict[str, Any]]],
]


def _stabilized_rmse_weights(rmse: np.ndarray) -> Optional[np.ndarray]:
    rmse_arr = np.asarray(rmse, dtype=float).reshape(-1)
    if rmse_arr.size == 0 or not np.all(np.isfinite(rmse_arr)):
        return None
    ordered = np.sort(rmse_arr)
    lo, hi = ordered[(len(ordered) - 1) // 2], ordered[len(ordered) // 2]
    scale = lo + (hi - lo) / 2
    if scale == 0:
        perfect = rmse_arr == 0
        return perfect / perfect.sum()
    with np.errstate(over="ignore"):
        log_weights = -0.5 * np.square(rmse_arr / scale)
    log_weights = log_weights - float(np.max(log_weights))
    weights = np.exp(log_weights)
    total = float(np.sum(weights))
    if not np.isfinite(total) or total <= 0.0:
        return None
    return weights / total


def _prepare_ensemble_cv_default(
    series: pd.Series,
    methods: List[str],
    horizon: int,
    seasonality: Optional[int],
    params_map: Dict[str, Dict[str, Any]],
    cv_points: int,
    min_train: int,
    dispatch_with_error: ComponentDispatchFn,
    failure_sink: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    # idx is the first unseen observation, so idx + horizon == len(series)
    # is the most recent complete validation window.
    end = len(series) - horizon + 1
    candidate_idx = range(max(min_train, 3, end - cv_points), end)

    rows: List[List[float]] = []
    targets: List[float] = []
    horizon_i = int(horizon)
    nan_forecast = np.full(horizon_i, np.nan, dtype=float)
    for idx in candidate_idx:
        train = series.iloc[:idx]
        row_forecasts: List[np.ndarray] = []
        any_valid = False
        for method_name in methods:
            fc, error_detail = dispatch_with_error(
                method_name,
                train,
                horizon,
                seasonality,
                params_map.get(method_name, {}),
            )
            fc_arr = finite_forecast_array(fc, (horizon_i,))
            if fc_arr is None:
                _append_failure(
                    failure_sink,
                    stage="cv",
                    method_name=method_name,
                    anchor_index=idx,
                    error_detail=error_detail
                    or {"error": "Expected one finite real point per step", "error_type": "invalid_forecast"},
                )
                row_forecasts.append(nan_forecast)
                continue
            row_forecasts.append(fc_arr)
            any_valid = True
        if not any_valid:
            continue
        target_slice = finite_forecast_array(series.iloc[idx: idx + horizon_i], (horizon_i,))
        if target_slice is None:
            continue
        for step_idx in range(horizon_i):
            rows.append([float(forecast[step_idx]) for forecast in row_forecasts])
            targets.append(float(target_slice[step_idx]))

    if not rows:
        return np.empty((0, len(methods))), np.empty((0,))

    return np.asarray(rows, dtype=float), np.asarray(targets, dtype=float)


@ForecastRegistry.register("ensemble")
class EnsembleMethod(ForecastMethod):
    """Adaptive ensemble with averaging, RMSE weighting, or stacking."""

    PARAMS: List[Dict[str, Any]] = [
        {"name": "methods", "type": "list", "description": "Methods to ensemble (default: naive,theta,fourier_ols)"},
        {"name": "mode", "type": "str", "description": "average|rmse_weighted|stacking (default: average)"},
        {"name": "weights", "type": "list", "description": "Manual weights when mode=average"},
        {"name": "cv_points", "type": "int", "description": "Walk-forward anchors for weighting (default: max(6, 2*len(methods)))"},
        {"name": "min_train_size", "type": "int", "description": "Minimum history per CV anchor (default: max(30, horizon*3))"},
        {"name": "method_params", "type": "dict", "description": "Per-method parameter overrides"},
        {"name": "expose_components", "type": "bool", "description": "Include component forecasts in response (default: True)"},
    ]

    @property
    def name(self) -> str:
        return "ensemble"

    @property
    def category(self) -> str:
        return "ensemble"

    @property
    def supports_features(self) -> Dict[str, bool]:
        return {"price": True, "return": True, "volatility": True, "ci": False}

    def forecast(  # noqa: C901
        self,
        series: pd.Series,
        horizon: int,
        seasonality: int,
        params: Dict[str, Any],
        exog_future: Optional[pd.DataFrame] = None,
        **kwargs
    ) -> ForecastResult:
        cv_failures: List[Dict[str, Any]] = []
        component_failures: List[Dict[str, Any]] = []

        base_methods_in = params.get('methods')
        if isinstance(base_methods_in, str):
            base_methods = [m.strip().lower() for m in base_methods_in.split(',') if m.strip()]
        elif isinstance(base_methods_in, (list, tuple)):
            base_methods = [str(m).lower().strip() for m in base_methods_in if str(m).strip()]
        else:
            base_methods = ['naive', 'theta', 'fourier_ols']

        available_methods = set(get_available_forecast_methods())
        unavailable_methods = [
            method for method in base_methods
            if method not in available_methods or method == 'ensemble'
        ]
        if unavailable_methods:
            raise ValueError(
                "Ensemble methods are unavailable or unknown: "
                + ", ".join(unavailable_methods)
            )

        seen: set[str] = set()
        base_methods = [m for m in base_methods if not (m in seen or seen.add(m))]
        if not base_methods:
            raise ValueError(
                "Ensemble requires at least one available component method"
            )

        params_in = params.get('method_params') if isinstance(params.get('method_params'), dict) else {}
        params_map = {str(k).lower(): (v if isinstance(v, dict) else {}) for k, v in params_in.items()}
        mode = str(params.get('mode', 'average')).lower().strip()
        valid_modes = {"average", "rmse_weighted", "stacking"}
        if mode not in valid_modes:
            raise ValueError(
                "Ensemble mode must be one of: average, rmse_weighted, stacking"
            )
        cv_points, min_train = ensemble_cv_window(params, len(base_methods), horizon)
        expose_components = bool(params.get('expose_components', True))
        weights_vec = _normalize_weights(params.get('weights'), len(base_methods), clip_negative=False)
        if params.get("weights") is not None and mode != "average":
            raise ValueError("Manual ensemble weights require mode=average")
        if params.get('weights') is not None and weights_vec is None:
            raise ValueError(
                f"Ensemble weights must contain exactly {len(base_methods)} "
                "finite, non-negative values with a positive sum"
            )

        ensemble_meta: Dict[str, Any] = {
            'mode_requested': mode,
            'methods': list(base_methods),
            'cv_points_requested': cv_points,
        }
        params_used: Dict[str, Any] = {
            'methods': list(base_methods),
            'mode': mode,
            'cv_points': cv_points,
            'min_train_size': min_train,
            'expose_components': expose_components,
        }
        if params.get('weights') is not None:
            params_used['weights'] = params.get('weights')
        if params_map:
            params_used['method_params'] = params_map

        rmse = None
        ensemble_intercept = 0.0
        coeffs = None
        stacking_weight_semantics = None
        cv_rows = 0
        if mode in ('rmse_weighted', 'stacking'):
            X_cv, y_cv = _prepare_ensemble_cv_default(
                series,
                base_methods,
                horizon,
                seasonality,
                params_map,
                cv_points,
                min_train,
                dispatch_registered_forecast,
                failure_sink=cv_failures,
            )
            cv_rows = int(len(y_cv))
            cv_valid_per_method = np.sum(np.isfinite(X_cv), axis=0) if X_cv.size else np.zeros(len(base_methods))
            ensemble_meta['cv_valid_per_method'] = cv_valid_per_method.astype(int).tolist()
            ensemble_meta['cv_total_rows'] = cv_rows
            required_rows = max(3, len(base_methods) + (1 if mode == "stacking" else 0))
            if X_cv.shape[0] < required_rows:
                raise ValueError(
                    f"Ensemble mode '{mode}' requires at least {required_rows} "
                    f"cross-validation rows; received {X_cv.shape[0]}"
                )
            # Compare all members against the same outcomes. Otherwise one
            # model can improve its apparent score by missing difficult bars.
            complete_mask = np.all(np.isfinite(X_cv), axis=1)
            X_clean = X_cv[complete_mask]
            y_clean = y_cv[complete_mask]
            cv_rows = len(y_clean)
            ensemble_meta["cv_rows_used"] = cv_rows
            if cv_rows < required_rows:
                incomplete = [name for name, count in zip(base_methods, cv_valid_per_method) if count < len(y_cv)]
                raise ValueError(
                    f"Ensemble lacks sufficient valid CV forecasts for: {', '.join(incomplete)}; "
                    f"requires at least {required_rows} complete cross-validation rows; received {cv_rows}"
                )
            if mode == 'rmse_weighted':
                with np.errstate(over="ignore", invalid="ignore"):
                    errors = np.abs(X_clean - y_clean[:, None])
                    scales = np.max(errors, axis=0)
                    relative = errors / np.where(scales == 0, 1, scales)
                    rmse = scales * np.sqrt(np.mean(relative**2, axis=0))
                weights_vec = _stabilized_rmse_weights(rmse)
                if weights_vec is None:
                    raise ValueError("RMSE-weighted ensemble could not derive finite weights")
            else:
                X_aug = np.column_stack([np.ones(X_clean.shape[0]), X_clean])
                beta, _, rank, _ = np.linalg.lstsq(X_aug, y_clean, rcond=None)
                if rank != X_aug.shape[1] or not np.isfinite(beta).all():
                    raise ValueError("Stacking requires a full-rank fit with finite coefficients")
                ensemble_intercept = float(beta[0])
                coeffs = beta[1:]

        component_forecasts: List[np.ndarray] = []
        component_params_applied: Dict[str, Dict[str, Any]] = {}
        for method_name in base_methods:
            method_params = params_map.get(method_name, {})
            fc, error_detail = dispatch_registered_forecast(
                method_name,
                series,
                horizon,
                seasonality,
                method_params,
            )
            fc_arr = finite_forecast_array(fc, (horizon,))
            if fc_arr is None:
                _append_failure(
                    component_failures,
                    stage="component",
                    method_name=method_name,
                    error_detail=error_detail
                    or {"error": "Expected one finite real point per step", "error_type": "invalid_forecast"},
                )
                continue
            component_forecasts.append(fc_arr)
            if method_params:
                component_params_applied[method_name] = method_params

        if component_failures:
            failure_summary = "; ".join(
                f"{item.get('method')}: {item.get('error')}"
                for item in component_failures
            )
            raise ValueError(
                "Ensemble failed because requested component forecasts were not "
                f"all available: {failure_summary}"
            )
        if not component_forecasts:
            raise ValueError("Ensemble failed: no component forecasts")

        if mode != 'stacking':
            total = float(np.sum(weights_vec)) if weights_vec is not None else 0.0
            if weights_vec is None or total <= 0:
                weights_vec = np.full(len(base_methods), 1.0 / len(base_methods))
            else:
                weights_vec = weights_vec / total
            combined = np.zeros_like(component_forecasts[0], dtype=float)
            for weight, forecast in zip(weights_vec, component_forecasts):
                combined = combined + float(weight) * forecast
        else:
            if coeffs is None or coeffs.size != len(base_methods):
                raise ValueError("Stacking did not produce one coefficient per component")
            combined = np.full_like(component_forecasts[0], ensemble_intercept, dtype=float)
            for weight, forecast in zip(coeffs, component_forecasts):
                combined = combined + float(weight) * forecast
            coeff_total = float(np.sum(coeffs))
            if np.isfinite(coeff_total) and coeff_total > 0:
                weights_vec = coeffs / coeff_total
                stacking_weight_semantics = 'normalized_coefficients'
            else:
                weights_vec = coeffs
                stacking_weight_semantics = 'raw_coefficients'

        if not np.isfinite(combined).all() or not np.isfinite(weights_vec).all():
            raise ValueError("Ensemble produced non-finite predictions or weights")
        ensemble_meta.update({
            'mode_used': mode,
            'methods': list(base_methods),
            'cv_points_used': cv_rows // horizon,
            'weights': [float(w) for w in (weights_vec.tolist() if isinstance(weights_vec, np.ndarray) else weights_vec)],
        })
        params_used['mode_used'] = mode
        if rmse is not None:
            ensemble_meta['cv_rmse'] = [float(value) for value in rmse.tolist()]
        if mode == 'stacking':
            ensemble_meta['intercept'] = float(ensemble_intercept)
            ensemble_meta['coefficients'] = [float(value) for value in coeffs.tolist()]
            ensemble_meta['weight_semantics'] = stacking_weight_semantics
        if cv_failures:
            ensemble_meta['cv_failures'] = cv_failures
        if component_params_applied:
            ensemble_meta['params_applied'] = component_params_applied
        if expose_components:
            ensemble_meta['components'] = {
                method_name: [float(value) for value in forecast.tolist()]
                for method_name, forecast in zip(base_methods, component_forecasts)
            }

        return ForecastResult(
            forecast=combined,
            params_used=params_used,
            metadata=ensemble_meta,
        )
