"""Collect the past forecasts of one method and compare them with what followed."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..utils.statistics import sample_mean
from .backtest_scores import (
    directional_accuracy,
    forecast_errors,
    pooled_errors,
    qlike,
)
from .common import log_returns_from_prices
from .forecast_validation import (
    finite_forecast_array,
    matches_forecast_horizon,
    observed_volatility,
    validated_feature_usage,
)

# What a volatility forecast says about its inputs and its fit.
_VOLATILITY_EVIDENCE = (
    "params_used", "input_evidence", "fit_diagnostics", "denoise_used", "denoise_application", "proxy",
    "trust_level", "history_policy_ok", "clipped_forecast_steps", "warnings", "warning", "data_window",
    "components", "component_errors", "remediation",
)
_FEATURE_IDENTITY = (
    "status", "n_features", "adapter_columns", "selected_columns", "include_columns", "indicator_columns",
    "calendar_columns", "observed_feature_lag_bars", "observed_future_policy", "dimred_method", "dimred_n_features",
)
# A reduction can keep other features, or another number of them, at every test point.
_REDUCED = {"n_features", "adapter_columns", "selected_columns", "dimred_n_features"}


class FailedTest(ValueError):
    """A forecast that cannot be scored. ``details`` are shown with the message."""

    def __init__(self, message: str, **details: Any) -> None:
        super().__init__(message)
        self.details = details


@dataclass
class MethodRun:
    """The forecasts of one method at every test point, which is known by its bar's position."""

    rows: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    # Bars, mean absolute error and root mean squared error of each forecast.
    errors: Dict[int, Tuple[int, float, float]] = field(default_factory=dict)
    # What to compare with the benchmark, for forecasts of the whole horizon.
    losses: Dict[int, float] = field(default_factory=dict)
    # Expected change of the price as a fraction, for the same forecasts.
    signals: Dict[int, float] = field(default_factory=dict)
    # Whether each forecast that named a direction was right.
    calls: List[bool] = field(default_factory=list)
    incomplete_paths: int = 0

    def fail(self, anchor: int, named: Dict[str, Any], problem: Exception) -> None:
        self.rows[anchor] = {
            **named, "success": False, "error": str(problem) or type(problem).__name__,
            **getattr(problem, "details", {}),
        }

    @property
    def failures(self) -> List[Dict[str, Any]]:
        return [row for row in self.rows.values() if not row["success"]]

    @property
    def feature_usages(self) -> List[Dict[str, Any]]:
        return [row["feature_usage"] for row in self.rows.values() if row["success"] and "feature_usage" in row]

    @property
    def status(self) -> str:
        if not self.errors:
            return "failed"
        return "partial" if self.failures or self.incomplete_paths else "complete"

    @property
    def training_bars(self) -> Optional[int]:
        """The most history that any of the forecasts used."""
        return max((row.get("training_bars_used") or 0 for row in self.rows.values()), default=0) or None

    def losses_by(self, metric: str) -> Dict[int, float]:
        """The error of each forecast of the whole horizon, by the measure that ``metric`` averages."""
        position = {"avg_mae": 1, "avg_rmse": 2}.get(metric)
        return self.losses if position is None else {anchor: self.errors[anchor][position] for anchor in self.losses}

    def summary(self, quantity: str) -> Dict[str, Any]:
        """Average the errors over all test points."""
        out: Dict[str, Any] = {
            "success": bool(self.errors),
            "status": self.status,
            "num_tests": len(self.rows),
            "successful_tests": len(self.errors),
            "failed_tests": len(self.failures),
        }
        if self.failures:
            out.update({key: self.failures[0][key] for key in ("error", "error_code") if key in self.failures[0]})
        if not self.errors:
            return out
        out["avg_mae"], out["avg_rmse"] = pooled_errors(list(self.errors.values()))
        if quantity == "volatility":
            out["avg_qlike"] = sample_mean(np.array(list(self.losses.values()))) if self.losses else None
        else:
            out.update(directional_accuracy(self.calls))
        if usages := self.feature_usages:
            out["feature_usage"] = _feature_summary(usages)
        return out

    def add_path(
        self,
        anchor: int,
        named: Dict[str, Any],
        path: np.ndarray,
        actual: np.ndarray,
        times: List[str],
        *,
        last_close: float,
        returns: bool,
    ) -> None:
        """Score a forecast of prices or of log returns, bar by bar."""
        bars = len(path)
        with np.errstate(over="ignore"):
            errors = path - actual[:bars]
        if not np.isfinite(errors).all():
            raise FailedTest("Non-finite forecast errors")
        scores = forecast_errors(errors)
        row = {
            **named, "success": True, **scores,
            "forecast": path.tolist(), "actual": actual[:bars].tolist(), "actual_timestamps": times[:bars],
        }
        self.errors[anchor] = (bars, scores["mae"], scores["rmse"])
        self.rows[anchor] = row
        if bars < len(actual):
            # The bars that exist count for the errors, but not as a forecast of the whole horizon.
            row["horizon_used"] = bars
            self.incomplete_paths += 1
            return
        self.losses[anchor] = scores["rmse"]
        expected, moved = (_change(values, last_close, returns) for values in (path, actual))
        row["expected_return"] = expected
        self.signals[anchor] = expected
        # An unchanged price proves neither direction.
        if expected and moved:
            row["direction_correct"] = (expected > 0) == (moved > 0)
            self.calls.append(row["direction_correct"])

    def add_volatility(
        self, anchor: int, named: Dict[str, Any], result: Any, closes: np.ndarray, horizon: int
    ) -> None:
        """Compare a volatility forecast with the size of the moves that followed the first close."""
        evidence = {key: result[key] for key in _VOLATILITY_EVIDENCE if isinstance(result, dict) and result.get(key) is not None}
        if problem := _reported_failure(result):
            raise FailedTest(problem, **_error_code(result), **evidence)
        sigma = observed_volatility(result, ("volatility_horizon",), horizon=horizon)
        if result.get("trust_level") == "unusable" or result.get("history_policy_ok") is False:
            raise FailedTest(
                "The method itself marks this forecast as unusable, so it was not scored.",
                error_code="volatility_forecast_unusable",
                **evidence, **({} if sigma is None else {"forecast_sigma": sigma}),
            )
        if sigma is None or result.get("volatility_unit", "return_fraction") != "return_fraction":
            raise FailedTest("Expected finite nonnegative horizon volatility")
        if (closes <= 0).any():
            raise FailedTest("Volatility requires positive observed prices")
        realized = float(np.linalg.norm(log_returns_from_prices(closes)))
        error = abs(sigma - realized)
        window = result.get("data_window") or {}
        self.rows[anchor] = {
            **named, "success": True, "mae": error, "rmse": error,
            "forecast_sigma": sigma, "realized_sigma": realized,
            **({"training_bars_used": int(window["bars_used"])} if window.get("bars_used") else {}),
            **evidence,
        }
        self.errors[anchor] = (1, error, error)
        if (loss := qlike(sigma, realized)) is not None:
            self.losses[anchor] = loss

    def check_features(self, result: Dict[str, Any], horizon: int) -> Dict[str, Any]:
        """Make sure that the method really used the features, and the same ones as before."""
        usage, problem = validated_feature_usage(result, horizon=horizon)
        before = next(iter(self.feature_usages), usage)
        changing = _REDUCED if (usage or {}).get("dimred_method") else ()
        if usage is not None and any(usage.get(key) != before.get(key) for key in _FEATURE_IDENTITY if key not in changing):
            problem = "prepared feature identity changed across anchors"
        if usage is None or problem:
            raise FailedTest(
                f"Feature consumption could not be verified: {problem or 'missing feature usage'}",
                error_code="feature_consumption_unverified",
            )
        return usage


def _change(values: np.ndarray, last_close: float, returns: bool) -> float:
    """Change of the price over the whole path, as a fraction."""
    return math.expm1(min(float(values.sum()), 700.0)) if returns else float(values[-1] / last_close) - 1.0


def _reported_failure(result: Any) -> Optional[str]:
    if not isinstance(result, dict):
        return "The method returned no result."
    if result.get("error") or result.get("success", True) is not True:
        return str(result.get("error") or "The forecast failed.")
    return None


def _error_code(result: Any) -> Dict[str, Any]:
    code = result.get("error_code") if isinstance(result, dict) else None
    return {} if code is None else {"error_code": str(code)}


def forecast_path(result: Any, key: str, horizon: int) -> np.ndarray:
    """Read the forecast values, which may end before the horizon."""
    if problem := _reported_failure(result):
        raise FailedTest(problem, **_error_code(result))
    raw = result.get(key)
    bars = len(raw) if isinstance(raw, (list, tuple, np.ndarray)) else 0
    if not 0 < bars <= horizon or not matches_forecast_horizon(result, horizon) or (
        bars == horizon and result.get("truncated")
    ):
        raise FailedTest(f"Invalid {key} path or horizon")
    path = finite_forecast_array(raw, (bars,))
    if path is None:
        raise FailedTest("Non-finite or invalid forecast values")
    return path


def _feature_summary(usages: List[Dict[str, Any]]) -> Dict[str, Any]:
    rows = [usage["historical_rows"] for usage in usages]
    return {
        **{key: value for key, value in usages[0].items() if key != "historical_rows"},
        "anchors_verified": len(usages),
        "historical_rows_min": min(rows),
        "historical_rows_max": max(rows),
    }
