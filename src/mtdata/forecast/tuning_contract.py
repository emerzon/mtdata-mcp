from __future__ import annotations

import math
from typing import Annotated, Any, Literal

from pydantic import BeforeValidator, Field

from ..utils.coercion import exact_integer

TuningMetricLiteral = Literal[
    "avg_rmse",
    "avg_mae",
    "avg_directional_accuracy",
    "win_rate",
    "max_drawdown",
    "sharpe_ratio",
    "calmar_ratio",
    "annual_return",
    "avg_return_per_trade",
    "avg_win_loss_ratio",
    "kelly_fraction",
    "half_kelly_fraction",
]
TuningModeLiteral = Literal["auto", "min", "max"]


TUNING_METRIC_DIRECTIONS: dict[str, Literal["min", "max"]] = {
    "avg_rmse": "min",
    "avg_mae": "min",
    "avg_directional_accuracy": "max",
    "win_rate": "max",
    "max_drawdown": "min",
    "sharpe_ratio": "max",
    "calmar_ratio": "max",
    "annual_return": "max",
    "avg_return_per_trade": "max",
    "avg_win_loss_ratio": "max",
    "kelly_fraction": "max",
    "half_kelly_fraction": "max",
}

OPTIMIZE_HINTS_METRIC_DIRECTIONS: dict[str, Literal["min", "max"]] = {
    **TUNING_METRIC_DIRECTIONS,
    "composite": "max",
}

ANNUALIZED_TUNING_METRICS = frozenset(
    {"sharpe_ratio", "calmar_ratio", "annual_return", "composite"}
)
TRADING_TUNING_METRICS = frozenset(
    {
        "win_rate",
        "max_drawdown",
        "sharpe_ratio",
        "calmar_ratio",
        "annual_return",
        "avg_return_per_trade",
        "avg_win_loss_ratio",
        "kelly_fraction",
        "half_kelly_fraction",
    }
)
MIN_ANNUALIZED_TUNING_TRADES = 30

DEFAULT_FITNESS_WEIGHTS = {
    "sharpe_ratio": 0.4,
    "win_rate": 0.3,
    "inverse_max_drawdown": 0.2,
    "avg_return": 0.1,
}
FITNESS_COMPONENTS = {
    "sharpe_ratio": "sharpe_ratio",
    "win_rate": "win_rate",
    "inverse_max_drawdown": "max_drawdown",
    "avg_return": "avg_return_per_trade",
    "avg_rmse": "avg_rmse",
}


def validate_fitness_weights(weights: Any) -> dict[str, float]:
    """Validate before Pydantic can turn boolean weights into numbers."""
    if not isinstance(weights, dict) or not weights:
        raise ValueError("fitness_weights must be a nonempty metric-weight map.")
    parsed = {}
    for key, raw in weights.items():
        if key not in FITNESS_COMPONENTS:
            raise ValueError(f"Unsupported fitness_weights key {key!r}. Use: {', '.join(FITNESS_COMPONENTS)}.")
        try:
            value = float(raw)
        except (TypeError, ValueError, OverflowError):
            value = math.nan
        if isinstance(raw, bool) or not math.isfinite(value) or value < 0:
            raise ValueError(f"fitness_weights[{key!r}] must be a finite nonnegative number.")
        parsed[key] = value
    if not any(parsed.values()):
        raise ValueError("fitness_weights must include a positive weight.")
    return parsed


FitnessWeights = Annotated[
    dict[str, Annotated[float, Field(ge=0)]],
    BeforeValidator(validate_fitness_weights),
    Field(json_schema_extra={
        "minProperties": 1,
        "propertyNames": {"enum": list(FITNESS_COMPONENTS)},
        "not": {"additionalProperties": {"const": 0}},
    }),
]


def has_complete_forecast_backtest_coverage(result: Any) -> bool:
    """Allow legacy omissions, but never select partial or malformed anchor evidence."""
    if not isinstance(result, dict) or result.get("success", True) is not True or result.get("error"):
        return False
    status = str(result.get("status") or "").strip().lower()
    if status in {"partial", "failed", "error", "cancelled", "canceled", "omitted"}:
        return False
    if result.get("complete_success", True) is not True:
        return False
    try:
        counts = {
            key: exact_integer(result[key])
            for key in ("successful_tests", "num_tests", "failed_tests") if key in result
        }
    except ValueError:
        return False
    return (
        counts.get("failed_tests", 0) == 0
        and counts.get("successful_tests", 1) > 0
        and counts.get("num_tests", 1) > 0
        and ("num_tests" not in counts or "successful_tests" not in counts
             or counts["num_tests"] == counts["successful_tests"])
    )


def resolve_tuning_mode(metric: str, mode: str = "auto") -> Literal["min", "max"]:
    metric_key = str(metric or "").strip().lower()
    mode_key = str(mode or "auto").strip().lower()
    if mode_key == "max":
        return "max"
    if mode_key == "min":
        return "min"
    return TUNING_METRIC_DIRECTIONS.get(metric_key, "min")


def resolve_optimize_hints_mode(metric: str) -> Literal["min", "max"]:
    """Resolve an optimize-hints objective through the canonical contract."""
    metric_key = str(metric or "").strip().lower()
    try:
        return OPTIMIZE_HINTS_METRIC_DIRECTIONS[metric_key]
    except KeyError as exc:
        supported = ", ".join(sorted(OPTIMIZE_HINTS_METRIC_DIRECTIONS))
        raise ValueError(
            f"Unsupported optimize-hints metric: {metric or '<empty>'}. "
            f"Supported metrics: {supported}."
        ) from exc
