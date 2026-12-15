"""
Forecast optimization: genetic search for optimal settings across timeframes,
algorithms, parameters, and features.

This module provides the infrastructure for comprehensive hyperparameter optimization
via genetic algorithms, supporting multi-dimensional search over timeframes, methods,
method parameters, and optional feature indicators.
"""

import math
from typing import Any, Dict, List, Optional, Tuple

from ..utils.coercion import coerce_finite_float
from .tuning_contract import DEFAULT_FITNESS_WEIGHTS, validate_fitness_weights


def scale_metric_to_01(value: Optional[float], vmin: float = 0.0, vmax: float = 1.0) -> float:
    """Scale a metric to [0, 1] range for fitness aggregation.

    Args:
        value: The raw metric value (may be None or NaN)
        vmin: Expected minimum (values below → 0)
        vmax: Expected maximum (values above → 1)

    Returns:
        Scaled value in [0, 1], or 0.0 if value is None/NaN/invalid
    """
    if value is None:
        return 0.0
    try:
        fv = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(fv):
        return 0.0
    if vmax <= vmin:
        return 0.5
    scaled = (fv - vmin) / (vmax - vmin)
    return max(0.0, min(1.0, scaled))


def _bounded_symmetric_score(value: Any, *, scale: float) -> float:
    """Map a finite unbounded metric monotonically into the open unit interval."""
    try:
        metric = float(value)
        scale_value = float(scale)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(metric):
        return 0.0
    if not math.isfinite(scale_value) or scale_value <= 0.0:
        return 0.5
    magnitude = abs(metric)
    if magnitude == 0.0:
        return 0.5
    # This form avoids overflowing ``scale + magnitude`` for large finite
    # metrics while keeping the transform bounded and strictly monotone at
    # practical values.
    signed_ratio = math.copysign(
        1.0 / (1.0 + (scale_value / magnitude)),
        metric,
    )
    return 0.5 + (0.5 * signed_ratio)


def composite_fitness_score(
    backtest_metrics: Dict[str, Any],
    *,
    weights: Optional[Dict[str, float]] = None,
) -> float:
    """Compute a composite fitness score from backtest metrics.

    Default weights:
    - sharpe_ratio: 40% (risk-adjusted returns)
    - win_rate: 30% (forecast accuracy proxy)
    - inverse_max_drawdown: 20% (risk control)
    - avg_return: 10% (profitability)

    Args:
        backtest_metrics: Dict with keys like 'sharpe_ratio', 'win_rate', 'max_drawdown', etc.
        weights: Optional custom weights dict. Must sum to 1.0 (or will be auto-normalized).

    Returns:
        Composite score in [0, 1], higher is better.
    """
    if not isinstance(backtest_metrics, dict):
        return 0.0

    w = DEFAULT_FITNESS_WEIGHTS if weights is None else validate_fitness_weights(weights)
    # Normalize relative to the largest weight so finite weights cannot overflow.
    largest = max(w.values())
    total = math.fsum(v / largest for v in w.values())
    w = {k: (v / largest) / total for k, v in w.items()}

    # Retain a fixed denominator across candidates. Missing observations earn
    # no credit; in particular an unknown drawdown is not a neutral risk score.
    def observed(key: str) -> Optional[float]:
        raw = backtest_metrics.get(key)
        return None if isinstance(raw, bool) else coerce_finite_float(raw)

    score = 0.0
    for weight, metric in (("avg_rmse", "avg_rmse"), ("inverse_max_drawdown", "max_drawdown")):
        value = observed(metric)
        if value is not None and value >= 0:
            score += w.get(weight, 0.) / (1.0 + value)
    win_rate = observed("win_rate")
    if win_rate is not None and 0 <= win_rate <= 1:
        score += w.get("win_rate", 0.) * win_rate
    score += w.get("sharpe_ratio", 0.) * _bounded_symmetric_score(observed("sharpe_ratio"), scale=5.)
    score += w.get("avg_return", 0.) * _bounded_symmetric_score(observed("avg_return_per_trade"), scale=.1)
    return max(0.0, min(1.0, score))


def build_comprehensive_search_space(
    *,
    timeframes: Optional[List[str]] = None,
    methods: Optional[List[str]] = None,
    method_search_spaces: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Build a comprehensive search space for genetic optimization.

    Returns a structure like:
    {
        'timeframe': {'type': 'categorical', 'choices': ['H1', 'H4', 'D1']},
        'method': {'type': 'categorical', 'choices': ['theta', 'fourier_ols', 'drift']},
        '_method_spaces': {
            'theta': {'seasonality': {'type': 'int', 'min': 8, 'max': 72}},
            'fourier_ols': {...},
        },
    }

    Args:
        timeframes: List of timeframes to search (default: ['H1', 'H4', 'D1', 'W1'])
        methods: List of methods to search (default: fast classical baselines)
        method_search_spaces: Optional dict of method-specific parameter spaces

    Returns:
        Dict defining the comprehensive search space
    """
    if not timeframes:
        timeframes = ['H1', 'H4', 'D1', 'W1']
    if not methods:
        # Keep the implicit search local and predictable. Foundation methods may
        # download models or initialize heavyweight runtimes, so callers must opt
        # into them explicitly through ``methods``.
        methods = [
            'theta',
            'fourier_ols',
            'drift',
            'naive',
            'seasonal_naive',
            'ses',
            'holt',
        ]

    # Use provided method spaces or fall back to defaults
    from .tune import default_search_space as _default_search_space
    
    if method_search_spaces is None:
        method_search_spaces = _default_search_space(methods=methods)
    else:
        # Merge provided with defaults to ensure all methods have a space
        defaults = _default_search_space(methods=methods)
        method_search_spaces = {**defaults, **method_search_spaces}

    search_space: Dict[str, Any] = {
        'timeframe': {
            'type': 'categorical',
            'choices': list(timeframes),
        },
        'method': {
            'type': 'categorical',
            'choices': list(methods),
        },
        '_method_spaces': method_search_spaces,
    }

    return search_space


def extract_method_params_from_genotype(
    genotype: Dict[str, Any],
    search_space: Dict[str, Any],
) -> Tuple[str, str, Dict[str, Any]]:
    """Extract timeframe, method, and params from a genetic genotype.

    Args:
        genotype: Individual from the population (dict with 'timeframe', 'method', param keys)
        search_space: The comprehensive search space dict

    Returns:
        Tuple of (timeframe, method, method_params_dict)
    """
    timeframe = str(genotype.get('timeframe', 'H1'))
    method = str(genotype.get('method', 'theta'))

    method_spaces = search_space.get('_method_spaces', {})
    method_space = method_spaces.get(method, {})

    params: Dict[str, Any] = {}
    for param_name, _param_spec in method_space.items():
        if param_name in genotype:
            params[param_name] = genotype[param_name]

    return timeframe, method, params


__all__ = [
    'scale_metric_to_01',
    'composite_fitness_score',
    'build_comprehensive_search_space',
    'extract_method_params_from_genotype',
]
