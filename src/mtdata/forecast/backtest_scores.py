"""Score past forecasts, and judge whether any method is worth using.

Every method is compared with the simplest forecast at the same test points: that
the price stays where it is or, for volatility, the default method. A method is
recommended only if it beats that forecast by more than chance explains.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..analytics.trade_performance import PERFORMANCE_UNITS
from ..utils.statistics import holm_adjusted, positive_mean_p_value, sample_mean

# A method has to make errors that are smaller by this much, and be this unlikely
# to do so by luck, before it is called better.
SMALLEST_GAIN_PCT = 1.0
SIGNIFICANCE = 0.05

BENCHMARKS: Dict[str, Dict[str, Optional[str]]] = {
    "price": {"method": "naive", "meaning": "The price stays at the last close."},
    "return": {"method": "naive", "meaning": "The price stays at the last close, so every return is zero."},
    "volatility": {"method": "adaptive", "meaning": "The default method for volatility."},
}

_ERROR_UNITS = {"price": "price", "return": "log_return", "volatility": "return_fraction"}
_BACKTEST_UNITS = {
    **PERFORMANCE_UNITS,
    "avg_qlike": "dimensionless",
    "error_vs_benchmark_pct": "percent",
    "p_value": "probability",
    "avg_directional_accuracy": "fraction",
    "directional_accuracy_low_95": "fraction",
    "directional_accuracy_high_95": "fraction",
}


def backtest_units(quantity: str) -> Dict[str, str]:
    """Units of every field that a backtest can report."""
    unit = _ERROR_UNITS.get(quantity, quantity)
    return {**_BACKTEST_UNITS, "avg_rmse": unit, "avg_mae": unit}


def error_metric(quantity: str) -> str:
    """The average error by which methods are ranked."""
    return "avg_qlike" if quantity == "volatility" else "avg_rmse"


def forecast_errors(errors: np.ndarray) -> Dict[str, float]:
    """Mean absolute and root mean squared error, without overflow for huge misses."""
    absolute = np.abs(errors)
    scale = float(np.max(absolute)) or 1.0
    relative = absolute / scale
    return {
        "mae": scale * float(np.mean(relative)),
        "rmse": scale * math.sqrt(float(np.mean(relative ** 2))),
    }


def pooled_errors(rows: Sequence[Tuple[int, float, float]]) -> Tuple[float, float]:
    """Average (bars, mae, rmse) of several forecasts over all of their bars."""
    total = sum(bars for bars, _, _ in rows)
    largest = max(max(mae, rmse) for _, mae, rmse in rows)
    if not largest:
        return 0.0, 0.0
    # Binary scaling avoids another rounding step on the individual errors.
    scale = math.ldexp(1.0, math.frexp(largest)[1] - 1)
    absolute = math.fsum(bars * (mae / scale) for bars, mae, _ in rows)
    squared = math.fsum(bars * (rmse / scale) ** 2 for bars, _, rmse in rows)
    return scale * (absolute / total), scale * math.sqrt(squared / total)


def qlike(forecast: float, realized: float) -> Optional[float]:
    """Loss of a volatility forecast, or None if the price did not move at all.

    It is 0 for a perfect forecast and grows faster if the forecast was too low.
    Unlike a squared error it is not dominated by the few wildest periods.
    """
    if realized <= 0:
        return None
    # The loss of a hopeless forecast would overflow, and that of zero is infinite.
    log_ratio = min(2.0 * (math.log(realized) - math.log(forecast)), 50.0) if forecast > 0 else 50.0
    return math.expm1(log_ratio) - log_ratio


def compare_losses(
    own: Mapping[int, float], benchmark: Mapping[int, float], *, root: bool
) -> Dict[str, Optional[float]]:
    """Compare the losses at the test points that both forecasts have.

    ``root`` marks root mean squared errors, which are squared before averaging.
    The p-value is the chance of an advantage this large between equally good
    forecasts. The tests don't overlap, so their losses count as independent.
    """
    common = sorted(own.keys() & benchmark.keys())
    if not common:
        return {"error_vs_benchmark_pct": None, "p_value": None}
    losses, reference = (np.array([source[anchor] for anchor in common]) for source in (own, benchmark))
    if root:
        scale = max(losses.max(), reference.max()) or 1.0
        losses, reference = (losses / scale) ** 2, (reference / scale) ** 2
    average, usual = sample_mean(losses), sample_mean(reference)
    ratio = average / usual if usual > 0 else None
    if ratio is not None and root:
        ratio = math.sqrt(ratio)
    return {
        "error_vs_benchmark_pct": None if ratio is None else 100.0 * (ratio - 1.0),
        "p_value": positive_mean_p_value(reference - losses),
    }


def judge(comparisons: Mapping[str, Dict[str, Any]]) -> None:
    """Say which methods are better or worse than the benchmark.

    With many methods one is likely to look good or bad by luck. The p-values are
    raised for the number of methods that were tried. They tell how likely chance is
    to make a method look so good, so one that is worse has none.
    """
    tested = [row for row in comparisons.values() if row["p_value"] is not None]
    lucky = holm_adjusted([row["p_value"] for row in tested])
    unlucky = holm_adjusted([1.0 - row["p_value"] for row in tested])
    for row in comparisons.values():
        row["verdict"] = "no_clear_difference"
    for row, good_luck, bad_luck in zip(tested, lucky, unlucky, strict=True):
        change = row["error_vs_benchmark_pct"]
        row["p_value"] = round(good_luck, 4)
        if change is not None:
            if good_luck <= SIGNIFICANCE and change <= -SMALLEST_GAIN_PCT:
                row["verdict"] = "better"
            elif bad_luck <= SIGNIFICANCE and change >= SMALLEST_GAIN_PCT:
                row.update(verdict="worse", p_value=None)
            row["error_vs_benchmark_pct"] = round(change, 2)


def likely_luck(p_value: float) -> str:
    """Say how a small p-value supports a claim."""
    return f"Chance rarely explains that (p-value {f'{p_value:g}' if p_value else 'below 0.0001'})."


def recommend(quantity: str, ranked: Sequence[Mapping[str, Any]], test_points: int) -> Dict[str, Any]:
    """Name the method to use, given the rows of all methods from best to worst.

    One that missed test points had another task than the others, so it is only mentioned.
    """
    benchmark = BENCHMARKS[quantity]
    found = [row for row in ranked if row.get("verdict") == "better"]
    better = next((row for row in found if row.get("status", "complete") == "complete"), None)
    if better is not None:
        return {
            "method": better["method"],
            "beats_benchmark": True,
            "explanation": (
                f"At the same {test_points} test points, the errors of {better['method']} were "
                f"{-better['error_vs_benchmark_pct']:g}% smaller than those of the benchmark. "
                f"{likely_luck(better['p_value'])}"
            ),
        }
    if test_points < 2:
        explanation = "One test point cannot show whether a method is better than the benchmark. Use more steps."
    elif found:
        row, failed = found[0], found[0].get("failed_tests")
        problem = f"{failed} of its {row['num_tests']} forecasts failed" if failed else "some of its forecasts ended early"
        explanation = (
            f"The errors of {row['method']} were {-row['error_vs_benchmark_pct']:g}% smaller than those of the benchmark, but "
            f"{problem}, so it is not recommended. No other method was reliably better."
        )
    elif quantity == "volatility":
        explanation = "No other method was reliably better than adaptive, the default."
    else:
        explanation = (
            "No method was reliably better than assuming that the price stays where it is, "
            "so none of them gives a direction worth trading."
        )
    return {"method": benchmark["method"], "beats_benchmark": False, "explanation": explanation}


def directional_accuracy(calls: Sequence[bool]) -> Dict[str, Any]:
    """Share of right directions, and the range that this many calls leave open."""
    from scipy.stats import binomtest

    if not calls:
        return {"directional_calls_made": 0}
    interval = binomtest(sum(calls), len(calls)).proportion_ci(method="wilson")
    return {
        "avg_directional_accuracy": sum(calls) / len(calls),
        "directional_accuracy_low_95": round(float(interval.low), 4),
        "directional_accuracy_high_95": round(float(interval.high), 4),
        "directional_calls_made": len(calls),
    }


def rank_methods(results: Mapping[str, Mapping[str, Any]], metric: str) -> List[str]:
    """Order the methods from the smallest error, with incomplete ones at the end."""
    def order(name: str) -> Tuple[bool, float, str]:
        error = results[name].get(metric)
        return not is_ranked(results[name], metric), math.inf if error is None else error, name

    return sorted(results, key=order)


def is_ranked(result: Mapping[str, Any], metric: str) -> bool:
    """A method that skipped test points had an easier or harder task than the others."""
    return result.get("status") == "complete" and result.get(metric) is not None
