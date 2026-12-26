"""Show the results of a forecast backtest as one short table and a few notes, and check them."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Dict, List

from ..analytics.trade_performance import MIN_TRADES
from ..utils.coercion import exact_integer, round_significant
from .backtest_runs import MethodRun
from .backtest_scores import is_ranked

_SCORES = (
    "status", "successful_tests", "failed_tests", "avg_qlike", "avg_rmse", "avg_mae", "error_vs_benchmark_pct",
    "p_value", "verdict", "avg_directional_accuracy", "directional_accuracy_low_95", "directional_accuracy_high_95",
    "directional_calls_made",
)
_TRADING = (
    "trades_observed", "win_rate_pct", "avg_return_per_trade_pct", "cumulative_return_pct", "max_drawdown_pct",
)
# Known even if too few trades support the others.
_CERTAIN = {"trades_observed", "cumulative_return_pct"}


def ranked_table(results: Sequence[Mapping[str, Any]], metric: str) -> List[Dict[str, Any]]:
    """One row for each method, from best to worst, with the same columns in every row.

    Methods that missed a test point come last without a rank, because the others
    had a harder or an easier task.
    """
    rows: List[Dict[str, Any]] = []
    rank = 0
    for result in results:
        rank += is_ranked(result, metric)
        metrics = result.get("metrics") or {}
        shown = set(_TRADING) if metrics.get("trades_observed", 0) >= MIN_TRADES else _CERTAIN
        rows.append({
            "rank": rank if is_ranked(result, metric) else None,
            "method": result["method"],
            **{key: result.get(key) for key in _SCORES},
            "forecasts_not_traded": result.get("forecasts_not_traded"),
            **{key: metrics.get(key) if key in shown else None for key in _TRADING},
            "trading_result": (result.get("evidence") or {}).get("classification"),
            "metrics_reason": result.get("metrics_reason"),
            "training_bars": result.get("training_bars"),
            "error": result.get("error"),
        })
    for count in ("failed_tests", "forecasts_not_traded"):
        if not any(row[count] for row in rows):
            rows = [{**row, count: None} for row in rows]
    used = {"rank"} | {key for row in rows for key, value in row.items() if value is not None}
    return [{key: _shown(value) for key, value in row.items() if key in used} for row in rows]


def _shown(value: Any) -> Any:
    return round_significant(value) if isinstance(value, float) else value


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


def run_warnings(runs: Mapping[str, MethodRun]) -> List[str]:
    """What to know about the forecasts behind the averages."""
    notes: List[str] = []
    for method, run in runs.items():
        total, failed = len(run.rows), len(run.failures)
        if failed and failed < total:
            notes.append(
                f"{failed} of {total} forecasts of {method} failed, so it has no rank. "
                f"First problem: {run.failures[0]['error']}"
            )
        if run.incomplete_paths:
            notes.append(
                f"{run.incomplete_paths} of {total} forecasts of {method} ended before the horizon. "
                "Their bars count for the average errors only."
            )
    return [*notes, *short_history_warnings(runs)]


def short_history_warnings(runs: Mapping[str, MethodRun]) -> List[str]:
    """Name the methods whose forecasts often had too little to learn from."""
    short_history: List[str] = []
    for method, run in runs.items():
        short = [row for row in run.rows.values() if row.get("history_sample_ok") is False]
        if short:
            wanted = max(row.get("recommended_history_bars") or 0 for row in short)
            advice = f" (recommended: {wanted} bars)" if wanted else ""
            short_history.append(f"{len(short)} of {len(run.rows)} for {method}{advice}")
    if not short_history:
        return []
    return [f"Some forecasts used less history than recommended: {', '.join(short_history)}."]
