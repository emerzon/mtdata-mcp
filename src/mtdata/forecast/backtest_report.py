"""Show the results of a forecast backtest as one short table and a few notes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Dict, List

from ..analytics.trade_performance import compact_metrics
from ..utils.coercion import round_significant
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


def ranked_table(results: Sequence[Mapping[str, Any]], metric: str) -> List[Dict[str, Any]]:
    """One row for each method, from best to worst, with the same columns in every row.

    Methods that missed a test point come last without a rank, because the others
    had a harder or an easier task.
    """
    rows: List[Dict[str, Any]] = []
    rank = 0
    for result in results:
        rank += is_ranked(result, metric)
        metrics = compact_metrics(result.get("metrics"))
        rows.append({
            "rank": rank if is_ranked(result, metric) else None,
            "method": result["method"],
            **{key: result.get(key) for key in _SCORES},
            **{key: metrics.get(key) for key in _TRADING},
            "trading_result": (result.get("evidence") or {}).get("classification"),
            "metrics_reason": result.get("metrics_reason"),
            "training_bars": result.get("training_bars"),
            "error": result.get("error"),
        })
    if not any(row["failed_tests"] for row in rows):
        rows = [{**row, "failed_tests": None} for row in rows]
    used = {"rank"} | {key for row in rows for key, value in row.items() if value is not None}
    return [{key: _shown(value) for key, value in row.items() if key in used} for row in rows]


def _shown(value: Any) -> Any:
    return round_significant(value) if isinstance(value, float) else value


def run_warnings(runs: Mapping[str, MethodRun]) -> List[str]:
    """What to know about the forecasts behind the averages."""
    notes: List[str] = []
    short_history: List[str] = []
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
        short = [row for row in run.rows.values() if row.get("history_sample_ok") is False]
        if short:
            wanted = max(row.get("recommended_history_bars") or 0 for row in short)
            advice = f" (recommended: {wanted} bars)" if wanted else ""
            short_history.append(f"{len(short)} of {total} for {method}{advice}")
    if short_history:
        notes.append(f"Some forecasts used less history than recommended: {', '.join(short_history)}.")
    return notes
