"""How much the answer depends on the stretch of history that a method learned from."""

from typing import Any, Callable

import numpy as np

from .barrier_calibration import BarHistory
from .barrier_outcomes import PairOutcomes


def calibration_windows(params: dict[str, Any]) -> list[int]:
    windows = params.get("calibration_windows")
    if not params.get("enable_stability_analysis", windows is not None):
        return []
    windows = windows if windows is not None else [100, 250, 500]
    if not isinstance(windows, list) or not 2 <= len(windows) <= 10 or any(
        type(w) is not int or not 10 <= w <= 100_000 for w in windows
    ) or len(set(windows)) != len(windows):
        raise ValueError("calibration_windows needs 2–10 distinct integers between 10 and 100000.")
    return sorted(windows)


def window_stability(
    history: BarHistory, params: dict[str, Any], score: Callable[[BarHistory], PairOutcomes],
) -> dict[str, Any]:
    """Score one trade again and again, each time learning from the last bars of one window only."""
    windows = calibration_windows(params)
    limits = np.asarray(params.get("stability_thresholds", [0.05, 0.10, 0.20]), dtype=float)
    if limits.shape != (3,) or not 0 < limits[0] < limits[1] < limits[2] <= 1:
        raise ValueError("stability_thresholds must be three increasing fractions in (0,1].")
    if len(history.closes) < max(windows):
        raise ValueError(f"Stability analysis needs {max(windows)} bars; received {len(history.closes)}.")
    rows = []
    for window in windows:
        outcome = score(history.last(window))
        rows.append({
            "bars": window, "prob_tp_first": float(outcome.prob_tp[0]), "prob_sl_first": float(outcome.prob_sl[0]),
            "prob_no_hit": float(outcome.prob_open[0]), "ev_pct": 100 * float(outcome.ev[0]),
        })
    tp = np.array([r["prob_tp_first"] for r in rows])
    sl = np.array([r["prob_sl_first"] for r in rows])
    spread = float(max(np.ptp(tp), np.ptp(sl)))
    flips = bool(np.min(tp - sl) < 0 < np.max(tp - sl))
    tier = max(int(np.searchsorted(limits, spread)), 2 if flips else 0)
    return {
        "windows": rows, "probability_range": spread, "direction_consistent": not flips,
        "classification": ("stable", "moderate", "unstable", "highly_unstable")[tier],
    }
