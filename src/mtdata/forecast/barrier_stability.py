"""Sensitivity to the training period, distinct from simulation sampling error."""

from typing import Any

import numpy as np

from .barrier_sample import score_sample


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


def window_stability(prices: np.ndarray, *, times: Any, params: dict[str, Any], **inputs: Any) -> dict[str, Any]:
    windows = calibration_windows(params)
    limits = np.asarray(params.get("stability_thresholds", [0.05, 0.10, 0.20]), dtype=float)
    if limits.shape != (3,) or not 0 < limits[0] < limits[1] < limits[2] <= 1:
        raise ValueError("stability_thresholds must be three increasing fractions in (0,1].")
    if len(prices) < max(windows):
        raise ValueError(f"Stability analysis needs {max(windows)} bars; received {len(prices)}.")
    rows = []
    for window in windows:
        values = score_sample(
            prices[-window:], times=None if times is None else times[-window:], params=params, **inputs,
        )
        rows.append({"bars": window, **values})
    tp = np.array([r["prob_tp_first"] for r in rows])
    sl = np.array([r["prob_sl_first"] for r in rows])
    spread = float(max(np.ptp(tp), np.ptp(sl)))
    flips = bool(np.min(tp - sl) < 0 < np.max(tp - sl))
    tier = max(int(np.searchsorted(limits, spread)), 2 if flips else 0)
    return {
        "windows_tested": len(rows), "windows": rows, "prob_tp_first_mean": float(tp.mean()),
        "prob_tp_first_min": float(tp.min()), "prob_tp_first_max": float(tp.max()),
        "probability_range": spread, "direction_consistent": not flips,
        "classification": ("stable", "moderate", "unstable", "highly_unstable")[tier],
    }
