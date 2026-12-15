"""Proper scoring rules for mutually exclusive first-passage outcomes."""

from typing import Any

import numpy as np

from .barriers_shared import _binomial_wilson_95

OUTCOMES = ("tp", "sl", "timeout")


def probability_scores(
    rows: list[dict[str, Any]], *, bins: int = 10, neutral: bool = False,
) -> dict[str, Any]:
    """Score forecasts against a sequential, Laplace-smoothed climatology."""
    classes = (*OUTCOMES, "tie") if neutral else OUTCOMES
    if not rows or not 2 <= bins <= 50:
        raise ValueError("Need observations and between 2 and 50 probability bins.")
    p = np.array([[r["probabilities"][k] for k in classes] for r in rows], dtype=float)
    if np.any(p < 0) or not np.allclose(p.sum(axis=1), 1, atol=1e-7):
        raise ValueError("Forecasts must be nonnegative and sum to one.")
    labels = np.array([classes.index(r["outcome"]) for r in rows])
    actual = np.eye(len(classes))[labels]
    # A forecast at t can only use labels resolved before t.
    counts = actual.cumsum(axis=0) - actual + 1
    baseline = counts / counts.sum(axis=1, keepdims=True)
    losses = ((p - actual) ** 2).sum(axis=1)
    reference = float(((baseline - actual) ** 2).sum(axis=1).mean())
    reliability = {}
    errors = {}
    for j, name in enumerate(classes):
        groups = np.minimum((p[:, j] * bins).astype(int), bins - 1)
        table = []
        weighted_error = 0.0
        for group in np.unique(groups):
            mask = groups == group
            n = int(mask.sum())
            expected = float(p[mask, j].mean())
            observed = float(actual[mask, j].mean())
            lower, upper = _binomial_wilson_95(observed, n)
            table.append({
                "range": [float(group / bins), float((group + 1) / bins)], "n": n,
                "predicted": expected, "observed": observed, "observed_ci95": [lower, upper],
                "sparse": n < 20,
            })
            weighted_error += n * abs(expected - observed)
        reliability[name] = table
        errors[name] = weighted_error / len(rows)
    brier = float(losses.mean())
    return {
        "samples": len(rows), "sample_status": "limited" if len(rows) < 50 else "available",
        "brier_score": brier, "base_rate_brier_score": reference,
        "brier_skill": 1 - brier / reference if reference else None,
        "brier_se": float(losses.std(ddof=1) / np.sqrt(len(rows))) if len(rows) > 1 else None,
        "log_loss": -float(np.log(np.maximum(p[np.arange(len(rows)), labels], 1e-15)).mean()),
        "ece": float(np.mean(list(errors.values()))), "ece_by_outcome": errors,
        "frequencies": {k: float(actual[:, j].mean()) for j, k in enumerate(classes)},
        "reliability": reliability,
        "realized_ev_pct": float(np.mean([r["net_return_pct"] for r in rows])),
        "ambiguous_bars": sum(bool(r["ambiguous"]) for r in rows),
    }
