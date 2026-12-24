"""Proper scoring rules for mutually exclusive first-passage outcomes."""

from typing import Any

import numpy as np

OUTCOMES = ("tp", "sl", "timeout")


def probability_scores(rows: list[dict[str, Any]], *, bins: int = 10) -> dict[str, Any]:
    """Score forecasts against a sequential, Laplace-smoothed climatology."""
    from statsmodels.stats.proportion import proportion_confint

    if not rows or not 2 <= bins <= 50:
        raise ValueError("Need observations and between 2 and 50 probability bins.")
    p = np.array([[r["probabilities"][k] for k in OUTCOMES] for r in rows], dtype=float)
    if np.any(p < 0) or not np.allclose(p.sum(axis=1), 1, atol=1e-7):
        raise ValueError("Forecasts must be nonnegative and sum to one.")
    labels = np.array([OUTCOMES.index(r["outcome"]) for r in rows])
    actual = np.eye(len(OUTCOMES))[labels]
    # A forecast at t can only use labels resolved before t.
    counts = actual.cumsum(axis=0) - actual + 1
    baseline = counts / counts.sum(axis=1, keepdims=True)
    losses = ((p - actual) ** 2).sum(axis=1)
    reference = float(((baseline - actual) ** 2).sum(axis=1).mean())
    reliability = {}
    errors = {}
    for j, name in enumerate(OUTCOMES):
        groups = np.minimum((p[:, j] * bins).astype(int), bins - 1)
        table = []
        weighted_error = 0.0
        for group in np.unique(groups):
            mask = groups == group
            n = int(mask.sum())
            expected = float(p[mask, j].mean())
            hits = float(actual[mask, j].sum())
            table.append({
                "range": [float(group / bins), float((group + 1) / bins)], "n": n,
                "predicted": expected, "observed": hits / n,
                "observed_ci95": [round(float(edge), 6) for edge in proportion_confint(hits, n, method="wilson")],
                "sparse": n < 20,
            })
            weighted_error += abs(hits - n * expected)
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
        "frequencies": {k: float(actual[:, j].mean()) for j, k in enumerate(OUTCOMES)},
        "reliability": reliability,
        "realized_ev_pct": float(np.mean([r["net_return_pct"] for r in rows])),
        "ambiguous_bars": sum(bool(r["ambiguous"]) for r in rows),
    }
