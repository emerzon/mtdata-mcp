"""Discrete loss quantiles and expected shortfall."""

from typing import Any

import numpy as np


def tail_average(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Average scalar or component P&L without overflowing a finite convex mean."""
    selected = weights > 0
    sample = values[selected]
    mass = weights[selected]
    scale = np.max(np.abs(sample), axis=0)
    scaled = sample / np.where(scale > 0, scale, 1.0)
    average = np.average(scaled, axis=0, weights=mass)
    # A rounding overshoot at +/-1 can overflow when restoring the scale.
    return np.clip(average, -1.0, 1.0) * scale


def empirical_loss_tail(pnl: np.ndarray, confidence: float, weights: Any = None) -> tuple[float, float, np.ndarray]:
    """Return the lower P&L cutoff, nonnegative CVaR and component weights.

    Scenarios are equally likely, unless ``weights`` says how much each one counts.
    Include exactly (1 - confidence) of the probability mass. Tied scenarios share the
    remaining mass, so component attribution does not depend on their order.
    """
    values = np.asarray(pnl, dtype=float)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("Expected a nonempty vector of finite P&L observations.")
    if not 0 < confidence < 1:
        raise ValueError("Confidence must be between zero and one.")
    shares = np.ones(values.size) if weights is None else np.asarray(weights, dtype=float)
    mass = 1.0 - confidence
    # 1 - 0.95 is a little more than 0.05. That must not take in one more scenario.
    cutoff = float(np.quantile(values, mass * (1 - 1e-9), weights=shares, method="inverted_cdf"))
    tail = np.where(values < cutoff, shares, 0.0) / shares.sum()
    ties = values == cutoff
    tail[ties] = (mass - tail.sum()) * shares[ties] / shares[ties].sum()
    tail /= mass
    return cutoff, max(0.0, -float(tail_average(values, tail))), tail
