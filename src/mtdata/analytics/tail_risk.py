"""Discrete loss quantiles and expected shortfall for equally likely scenarios."""

import math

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


def empirical_loss_tail(pnl: np.ndarray, confidence: float) -> tuple[float, float, np.ndarray]:
    """Return the lower P&L cutoff, nonnegative CVaR and component weights.

    Include exactly (1 - confidence) of the probability mass. Split the
    remaining mass uniformly across tied scenarios so component attribution
    does not depend on their order.
    """
    values = np.asarray(pnl, dtype=float)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("Expected a nonempty vector of finite P&L observations.")
    if not 0 < confidence < 1:
        raise ValueError("Confidence must be between zero and one.")
    mass = values.size * (1.0 - confidence)
    nearest = round(mass)
    if nearest and math.isclose(mass, nearest, rel_tol=0, abs_tol=math.ulp(1.0) * values.size):
        mass = float(nearest)
    index = math.ceil(mass) - 1
    cutoff = float(np.partition(values, index)[index])
    weights = (values < cutoff).astype(float)
    ties = values == cutoff
    weights[ties] = (mass - weights.sum()) / ties.sum()
    weights /= mass
    return cutoff, max(0.0, -float(tail_average(values, weights))), weights
