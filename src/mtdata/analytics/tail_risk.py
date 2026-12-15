"""Discrete loss quantiles and expected shortfall for equally likely scenarios."""

import math

import numpy as np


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
    return cutoff, max(0.0, -float(weights @ values)), weights
