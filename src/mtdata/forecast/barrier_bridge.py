"""Touches of a level between two simulated closes (Brownian bridge)."""

import math

import numpy as np


def uses_joint(tp: float, sl: float, sigma: float) -> bool:
    """Whether one bar can reach both levels, so that their order needs the joint law.

    Drawing the two levels independently misstates first-hit odds by up to 0.14 when both
    lie within about one bar's volatility, and makes no difference beyond six of them.
    """
    return abs(math.log(tp / sl)) <= 6 * sigma


def level_hits(logs: np.ndarray, level: float, sigma: np.ndarray, uniform: np.ndarray, *, above: bool) -> np.ndarray:
    """Bars in which each path touches one level. ``logs`` starts with the price before the first bar."""
    side = 1.0 if above else -1.0
    before, after = side * (level - logs[:, :-1]), side * (level - logs[:, 1:])
    inside = (before > 0) & (after > 0)
    return (after <= 0) | (inside & (uniform < np.exp(-2 * np.where(inside, before * after, 0.0) / sigma**2)))


def _first_edge(x: np.ndarray, y: np.ndarray, width: np.ndarray) -> np.ndarray:
    """Distances from the edge in sigma units, with 0 < x < width.

    Convolving each image's first-exit flux with free propagation from
    that edge to y gives a Gaussian of distance |x+2kw|+|y|. Divide by
    the endpoint density to condition on y. Drift cancels in this ratio.
    """
    direct = np.abs(y - x)
    remainder = np.abs(y)
    # k=0 reduces to the familiar one-sided crossing probability.
    p = np.exp(-2 * x * np.maximum(y, 0))
    radius = 1 + math.ceil(5 / width.min()) if width.size else 0
    if radius > 2048:
        raise ValueError("TP and SL are too close together for this timeframe. Use a shorter one.")
    for k in range(1, radius + 1):
        for sign in (-1, 1):
            distance = 2 * k * width + sign * x + remainder
            p += sign * np.exp(-0.5 * (distance - direct) * (distance + direct))
    return np.clip(p, 0, 1)


def joint_hits(
    logs: np.ndarray, tp: float, sl: float, sigma: np.ndarray, uniform: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw one of lower first, upper first or survive, including gap endpoints.

    ``tp`` and ``sl`` are log levels, ``sigma`` the volatility of each bar.
    """
    low, high = min(tp, sl), max(tp, sl)
    starts, ends = logs[:, :-1], logs[:, 1:]
    inside = (starts > low) & (starts < high)
    scale = np.broadcast_to(sigma, starts.shape)[inside]
    width = (high - low) / scale
    x, y = (starts[inside] - low) / scale, (ends[inside] - low) / scale
    lower = _first_edge(x, y, width)
    upper = _first_edge(width - x, width - y, width)
    # Endpoints outside force *an* exit, not necessarily the nearer one first.
    total = np.where((y <= 0) | (y >= width), 1.0, lower + upper)
    u = uniform[inside]
    low_hit = np.zeros_like(inside)
    high_hit = np.zeros_like(inside)
    low_hit[inside] = u < lower
    high_hit[inside] = (u >= lower) & (u < total)
    return (high_hit, low_hit) if tp > sl else (low_hit, high_hit)
