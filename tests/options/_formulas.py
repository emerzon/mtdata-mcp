"""Closed formulas for options, written down independently of QuantLib, to compare its results with."""

from __future__ import annotations

from math import exp, log, pi, sqrt
from typing import Callable, Dict

import numpy as np
from scipy.stats import norm

BARRIER_TYPES = ("up_in", "up_out", "down_in", "down_out")


def barrier_price(
    spot: float,
    strike: float,
    barrier: float,
    years: float,
    vol: float,
    rate: float = 0.0,
    dividend: float = 0.0,
    *,
    barrier_type: str,
    option_type: str,
    rebate: float = 0.0,
) -> float:
    """Reiner and Rubinstein (1991), in the notation of Haug, The Complete Guide to Option Pricing Formulas."""
    carry, root, cdf = rate - dividend, vol * sqrt(years), norm.cdf
    mu = (carry - vol**2 / 2) / vol**2
    decay = sqrt(mu**2 + 2 * rate / vol**2)
    phi = 1 if option_type == "call" else -1
    eta = 1 if barrier_type.startswith("down") else -1
    ratio = barrier / spot

    def moved(distance: float) -> float:
        return log(distance) / root + (1 + mu) * root

    def plain(point: float) -> float:
        return phi * (
            spot * exp((carry - rate) * years) * cdf(phi * point)
            - strike * exp(-rate * years) * cdf(phi * (point - root))
        )

    def mirrored(point: float) -> float:
        return phi * (
            spot * exp((carry - rate) * years) * ratio ** (2 * (mu + 1)) * cdf(eta * point)
            - strike * exp(-rate * years) * ratio ** (2 * mu) * cdf(eta * (point - root))
        )

    a, b = plain(moved(spot / strike)), plain(moved(spot / barrier))
    c, d = mirrored(moved(barrier**2 / (spot * strike))), mirrored(moved(ratio))
    z = log(ratio) / root + decay * root
    never_hit = rebate * exp(-rate * years) * (
        cdf(eta * (moved(spot / barrier) - root)) - ratio ** (2 * mu) * cdf(eta * (moved(ratio) - root))
    )
    when_hit = rebate * (
        ratio ** (mu + decay) * cdf(eta * z) + ratio ** (mu - decay) * cdf(eta * (z - 2 * decay * root))
    )
    in_price = {
        ("down", "call"): (c, a - b + d),
        ("up", "call"): (a, b - c + d),
        ("down", "put"): (b - c + d, a),
        ("up", "put"): (a - b + d, c),
    }[barrier_type.split("_")[0], option_type][0 if strike > barrier else 1]
    return in_price + never_hit if barrier_type.endswith("_in") else a - in_price + when_hit


def black_price(forward: float, strike: float, years: float, vol: float, *, side: str, rate: float = 0.0) -> float:
    """Price of a plain option on a forward price."""
    deviation, sign = vol * sqrt(years), 1 if side == "call" else -1
    point = log(forward / strike) / deviation + deviation / 2
    cdf = norm.cdf
    return exp(-rate * years) * sign * (forward * cdf(sign * point) - strike * cdf(sign * (point - deviation)))


def heston_price(forward: float, strike: float, years: float, params: Dict[str, float], *, side: str, rate: float) -> float:
    """Price of a plain option in Heston's model: Lewis (2001), with the characteristic function of Albrecher et al. (2007)."""
    v0, kappa, theta, sigma, rho = (params[name] for name in ("v0", "kappa", "theta", "sigma", "rho"))
    points, weights = np.polynomial.legendre.leggauss(64)
    edges = max(200.0, 60.0 / sqrt(max(v0, theta) * years)) * np.linspace(0, 1, 41) ** 2
    half = np.diff(edges)[:, None] / 2
    u = (edges[:-1, None] + half + half * points).ravel()
    iz = 1j * (u - 0.5j)
    drift = kappa - rho * sigma * iz
    root = np.sqrt(drift**2 + sigma**2 * (iz + (u - 0.5j) ** 2))
    ratio, decay = (drift - root) / (drift + root), np.exp(-root * years)
    level = kappa * theta / sigma**2 * ((drift - root) * years - 2 * np.log((1 - ratio * decay) / (1 - ratio)))
    spread = (drift - root) / sigma**2 * (1 - decay) / (1 - ratio * decay)
    wave = np.exp(1j * u * log(forward / strike) + level + spread * v0).real / (u**2 + 0.25)
    call = forward - sqrt(forward * strike) / pi * float(wave @ (half * weights).ravel())
    return exp(-rate * years) * (call if side == "call" else call - forward + strike)


def slope(price: Callable[[float], float], at: float, step: float) -> float:
    """First derivative, exact to the fourth power of the step."""
    return (price(at - 2 * step) - 8 * price(at - step) + 8 * price(at + step) - price(at + 2 * step)) / (12 * step)


def curvature(price: Callable[[float], float], at: float, step: float) -> float:
    """Second derivative, exact to the fourth power of the step."""
    near, far = price(at - step) + price(at + step), price(at - 2 * step) + price(at + 2 * step)
    return (16 * near - far - 30 * price(at)) / (12 * step**2)
