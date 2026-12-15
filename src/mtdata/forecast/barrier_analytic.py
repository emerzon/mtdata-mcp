"""Continuous double-exit law for constant-coefficient log prices."""

import math

from scipy.special import erfcx, ndtr


def double_barrier_gbm(
    anchor: float, tp: float, sl: float, *, mu: float, sigma: float, horizon: int,
) -> dict[str, float]:
    """First-exit probabilities; mu and sigma are *log* parameters per bar.

    Integrate the absorbing Brownian heat kernel's image flux at each edge.
    Standardize by horizon volatility to keep the image count bounded. When
    width < 1/4 the first survival eigenmode is below exp(-8*pi**2) at zero
    drift (a drift tilt can at most add width**2/2 to that exponent).
    """
    if (not all(map(math.isfinite, (anchor, tp, sl, mu, sigma, horizon)))
            or not 0 < min(tp, sl) < anchor < max(tp, sl) or horizon <= 0 or sigma < 0):
        raise ValueError("Expected interior anchor, positive levels and horizon, nonnegative sigma.")
    long = tp > anchor
    a = math.log(anchor / min(tp, sl))
    b = math.log(max(tp, sl) / anchor)
    scale = sigma * math.sqrt(horizon)
    if not scale:
        lower, upper = float(mu * horizon <= -a), float(mu * horizon >= b)
    else:
        a, b, drift = a / scale, b / scale, mu * horizon / scale
        width = a + b
        if width < 0.25:
            rate = -2 * abs(drift)
            if not rate:
                upper = a / width
            elif drift > 0:
                upper = math.expm1(rate * a) / math.expm1(rate * width)
            else:
                upper = math.exp(rate * b) * math.expm1(rate * a) / math.expm1(rate * width)
            lower = 1 - upper
        else:
            def exit_mass(distance: float, toward: float) -> float:
                speed = abs(toward)
                # Distances are d + 2kw. Pair +/- images; the remaining
                # zero-drift normal tails beyond ten sigma are negligible.
                terms = []
                radius = math.ceil(5 / width) + 1
                for k in range(-radius, radius + 1):
                    image = distance + 2 * k * width
                    x = abs(image)
                    tilt = -speed * max(0.0, x - distance) if toward >= 0 else -speed * (x + distance)
                    z = x - speed
                    # erfcx avoids the product exp(2*x*speed) * Phi(-x-speed).
                    tail = 0.5 * math.exp(-0.5 * z * z) * erfcx((x + speed) / math.sqrt(2))
                    terms.append(math.copysign(math.exp(tilt) * (ndtr(-z) + tail), image))
                return min(1.0, max(0.0, math.fsum(terms)))

            lower, upper = exit_mass(a, -drift), exit_mass(b, drift)
    return {
        "prob_tp_first": upper if long else lower,
        "prob_sl_first": lower if long else upper,
        "prob_no_hit": max(0.0, 1 - lower - upper),
    }


def reference_check(
    row: dict, anchor: float, mu: float, sigma: float, horizon: int,
) -> dict[str, float]:
    exact = double_barrier_gbm(anchor, row["tp_price"], row["sl_price"], mu=mu, sigma=sigma, horizon=horizon)
    delta = max(abs(value - row[key]) for key, value in exact.items())
    return {**exact, "max_absolute_difference": delta}
