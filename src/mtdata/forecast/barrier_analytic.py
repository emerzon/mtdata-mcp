"""Exact odds and payoffs of TP/SL pairs for prices with constant drift and volatility.

Simulating this model only adds noise. The best of 63 noisy pairs often looked
profitable although all of them lost, and another seed chose another pair.
"""

import math
from typing import Any

import numpy as np
from scipy.special import erfcx, ndtr

from .barrier_outcomes import PairOutcomes, log_growth


def _exit_mass(distance: np.ndarray, toward: np.ndarray, width: np.ndarray) -> np.ndarray:
    """Probability of leaving first at the edge ``distance`` away, by the method of images."""
    speed = np.abs(toward)
    total = np.zeros_like(distance)
    # Pair +/- images; the remaining zero-drift normal tails beyond ten sigma are negligible.
    radius = math.ceil(5 / width.min()) + 1
    for k in range(-radius, radius + 1):
        image = distance + 2 * k * width
        x = np.abs(image)
        tilt = np.where(toward >= 0, -speed * np.maximum(0.0, x - distance), -speed * (x + distance))
        z = x - speed
        # erfcx avoids the product exp(2*x*speed) * Phi(-x-speed).
        tail = 0.5 * np.exp(-0.5 * z * z) * erfcx((x + speed) / math.sqrt(2))
        total += np.copysign(np.exp(tilt) * (ndtr(-z) + tail), image)
    return np.clip(total, 0.0, 1.0)


def double_barrier_gbm(anchor: Any, tp: Any, sl: Any, *, mu: Any, sigma: Any, horizon: Any) -> dict[str, Any]:
    """First-exit probabilities; mu and sigma are *log* parameters per bar.

    Arguments may be arrays that broadcast against each other. Integrates the image
    flux of the absorbing Brownian heat kernel at each edge. Distances are divided by
    the horizon volatility to keep the image count bounded. When the levels are less
    than a quarter of it apart, the first survival eigenmode is below exp(-8*pi**2) at
    zero drift, so an exit is certain.
    """
    inputs = np.broadcast_arrays(anchor, tp, sl, mu, sigma, horizon)
    shape = inputs[0].shape
    anchor, tp, sl, mu, sigma, horizon = values = [np.ravel(value).astype(float) for value in inputs]
    low, high = np.minimum(tp, sl), np.maximum(tp, sl)
    if not (np.isfinite(values).all()
            and ((0 < low) & (low < anchor) & (anchor < high) & (horizon > 0) & (sigma >= 0)).all()):
        raise ValueError("Expected interior anchor, positive levels and horizon, nonnegative sigma.")
    down, up = np.log(anchor / low), np.log(high / anchor)
    scale, trend = sigma * np.sqrt(horizon), mu * horizon
    lower, upper = (trend <= -down).astype(float), (trend >= up).astype(float)
    moving = scale > 0
    if moving.any():
        a, b, drift = (part[moving] / scale[moving] for part in (down, up, trend))
        width = a + b
        reached_low, reached_high = np.empty_like(width), np.empty_like(width)
        narrow = width < 0.25
        if narrow.any():
            rate = -2 * np.abs(drift[narrow])
            near, far, gap = a[narrow], b[narrow], width[narrow]
            with np.errstate(divide="ignore", invalid="ignore"):
                share = np.expm1(rate * near) / np.expm1(rate * gap)
            share = np.where(rate == 0, near / gap, np.where(drift[narrow] > 0, share, share * np.exp(rate * far)))
            reached_high[narrow], reached_low[narrow] = share, 1 - share
        if not narrow.all():
            wide = ~narrow
            reached_low[wide] = _exit_mass(a[wide], -drift[wide], width[wide])
            reached_high[wide] = _exit_mass(b[wide], drift[wide], width[wide])
        lower[moving], upper[moving] = reached_low, reached_high
    long = tp > anchor
    odds = {
        "prob_tp_first": np.where(long, upper, lower),
        "prob_sl_first": np.where(long, lower, upper),
        "prob_no_hit": np.maximum(0.0, 1 - lower - upper),
    }
    return {name: value.reshape(shape)[()] for name, value in odds.items()}


def score_exactly(
    *, anchor: float, entry: float, tp: np.ndarray, sl: np.ndarray, mu: float, sigma: float,
    shares: np.ndarray, cost: float = 0.0,
) -> PairOutcomes:
    """Trade every pair from ``entry`` while the price at which it can be closed starts at ``anchor``.

    ``shares`` is the variance of each coming bar relative to the average one, and
    ``cost`` what a round trip costs besides the spread, as a fraction of the entry price.
    """
    elapsed = np.cumsum(shares)
    horizon = elapsed[-1]
    by_bar = double_barrier_gbm(anchor, tp[:, None], sl[:, None], mu=mu, sigma=sigma, horizon=elapsed)
    prob_tp, prob_sl, prob_open = (by_bar[name][:, -1] for name in ("prob_tp_first", "prob_sl_first", "prob_no_hit"))
    # The price itself as a yardstick shifts the drift by the variance. That gives the
    # average price, and the average squared price, of trades that reach no level.
    price_open, square_open = (
        (anchor / entry) ** power * np.exp((power * mu + power**2 * sigma**2 / 2) * horizon)
        * double_barrier_gbm(anchor, tp, sl, mu=mu + power * sigma**2, sigma=sigma, horizon=horizon)["prob_no_hit"]
        for power in (1, 2)
    )
    side = np.where(tp > sl, 1.0, -1.0)
    win, loss = side * (tp / entry - 1) - cost, side * (1 - sl / entry) + cost
    gross_open = side * (price_open - prob_open)
    gross_square = square_open - 2 * price_open + prob_open
    ev_open = gross_open - cost * prob_open
    square_open = gross_square - 2 * cost * gross_open + cost**2 * prob_open
    untouched = np.hstack((np.ones((len(tp), 1)), by_bar["prob_no_hit"]))
    return PairOutcomes(
        prob_tp=prob_tp, prob_sl=prob_sl, tp_by_bar=by_bar["prob_tp_first"], sl_by_bar=by_bar["prob_sl_first"],
        ev=prob_tp * win - prob_sl * loss + ev_open,
        square=prob_tp * win**2 + prob_sl * loss**2 + square_open,
        ev_open=ev_open, square_open=square_open, win=win, loss=loss,
        growth=prob_tp * log_growth(win) + prob_sl * log_growth(-loss) + ev_open - square_open / 2,
        exposure=(untouched[:, 1:] + untouched[:, :-1]) @ shares / 2,
        ev_error=np.zeros(len(tp)), prob_error=np.zeros(len(tp)),
    )
