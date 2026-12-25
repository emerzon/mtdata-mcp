"""How volatile a market is now, and whether its price goes somewhere."""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from scipy.stats import norm, percentileofscore

from ..forecast.volatility_models import fit_garch, garch_path, garch_scale

# Not tuned. On 14 markets from M5 to D1, in earlier and in later years, the next 24 bars were volatile in 43 to 58% of the
# cases after a volatile stretch and in 11 to 24% after a calm one. By chance, it would be a third.
RECENT_BARS = 20
EARLIER_BARS = 500
FEWEST_RETURNS = 60
FEWEST_GARCH_RETURNS = 100
# With random signs, the returns of 14 markets from M5 to D1 reached this score in 3 to 6% of the windows of 160 bars.
TREND_SCORE = 2.0
LEVELS = ("calm", "normal", "volatile")


class Level(NamedTuple):
    """A volatility per bar, and how many percent of earlier times were calmer."""

    per_bar: float
    percentile: float

    @property
    def name(self) -> str:
        """The lowest third is calm, the highest is volatile."""
        return LEVELS[min(2, int(3 * self.percentile / 100))]


class Trend(NamedTuple):
    """How far the price went compared with random steps of the same sizes, and how often those go at least as far."""

    score: float
    by_chance: float

    @property
    def direction(self) -> str:
        return "none" if abs(self.score) < TREND_SCORE else "up" if self.score > 0 else "down"


class GarchState(NamedTuple):
    level: Level
    path: np.ndarray
    converged: bool


def compare(per_bar: float, others: np.ndarray) -> Level:
    return Level(float(per_bar), float(percentileofscore(others, per_bar, kind="mean")))


def stretches(returns: np.ndarray) -> np.ndarray:
    """Volatility per bar in every stretch of 20 bars."""
    return np.sqrt(np.lib.stride_tricks.sliding_window_view(returns**2, RECENT_BARS).mean(axis=1))


def volatility_now(returns: np.ndarray) -> Level:
    """Compare the newest 20 bars with every stretch of 20 bars among the 500 before them."""
    earlier = returns[-(RECENT_BARS + EARLIER_BARS):-RECENT_BARS]
    return compare(stretches(returns[-RECENT_BARS:])[0], stretches(earlier))


def trend(returns: np.ndarray) -> Trend:
    """Compare the whole move with random steps: their typical distance is the root of the sum of the squared steps."""
    distance = math.sqrt(float(np.sum(returns**2)))
    score = float(np.sum(returns)) / distance if distance else 0.0
    return Trend(score, float(2 * norm.sf(abs(score))))


def garch_state(returns: np.ndarray, p: int = 1, q: int = 1) -> GarchState:
    """The volatility that a GARCH model expects right after the newest bar, compared with that of all bars.

    It knows the newest move. The volatility that the model gives for the newest bar itself does not: after moves of more
    than three times the usual size, it was at the 75th to 84th percentile and this one at the 88th to 99th.
    """
    from arch import arch_model

    scale = garch_scale(returns)
    fitted = fit_garch(arch_model, returns * scale, "garch", p=p, q=q, mean="Zero", dist="normal")
    path = np.asarray(fitted.conditional_volatility, dtype=float) / scale
    ahead = math.sqrt(float(garch_path(fitted, "garch", 1)[0])) / scale
    if not (np.isfinite(path).all() and math.isfinite(ahead)):
        raise ValueError("The GARCH fit has no usable volatility.")
    return GarchState(compare(ahead, path), path, fitted.convergence_flag == 0)
