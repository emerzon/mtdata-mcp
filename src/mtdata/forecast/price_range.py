"""How far the price may end from its forecast.

Recent volatility answers that better than the forecasting models do. On past prices of 15
markets, from M15 to D1 and up to 12 bars ahead, no range that comes with a model was as
good as one built from volatility: the best were 6 to 8% worse, ARIMA 13% and the theta
models 23%, measured by how narrow a range is and how far prices end outside it. This one
also kept its promise: the price ended inside the 90% range in 91% of the cases.
"""

import math
from typing import Optional

import numpy as np
from scipy.stats import t as student_t

from .volatility_models import recency_weights, usual_variances

# With 20 bars, a 90% range held in 86% of the cases, with 100 bars in 88%.
FEWEST_BARS = 20
# Large moves are more frequent than in a normal distribution. This shape fitted best.
_DEGREES_OF_FREEDOM = 6


def bars_for_range(seconds: int) -> int:
    """Fewest bars to build a range from, if there are so many: four weeks, or two weeks of M1.

    They show every hour, night and weekend more than once. After 540 weekends of forex pairs, the first M5 bar ended
    inside its 90% range in 17% of the cases with 1,000 bars, and in 80% with four weeks. On M1, two weeks did as well.
    """
    return min(28 * 86_400 // seconds, 20_160)


def expected_moves(
    closes: np.ndarray, times: np.ndarray, horizon: int, seconds: int, *, left: Optional[float] = None,
    opens: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, Optional[str]]:
    """Typical log move from the last close to each coming bar, and of each coming bar alone.

    The third part is a warning if one past move would have dominated both. ``times`` are the opening times of the past
    bars, and ``seconds`` is their length. If the last bar still runs, ``left`` is the share of its time that is to come.
    Its close is the present price then, and its rest is the first of the coming bars. ``opens`` says when these open, if
    that is known already.
    """
    returns = np.diff(np.log(closes))
    if left is not None and opens is not None:
        opens = opens[1:] if len(opens) > 1 else None  # The first one is the last bar.
    usual = usual_variances(returns, times, horizon, seconds, opens=opens)
    typical, passed, ahead = returns**2 / usual.scale, np.ones(len(returns)), usual.ahead
    if left is not None:
        # The move of the running bar counts by the time that it took. Without it, the 90% range held in only 78% of
        # 765 cases in which the price had just moved far, and with it in 85%.
        passed[-1], ahead = 1 - left, np.append(left * usual.past[-1], ahead)[:horizon]
    weights = (recency_weights(len(typical), bars) for bars in range(1, horizon + 1))
    level = np.array([weight @ typical / (weight @ passed) for weight in weights])
    return np.sqrt(level * np.cumsum(ahead)), np.sqrt(level * ahead), usual.warning


def rest_of_range(reach: np.ndarray, left: float) -> np.ndarray:
    """How far a range reaches if only this share of its first bar is ``left``. What is over is certain."""
    first = reach[0] ** 2
    return np.sqrt(np.maximum(reach**2 - (1 - left) * first, left * first))


def half_width(moves: np.ndarray, predicted: np.ndarray, alpha: float) -> np.ndarray:
    """Distance from the forecast, in log terms, that is exceeded with a chance of ``alpha``.

    A forecast far from the last price is less certain, so the ``predicted`` log move
    widens the range as well.
    """
    reach = student_t.ppf(1 - alpha / 2, _DEGREES_OF_FREEDOM) * math.sqrt(1 - 2 / _DEGREES_OF_FREEDOM)
    return reach * np.hypot(moves, predicted)
