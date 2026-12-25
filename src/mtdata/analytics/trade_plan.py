"""A trade that is opened at a quote: what it costs, and how often it reaches its stop and its target.

The numbers come from the functions behind other tools: the typical move is that of ``forecast_volatility_estimate``,
the usual range that of ``forecast_generate``, and the odds are those of ``forecast_barrier_prob`` without a trend.
All of them know complete bars only, while a live forecast counts the move of the running bar as well.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from ..forecast.barrier_calibration import BarHistory
from ..forecast.barrier_constants import EXACT_METHOD
from ..forecast.barrier_costs import TradeCosts
from ..forecast.barrier_model import BarrierModel, learn
from ..forecast.price_range import FEWEST_BARS, expected_moves, half_width
from ..forecast.requests import DEFAULT_CI_ALPHA
from ..shared.constants import TIMEFRAME_SECONDS
from ..utils.coercion import round_significant

# The exact odds count on normally distributed moves, but far ones are more frequent. In 16,155 periods of 12 bars, a
# level one typical move away was reached first in 26% (exact odds: 27%), one 1.5 moves away in 12% (10%), one 2 moves
# away in 5% (3%), and one 3 moves away in 1.4% (0.1%).
_EXACT_UP_TO = 1.5
# Where prices move in jumps, they are too low for near exits as well: below 1% for 58 levels, of which 12 were reached.
_SMALLEST_EXACT = 0.01
# Share of past periods in which the price came this many typical moves far in one direction. Counted in the earlier half
# of 84,497 periods of 1 to 48 bars on 14 markets from M1 to D1. In the later half, it differed by 0.4 points at most.
_DISTANCES = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0)
_REACHED = (1.0, 0.76, 0.56, 0.39, 0.27, 0.18, 0.12, 0.054, 0.027, 0.013, 0.005)


@dataclass(frozen=True)
class Outlook:
    """What the last complete bars say about the next ``horizon`` ones. Distances are changes of the log price."""

    close: float
    typical_move: float
    usual_range: float  # In nine of ten cases, the price ends within this distance of the last close.
    model: BarrierModel
    warning: Optional[str]  # Names a past move so extreme that it only counts in part.

    @classmethod
    def from_bars(cls, bars: pd.DataFrame, symbol: str, timeframe: str, horizon: int) -> "Outlook":
        history = BarHistory.from_frame(bars, symbol, timeframe)
        if len(history.closes) < FEWEST_BARS:
            raise ValueError(f"There are {len(history.closes)} complete {timeframe} bars, and at least {FEWEST_BARS} are needed.")
        moves, _, warning = expected_moves(
            history.closes, history.times, horizon, TIMEFRAME_SECONDS[timeframe], opens=history.openings(horizon),
        )
        if not moves[-1] > 0:
            raise ValueError(f"The price has not moved in the last {len(history.closes)} complete {timeframe} bars.")
        return cls(
            close=float(history.closes[-1]),
            typical_move=float(moves[-1]),
            usual_range=float(half_width(moves[-1:], np.zeros(1), DEFAULT_CI_ALPHA)[0]),
            model=learn(EXACT_METHOD, {"drift_mode": "zero"}, history, horizon),
            warning=warning,
        )

    def distance(self, price: float, start: float) -> float:
        """How far a price is away from another one, in typical moves."""
        return abs(math.log(price / start)) / self.typical_move


@dataclass(frozen=True)
class SidePlan:
    """One side of a trade. The two sides of the quote are the entry and the closing price of its ``costs``."""

    costs: TradeCosts
    stop_loss: float
    take_profit: float
    outlook: Outlook

    @property
    def cost_share(self) -> float:
        """What a round trip costs, as a share of the loss at the stop."""
        return self.costs.total / (100.0 * abs(self.stop_loss / self.costs.entry_price - 1.0))

    def odds(self) -> Dict[str, Any]:
        """How often each exit comes first within the horizon, and how often the target has to.

        ``breakeven_win_rate`` is the share of the trades that reach an exit in which it has to be the target, or the
        costs are not paid.
        """
        start = self.costs.closing_price
        if not min(self.stop_loss, self.take_profit) < start < max(self.stop_loss, self.take_profit):
            return {}  # The spread is wider than the distance of an exit.
        result = self.outlook.model.score(self.take_profit, self.stop_loss, **self.costs.trade)
        needed = {"breakeven_win_rate": round(float(result.metrics()["breakeven_win_rate"][0]), 3)}
        target, stop = (self.outlook.distance(level, start) for level in (self.take_profit, self.stop_loss))
        first = {
            name: round_significant(float(chance[0]), 2)
            for name, chance in (("prob_tp_first", result.prob_tp), ("prob_sl_first", result.prob_sl))
        }
        if max(target, stop) > _EXACT_UP_TO or min(first.values()) < _SMALLEST_EXACT:
            return {**needed, "odds": (
                f"In past periods of this length, the price came as far as the target ({target:.1f} typical moves) in "
                f"{_reached(target)} of all cases, and as far as the stop ({stop:.1f}) in {_reached(stop)}."
            )}
        return {**needed, **first, "prob_no_hit": round(max(0.0, 1.0 - sum(first.values())), 2)}


def _reached(distance: float) -> str:
    share = math.exp(np.interp(distance, _DISTANCES, np.log(_REACHED)))
    return f"about {100 * share:.0f}%" if share >= 0.01 else "less than 1%"
