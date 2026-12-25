"""What each method of regime_detect answers. The measures are in ``analytics``."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, NamedTuple

import numpy as np

from ...analytics.market_state import FEWEST_GARCH_RETURNS, Level, garch_state
from ...utils.coercion import round_significant


class Refused(ValueError):
    """A request that these bars or settings cannot answer."""


class Window(NamedTuple):
    """The returns to analyse, and when each of their bars opened."""

    returns: np.ndarray
    opened: List[str]


def in_percent(value: float) -> float:
    return round_significant(100 * float(value), 3)


def _describe(level: Level) -> Dict[str, Any]:
    return {
        "label": level.name, "volatility_pct": in_percent(level.per_bar), "percentile": round(level.percentile),
    }


def _need(window: Window, fewest: int, method: str) -> None:
    if len(window.returns) < fewest:
        raise Refused(f"{method} needs at least {fewest + 1} bars; there are {len(window.returns) + 1}.")


def garch(window: Window, settings: Mapping[str, Any]) -> Dict[str, Any]:
    """How volatile the next bar is expected to be, compared with all bars of the window."""
    _need(window, FEWEST_GARCH_RETURNS, "garch")
    state = garch_state(window.returns, settings["p_order"], settings["q_order"])
    answer: Dict[str, Any] = {"current_regime": _describe(state.level)}
    if not state.converged:
        answer["warnings"] = [
            "The GARCH fit stopped before it had settled, so this volatility is rough. A longer lookback may help."
        ]
    answer["series"] = {"times": window.opened, "volatility_pct": [in_percent(value) for value in state.path]}
    return answer
