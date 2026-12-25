"""Forecast from the past stretches of bars that moved most like the latest one."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import find_peaks

from ...shared.constants import TIMEFRAME_SECONDS
from ...utils.time import (
    _format_time_minimal,
    _format_time_minimal_local,
    _use_client_tz,
)
from ..common import interval_from_paths
from ..forecast_registry import ForecastRegistry
from ..forecast_validation import ANALOG_WINDOW, forecast_count
from ..interface import ForecastCallContext, ForecastMethod, ForecastResult
from ..requests import forecast_ci_alpha
from ..volatility_models import usual_variances

_FEWEST_MATCHES = 10
_MATCHES_SHOWN = 5


def _most_similar(moves: np.ndarray, window: int, horizon: int, count: int) -> Tuple[np.ndarray, np.ndarray]:
    """First bars of the stretches most like the latest one, and their similarity.

    Similarity is the cosine between the bar-to-bar moves, from -1 to 1, so that neither the
    price level nor the size of the moves matters. Each match is the best within a quarter of
    the window, which keeps shifted copies of the same stretch out.
    """
    stretches = sliding_window_view(moves[:-horizon], window)
    latest = moves[-window:]
    sizes = np.linalg.norm(stretches, axis=1)
    scale = sizes * np.linalg.norm(latest)
    similarity = np.divide(stretches @ latest, scale, out=np.full(len(sizes), -1.0), where=scale > 0)
    best, _ = find_peaks(similarity, distance=max(1, window // 4))
    best = best[np.argsort(-similarity[best], kind="stable")[:count]]
    return best, similarity[best]


@ForecastRegistry.register("analog")
class AnalogMethod(ForecastMethod):
    """Find past stretches that moved like the latest one, and take the median of what followed.

    Moves are compared with what is usual at their hour, and past ones are scaled to the size
    of the latest ones, because a calm stretch and a wild one can have the same shape. On 15
    markets, more matches gave smaller errors, and neither time warping, other symbols nor
    other timeframes helped (docs/forecast/PATTERN_SEARCH.md).

    Without the hours, one gap over a night made the range up to 16 times as wide as usual.
    With them, it was 9% better on M5, 11% on M15, 6% on H1 and 2% on H4 at 21,000 past
    points, but still 4 to 6% worse than the range from recent volatility.
    """

    PARAMS: List[Dict[str, Any]] = [
        {
            "name": "window_size", "type": "int",
            "description": f"Bars of the latest stretch that past ones are compared with (default: {ANALOG_WINDOW}).",
        },
        {"name": "top_k", "type": "int", "description": "Most similar past stretches to use (default: 200)."},
    ]

    @property
    def name(self) -> str:
        return "analog"

    @property
    def category(self) -> str:
        return "analog"

    @property
    def required_packages(self) -> List[str]:
        return ["scipy"]

    @property
    def supports_features(self) -> Dict[str, bool]:
        return {"price": True, "return": True, "volatility": False, "ci": True}

    def has_own_range(self, params: Dict[str, Any], *, smoothed: bool = False) -> bool:
        return not smoothed

    def prepare_forecast_call(
        self, params: Dict[str, Any], call_kwargs: Dict[str, Any], context: ForecastCallContext,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        target = context.target_info or {}
        return params, {
            **call_kwargs, "opened": context.history_df["time"].to_numpy(dtype=float),
            "seconds": None if target.get("mode") == "custom" else TIMEFRAME_SECONDS[context.timeframe],
            "observed": context.target_series.to_numpy(dtype=float),
            "log_moves": context.quantity != "return" or target.get("transform", "").startswith("log_return"),
        }

    def forecast(
        self,
        series: pd.Series,
        horizon: int,
        seasonality: int,
        params: Dict[str, Any],
        exog_future: Optional[pd.DataFrame] = None,
        *,
        quantity: str = "price",
        ci_alpha: Any = None,
        opened: Optional[np.ndarray] = None,
        seconds: Optional[int] = None,
        observed: Optional[np.ndarray] = None,
        log_moves: bool = True,
        **kwargs: Any,
    ) -> ForecastResult:
        """``opened`` says when the bars of the history opened, and ``seconds`` how long they are, if hours matter.

        ``observed`` has the values as they were, if ``series`` has them without their usual hours.
        """
        window = forecast_count("window_size", params.get("window_size", ANALOG_WINDOW), minimum=5)
        count = forecast_count("top_k", params.get("top_k", 200), minimum=_FEWEST_MATCHES)
        horizon, alpha = forecast_count("horizon", horizon), forecast_ci_alpha(ci_alpha)
        values = series.to_numpy(dtype=float)
        returns = quantity == "return"
        if not returns and (values <= 0).any():
            raise ValueError("The analog method compares percentage changes, so every value must be above 0.")
        moves = values if returns else np.diff(np.log(values))
        if not np.any(moves[-window:]):
            raise ValueError(f"The latest {window} bars did not move, so there is nothing to compare with the past.")

        # The first of these bars is the one before the first move.
        opened = None if opened is None else opened[-(len(moves) + 1):]
        typical, ahead, metadata = moves, np.ones(horizon), {}
        if opened is not None and seconds:
            usual = usual_variances(moves, opened, horizon, seconds)
            typical, ahead = moves / np.sqrt(usual.scale), np.sqrt(usual.ahead)
            if usual.warning:
                metadata["warnings"] = [usual.warning]

        first, similarity = np.empty(0, int), np.empty(0)
        if len(moves) >= window + horizon + 2:
            first, similarity = _most_similar(typical, window, horizon, count)
        if len(first) < _FEWEST_MATCHES:
            raise ValueError(
                f"Found {len(first)} past stretches similar to the latest {window} bars in {len(values)} bars of history; "
                f"at least {_FEWEST_MATCHES} are needed. Use a longer history (lookback) or a smaller window_size."
            )
        sizes = np.linalg.norm(sliding_window_view(typical, window)[first], axis=1)
        after = sliding_window_view(typical[window:], horizon)[first]
        scaled = after * (np.linalg.norm(typical[-window:]) / sizes)[:, None] * ahead
        paths = scaled if returns else values[-1] * np.exp(np.cumsum(scaled, axis=1))
        interval, about_range = interval_from_paths(paths, alpha)
        metadata |= {**about_range, "matches": len(first), "median_similarity": round(float(np.median(similarity)), 3)}
        if opened is not None:
            shown = _format_time_minimal_local if _use_client_tz() else _format_time_minimal
            metadata["best_matches"] = matches = [
                {
                    "first_bar": shown(opened[start + returns]), "last_bar": shown(opened[start + window]),
                    "similarity": round(float(alike), 3),
                }
                for start, alike in list(zip(first, similarity))[:_MATCHES_SHOWN]
            ]
            if log_moves:  # Only they add up to the change over all bars.
                real = moves if returns or observed is None else np.diff(np.log(observed))
                for start, match in zip(first, matches):
                    change = np.expm1(real[start + window:start + window + horizon].sum())
                    match["change_after_pct"] = round(100 * float(change), 3)
        return ForecastResult(
            forecast=np.median(paths, axis=0), ci_values=interval,
            params_used={"window_size": window, "top_k": count}, metadata=metadata,
        )
