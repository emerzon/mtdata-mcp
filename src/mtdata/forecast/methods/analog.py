"""Forecast from the past stretches of bars that moved most like the latest one."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import find_peaks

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

_FEWEST_MATCHES = 10
_MATCHES_SHOWN = 5


def _most_similar(moves: np.ndarray, window: int, horizon: int, count: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """First bars of the stretches most like the latest one, their similarity, and the moves that followed.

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
    return best, similarity[best], sliding_window_view(moves[window:], horizon)[best]


@ForecastRegistry.register("analog")
class AnalogMethod(ForecastMethod):
    """Find past stretches that moved like the latest one, and take the median of what followed.

    Past moves are scaled to the size of the latest ones, because a calm stretch and a wild
    one can have the same shape. On 15 markets, more matches gave smaller errors, and neither
    time warping, other symbols nor other timeframes helped (docs/forecast/PATTERN_SEARCH.md).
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
        transform = (context.target_info or {}).get("transform", "")
        return params, {
            **call_kwargs, "times": context.history_df["time"].reindex(context.target_series.index),
            "log_moves": context.quantity != "return" or transform.startswith("log_return"),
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
        times: Optional[pd.Series] = None,
        log_moves: bool = True,
        **kwargs: Any,
    ) -> ForecastResult:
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

        first, similarity, after = np.empty(0, int), np.empty(0), np.empty((0, horizon))
        if len(moves) >= window + horizon + 2:
            first, similarity, after = _most_similar(moves, window, horizon, count)
        if len(first) < _FEWEST_MATCHES:
            raise ValueError(
                f"Found {len(first)} past stretches similar to the latest {window} bars in {len(values)} bars of history; "
                f"at least {_FEWEST_MATCHES} are needed. Use a longer history (lookback) or a smaller window_size."
            )
        sizes = np.linalg.norm(sliding_window_view(moves, window)[first], axis=1)
        scaled = after * (np.linalg.norm(moves[-window:]) / sizes)[:, None]
        paths = scaled if returns else values[-1] * np.exp(np.cumsum(scaled, axis=1))
        interval, metadata = interval_from_paths(paths, alpha)
        metadata |= {"matches": len(first), "median_similarity": round(float(np.median(similarity)), 3)}
        if times is not None:
            opened, last = times.to_numpy(dtype=float), window - 1 if returns else window
            shown = _format_time_minimal_local if _use_client_tz() else _format_time_minimal
            metadata["best_matches"] = [
                {
                    "first_bar": shown(opened[start]),
                    "last_bar": shown(opened[start + last]),
                    "similarity": round(float(alike), 3),
                    # Only log changes add up to the change of the whole time.
                    **({"change_after_pct": round(100 * float(np.expm1(moved.sum())), 3)} if log_moves else {}),
                }
                for start, alike, moved in list(zip(first, similarity, after))[:_MATCHES_SHOWN]
            ]
        return ForecastResult(
            forecast=np.median(paths, axis=0), ci_values=interval,
            params_used={"window_size": window, "top_k": count}, metadata=metadata,
        )
