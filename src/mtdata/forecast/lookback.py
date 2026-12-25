"""How much history a forecast learns from, unless the request says so."""

from __future__ import annotations

from typing import Any, Dict, Optional

from ..shared.constants import TIMEFRAME_SECONDS
from .forecast_registry import PRETRAINED_METHODS, ForecastRegistry
from .forecast_validation import (
    ANALOG_WINDOW,
    ensemble_cv_window,
    ensemble_member_params,
    ensemble_mode,
    forecast_count,
)
from .series_traits import default_seasonality

# Trends measured on fewer bars are mostly noise: forecasts from 100 bars are several
# percent worse than forecasts from 1,000 (docs/forecast/METHODS.md). A thousand weekly
# or monthly bars, however, would be decades of prices.
_HISTORY_BARS = 1000
_HISTORY_YEARS = 5
_HISTORY_SEASONS = 3
# The more past stretches there are to choose from, the more similar the best ones are.
_ANALOG_BARS = 5000
_ANALOG_YEARS = 10
# Pretrained models recognize the pattern of a week in more bars. With 4,000 instead of 1,000,
# Chronos-3 and Timestral made 4 to 6% smaller errors on volume 48 bars ahead.
_PRETRAINED_BARS = 4000
# Least history of a forecast of the past, if no lookback says otherwise.
FEWEST_TRAINING_BARS = 50


def forecast_seasonality(params: Dict[str, Any], timeframe: str) -> int:
    """Bars of a season: the given number, or a day of bars."""
    if params.get("seasonality") is None:
        return default_seasonality(timeframe)
    return forecast_count("seasonality", params["seasonality"], minimum=0)


def asked_season(method: str, params: Dict[str, Any], seasonality: int) -> Optional[int]:
    """The season that a request or its method insists on, 0 or 1 for none, or None if the history decides."""
    return ForecastRegistry.get(method).asked_season(params, seasonality)


def fewest_bars(method: str, horizon: int, seasonality: int, params: Dict[str, Any]) -> int:
    """History below which a forecast is marked as unreliable."""
    if method == "analog":
        window = forecast_count("window_size", params.get("window_size", ANALOG_WINDOW), minimum=5)
        return max(300, horizon + 9 * window)
    season = asked_season(method, params, seasonality) or 0
    if method == "ensemble" and ensemble_mode(params) == "rmse_weighted":
        tests, shortest = ensemble_cv_window(params, len(ensemble_member_params(params)), horizon)
        return max(100, shortest + horizon + tests + 2, horizon + 2 * season)
    if method == "seasonal_naive":
        return max(3 * season, horizon + season + 2)
    if method in ("theta", "fourier_ols"):
        return max(300, horizon + (2 * season if season else 50))
    return max(100, horizon + (2 * season if season else 10))


def training_bars(
    method: str, horizon: int, lookback: Optional[int], seasonality: int, timeframe: str,
    params: Optional[Dict[str, Any]] = None,
) -> int:
    """The given lookback, or the usual history of the method. An ensemble loads what its methods need.

    Raises ValueError if a setting is wrong, also with a lookback, so that nothing is loaded for it.
    """
    params = params or {}
    fewest = fewest_bars(method, horizon, seasonality, params)
    if lookback:
        return int(lookback)
    bars, years = _HISTORY_BARS, _HISTORY_YEARS
    if method == "analog":
        bars, years = _ANALOG_BARS, _ANALOG_YEARS
    elif method in PRETRAINED_METHODS:
        bars = _PRETRAINED_BARS
    recent = min(bars, int(years * 365.25 * 86400 / TIMEFRAME_SECONDS[timeframe]))
    if method == "ensemble":
        members = ensemble_member_params(params)
        recent = max(default_training_bars(name, horizon, timeframe, own) for name, own in members.items())
        if ensemble_mode(params) == "rmse_weighted":
            recent += horizon + ensemble_cv_window(params, len(members), horizon)[0] - 1
    seasons = _HISTORY_SEASONS * (asked_season(method, params, seasonality) or 0)
    return max(fewest, recent, seasons)


def default_training_bars(method: str, horizon: int, timeframe: str, params: Optional[Dict[str, Any]] = None) -> int:
    """History that a live forecast learns from if no lookback is given."""
    method, params = str(method).strip().lower(), params or {}
    return training_bars(method, int(horizon), None, forecast_seasonality(params, timeframe), timeframe, params)
