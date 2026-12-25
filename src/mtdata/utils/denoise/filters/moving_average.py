"""Moving averages: EMA, SMA, KAMA and the rolling median."""
from typing import Any, Dict

import numpy as np
import pandas as pd

from ...indicators import pta
from ..base import DenoiseParameterError, _series_like, register_filter


def ema_alpha(params: Dict[str, Any]) -> float:
    """Validate EMA configuration and resolve its effective smoothing weight."""
    parameter = "alpha" if params.get("alpha") is not None else "span"
    raw = params.get(parameter, 10)
    allowed = "0 < alpha <= 1" if parameter == "alpha" else "integer span >= 1"
    try:
        value = float(raw)
        valid = np.isfinite(value) and not isinstance(raw, bool) and (
            0 < value <= 1 if parameter == "alpha" else value >= 1 and value.is_integer()
        )
    except (TypeError, ValueError, OverflowError):
        valid = False
    if not valid:
        raise DenoiseParameterError("ema", parameter, raw, allowed)
    alpha = value if parameter == "alpha" else 2.0 / (value + 1.0)
    if 1.0 - alpha == 1.0:
        raise DenoiseParameterError("ema", parameter, raw, allowed + " with representable EMA decay")
    return alpha


@register_filter('ema')
def _denoise_ema_series(
    s: pd.Series,
    x: np.ndarray,
    params: Dict[str, Any],
    causality: str,
) -> pd.Series:
    alpha = ema_alpha(params)
    y = pd.Series(x).ewm(alpha=alpha, adjust=False).mean().values
    if causality == 'zero_phase':
        y2 = pd.Series(x[::-1]).ewm(alpha=alpha, adjust=False).mean().values[::-1]
        y = 0.5 * (y + y2)
    return _series_like(s, y)


def _rolling(x: np.ndarray, window: int, causality: str) -> Any:
    centered = causality == 'zero_phase'
    # An even number of bars has no bar in its middle, so a centred window takes one more.
    return pd.Series(x).rolling(window | 1 if centered else window, min_periods=1, center=centered)


@register_filter('sma')
def _denoise_sma_series(
    s: pd.Series,
    x: np.ndarray,
    params: Dict[str, Any],
    causality: str,
) -> pd.Series:
    return _series_like(s, _rolling(x, params['window'], causality).mean().values)


@register_filter('median')
def _denoise_median_series(
    s: pd.Series,
    x: np.ndarray,
    params: Dict[str, Any],
    causality: str,
) -> pd.Series:
    return _series_like(s, _rolling(x, params['window'], causality).median().values)


def _kama(x: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
    average = pta.kama(pd.Series(x), length=params['window'], fast=params['fast'], slow=params['slow'])
    return average.fillna(pd.Series(x)).to_numpy()  # The first bars have no value.


@register_filter('kama')
def _denoise_kama_series(
    s: pd.Series,
    x: np.ndarray,
    params: Dict[str, Any],
    causality: str,
) -> pd.Series:
    y = _kama(x, params)
    if causality == 'zero_phase':
        y = 0.5 * (y + _kama(x[::-1], params)[::-1])
    return _series_like(s, y)
