"""
Forecast engine core logic and orchestration.
"""

import logging
from contextlib import suppress
from datetime import datetime, timezone
from functools import partial
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Literal,
    Optional,
    Tuple,
    get_args,
)

import numpy as np
import pandas as pd

from ..bootstrap.settings import mt5_config
from ..services.data_service import NoHistory
from ..shared.constants import (
    CALENDAR_TIMEFRAMES,
    DEFAULT_FORECAST_METHOD,
    SANITY_BARS_TOLERANCE,
    TIMEFRAME_MAP,
    TIMEFRAME_SECONDS,
)
from ..shared.schema import DenoiseSpec, ForecastMethodLiteral, TimeframeLiteral
from ..shared.validators import (
    invalid_timeframe_error,
    unsupported_timeframe_seconds_error,
)
from ..utils.coercion import finite_real
from ..utils.denoise import (
    apply_denoise,
    consume_denoise_warnings,
    effective_denoise_base_col,
)
from ..utils.denoise import (
    normalize_denoise_spec as _normalize_denoise_spec,
)
from ..utils.freshness import (
    completed_bar_freshness_fields,
    forex_holiday,
    format_age_seconds,
)
from ..utils.mt5 import (
    broker_now_epoch,
    get_cached_mt5_time_alignment,
    get_symbol_info_cached,
    price_digits_optional,
    symbol_candle_price_basis_for,
    terminal_warnings,
)
from ..utils.time import (
    _format_time_minimal,
    _format_time_minimal_local,
    _resolve_client_tz,
    _use_client_tz,
    bar_close_epoch,
    display_timezone_label,
    format_epoch_utc,
)
from ..utils.time_of_day import full_week
from ..utils.utils import (
    parse_kv_or_json as _parse_kv_or_json,
)
from . import forecast_preprocessing as _forecast_preprocessing
from .common import (
    _parse_as_of_bound,
    describe_forecast_calendar_treatment,
    is_standard_weekend_closed_epoch,
    next_times_from_last,
    resolve_forecast_symbol,
    trades_on_weekends,
    uses_exchange_intraday_projection,
)
from .common import (
    fetch_history as _fetch_history,
)
from .exceptions import StoredModelError, UnknownFeatureColumnError
from .forecast_validation import (
    ANALOG_WINDOW,
    attach_denoise_causality_disclosure,
    ensemble_cv_window,
    ensemble_members,
    ensemble_mode,
    finite_forecast_array,
    forecast_count,
    forecast_interval_paths,
    forecast_method_resolution_error,
    format_invalid_method_error,
    validated_feature_usage,
)
from .interface import (
    ArtifactCompatibilityError,
    ForecastCallContext,
    ForecastResult,
)
from .model_compatibility import fingerprint_mismatches
from .observations import FORECAST_PATH_FIELDS, FORECAST_ROW_KEYS
from .price_range import (
    FEWEST_BARS,
    bars_for_range,
    expected_moves,
    half_width,
    rest_of_range,
)
from .requests import MAX_FORECAST_HORIZON, ModelCacheLiteral, forecast_ci_alpha
from .series_traits import default_seasonality

if TYPE_CHECKING:
    from .interface import ForecastMethod, TrainedModelHandle


class _AsyncTrainingStarted(Exception):
    """Raised by ``_run_registered_forecast_method`` when an async training
    task is submitted instead of producing a synchronous forecast."""

    def __init__(self, response: Dict[str, Any]) -> None:
        self.response = response
        super().__init__("async training started")


from .forecast_registry import (
    PRETRAINED_METHODS,
    ForecastRegistry,
)
from .forecast_registry import (
    get_available_forecast_methods as _get_available_methods,
)
from .target_builder import (
    build_target_series,
    target_lag,
)
from .training import (
    TrainingSpec,
    bars_until_outdated,
    store_model,
    training_end,
    training_spec,
    training_window,
)

logger = logging.getLogger(__name__)

# Real closing prices, kept if denoising overwrites them. Features skip names like this.
_TRADED_CLOSE = "__traded_close"
_FEATURE_CAPABILITY_ERROR_CODE = "feature_consumption_unsupported"
_FEATURE_ATTESTATION_ERROR_CODE = "feature_consumption_unverified"
_FORECAST_DIMRED_ERROR_CODE = "forecast_dimred_unsupported"


def _forex_forecast_market_status(epoch: Any) -> str:
    try:
        float(epoch)
    except Exception:
        return "unknown"
    return "closed_weekend" if is_standard_weekend_closed_epoch(epoch) else "open"


def _forecast_calendar_gap_rows(
    future_epochs: List[float],
    tf_secs: int,
    fmt_time: Any,
) -> Tuple[List[Dict[str, Any]], int]:
    try:
        step = float(tf_secs)
    except Exception:
        return [], 0
    if step <= 0:
        return [], 0

    gaps: List[Dict[str, Any]] = []
    total_skipped = 0
    for previous_epoch, current_epoch in zip(future_epochs, future_epochs[1:]):
        delta = float(current_epoch) - float(previous_epoch)
        if delta <= step * 1.5:
            continue
        skipped_bars = max(1, int(round(delta / step)) - 1)
        total_skipped += skipped_bars
        holiday = forex_holiday(datetime.fromtimestamp(float(previous_epoch) + step, tz=timezone.utc))
        gaps.append(
            {
                "from": fmt_time(float(previous_epoch) + step),
                "to": fmt_time(float(current_epoch) - step),
                "skipped_bars": skipped_bars,
                "reason": "holiday" if holiday else "weekend",
            }
        )
    return gaps, total_skipped


def feature_capability_error(
    methods: List[str],
    *,
    features: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Reject feature forecasts unless every adapter has audited exog support."""
    if not isinstance(features, dict) or not features:
        return None

    incompatible: List[Dict[str, Any]] = []
    for method_name in methods:
        try:
            adapter = ForecastRegistry.get(str(method_name))
        except Exception:
            historical = False
            future = False
        else:
            historical = bool(
                getattr(adapter, "supports_historical_exog", False)
            )
            future = bool(getattr(adapter, "supports_future_exog", False))
        if not historical or not future:
            incompatible.append(
                {
                    "method": str(method_name),
                    "supports_historical_exog": historical,
                    "supports_future_exog": future,
                }
            )

    if not incompatible:
        return None
    compatible_methods: List[str] = []
    for method_name in _get_available_methods():
        try:
            adapter = ForecastRegistry.get(str(method_name))
        except Exception:
            continue
        if bool(getattr(adapter, "supports_historical_exog", False)) and bool(
            getattr(adapter, "supports_future_exog", False)
        ):
            compatible_methods.append(str(method_name))
    names = ", ".join(row["method"] for row in incompatible)
    return {
        "error": (
            "Feature-bearing forecasts require audited consumption of both "
            "historical and future exogenous inputs; unsupported methods: "
            f"{names}."
        ),
        "error_code": _FEATURE_CAPABILITY_ERROR_CODE,
        "incompatible_methods": incompatible,
        "compatible_methods": sorted(compatible_methods),
        "remediation": (
            "Select a compatible method reported by forecast_list_methods, or "
            "remove --features for a univariate forecast."
        ),
    }


def _forecast_dimred_method_error(
    dimred_method: Optional[str],
) -> Optional[Dict[str, Any]]:
    if str(dimred_method or "").strip().lower() != "tsne":
        return None
    return {
        "error": (
            "dimred method 'tsne' is not supported for forecasting because "
            "t-SNE cannot transform out-of-sample prediction rows; use pca, "
            "svd, umap, or selectkbest"
        ),
        "error_code": _FORECAST_DIMRED_ERROR_CODE,
        "valid_values": {
            "dimred_method": ["pca", "selectkbest", "svd", "umap"]
        },
    }



def _forecast_window(horizon: Any, lookback: Any) -> tuple[int, Optional[int]]:
    return (
        forecast_count("horizon", horizon, maximum=MAX_FORECAST_HORIZON),
        forecast_count("lookback", lookback) if lookback is not None else None,
    )


def _forecast_seasonality(params: Dict[str, Any], timeframe: str) -> int:
    if params.get("seasonality") is None:
        return default_seasonality(timeframe)
    return forecast_count("seasonality", params["seasonality"], minimum=0)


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
# Methods that repeat the last season, even if the history shows no pattern.
_SEASONAL_METHODS = frozenset({"seasonal_naive", "sf_seasonalnaive"})


def _season_to_show(method_l: str, seasonality: int, params: Dict[str, Any]) -> int:
    """The season that the history has to contain several times, or 0.

    One that nobody asked for makes no history longer. If the bars are too few to show it,
    the forecast does without.
    """
    if params.get("seasonality") is not None:
        return seasonality
    given = params.get("season_length")
    lengths = [finite_real(value) for value in (given if isinstance(given, (list, tuple)) else [given])]
    longest = max((int(length) for length in lengths if length is not None), default=0)
    return longest or (seasonality if method_l in _SEASONAL_METHODS else 0)


def _fewest_bars(method_l: str, horizon: int, seasonality: int, params: Dict[str, Any]) -> int:
    """History below which a forecast is marked as unreliable."""
    season = _season_to_show(method_l, seasonality, params)
    if method_l == 'analog':
        window = forecast_count("window_size", params.get("window_size", ANALOG_WINDOW), minimum=5)
        return max(300, int(horizon) + 9 * window)
    if method_l == 'ensemble':
        if ensemble_mode(params) == 'rmse_weighted':
            cv_points, min_train = ensemble_cv_window(params, len(ensemble_members(params)), horizon)
            return max(100, min_train + int(horizon) + cv_points + 2)
        return max(100, int(horizon) + 10)
    if method_l == 'seasonal_naive':
        return max(3 * season, int(horizon) + season + 2)
    if method_l in ('theta', 'fourier_ols'):
        return max(300, int(horizon) + (2 * season if season else 50))
    return max(100, int(horizon) + (2 * season if season else 10))


def _calculate_lookback_bars(method_l: str, horizon: int, lookback: Optional[int],
                             seasonality: int, timeframe: str,
                             params: Optional[Dict[str, Any]] = None) -> int:
    """History that a forecast learns from: the given lookback, or the default."""
    if lookback is not None and lookback > 0:
        return int(lookback)
    params = params or {}
    fewest = _fewest_bars(method_l, horizon, seasonality, params)
    bars, years = _HISTORY_BARS, _HISTORY_YEARS
    if method_l == 'analog':
        bars, years = _ANALOG_BARS, _ANALOG_YEARS
    elif method_l in PRETRAINED_METHODS:
        bars = _PRETRAINED_BARS
    recent = min(bars, int(years * 365.25 * 86400 / TIMEFRAME_SECONDS[timeframe]))
    return max(fewest, recent, _HISTORY_SEASONS * _season_to_show(method_l, seasonality, params))


def default_training_bars(
    method: str, horizon: int, timeframe: str, params: Optional[Dict[str, Any]] = None
) -> int:
    """History that a live forecast fits when no lookback is given."""
    params = params or {}
    return _calculate_lookback_bars(
        str(method).strip().lower(), int(horizon), None,
        _forecast_seasonality(params, timeframe), timeframe, params=params,
    )


def _denoise_history(df: pd.DataFrame, denoise: Any) -> Tuple[str, Optional[Any]]:
    """Smooth the history in place. Returns the column to forecast and the settings used."""
    normalized = _normalize_denoise_spec(denoise, default_when='pre_ti')
    traded = df["close"].copy() if "close" in df.columns else None
    added = apply_denoise(df, normalized) if normalized else []
    if traded is not None and not df["close"].equals(traded):
        df[_TRADED_CLOSE] = traded
    return effective_denoise_base_col(df, normalized, base_col='close', added_columns=added), normalized


def _resolve_history_context(
    *,
    symbol: str,
    timeframe: TimeframeLiteral,
    need: int,
    as_of: Optional[str],
    start: Optional[str],
    end: Optional[str],
    prefetched_df: Optional[pd.DataFrame],
    prefetched_base_col: Optional[str],
    prefetched_denoise_spec: Optional[Any],
    denoise: Optional[DenoiseSpec],
    newest_only: bool = False,
) -> Tuple[pd.DataFrame, str, Optional[Any]]:
    """Return the source DataFrame, active base column, and denoise spec used.

    A range without an end runs to the latest closed bar. ``newest_only`` takes the last
    ``need`` bars of a range instead of all. Of prefetched bars, only the last ``need`` count.
    """
    if prefetched_df is not None:
        df = prefetched_df.iloc[-int(need):].copy()
        dn_spec_used = None
        if prefetched_denoise_spec:
            dn_spec_used = _normalize_denoise_spec(
                prefetched_denoise_spec,
                default_when='pre_ti',
            )
        elif denoise:
            base_col, dn_spec_used = _denoise_history(df, denoise)
            if not prefetched_base_col:
                return df, base_col, dn_spec_used
        if prefetched_base_col:
            base_col = prefetched_base_col
        else:
            base_col = effective_denoise_base_col(
                df, dn_spec_used, base_col='close'
            )
            if base_col == 'close' and 'close_dn' in df.columns:
                base_col = 'close_dn'
        return df, base_col, dn_spec_used

    load = partial(_fetch_history, symbol, timeframe)
    if not start:
        df = load(int(need), as_of, **({"end": end} if end else {}))
    elif newest_only:
        df = load(int(need), start=start, end=end, range_selection="last_n")
    else:
        df = load(int(need), start=start, end=end)
    if len(df) < 3:
        raise ValueError("Not enough closed bars to compute forecast")

    if denoise:
        return (df, *_denoise_history(df, denoise))
    return df, 'close', None


def _bars_before(df: pd.DataFrame, symbol: str, timeframe: str, prefetched_df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Older bars, which only the range is built from, because the method may learn from less than a week."""
    if prefetched_df is not None:
        return prefetched_df.iloc[:len(prefetched_df) - len(df)]
    missing, first = bars_for_range(TIMEFRAME_SECONDS[timeframe]) - len(df), float(df["time"].iloc[0])
    if missing > 0:
        with suppress(NoHistory, RuntimeError):
            older = _fetch_history(symbol, timeframe, missing, end=format_epoch_utc(first))
            return older[older["time"] < first]
    return df.iloc[:0]


def _prepare_target_series_context(
    *,
    df: pd.DataFrame,
    quantity_l: str,
    base_col: str,
    target_spec: Optional[Dict[str, Any]],
) -> Tuple[pd.Series, str, str, Dict[str, Any]]:
    """Prepare the effective base column and target series consumed by forecasters."""
    times = finite_forecast_array(df.get("time"), (len(df),))
    if times is None or np.any(times[1:] <= times[:-1]):
        raise ValueError("Forecast history requires distinct, increasing bar times.")
    if not target_spec:
        for column in dict.fromkeys(("close", base_col)):
            if column not in df:
                continue
            prices = _target_after_warmup(df[column])
            if (prices <= 0).any():
                raise ValueError(f"Forecast history requires positive prices in '{column}'.")
    base_col_initial = base_col
    base_col_prepared = _forecast_preprocessing._prepare_base_data(df, quantity_l, base_col)

    target_info: Dict[str, Any] = {}
    if target_spec:
        y_arr, target_info = build_target_series(df, base_col_initial, target_spec, quantity=quantity_l)
        target_series = pd.Series(y_arr, index=df.index)
        base_col_final = target_info.get('base', base_col_initial)
    else:
        base_col_final = base_col_prepared
        target_series = df[base_col_final]
        if quantity_l == 'return':
            target_info = {'mode': 'return', 'base': base_col_initial, 'transform': 'log_return'}
        else:
            target_info = {'mode': quantity_l, 'base': base_col_final, 'transform': 'none'}

    target_series = _target_after_warmup(target_series, custom_target=base_col_final if target_spec else None)
    return target_series, base_col_initial, base_col_final, target_info


def _target_after_warmup(series: pd.Series, *, custom_target: Optional[str] = None) -> pd.Series:
    """Allow leading indicator/lag warmup, never splice out an interior or final bar."""
    if custom_target and (series.empty or not np.isfinite(series.iloc[-1])):
        raise ValueError(
            f"The latest bar has no finite value for target '{custom_target}'. "
            "Forecasts require observations through the latest completed bar."
        )
    present = np.flatnonzero(series.notna().to_numpy())
    if not present.size:
        raise ValueError(f"Not enough valid data points in column '{series.name}'")
    tail = series.iloc[present[0]:]
    if tail.dtype.kind in "iuf":
        values = tail.to_numpy(dtype=float)
        if np.isfinite(values).all():
            return tail
    else:
        values = finite_forecast_array(tail, (len(tail),))
        if values is not None:
            return pd.Series(values, index=tail.index, name=tail.name)
    if custom_target:
        raise ValueError(f"Target '{custom_target}' has missing or nonfinite observations after warmup.")
    raise ValueError("Forecast target must be finite and continuous through the latest bar.")


def _price_bounds_from_returns(
    returns: np.ndarray, bounds: Tuple[np.ndarray, np.ndarray], prices: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Price range that belongs to the ranges of single returns.

    The errors of the bars are independent, so their squares add up. Adding up the bounds
    themselves would assume the worst case for every bar at once.
    """
    below, above = (np.sqrt(np.cumsum(step**2)) for step in (returns - bounds[0], bounds[1] - returns))
    return prices * np.exp(-below), prices * np.exp(above)


def _traded_closes(df: pd.DataFrame, base_col: str) -> np.ndarray:
    """Real closing prices, also if denoising has replaced the close column."""
    column = next(name for name in (_TRADED_CLOSE, "close", base_col) if name in df.columns)
    return pd.to_numeric(df[column], errors="coerce").to_numpy(dtype=float)


def _warn(metadata: Dict[str, Any], text: str) -> None:
    given = metadata.get("warnings") or []
    metadata["warnings"] = [*(given if isinstance(given, list) else [given]), text]


def _begin_at(price: float, path: Any, *, base: float, returns: bool) -> np.ndarray:
    """Let a path of prices or returns begin at this price. ``base`` is the one that it began at."""
    values = np.asarray(path, dtype=float)
    if not returns:
        return values * (price / base)
    moved = np.zeros(values.shape[-1])
    moved[0] = np.log(price / base)
    return values + moved


def _rest_of_own_range(point: np.ndarray, bounds: np.ndarray, left: float, *, returns: bool) -> np.ndarray:
    """The range of a method that counts from the open of the running bar, as seen from now."""
    if returns:
        return np.column_stack((point[0] + (bounds[:, 0] - point[0]) * np.sqrt(left), bounds[:, 1:]))
    lower, upper = (rest_of_range(np.abs(np.log(bound / point)), left) for bound in bounds)
    return np.array((point * np.exp(-lower), point * np.exp(upper)))


def _range_from_volatility(
    closes: np.ndarray, times: np.ndarray, prices: np.ndarray, returns: Optional[np.ndarray],
    seconds: int, alpha: float, metadata: Dict[str, Any], left: Optional[float],
) -> Tuple[Optional[Tuple[np.ndarray, np.ndarray]], Optional[Tuple[np.ndarray, np.ndarray]]]:
    """Range of the forecast and of its prices, or two times None and the reason in ``metadata``.

    If the last bar still runs, its close is the present price, and ``left`` the share of its time that is to come.
    """
    known = np.isfinite(closes)
    closes, times = closes[known], times[known]
    reason = metadata.pop("ci_unavailable_reason", None)
    if reason:
        _warn(metadata, f"{reason} Recent volatility is used instead.")
    if len(closes) < FEWEST_BARS or np.ptp(closes) == 0:
        metadata["ci_unavailable_reason"] = (
            f"A range needs at least {FEWEST_BARS} bars of history; there are {len(closes)}."
            if len(closes) < FEWEST_BARS else
            f"The price did not move in the last {len(closes)} bars, so its usual moves are unknown."
        )
        return None, None
    until, single, warning = expected_moves(closes, times, len(prices), seconds, left=left)
    if warning:
        _warn(metadata, warning)
    if seconds < 86_400 and full_week(times, times[-1] + 1) is None:
        _warn(metadata, "With less than a week of history, the range ignores the time of day.")
    half = half_width(until, np.log(prices / closes[-1]), alpha)
    price_bounds = prices * np.exp(-half), prices * np.exp(half)
    if returns is None:
        return price_bounds, price_bounds
    half = half_width(single, np.diff(np.log(prices), prepend=np.log(closes[-1])), alpha)
    return (returns - half, returns + half), price_bounds


def _has_own_range(method: str, params: Dict[str, Any], *, smoothed: bool = False) -> bool:
    check = getattr(ForecastRegistry.get(method), "has_own_range", None)
    return bool(check and check(params, smoothed=smoothed))


def _add_indicator_features(
    df: pd.DataFrame, features: Optional[Dict[str, Any]], exog_used: Optional[np.ndarray]
) -> List[str]:
    """Add requested indicators to the bars, unless the caller supplies finished features."""
    if exog_used is not None or not features:
        return []
    try:
        return _forecast_preprocessing.add_indicator_features(df, features, parse_kv_or_json=_parse_kv_or_json)
    except ValueError as exc:
        raise ValueError(f"Requested features could not be prepared: {exc}") from exc


def _prepare_feature_context(
    *,
    df: pd.DataFrame,
    features: Optional[Dict[str, Any]],
    indicator_columns: List[str],
    exog_used: Optional[np.ndarray],
    exog_future: Optional[np.ndarray],
    tf_secs: int,
    horizon: int,
    target_series: pd.Series,
    dimred_method: Optional[str],
    dimred_params: Optional[Dict[str, Any]],
    timeframe: str = "",
    symbol: Optional[str] = None,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Dict[str, Any]]:
    """Prepare training and future exogenous features if requested."""
    X = exog_used
    future_exog = exog_future
    feat_info: Dict[str, Any] = {}
    if X is None and features:
        future_times = next_times_from_last(
            float(df['time'].iloc[-1]),
            int(tf_secs),
            int(horizon),
            skip_weekends=not trades_on_weekends(symbol, df.get("time")),
            timeframe=timeframe,
            symbol=symbol,
            observed_times=df.get("time"),
        )
        try:
            X, built_future_exog, feat_info = _forecast_preprocessing.prepare_features(
                df,
                features,
                future_times,
                horizon,
                training_index=target_series.index,
                dimred_method=dimred_method,
                dimred_params=dimred_params,
                indicator_columns=indicator_columns,
                parse_kv_or_json=_parse_kv_or_json,
                reducer_factory=_forecast_preprocessing._create_dimred_reducer,
            )
        except UnknownFeatureColumnError as exc:
            X, built_future_exog, feat_info = None, None, {
                "error": str(exc),
                "error_code": exc.error_code,
                **exc.details(),
            }
        except Exception as exc:
            logger.warning("Feature preparation failed: %s", exc)
            X, built_future_exog, feat_info = None, None, {'error': f"feature_build_error: {str(exc)}"}
        if future_exog is None:
            future_exog = built_future_exog
    return X, future_exog, feat_info


def build_training_spec(
    symbol: str,
    timeframe: TimeframeLiteral = "H1",
    method: ForecastMethodLiteral = DEFAULT_FORECAST_METHOD,
    horizon: int = 12,
    lookback: Optional[int] = None,
    as_of: Optional[str] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
    params: Optional[Dict[str, Any]] = None,
    quantity: Literal["price", "return", "volatility"] = "price",
    denoise: Optional[DenoiseSpec] = None,
    features: Optional[Dict[str, Any]] = None,
    dimred_method: Optional[str] = None,
    dimred_params: Optional[Dict[str, Any]] = None,
    target_spec: Optional[Dict[str, Any]] = None,
    exog_used: Optional[np.ndarray] = None,
    exog_future: Optional[np.ndarray] = None,
    prefetched_df: Optional[pd.DataFrame] = None,
    prefetched_base_col: Optional[str] = None,
    prefetched_denoise_spec: Optional[Any] = None,
) -> TrainingSpec:
    """Load and prepare what a method learns from, in the same way as a forecast does."""
    horizon, lookback = _forecast_window(horizon, lookback)
    target_lag(target_spec)
    method_l = str(method).lower().strip()
    quantity_l = str(quantity).lower().strip()
    if timeframe not in TIMEFRAME_MAP:
        raise ValueError(invalid_timeframe_error(timeframe, TIMEFRAME_MAP))
    tf_secs = TIMEFRAME_SECONDS.get(timeframe)
    if not tf_secs:
        raise ValueError(unsupported_timeframe_seconds_error(timeframe))
    symbol, _ = resolve_forecast_symbol(symbol)
    available_methods = _get_available_methods()
    if method_l not in available_methods:
        resolution_error = forecast_method_resolution_error(method)
        if resolution_error is not None:
            raise ValueError(resolution_error["error"])
        raise ValueError(format_invalid_method_error(method, list(available_methods)))
    if quantity_l == "volatility" or method_l.startswith("vol_"):
        raise ValueError("Use forecast_volatility for volatility models")

    dimred_error = _forecast_dimred_method_error(dimred_method)
    if dimred_error is not None:
        raise ValueError(str(dimred_error["error"]))
    if feature_error := feature_capability_error([method_l], features=features):
        raise ValueError(str(feature_error["error"]))

    p = _parse_kv_or_json(params)
    seasonality = _forecast_seasonality(p, timeframe)
    need = _calculate_lookback_bars(method_l, int(horizon), lookback, seasonality, timeframe, params=p)
    df, base_col, denoise_used = _resolve_history_context(
        symbol=symbol,
        timeframe=timeframe,
        need=need,
        as_of=as_of,
        start=start,
        end=end,
        prefetched_df=prefetched_df,
        prefetched_base_col=prefetched_base_col,
        prefetched_denoise_spec=prefetched_denoise_spec,
        denoise=denoise,
        newest_only=lookback is not None,
    )
    if p.get("seasonality") is None and "time" in df.columns:
        seasonality = default_seasonality(timeframe, df["time"])
    indicator_columns = _add_indicator_features(df, features, exog_used)
    target_series, _, base_col, _ = _prepare_target_series_context(
        df=df,
        quantity_l=quantity_l,
        base_col=base_col,
        target_spec=target_spec,
    )
    if len(target_series) < 3:
        raise ValueError(f"Not enough valid data points in column '{base_col}'")
    X, _, feature_info = _prepare_feature_context(
        df=df,
        features=features,
        indicator_columns=indicator_columns,
        exog_used=exog_used,
        exog_future=exog_future,
        tf_secs=int(tf_secs),
        horizon=int(horizon),
        target_series=target_series,
        timeframe=timeframe,
        dimred_method=dimred_method,
        dimred_params=dimred_params,
        symbol=symbol,
    )
    if features and feature_info.get("error"):
        raise ValueError(
            "Requested features could not be prepared: "
            f"{feature_info['error']}"
        )
    return training_spec(
        ForecastRegistry.get(method_l),
        method=method_l,
        symbol=symbol,
        timeframe=str(timeframe),
        horizon=int(horizon),
        seasonality=int(seasonality),
        params=p,
        quantity=quantity_l,
        series=target_series,
        exog=X,
        window=training_window(lookback, as_of, start, end),
        lookback_bars=need,
        df=df,
        base_col=base_col,
        denoise=denoise_used,
        features=features,
        target_spec=target_spec,
        dimred_method=dimred_method,
        dimred_params=dimred_params,
    )


def _build_engine_diagnostics(
    *,
    df: pd.DataFrame,
    need: int,
    method_minimum_history_bars: int,
    lookback: Optional[int],
    seasonality: int,
    quantity_l: str,
    base_col: str,
    target_series: pd.Series,
) -> Dict[str, Any]:
    history_start_epoch: Optional[float]
    history_end_epoch: Optional[float]
    try:
        history_start_epoch = float(df['time'].iloc[0])
    except Exception:
        history_start_epoch = None
    try:
        history_end_epoch = float(df['time'].iloc[-1])
    except Exception:
        history_end_epoch = None

    fmt_time = _format_time_minimal_local if _use_client_tz() else _format_time_minimal
    diagnostics: Dict[str, Any] = {
        "lookback_bars_requested": int(lookback) if lookback is not None else None,
        "history_fetch_bars_requested": int(need),
        "minimum_history_bars_requested": int(method_minimum_history_bars),
        "history_bars_received": int(len(df)),
        "history_bars_used": int(len(df)),
        "target_points_used": int(len(target_series)),
        "seasonality_used": int(seasonality),
        "quantity": quantity_l,
        "base_col_used": str(base_col),
    }
    if history_start_epoch is not None:
        diagnostics["history_start_epoch"] = history_start_epoch
        diagnostics["history_start_time"] = fmt_time(history_start_epoch)
    if history_end_epoch is not None:
        diagnostics["history_end_epoch"] = history_end_epoch
        diagnostics["history_end_time"] = fmt_time(history_end_epoch)
    history_quality = df.attrs.get("history_quality")
    if isinstance(history_quality, dict):
        diagnostics["history_quality"] = dict(history_quality)
    return diagnostics


def _forecast_history_sample_quality(
    *,
    method: str,
    horizon: int,
    history_bars: int,
    lookback_requested: Optional[int] = None,
    method_minimum_history_bars: Optional[int] = None,
) -> Dict[str, Any]:
    horizon_recommended = max(30, 3 * max(1, int(horizon)))
    method_minimum = (
        max(1, int(method_minimum_history_bars))
        if method_minimum_history_bars is not None
        else None
    )
    recommended = max(horizon_recommended, method_minimum or 0)
    bars = max(0, int(history_bars))
    horizon_recommended_ok = bars >= horizon_recommended
    method_minimum_ok = method_minimum is None or bars >= method_minimum
    recommended_ok = bars >= recommended
    requested = (
        max(1, int(lookback_requested))
        if lookback_requested is not None
        else None
    )
    lookback_satisfied = requested is None or bars >= requested
    sample_ok = recommended_ok and lookback_satisfied
    out: Dict[str, Any] = {
        "history_sample_ok": sample_ok,
        "forecast_reliability": "adequate" if sample_ok else "low",
        "recommended_history_bars": recommended,
    }
    if method_minimum is not None:
        out["history_recommendation_basis"] = (
            "method_minimum"
            if method_minimum >= horizon_recommended
            else "horizon_sample_rule"
        )
        out["method_minimum_history_bars"] = method_minimum
        out["method_history_satisfied"] = method_minimum_ok
        out["method_history_shortfall_bars"] = max(0, method_minimum - bars)
    if requested is not None:
        out["lookback_satisfied"] = lookback_satisfied
        out["lookback_shortfall_bars"] = max(0, requested - bars)
    if not recommended_ok:
        out["history_shortfall_bars"] = recommended - bars
    if not sample_ok:
        if not method_minimum_ok and not lookback_satisfied:
            reason = "below_method_minimum_and_requested_lookback"
        elif not method_minimum_ok:
            reason = "below_method_minimum_history"
        elif not horizon_recommended_ok and not lookback_satisfied:
            reason = "below_recommended_history_and_requested_lookback"
        elif not horizon_recommended_ok:
            reason = "below_recommended_history"
        else:
            reason = "requested_lookback_shortfall"
        out["forecast_reliability_reason"] = reason
        warning_parts: List[str] = []
        issues: List[Dict[str, Any]] = []
        if not method_minimum_ok and method_minimum is not None:
            issues.append(
                {
                    "code": "history_below_method_minimum",
                    "method": method,
                    "required_bars": method_minimum,
                    "received_bars": bars,
                    "shortfall_bars": method_minimum - bars,
                }
            )
            warning_parts.append(
                f"Low-history forecast: method '{method}' used {bars} bars; its "
                f"minimum history is {method_minimum} bars "
                f"({method_minimum - bars} bars short)."
            )
        elif not horizon_recommended_ok:
            warning_parts.append(
                f"Low-history forecast: method '{method}' used {bars} bars; at least "
                f"{horizon_recommended} are recommended for horizon {int(horizon)}."
            )
        if requested is not None and not lookback_satisfied:
            issues.append(
                {
                    "code": "requested_lookback_shortfall",
                    "required_bars": requested,
                    "received_bars": bars,
                    "shortfall_bars": requested - bars,
                }
            )
            warning_parts.append(
                f"Requested lookback was not satisfied: {bars} of {requested} bars "
                f"were available ({requested - bars} bars short)."
            )
        if issues:
            out["history_sample_issues"] = issues
        warning_parts.append(
            "Treat the result as exploratory and validate it with "
            "forecast_backtest_run."
        )
        out["warning"] = " ".join(warning_parts)
    return out


# Even for the same bars, so a later forecast would give the model other features than it has learned from.
_UMAP = "UMAP reduces the features differently every time"


class _ModelUnusable(Exception):
    """Why a stored model cannot serve a forecast, in words for the user."""


def _lookback_of_model(model_id: str) -> Optional[int]:
    """The lookback that a stored model was trained with, if one was given."""
    from .model_store import model_store

    with suppress(OSError):  # reported when the model is needed
        if handle := model_store.get(model_id):
            return (handle.metadata.get("training_window") or {}).get("lookback")
    return None


def _find_stored_model(spec: TrainingSpec, model_id: Optional[str]) -> "TrainedModelHandle":
    """The stored model that a request names, or else the one that fits its settings."""
    from .model_store import model_store, store_problem

    if model_id and model_id.rpartition("/")[0] != spec.model_id.rpartition("/")[0]:
        raise _ModelUnusable(f"The model ID '{model_id}' does not belong to {spec.method} on {spec.data_scope}.")
    try:
        handle = model_store.get(model_id or spec.model_id, include_expired=True)
    except OSError as exc:
        raise _ModelUnusable(f"The model store cannot be read: {store_problem(exc)}.") from exc
    if handle is not None and not model_store.has_expired(handle):
        if handle.params_hash != spec.params_hash:
            # Models of older versions have another identity, too, and then no change of the settings helps.
            problem = ForecastRegistry.get(spec.method).artifact_problem(model_store.model_path(handle))
            if problem:
                raise _ModelUnusable(problem)
        return handle
    wanted = f"stored model '{model_id}'" if model_id else (
        f"stored model of {spec.method} for {spec.data_scope} with these settings"
    )
    if handle is None:
        raise _ModelUnusable(f"There is no {wanted}.")
    raise _ModelUnusable(
        f"The {wanted} has expired. It was last used on {format_epoch_utc(handle.last_used)}, "
        f"and models are kept for {model_store.ttl_seconds / 86400:g} days without use."
    )


def _forecast_with_stored_model(
    forecaster: "ForecastMethod",
    spec: TrainingSpec,
    handle: "TrainedModelHandle",
    times: pd.Series,
    predict: Callable[[Any], ForecastResult],
    *,
    goes_on: bool,
) -> Tuple[ForecastResult, int]:
    """Forecast with a stored model. Also returns how many bars it has not seen.

    ``goes_on`` says whether the method can continue a model with newer bars.
    """
    from .model_store import model_store

    learned = float(handle.metadata["training_context"]["training_end_epoch"])
    newest = float(times.iloc[-1])
    closed_at = format_epoch_utc(bar_close_epoch(newest, spec.timeframe))
    new_bars, limit = int((times > learned).sum()), bars_until_outdated(spec.seasonality)
    problem = f"The stored model learned from bars up to {training_end(handle)}"
    if learned > newest:
        raise _ModelUnusable(f"{problem}, but the last bar for this forecast closed at {closed_at}.")
    if new_bars and not goes_on:
        raise _ModelUnusable(
            f"{problem}, and {spec.method} cannot continue it with newer bars. The last one closed at {closed_at}."
        )
    if new_bars > limit or new_bars == len(times):
        raise _ModelUnusable(f"{problem}. The last bar closed at {closed_at}, and more than {limit} new bars are too many.")
    try:
        result = predict(forecaster.deserialize_artifact(model_store.load_bytes(handle.model_id)))
    except Exception as exc:
        logger.warning("Stored model %s cannot be used: %s", handle.model_id, exc)
        if isinstance(exc, ArtifactCompatibilityError):
            raise _ModelUnusable(str(exc)) from exc
        raise _ModelUnusable(f"The forecast with the stored model failed: {type(exc).__name__}: {exc}") from exc
    model_store.mark_used(handle.model_id)
    return result, new_bars


def _submit_async_training(
    spec: TrainingSpec, answer: Callable[["TrainedModelHandle"], Dict[str, Any]]
) -> Dict[str, Any]:
    """Train in the background. ``answer`` makes the forecast for the same bars when the model is there."""
    from .task_manager import get_task_manager

    manager = get_task_manager()
    task_id, is_new = manager.submit(spec, answer)
    return {
        "success": True,
        "status": manager.get_status(task_id).status,
        "task_id": task_id,
        "method": spec.method,
        "data_scope": spec.data_scope,
        "next_step": (
            f"forecast_task_wait(task_id='{task_id}') returns the forecast as soon as the model is trained."
            if is_new else
            "This model is being trained already, for an earlier request. Call forecast_generate again when "
            f"forecast_task_wait(task_id='{task_id}') says that the training has finished."
        ),
    }


def _run_registered_forecast_method(
    *,
    method_l: str,
    method: ForecastMethodLiteral,
    df: pd.DataFrame,
    target_series: pd.Series,
    horizon: int,
    seasonality: int,
    params: Dict[str, Any],
    ci_alpha: Optional[float],
    as_of: Optional[str],
    lookback_bars: int,
    window: Optional[Dict[str, Any]] = None,
    quantity_l: str,
    symbol: str,
    timeframe: TimeframeLiteral,
    base_col: str,
    denoise_spec_used: Optional[Any],
    X: Optional[np.ndarray],
    future_exog: Optional[np.ndarray],
    features: Optional[Dict[str, Any]] = None,
    feature_info: Optional[Dict[str, Any]] = None,
    target_spec: Optional[Dict[str, Any]] = None,
    dimred_method: Optional[str] = None,
    dimred_params: Optional[Dict[str, Any]] = None,
    async_mode: bool = False,
    model_id: Optional[str] = None,
    model_cache: ModelCacheLiteral = "use_existing",
    complete: Callable[..., Dict[str, Any]] = dict,
) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
    """Forecast with a method. In the background, ``complete`` turns the forecast into the answer of the job."""
    forecaster = ForecastRegistry.get(method_l)
    method_params = dict(params)
    declared_params = getattr(forecaster, "PARAMS", ())
    accepts_ci_param = any(
        isinstance(spec, dict) and spec.get("name") == "ci_alpha"
        for spec in declared_params
    )
    if ci_alpha is not None and accepts_ci_param and 'ci_alpha' not in method_params:
        method_params['ci_alpha'] = ci_alpha
    requested_model_id = str(model_id or "").strip()
    if model_cache not in get_args(ModelCacheLiteral):
        raise ValueError(f"model_cache must be one of: {', '.join(get_args(ModelCacheLiteral))}")
    if model_cache == "ephemeral" and requested_model_id:
        raise ValueError("model_id cannot be used with model_cache='ephemeral'")
    if async_mode and model_cache not in ("use_existing", "reuse"):
        raise ValueError("async_mode stores the model that it trains, so model_cache must be use_existing or reuse")
    supports_training = bool(getattr(forecaster, 'supports_training', False))
    if async_mode and not supports_training:
        raise ValueError(
            f"async_mode is not supported for non-trainable method '{method_l}'. "
            "Omit async_mode or select a trainable method."
        )
    if requested_model_id and not supports_training:
        raise ValueError(
            f"model_id '{requested_model_id}' was provided, but method "
            f"'{method_l}' does not support stored model prediction. "
            "Use forecast_models_list to inspect stored trainable models, or omit model_id."
        )

    call_kwargs: Dict[str, Any] = {
        'ci_alpha': ci_alpha,
        'as_of': as_of,
        'quantity': quantity_l,
        'timeframe': timeframe,
    }
    if X is not None:
        call_kwargs['exog_used'] = X
    call_context = ForecastCallContext(
        method=method_l,
        symbol=symbol,
        timeframe=str(timeframe),
        quantity=quantity_l,
        horizon=int(horizon),
        seasonality=int(seasonality),
        base_col=str(base_col),
        ci_alpha=ci_alpha,
        as_of=as_of,
        denoise_spec_used=denoise_spec_used,
        history_df=df,
        target_series=target_series,
        exog_used=X,
        future_exog=future_exog,
        features=dict(features) if isinstance(features, dict) else None,
        feature_info=dict(feature_info) if isinstance(feature_info, dict) else None,
    )
    prepare_call = getattr(forecaster, "prepare_forecast_call", None)
    if callable(prepare_call):
        method_params, call_kwargs = prepare_call(
            method_params,
            call_kwargs,
            call_context,
        )

    # --- Model store fast path ---
    if supports_training:
        spec = training_spec(
            forecaster,
            method=method_l,
            symbol=symbol,
            timeframe=str(timeframe),
            horizon=horizon,
            seasonality=seasonality,
            params=method_params,
            quantity=quantity_l,
            series=target_series,
            exog=X,
            window=window or training_window(as_of=as_of),
            lookback_bars=lookback_bars,
            df=df,
            base_col=base_col,
            denoise=denoise_spec_used,
            features=features,
            target_spec=target_spec,
            dimred_method=dimred_method,
            dimred_params=dimred_params,
        )
        goes_on = spec.window["mode"] == "latest" and forecaster.supports_live_model_update
        storable = (feature_info or {}).get("dimred_method") != "umap"

        def predict(model: Any) -> ForecastResult:
            return forecaster.predict_with_model(
                model, target_series, horizon, seasonality, method_params, exog_future=future_exog, **call_kwargs
            )

        def answer(res: ForecastResult, model: Optional["TrainedModelHandle"] = None, new_bars: Optional[int] = None):
            metadata = {**(res.metadata or {}), "params_used": res.params_used}
            if model_cache == "reuse" and not storable:
                _warn(metadata, f"The model could not be stored: {_UMAP}.")
            if model is not None:
                training = "background_training" if async_mode else "synchronous_training"
                metadata["model_info"] = {
                    "model_id": model.model_id,
                    "source": training if new_bars is None else "model_store",
                    "reuse_policy": "live_latest_artifact" if goes_on else "exact_training_anchor",
                    "trained_at": format_epoch_utc(model.created_at),
                    "training_end": training_end(model),
                    "training_bars": model.metadata["training_context"]["target_points"],
                    "model_staleness_bars": new_bars or 0,
                }
            return res.forecast, res.ci_values, metadata

        if model_cache != "ephemeral":
            try:
                if not storable:
                    raise _ModelUnusable(f"No stored model can be used: {_UMAP}.")
                stored = _find_stored_model(spec, requested_model_id)
                if stored.params_hash != spec.params_hash:
                    differences = fingerprint_mismatches(
                        stored.metadata.get("compatibility_fingerprint"), spec.fingerprint
                    )
                    raise StoredModelError(
                        f"The stored model '{requested_model_id}' was trained with other settings: "
                        f"{', '.join(differences)}.",
                        code="forecast_model_incompatible",
                        details={"model_id": requested_model_id, "mismatches": differences},
                        remediation=(
                            "Use the settings of the model, as in the reuse_request of forecast_models_list with "
                            "detail=full, or leave out model_id to train a model for yours."
                        ),
                    )
                res, new_bars = _forecast_with_stored_model(
                    forecaster, spec, stored, df["time"], predict, goes_on=goes_on,
                )
                return answer(res, stored, new_bars)
            except _ModelUnusable as exc:
                if requested_model_id:
                    raise StoredModelError(
                        str(exc), remediation="Leave out model_id to train a new model for this forecast."
                    ) from exc
                if model_cache == "require_existing":
                    raise StoredModelError(
                        str(exc), remediation="Train a model with forecast_train, or leave out model_cache=require_existing."
                    ) from exc
                logger.debug("%s", exc)

        if async_mode:
            def answer_of_job(model: "TrainedModelHandle") -> Dict[str, Any]:
                from .model_store import model_store

                res = predict(forecaster.deserialize_artifact(model_store.load_bytes(model.model_id)))
                if storable:
                    return complete(*answer(res, model))
                model_store.delete(model.model_id)
                return complete(*answer(res))

            raise _AsyncTrainingStarted(_submit_async_training(spec, answer_of_job))

        trained = forecaster.train(
            target_series, horizon, seasonality, spec.params, exog=X, timeframe=str(timeframe),
        )
        res = predict(forecaster.deserialize_artifact(trained.artifact_bytes))
        res.metadata = {**(trained.metadata or {}), **(res.metadata or {})}
        stored = None
        if model_cache == "reuse" and storable:
            from .model_store import model_store, store_problem

            try:
                stored = store_model(model_store, spec, trained)
            except OSError as exc:
                logger.warning("Model %s could not be stored: %s", spec.model_id, exc)
                _warn(res.metadata, f"The model could not be stored: {store_problem(exc)}.")
        return answer(res, stored)

    res = forecaster.forecast(
        target_series,
        horizon,
        seasonality,
        method_params,
        exog_future=future_exog,
        **call_kwargs,
    )
    metadata = res.metadata or {}
    metadata['params_used'] = res.params_used
    return res.forecast, res.ci_values, metadata


def _merge_engine_diagnostics(metadata: Dict[str, Any], diagnostics: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(metadata, dict):
        metadata = {}
    existing_diagnostics = metadata.get("diagnostics")
    if not isinstance(existing_diagnostics, dict):
        existing_diagnostics = {}
    # Only the engine knows the actual target rows and the prepared feature set.
    merged = {**existing_diagnostics, **diagnostics}
    if "feature_preparation" not in diagnostics:
        merged.pop("feature_preparation", None)
    return {**metadata, "diagnostics": merged}


def _last_price_freshness_fields(
    *,
    last_epoch: float,
    tf_secs: int,
    now_epoch: Optional[float] = None,
    symbol: Optional[str] = None,
) -> Dict[str, Any]:
    timeframe = next(
        (
            name
            for name, seconds in TIMEFRAME_SECONDS.items()
            if int(seconds) == int(tf_secs)
        ),
        None,
    )
    if timeframe is None:
        return {}
    freshness = completed_bar_freshness_fields(
        symbol,
        timeframe,
        last_epoch,
        now_epoch=now_epoch,
        item="forecast anchor",
        tolerance_bars=SANITY_BARS_TOLERANCE,
    )
    if not freshness:
        return {}
    rounded_age = int(freshness["data_age_seconds"])
    out: Dict[str, Any] = {
        "last_price_age_seconds": rounded_age,
        "last_price_stale": bool(freshness["data_stale"]),
        "freshness_basis": freshness["freshness_basis"],
        "freshness_age_metric": freshness["freshness_age_metric"],
        "last_observation_close_epoch": freshness["data_as_of_epoch"],
        "stale_after_seconds": freshness["stale_after_seconds"],
    }
    age_text = format_age_seconds(rounded_age)
    if age_text:
        out["last_price_age"] = age_text
    for key in (
        "market_status",
        "market_status_reason",
        "market_status_source",
        "note",
        "freshness_policy_relaxed",
        "assumed_closure_start",
        "assumed_closure_end",
        "assumed_closure_seconds",
        "history_policy_ok",
        "stale_warning",
    ):
        if key in freshness:
            out[key] = freshness[key]
    return out


def _forecast_direction_threshold_from_history(
    price_anchors: Any,
    horizon: int,
) -> Tuple[float, str]:
    minimum_pct = 0.05
    anchor_values = np.asarray(price_anchors, dtype=float)
    if anchor_values.size <= 1:
        return minimum_pct, "minimum_effect_size_0.05_pct"
    previous_values = anchor_values[:-1]
    valid_returns = np.isfinite(previous_values) & (previous_values != 0.0)
    if not np.any(valid_returns):
        return minimum_pct, "minimum_effect_size_0.05_pct"
    absolute_returns_pct = np.abs(
        (anchor_values[1:][valid_returns] - previous_values[valid_returns])
        / previous_values[valid_returns]
        * 100.0
    )
    median_bar_move_pct = float(np.median(absolute_returns_pct))
    horizon_noise_pct = median_bar_move_pct * float(
        np.sqrt(max(1, int(horizon)))
    )
    return (
        max(minimum_pct, horizon_noise_pct),
        "max(0.05_pct,median_abs_bar_return_pct*sqrt(horizon))",
    )


def _forecast_target_bar_states(
    future_epochs: List[float],
    tf_secs: int,
    *,
    now_epoch: Optional[float] = None,
) -> List[str]:
    current_epoch = (
        broker_now_epoch()
        if now_epoch is None
        else float(now_epoch)
    )
    step_seconds = max(1, int(tf_secs))
    states: List[str] = []
    for value in future_epochs:
        bar_open = float(value)
        if current_epoch < bar_open:
            states.append("future")
        elif current_epoch < bar_open + step_seconds:
            states.append("forming")
        else:
            states.append("closed")
    return states


def _forecast_bar_state_reference_epoch(
    as_of: Optional[str],
    *,
    timeframe: Optional[str] = None,
    historical_cutoff_epoch: Optional[float] = None,
) -> float:
    if as_of:
        parsed = _parse_as_of_bound(as_of, timeframe=timeframe)
        if parsed is not None:
            if parsed.tzinfo is None or parsed.utcoffset() is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            else:
                parsed = parsed.astimezone(timezone.utc)
            return float(parsed.timestamp())
    if historical_cutoff_epoch is not None:
        return float(historical_cutoff_epoch)
    return broker_now_epoch()


def _forecast_session_projection_metadata(
    enabled: bool,
    *,
    horizon: int,
    tf_secs: int,
    calendar_treatment: str = "",
) -> Dict[str, Any]:
    if not enabled:
        return {}
    if calendar_treatment == "broker_observed_weekday_slots_standard_weekend_holidays_unknown":
        return {
            "forecast_nominal_step_seconds": int(tf_secs),
            "horizon_note": (
                f"{horizon} broker-session bars projected from observed weekday slots "
                "and standard 24/5 closures; broker holiday and exceptional closures are unknown."
            ),
        }
    return {
        "forecast_nominal_step_seconds": int(tf_secs),
        "horizon_note": (
            f"{horizon} exchange-session bars forecast; overnight, weekend, "
            "holiday, and shortened-session closures do not count toward the horizon."
        ),
    }


_ENGINE_OUTPUT_KEYS = {
    *FORECAST_ROW_KEYS, "lower", "upper", "digits", "price_precision",
    "ci_status", "ci_available", "ci_alpha", "uncertainty", "forecast_vs_last_price",
    "last_price", "last_price_source", "price_basis", "direction_threshold_pct",
    "direction_threshold_basis", "forecast_market_status", "target", "target_units",
    "target_quantity", "last_target", "timeframe", "symbol", "symbol_requested",
    *(key for primary, field in FORECAST_PATH_FIELDS.values()
      for key in (primary, f"lower_{field}", f"upper_{field}")),
}


def _attach_method_metadata(result: Dict[str, Any], metadata: Dict[str, Any]) -> None:
    """Merge diagnostics without injecting or overriding optional engine observations."""
    ensemble = str(result.get("method", "")).lower() == "ensemble"
    shared = {"params_used", "diagnostics", "model_info", "ci_unavailable_reason"}
    for key, value in metadata.items():
        if key == "warnings":
            for warning in value if isinstance(value, list) else [value]:
                if warning and warning not in result.get("warnings", []):
                    result.setdefault("warnings", []).append(warning)
        elif key not in _ENGINE_OUTPUT_KEYS and key not in result:
            if ensemble and key not in shared:
                result.setdefault("ensemble", {})[key] = value
            else:
                result[key] = value


def _format_forecast_output(
    forecast_values: np.ndarray,
    last_epoch: float,
    tf_secs: int,
    horizon: int,
    base_col: str,
    df: pd.DataFrame,
    ci_alpha: Optional[float],
    ci_values: Optional[np.ndarray],
    method: str,
    quantity: str,
    denoise_used: bool,
    metadata: Optional[Dict[str, Any]] = None,
    digits: Optional[int] = None,
    forecast_return_values: Optional[np.ndarray] = None,
    reconstructed_prices: Optional[np.ndarray] = None,
    reconstructed_price_ci: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    symbol: Optional[str] = None,
    timeframe: Optional[str] = None,
    target_info: Optional[Dict[str, Any]] = None,
    last_target_value: Optional[float] = None,
    now_epoch: Optional[float] = None,
    running_bar: Optional[Tuple[float, float]] = None,
) -> Dict[str, Any]:
    """Format forecast output with proper structure.

    ``running_bar`` holds the opening time and the present price of the first bar, if that has begun.
    """
    # Generate future time indices
    observed_times = df.get("time")
    session_projection = uses_exchange_intraday_projection(
        symbol,
        tf_secs,
        observed_times=observed_times,
    )
    weekend_projection = not trades_on_weekends(symbol, observed_times)
    begun = [] if running_bar is None else [running_bar[0]]
    future_epochs = begun + next_times_from_last(
        begun[0] if begun else last_epoch,
        tf_secs,
        horizon - len(begun),
        skip_weekends=weekend_projection,
        timeframe=timeframe,
        symbol=symbol,
        observed_times=observed_times,
    )
    use_client_tz = _use_client_tz()
    client_tz = _resolve_client_tz() if use_client_tz else None
    fmt_time = _format_time_minimal_local if use_client_tz else _format_time_minimal
    timezone_label = display_timezone_label(
        use_client_tz=use_client_tz,
        client_tz=client_tz,
        fallback="local",
    )
    forecast_times = [fmt_time(float(epoch)) for epoch in future_epochs]
    forecast_bar_states = _forecast_target_bar_states(
        future_epochs,
        tf_secs,
        now_epoch=now_epoch,
    )
    last_bar_open_time = fmt_time(float(last_epoch))
    calendar_timeframe = str(timeframe or "").upper() in CALENDAR_TIMEFRAMES
    if calendar_timeframe or session_projection:
        calendar_gaps, skipped_bars = [], 0
    else:
        calendar_gaps, skipped_bars = _forecast_calendar_gap_rows(
            future_epochs if begun else [float(last_epoch), *future_epochs],
            tf_secs,
            fmt_time,
        )
    closes = _traded_closes(df, base_col)
    finite_price_anchors = closes[np.isfinite(closes)]
    last_price = float(finite_price_anchors[-1]) if finite_price_anchors.size else None
    direction_threshold_pct, direction_threshold_basis = (
        _forecast_direction_threshold_from_history(finite_price_anchors, horizon)
    )

    # Build base result
    forecast_start_epoch = float(future_epochs[0]) if future_epochs else None
    forecast_start_gap_bars = (
        1.0
        if (
            calendar_timeframe or session_projection or weekend_projection
        ) and forecast_start_epoch is not None
        else float(forecast_start_epoch - float(last_epoch)) / float(tf_secs)
        if forecast_start_epoch is not None and tf_secs
        else None
    )
    current_epoch = (
        broker_now_epoch()
        if now_epoch is None
        else float(now_epoch)
    )
    observation_close_epoch = (
        bar_close_epoch(float(last_epoch), timeframe)
        if timeframe
        else float(last_epoch) + float(tf_secs)
    )
    last_observation_time = fmt_time(float(observation_close_epoch))
    result: Dict[str, Any] = {
        "success": True,
        "method": method,
        "horizon": horizon,
        "base_col": base_col,
        "last_observation_epoch": float(observation_close_epoch),
        "last_bar_open_epoch": float(last_epoch),
        "last_bar_open": last_bar_open_time,
        "last_observation_time": last_observation_time,
        "data_as_of": last_observation_time,
        "bar_timestamp_basis": "mt5_bar_open",
        "last_bar_complete": observation_close_epoch <= current_epoch,
        "timezone": timezone_label,
        "forecast_from": {
            "time": fmt_time(current_epoch) if begun else last_observation_time,
            "anchor": "current_price" if begun else "last_completed_bar_close",
        },
        "forecast_start_epoch": forecast_start_epoch,
        "forecast_start_time": forecast_times[0] if forecast_times else None,
        "forecast_start_gap_bars": forecast_start_gap_bars,
        "forecast_start_gap_note": (
            "Bars from the last closed observation to the first forecast; "
            "1.0 means the next timeframe bar."
        ),
        "forecast_anchor": "next_timeframe_bar_after_last_observation",
        "forecast_step_seconds": (
            None if calendar_timeframe or session_projection else int(tf_secs)
        ),
        "forecast_epoch": future_epochs,
        "forecast_time": forecast_times,
        "forecast_bar_states": forecast_bar_states,
        "horizon_includes_forming_bar": "forming" in forecast_bar_states,
        "forecast_time_semantics": "target_bar_open_time",
        "forecast_value_semantics": (
            "target_bar_log_return_and_reconstructed_close"
            if quantity == "return"
            else "target_bar_close"
            if quantity == "price"
            else "target_bar_value"
        ),
        "last_price": last_price,
        "current_price": running_bar[1] if running_bar else None,
        "last_price_source": "candle_close" if last_price is not None else None,
        "price_basis": (
            symbol_candle_price_basis_for(symbol) if last_price is not None else None
        ),
        "direction_threshold_pct": float(direction_threshold_pct),
        "direction_threshold_basis": direction_threshold_basis,
        "calendar_treatment": describe_forecast_calendar_treatment(
            symbol,
            tf_secs,
            calendar_timeframe=calendar_timeframe,
            observed_times=observed_times,
        ),
    }
    result.update(
        _forecast_session_projection_metadata(
            session_projection,
            horizon=horizon,
            tf_secs=tf_secs,
            calendar_treatment=result["calendar_treatment"],
        )
    )
    if calendar_gaps:
        result["forecast_calendar_gaps"] = calendar_gaps
        result["horizon_note"] = (
            f"{horizon} trading bars forecast; {skipped_bars} "
            f"{str(timeframe or '').upper() or 'timeframe'} bars skipped "
            f"({', '.join(dict.fromkeys(gap['reason'] for gap in calendar_gaps))})."
        )

    # Choose which arrays to expose. Custom targets retain their own semantic
    # identity instead of being mislabeled as close prices or returns.
    custom_target = str((target_info or {}).get("mode") or "") == "custom"
    if custom_target:
        quantity = "custom"
        result.pop("last_price", None)
        result.pop("current_price")
        result.pop("last_price_source", None)
        result.pop("price_basis", None)
        result.pop("direction_threshold_pct", None)
        result.pop("direction_threshold_basis", None)
        result["forecast_target"] = [float(v) for v in forecast_values]
        result["target"] = dict(target_info or {})
        result["target_quantity"] = (target_info or {}).get("quantity")
        result["target_units"] = (target_info or {}).get("units")
        result["last_target"] = last_target_value
        result["forecast_value_semantics"] = "target_bar_custom_transformed_value"
    elif quantity == 'return':
        if forecast_return_values is None:
            forecast_return_values = forecast_values
        result["forecast_return"] = [float(v) for v in forecast_return_values]
        if reconstructed_prices is not None:
            result["forecast_price"] = [float(v) for v in reconstructed_prices]
    elif reconstructed_prices is not None:
        result["forecast_price"] = [float(v) for v in reconstructed_prices]
    else:
        result["forecast_price"] = [float(v) for v in forecast_values]
    
    digits = price_digits_optional(digits)
    if digits is not None:
        result["digits"] = digits

    if ci_alpha is not None:
        result["ci_alpha"] = float(ci_alpha)
        result["ci_available"] = ci_values is not None
        result["ci_status"] = "unavailable" if ci_values is None else "available"
        if ci_values is None:
            reason = (metadata or {}).get("ci_unavailable_reason") or (
                f"'{method}' has no range for this target, so this is a point forecast only. "
                "forecast_list_methods with supports_ci=true shows methods that have one."
            )
            result.setdefault("warnings", []).append(str(reason))
        else:
            lower, upper = ([float(v) for v in bound] for bound in ci_values)
            field = "target" if custom_target else "return" if quantity == "return" else "price"
            result[f"lower_{field}"], result[f"upper_{field}"] = lower, upper
            if field != "price":
                # Generic names for simple renderers, which otherwise expect prices.
                result["lower"], result["upper"] = lower, upper
            if field == "return" and reconstructed_price_ci is not None:
                result["lower_price"], result["upper_price"] = (
                    [float(v) for v in bound] for bound in reconstructed_price_ci
                )

    # Add metadata
    result.update({
        "quantity": quantity,
        "denoise_applied": denoise_used,
    })
    
    if metadata:
        _attach_method_metadata(result, metadata)

    if (
        weekend_projection
        and not session_projection
        # Weekly and monthly bars open on days without trading.
        and not calendar_timeframe
        and forecast_times
    ):
        market_status = [_forex_forecast_market_status(epoch) for epoch in future_epochs]
        weekend_count = sum(1 for status in market_status if status == "closed_weekend")
        if weekend_count:
            result["forecast_market_status"] = market_status
            result["open_market_forecast_bars"] = int(len(forecast_times) - weekend_count)
            result["closed_market_forecast_bars"] = weekend_count
            note = (
                f"{weekend_count} of {len(forecast_times)} forecast bars fall within "
                "the standard 24/5 weekend closure; treat those timestamps as "
                "closed-market placeholders."
            )
            warnings = result.get("warnings")
            if not isinstance(warnings, list):
                warnings = [] if warnings in (None, "", [], {}) else [warnings]
            if note not in warnings:
                warnings.append(note)
            result["warnings"] = warnings
            result["market_hours_note"] = note

    return result


def forecast_engine(  # noqa: C901
    symbol: str,
    timeframe: TimeframeLiteral = "H1",
    method: ForecastMethodLiteral = DEFAULT_FORECAST_METHOD,
    horizon: int = 12,
    lookback: Optional[int] = None,
    as_of: Optional[str] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
    params: Optional[Dict[str, Any]] = None,
    ci_alpha: Optional[float] = None,
    quantity: Literal['price','return','volatility'] = 'price',
    denoise: Optional[DenoiseSpec] = None,
    features: Optional[Dict[str, Any]] = None,
    dimred_method: Optional[str] = None,
    dimred_params: Optional[Dict[str, Any]] = None,
    target_spec: Optional[Dict[str, Any]] = None,
    exog_used: Optional[np.ndarray] = None,
    exog_future: Optional[np.ndarray] = None,
    prefetched_df: Optional[pd.DataFrame] = None,
    prefetched_base_col: Optional[str] = None,
    prefetched_denoise_spec: Optional[Any] = None,
    async_mode: bool = False,
    model_id: Optional[str] = None,
    model_cache: ModelCacheLiteral = "use_existing",
    shape_answer: Callable[[Dict[str, Any]], Dict[str, Any]] = dict,
) -> Dict[str, Any]:
    """Core forecast engine implementation.

    This is the main orchestration function that coordinates all forecasting operations.
    With ``async_mode``, the background job keeps the answer after ``shape_answer`` has given it its form.
    """
    try:
        try:
            horizon, lookback = _forecast_window(horizon, lookback)
            target_lag(target_spec)
        except ValueError as exc:
            return {"error": str(exc), "error_code": "invalid_forecast_window"}
        
        # Validation
        if timeframe not in TIMEFRAME_MAP:
            return {"error": invalid_timeframe_error(timeframe, TIMEFRAME_MAP)}
        tf_secs = TIMEFRAME_SECONDS.get(timeframe)
        if not tf_secs:
            return {"error": unsupported_timeframe_seconds_error(timeframe)}

        symbol, symbol_requested = resolve_forecast_symbol(symbol)

        method_l = str(method).lower().strip()
        quantity_l = str(quantity).lower().strip()
        
        # Refresh available methods
        available_methods = _get_available_methods()
        if method_l not in available_methods:
            resolution_error = forecast_method_resolution_error(method)
            if resolution_error is not None:
                return resolution_error
            return {
                "error": format_invalid_method_error(method, list(available_methods)),
                "error_code": "invalid_method",
            }

        # Volatility models have a dedicated endpoint
        if quantity_l == 'volatility' or method_l.startswith('vol_'):
            return {"error": "Use forecast_volatility for volatility models"}

        dimred_error = _forecast_dimred_method_error(dimred_method)
        if dimred_error is not None:
            return dimred_error
        if feature_error := feature_capability_error([method_l], features=features):
            return feature_error

        # Parse method params
        p = _parse_kv_or_json(params)
        try:
            ci_alpha = forecast_ci_alpha(ci_alpha)
            if "ci_alpha" in p:
                if forecast_ci_alpha(p["ci_alpha"]) != ci_alpha:
                    raise ValueError("params.ci_alpha conflicts with ci_alpha; specify ci_alpha only at the top level.")
                p = {key: value for key, value in p.items() if key != "ci_alpha"}
        except ValueError as exc:
            return {"error": str(exc), "error_code": "invalid_ci_alpha"}
        if model_id and lookback is None:
            lookback = _lookback_of_model(model_id)
        try:
            seasonality = _forecast_seasonality(p, timeframe)
            need = _calculate_lookback_bars(method_l, horizon, lookback, seasonality, timeframe, params=p)
        except ValueError as exc:
            return {"error": str(exc), "error_code": "invalid_forecast_window"}

        if method_l == 'seasonal_naive' and (not seasonality or seasonality <= 0):
            return {"error": "seasonal_naive requires a positive 'seasonality' in params or auto period"}

        # Fetch data (or reuse prefetched) and optional denoise
        try:
            df, base_col, dn_spec_used = _resolve_history_context(
                symbol=symbol,
                timeframe=timeframe,
                need=need,
                as_of=as_of,
                start=start,
                end=end,
                prefetched_df=prefetched_df,
                prefetched_base_col=prefetched_base_col,
                prefetched_denoise_spec=prefetched_denoise_spec,
                denoise=denoise,
                newest_only=lookback is not None,
            )
        except ValueError as ex:
            return {"error": str(ex)}
        except Exception as ex:
            return {"error": str(ex)}
        if p.get("seasonality") is None and "time" in df.columns:
            seasonality = default_seasonality(timeframe, df["time"])
        method_minimum_history_bars = _fewest_bars(method_l, horizon, seasonality, p)
        history_warnings = df.attrs.get("warnings")
        if not isinstance(history_warnings, list):
            history_warnings = []
        if async_mode:
            # The tool adds these to its own answer. That of a job comes later, when the problem may be over.
            history_warnings = [*terminal_warnings(), *history_warnings]
        denoise_warnings = consume_denoise_warnings(df)

        try:
            indicator_columns = _add_indicator_features(df, features, exog_used)
        except ValueError as ex:
            return {"error": str(ex), "error_code": "feature_build_error"}
        # Prepare target series, honoring target_spec if provided
        try:
            target_series, _, base_col, target_info = _prepare_target_series_context(
                df=df,
                quantity_l=quantity_l,
                base_col=base_col,
                target_spec=target_spec,
            )
        except Exception as ex:
            if target_spec:
                return {"error": f"Invalid target_spec: {ex}"}
            return {"error": str(ex), "error_code": "invalid_forecast_history"}

        if len(target_series) < 3:
            return {"error": f"Not enough valid data points in column '{base_col}'"}

        # Prepare feature matrices if applicable (only if exog_used not provided).
        X, future_exog, feature_info = _prepare_feature_context(
            df=df,
            features=features,
            indicator_columns=indicator_columns,
            exog_used=exog_used,
            exog_future=exog_future,
            tf_secs=tf_secs,
            horizon=horizon,
            target_series=target_series,
            timeframe=timeframe,
            dimred_method=dimred_method,
            dimred_params=dimred_params,
            symbol=symbol,
        )
        if features and feature_info.get("error"):
            error_code = str(feature_info.get("error_code") or "feature_build_error")
            error_text = str(feature_info.get("error") or "")
            if error_code == "unknown_feature_column":
                payload = {
                    "error": error_text,
                    "error_code": error_code,
                }
            else:
                payload = {
                    "error": (
                        "Requested features could not be prepared: "
                        f"{error_text}"
                    ),
                    "error_code": error_code,
                }
            for key in ("unknown_columns", "available_columns"):
                value = feature_info.get(key)
                if value not in (None, "", [], {}):
                    payload[key] = value
            return payload

        # Get last timestamp and values
        last_epoch = float(df['time'].iloc[-1])
        older = df.iloc[:0] if ci_alpha is None or target_spec else _bars_before(df, symbol, timeframe, prefetched_df)

        # Core run diagnostics to make model context explicit for users.
        engine_diagnostics = _build_engine_diagnostics(
            df=df,
            need=need,
            method_minimum_history_bars=method_minimum_history_bars,
            lookback=lookback,
            seasonality=seasonality,
            quantity_l=quantity_l,
            base_col=base_col,
            target_series=target_series,
        )
        sample_quality = _forecast_history_sample_quality(
            method=method_l,
            horizon=horizon,
            history_bars=len(df),
            lookback_requested=lookback,
            method_minimum_history_bars=method_minimum_history_bars,
        )
        engine_diagnostics.update(
            {
                key: value
                for key, value in sample_quality.items()
                if key != "warning"
            }
        )
        if feature_info:
            engine_diagnostics["feature_preparation"] = feature_info
        broker_time_check_result: Optional[Dict[str, Any]] = None
        broker_time_check_enabled = bool(getattr(mt5_config, "broker_time_check_enabled", False))
        broker_time_check_ttl_seconds = int(getattr(mt5_config, "broker_time_check_ttl_seconds", 60))
        if (
            broker_time_check_enabled
            and prefetched_df is None
            and as_of is None
            and end is None
        ):
            try:
                broker_time_check_result = get_cached_mt5_time_alignment(
                    symbol=symbol,
                    probe_timeframe='M1',
                    ttl_seconds=broker_time_check_ttl_seconds,
                )
            except Exception as exc:
                broker_time_check_result = {
                    "symbol": str(symbol),
                    "probe_timeframe": "M1",
                    "status": "unavailable",
                    "reason": "inspection_failed",
                    "error": str(exc),
                }
            engine_diagnostics["broker_time_check"] = broker_time_check_result

        # Get symbol info for digits
        digits = None
        try:
            s_info = get_symbol_info_cached(symbol)
            if s_info:
                digits = s_info.digits
        except Exception:
            pass

        custom_target = target_info.get("mode") == "custom"
        is_live = prefetched_df is None and as_of is None and end is None
        running_bar = df.attrs.get("running_bar") if is_live and not custom_target else None
        closes, of_returns, left = _traded_closes(df, base_col), quantity_l == "return" and not custom_target, None
        # What the range is built from: bars that the method has not seen, too.
        known = [(older["time"], _traded_closes(older, base_col)), (df["time"], closes)]
        if running_bar is not None:
            opened, present_price = running_bar
            closing = bar_close_epoch(opened, timeframe)
            left = max(0.0, (closing - broker_now_epoch()) / (closing - opened))
            known.append(([opened], [present_price]))
        else:
            present_price = closes[-1]
        # Recent volatility gives better ranges than the models do, but only for prices and returns.
        own_range = custom_target or _has_own_range(method_l, p, smoothed=dn_spec_used is not None)

        def complete(  # noqa: C901
            forecast_values: Any, ci_values: Any, metadata: Dict[str, Any]
        ) -> Dict[str, Any]:
            """Check what the method returned, and make the answer of it."""
            if forecast_values is None:
                return {"error": f"Method '{method}' returned no forecast values"}

            forecast_values = finite_forecast_array(forecast_values, (horizon,))
            if forecast_values is None:
                return {
                    "error": f"Method '{method}' must return exactly {horizon} finite forecast values.",
                    "error_code": "invalid_forecast_path",
                }
            ci_values = forecast_interval_paths(ci_values, forecast_values) if own_range else None
            if target_info.get("quantity") == "volume":
                # Models know nothing about units, but there is no negative volume.
                forecast_values = np.maximum(forecast_values, 0.0)
                ci_values = None if ci_values is None else np.maximum(ci_values, 0.0)
            metadata = _merge_engine_diagnostics(metadata, engine_diagnostics)
            if isinstance(features, dict) and features:
                _, attestation_error = validated_feature_usage(
                    metadata,
                    horizon=horizon,
                )
                if attestation_error is not None:
                    return {
                        "error": (
                            "Feature consumption could not be verified: "
                            f"{attestation_error}."
                        ),
                        "error_code": _FEATURE_ATTESTATION_ERROR_CODE,
                        "method": method_l,
                        "remediation": (
                            "Use a feature-capable method whose runtime adapter emits "
                            "complete feature-consumption diagnostics."
                        ),
                    }

            prices = price_bounds = None
            if not custom_target:
                # Methods learn from closed bars only, and smoothed ones lag behind the price.
                begin = partial(
                    _begin_at, present_price, base=closes[-1] if of_returns else float(target_series.iloc[-1]), returns=of_returns,
                )
                with np.errstate(over="ignore"):
                    forecast_values, ci_values = begin(forecast_values), None if ci_values is None else begin(ci_values)
                    if members := metadata.get("components"):
                        metadata["components"] = {name: begin(path).tolist() for name, path in members.items()}
                    prices = closes[-1] * np.exp(np.cumsum(forecast_values)) if of_returns else forecast_values
                prices = finite_forecast_array(prices, (horizon,))
                if prices is None or np.any(prices <= 0):
                    return {
                        "error": f"Method '{method}' did not return a possible price for every bar.",
                        "error_code": "invalid_forecast_path",
                    }
            returns = forecast_values if of_returns else None
            range_source = "method"
            if ci_values is not None:
                if left is not None:
                    ci_values = _rest_of_own_range(forecast_values, ci_values, left, returns=of_returns)
                if of_returns:
                    price_bounds = _price_bounds_from_returns(returns, ci_values, prices)
            elif ci_alpha is not None and not custom_target:
                range_source = "recent_volatility"
                if not own_range and _has_own_range(method_l, p):
                    metadata["ci_unavailable_reason"] = f"The range of {method_l} would describe smoothed prices."
                times, traded = (np.concatenate(part).astype(float) for part in zip(*known))
                ci_values, price_bounds = _range_from_volatility(
                    traded, times, prices, returns, int(tf_secs), ci_alpha, metadata, left,
                )

            # Format and return output
            denoise_used = dn_spec_used is not None
            historical_cutoff_epoch = (
                bar_close_epoch(last_epoch, timeframe)
                if end is not None
                else None
            )
            bar_state_reference_epoch = _forecast_bar_state_reference_epoch(
                as_of,
                timeframe=timeframe,
                historical_cutoff_epoch=historical_cutoff_epoch,
            )
            result = _format_forecast_output(
                forecast_values,
                last_epoch,
                tf_secs,
                horizon,
                base_col,
                df,
                ci_alpha,
                ci_values,
                method,
                quantity_l,
                denoise_used,
                metadata,
                digits=digits,
                forecast_return_values=returns,
                reconstructed_prices=None if returns is None else prices,
                reconstructed_price_ci=price_bounds,
                symbol=symbol,
                timeframe=timeframe,
                target_info=target_info,
                last_target_value=(
                    float(target_series.iloc[-1]) if len(target_series) else None
                ),
                now_epoch=bar_state_reference_epoch,
                running_bar=running_bar,
            )
            if result.get("ci_status") == "available":
                result["interval_method"] = range_source
            result["symbol"] = symbol
            if symbol_requested:
                result["symbol_requested"] = symbol_requested
            if as_of is not None:
                result["bar_state_reference"] = "as_of"
                result["bar_state_reference_time"] = str(as_of)
            elif historical_cutoff_epoch is not None:
                result["bar_state_reference"] = "historical_cutoff"
                result["bar_state_reference_time"] = _format_time_minimal(
                    bar_state_reference_epoch
                )
            else:
                result["bar_state_reference"] = "retrieval_time"
                result["bar_state_reference_time"] = _format_time_minimal(
                    bar_state_reference_epoch
                )
            result.update(
                {
                    key: value
                    for key, value in sample_quality.items()
                    if key != "warning"
                }
            )
            if sample_warning := sample_quality.get("warning"):
                result["warnings"] = [
                    *(result.get("warnings") or []), {"code": "history_too_short", "message": sample_warning},
                ]
            if broker_time_check_result and broker_time_check_result.get("status") == "misaligned":
                warning_text = str(broker_time_check_result.get("warning") or "").strip()
                if warning_text:
                    warnings = result.get("warnings")
                    if not isinstance(warnings, list):
                        warnings = []
                    if warning_text not in warnings:
                        warnings.append(warning_text)
                    if warnings:
                        result["warnings"] = warnings
            data_warnings = [*history_warnings, *denoise_warnings]
            if data_warnings:
                warnings = result.get("warnings")
                if not isinstance(warnings, list):
                    warnings = []
                for warning in data_warnings:
                    if warning not in warnings:
                        warnings.append(warning)
                if warnings:
                    result["warnings"] = warnings
            if as_of is None and end is None:
                result.update(
                    _last_price_freshness_fields(
                        last_epoch=last_epoch,
                        tf_secs=int(tf_secs),
                        symbol=symbol,
                    )
                )
            attach_denoise_causality_disclosure(result, dn_spec_used)
            return result

        try:
            forecast = _run_registered_forecast_method(
                method_l=method_l,
                method=method,
                df=df,
                target_series=target_series,
                horizon=horizon,
                seasonality=seasonality,
                params=p,
                ci_alpha=ci_alpha if own_range else None,
                as_of=as_of,
                lookback_bars=need,
                window=training_window(lookback, as_of, start, end),
                quantity_l=quantity_l,
                symbol=symbol,
                timeframe=timeframe,
                base_col=base_col,
                denoise_spec_used=dn_spec_used,
                X=X,
                future_exog=future_exog,
                features=features,
                feature_info=feature_info,
                target_spec=target_spec,
                dimred_method=dimred_method,
                dimred_params=dimred_params,
                async_mode=async_mode,
                model_id=model_id,
                model_cache=model_cache,
                complete=lambda *forecast: shape_answer(complete(*forecast)),
            )
        except _AsyncTrainingStarted as at:
            return at.response
        except StoredModelError:
            raise
        except ValueError as e:
            if method_l == 'ensemble':
                return {"error": str(e)}
            return {"error": f"Forecast method '{method}' failed: {str(e)}"}
        except Exception as e:
            return {"error": f"Forecast method '{method}' failed: {str(e)}"}
        return complete(*forecast)

    except StoredModelError:
        raise
    except Exception as e:
        return {"error": f"Forecast engine failed: {str(e)}"}

