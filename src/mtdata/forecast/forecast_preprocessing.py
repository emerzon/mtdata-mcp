"""
Forecast preprocessing and feature engineering helpers.

This module is the canonical home for forecast data preparation so the
wrapper and engine can stay thin.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..shared.schema import HOLD_LATEST, check_feature_settings
from ..utils.dimred import fit_reducer
from ..utils.indicators import (
    _apply_ta_indicators,
)
from ..utils.indicators import (
    _parse_ti_specs as _parse_ti_specs_util,
)
from ..utils.ohlcv import observed_real, select_ohlcv_volume
from ..utils.utils import parse_kv_or_json as _parse_kv_or_json
from .exceptions import UnknownFeatureColumnError
from .target_builder import _log_return_array

ParseKvFn = Callable[[Any], Any]
ParseTiFn = Callable[[Any], Any]
ApplyTiFn = Callable[..., Any]


def _safe_log_return_series(values: pd.Series) -> pd.Series:
    """Feature-engineering log returns with canonical invalid-price masking."""
    numeric = observed_real(values).astype(float)
    out = _log_return_array(numeric.to_numpy(dtype=float), k=1)
    return pd.Series(out, index=numeric.index, dtype=float)


def _prepare_base_data(df: pd.DataFrame, quantity: str, base_col: str = "close") -> str:
    """Prepare the modeling base column."""
    source_col = base_col if base_col in df.columns else "close"

    if quantity == "return":
        df["__log_return"] = _safe_log_return_series(df[source_col])
        return "__log_return"
    if quantity == "volatility":
        df["__log_return"] = _safe_log_return_series(df[source_col])
        df["__squared_return"] = df["__log_return"] ** 2
        return "__squared_return"
    return source_col


def _coerce_feature_config(
    features_cfg: Optional[Any],
    *,
    parse_kv_or_json: ParseKvFn = _parse_kv_or_json,
) -> Dict[str, Any]:
    if not features_cfg:
        return {}
    parsed = features_cfg if isinstance(features_cfg, dict) else parse_kv_or_json(features_cfg)
    return dict(check_feature_settings(parsed))


_INCLUDE_FORBIDDEN_COLUMNS = {"time"}

_FUTURE_COVARIATE_ALIASES = {
    "hour": "hour",
    "hr": "hour",
    "dow": "dow",
    "wday": "dow",
    "weekday": "dow",
    "dayofweek": "dow",
    "month": "month",
    "mo": "month",
    "day": "day",
    "dom": "day",
    "doy": "doy",
    "dayofyear": "doy",
    "week": "week",
    "woy": "week",
    "minute": "minute",
    "min": "minute",
    "mod": "mod",
    "minute_of_day": "mod",
    "is_weekend": "is_weekend",
    "weekend": "is_weekend",
    "is_holiday": "is_holiday",
    "holiday": "is_holiday",
}
_FUTURE_COVARIATE_HELP = (
    "hour, dow, month, day, doy, week, minute, mod, is_weekend, "
    "is_holiday, or fourier:<positive integer>"
)


def _explicit_include_tokens(include: Any) -> Optional[List[str]]:
    """Return explicit include/exog tokens, or None for the ohlcv shorthand."""
    if isinstance(include, str):
        stripped = include.strip()
        if not stripped:
            return []
        if stripped.lower() == "ohlcv":
            return None
        return [tok.strip() for tok in stripped.replace(",", " ").split() if tok.strip()]
    if isinstance(include, (list, tuple)):
        return [str(tok).strip() for tok in include if str(tok).strip()]
    return []


def _process_include_specification(df: pd.DataFrame, fcfg: Dict[str, Any]) -> List[str]:
    """Resolve feature columns requested via include/exog.

    The ``ohlcv`` shorthand is open, high, low and one kind of volume. Explicit
    names that are missing from the frame are rejected rather than silently
    dropping the model back to univariate.
    """
    include = fcfg.get("include", fcfg.get("exog"))
    if not include:
        return []
    if not isinstance(include, (str, list, tuple)):
        raise ValueError(
            "features.include/exog must be 'ohlcv', a column-name string, "
            "or a list of column names."
        )

    tokens = _explicit_include_tokens(include)
    if tokens is None:
        volume, _ = select_ohlcv_volume(df)
        return [col for col in ("open", "high", "low", volume) if col in df.columns]

    include_cols: List[str] = []
    unknown: List[str] = []
    for tok in tokens:
        if tok in _INCLUDE_FORBIDDEN_COLUMNS:
            raise ValueError(
                "Feature column 'time' cannot be used as an observed regressor; "
                "request calendar values through features.future_covariates instead."
            )
        if tok in df.columns:
            include_cols.append(tok)
        else:
            unknown.append(tok)
    if unknown:
        available = [str(col) for col in df.columns]
        raise UnknownFeatureColumnError(
            list(dict.fromkeys(unknown)),
            available,
        )
    return list(dict.fromkeys(include_cols))


def _add_technical_indicators(
    df: pd.DataFrame,
    fcfg: Dict[str, Any],
    *,
    parse_ti_specs: ParseTiFn = _parse_ti_specs_util,
    apply_ta_indicators: ApplyTiFn = _apply_ta_indicators,
) -> List[str]:
    """Apply requested indicators and return numeric indicator columns."""
    ind_specs = fcfg.get("indicators")
    if ind_specs is None:
        ind_specs = fcfg.get("ti")
    if not ind_specs:
        return []

    try:
        specs = parse_ti_specs(str(ind_specs)) if isinstance(ind_specs, str) else ind_specs
    except Exception as ex:
        raise ValueError(
            f"Requested technical indicators could not be parsed: {ex}"
        ) from ex
    if not specs:
        raise ValueError(
            "Requested technical indicators did not contain any valid specifications."
        )

    try:
        applied_cols = apply_ta_indicators(
            df,
            ind_specs if isinstance(ind_specs, str) else specs,
        )
    except Exception as ex:
        raise ValueError(
            f"Requested technical indicators could not be applied: {ex}"
        ) from ex

    return list(dict.fromkeys(applied_cols))


def add_indicator_features(
    df: pd.DataFrame,
    features_cfg: Optional[Dict[str, Any]],
    *,
    parse_kv_or_json: ParseKvFn = _parse_kv_or_json,
) -> List[str]:
    """Add the indicators of a feature request to the bars, and return their columns.

    The target can be one of them, so they have to exist before it is prepared.
    """
    return _add_technical_indicators(df, _coerce_feature_config(features_cfg, parse_kv_or_json=parse_kv_or_json))


def _create_fourier_features(
    token: str,
    t_train: np.ndarray,
    t_future: np.ndarray,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[str]]:
    """Create Fourier terms for a token like fourier:24."""
    try:
        period = int(str(token).split(":", 1)[1])
    except (IndexError, TypeError, ValueError) as exc:
        raise ValueError(
            f"Future covariate {token!r} requires a positive integer period."
        ) from exc
    if period <= 0:
        raise ValueError(
            f"Future covariate {token!r} requires a positive integer period."
        )

    w = 2.0 * math.pi / float(period)
    idx_tr = np.arange(np.asarray(t_train).size, dtype=float)
    idx_tf = float(idx_tr.size) + np.arange(np.asarray(t_future).size, dtype=float)
    return (
        [np.sin(w * idx_tr), np.cos(w * idx_tr)],
        [np.sin(w * idx_tf), np.cos(w * idx_tf)],
        [f"fx_sin_{period}", f"fx_cos_{period}"],
    )


def _create_hour_features(
    t_train: np.ndarray,
    t_future: np.ndarray,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Create raw hour-of-day values."""
    try:
        hrs_tr = pd.to_datetime(t_train, unit="s", utc=True).hour.to_numpy()
        hrs_tf = pd.to_datetime(t_future, unit="s", utc=True).hour.to_numpy()
        return hrs_tr.astype(float), hrs_tf.astype(float)
    except Exception:
        return None, None


def _create_dow_features(
    t_train: np.ndarray,
    t_future: np.ndarray,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Create raw day-of-week values."""
    try:
        dow_tr = pd.to_datetime(t_train, unit="s", utc=True).day_of_week.to_numpy()
        dow_tf = pd.to_datetime(t_future, unit="s", utc=True).day_of_week.to_numpy()
        return dow_tr.astype(float), dow_tf.astype(float)
    except Exception:
        return None, None


def _normalize_future_covariates(value: Any) -> List[str]:
    """Return canonical future-covariate tokens or reject the whole request."""
    if not value:
        return []
    if isinstance(value, str):
        raw_tokens = [
            token.strip()
            for token in value.replace(",", " ").split()
            if token.strip()
        ]
    elif isinstance(value, (list, tuple)):
        raw_tokens = [str(token).strip() for token in value if str(token).strip()]
    else:
        raise ValueError(
            "features.future_covariates must be a token string or a list of tokens."
        )

    if not raw_tokens:
        raise ValueError(
            "features.future_covariates was provided but contained no covariate tokens."
        )

    normalized: List[str] = []
    unknown: List[str] = []
    for raw_token in raw_tokens:
        token = raw_token.lower()
        canonical = _FUTURE_COVARIATE_ALIASES.get(token)
        if canonical is not None:
            normalized.append(canonical)
            continue
        if token.startswith("fourier:"):
            try:
                period = int(token.split(":", 1)[1])
            except (IndexError, TypeError, ValueError):
                period = 0
            if period > 0:
                normalized.append(f"fourier:{period}")
                continue
        unknown.append(raw_token)

    if unknown:
        raise ValueError(
            "Unknown future covariate token(s): "
            f"{', '.join(dict.fromkeys(unknown))}. Supported values: "
            f"{_FUTURE_COVARIATE_HELP}."
        )
    return list(dict.fromkeys(normalized))


def _build_calendar_features(  # noqa: C901
    df: pd.DataFrame,
    fcfg: Dict[str, Any],
    future_times: List[float],
) -> Tuple[Optional[pd.DataFrame], Optional[np.ndarray], List[str]]:
    fut_cov = fcfg.get("future_covariates")
    if not fut_cov:
        return None, None, []

    tokens = _normalize_future_covariates(fut_cov)

    dt_train = None
    dt_future = None

    def _ensure_dt() -> None:
        nonlocal dt_train, dt_future
        if dt_train is None:
            try:
                dt_train = pd.to_datetime(df["time"].astype(float).to_numpy(), unit="s", utc=True)
            except Exception as exc:
                raise ValueError(
                    "Requested future covariates could not be built from the "
                    f"training time column: {exc}"
                ) from exc
        if dt_future is None:
            try:
                dt_future = pd.to_datetime(np.asarray(future_times, dtype=float), unit="s", utc=True)
            except Exception as exc:
                raise ValueError(
                    "Requested future covariates could not be built from future "
                    f"timestamps: {exc}"
                ) from exc
        if bool(pd.isna(dt_train).any()) or bool(pd.isna(dt_future).any()):
            raise ValueError(
                "Requested future covariates require finite training and future timestamps."
            )

    tr_list: List[np.ndarray] = []
    tf_list: List[np.ndarray] = []
    cal_cols: List[str] = []
    try:
        t_train = df["time"].astype(float).to_numpy()
    except Exception as exc:
        raise ValueError(
            "Requested future covariates could not be built from the training "
            f"time column: {exc}"
        ) from exc
    try:
        t_future = np.asarray(future_times, dtype=float)
    except Exception as exc:
        raise ValueError(
            "Requested future covariates could not be built from future "
            f"timestamps: {exc}"
        ) from exc

    for token in tokens:
        if token.startswith("fourier:"):
            tr_feats, tf_feats, cols = _create_fourier_features(token, t_train, t_future)
            tr_list.extend(tr_feats)
            tf_list.extend(tf_feats)
            cal_cols.extend(cols)
            continue

        _ensure_dt()

        if token == "hour":
            vals_tr, vals_tf = _create_hour_features(t_train, t_future)
            if vals_tr is None or vals_tf is None:
                raise ValueError("Requested future covariate 'hour' could not be built.")
            w = 2.0 * math.pi / 24.0
            tr_list.extend([np.sin(w * vals_tr), np.cos(w * vals_tr)])
            tf_list.extend([np.sin(w * vals_tf), np.cos(w * vals_tf)])
            cal_cols.extend(["hr_sin", "hr_cos"])
        elif token == "dow":
            vals_tr, vals_tf = _create_dow_features(t_train, t_future)
            if vals_tr is None or vals_tf is None:
                raise ValueError("Requested future covariate 'dow' could not be built.")
            w = 2.0 * math.pi / 7.0
            tr_list.extend([np.sin(w * vals_tr), np.cos(w * vals_tr)])
            tf_list.extend([np.sin(w * vals_tf), np.cos(w * vals_tf)])
            cal_cols.extend(["dow_sin", "dow_cos"])
        elif token == "month":
            vals_tr = dt_train.month.to_numpy() - 1
            vals_tf = dt_future.month.to_numpy() - 1
            w = 2.0 * math.pi / 12.0
            tr_list.extend([np.sin(w * vals_tr), np.cos(w * vals_tr)])
            tf_list.extend([np.sin(w * vals_tf), np.cos(w * vals_tf)])
            cal_cols.extend(["mo_sin", "mo_cos"])
        elif token == "day":
            vals_tr = dt_train.day.to_numpy() - 1
            vals_tf = dt_future.day.to_numpy() - 1
            w = 2.0 * math.pi / 31.0
            tr_list.extend([np.sin(w * vals_tr), np.cos(w * vals_tr)])
            tf_list.extend([np.sin(w * vals_tf), np.cos(w * vals_tf)])
            cal_cols.extend(["dom_sin", "dom_cos"])
        elif token == "doy":
            vals_tr = dt_train.day_of_year.to_numpy() - 1
            vals_tf = dt_future.day_of_year.to_numpy() - 1
            w = 2.0 * math.pi / 365.25
            tr_list.extend([np.sin(w * vals_tr), np.cos(w * vals_tr)])
            tf_list.extend([np.sin(w * vals_tf), np.cos(w * vals_tf)])
            cal_cols.extend(["doy_sin", "doy_cos"])
        elif token == "week":
            vals_tr = dt_train.isocalendar().week.to_numpy().astype(float) - 1
            vals_tf = dt_future.isocalendar().week.to_numpy().astype(float) - 1
            w = 2.0 * math.pi / 52.143
            tr_list.extend([np.sin(w * vals_tr), np.cos(w * vals_tr)])
            tf_list.extend([np.sin(w * vals_tf), np.cos(w * vals_tf)])
            cal_cols.extend(["woy_sin", "woy_cos"])
        elif token == "minute":
            vals_tr = dt_train.minute.to_numpy()
            vals_tf = dt_future.minute.to_numpy()
            w = 2.0 * math.pi / 60.0
            tr_list.extend([np.sin(w * vals_tr), np.cos(w * vals_tr)])
            tf_list.extend([np.sin(w * vals_tf), np.cos(w * vals_tf)])
            cal_cols.extend(["min_sin", "min_cos"])
        elif token == "mod":
            vals_tr = dt_train.hour.to_numpy() * 60 + dt_train.minute.to_numpy()
            vals_tf = dt_future.hour.to_numpy() * 60 + dt_future.minute.to_numpy()
            w = 2.0 * math.pi / 1440.0
            tr_list.extend([np.sin(w * vals_tr), np.cos(w * vals_tr)])
            tf_list.extend([np.sin(w * vals_tf), np.cos(w * vals_tf)])
            cal_cols.extend(["mod_sin", "mod_cos"])
        elif token == "is_weekend":
            tr_list.append((dt_train.day_of_week >= 5).astype(float))
            tf_list.append((dt_future.day_of_week >= 5).astype(float))
            cal_cols.append("is_weekend")
        elif token == "is_holiday":
            country = str(fcfg.get("country", "US") or "US").strip()
            try:
                import holidays

                years_tr = dt_train.year.unique()
                years_tf = dt_future.year.unique()
                all_years = np.unique(np.concatenate([years_tr, years_tf]))
                hol_cal = holidays.country_holidays(country, years=all_years)
                tr_list.append(
                    np.array(
                        [1.0 if value.date() in hol_cal else 0.0 for value in dt_train],
                        dtype=float,
                    )
                )
                tf_list.append(
                    np.array(
                        [1.0 if value.date() in hol_cal else 0.0 for value in dt_future],
                        dtype=float,
                    )
                )
                cal_cols.append("is_holiday")
            except Exception as exc:
                raise ValueError(
                    "Requested future covariate 'is_holiday' could not be built "
                    f"for country {country!r}: {exc}"
                ) from exc

    if not tr_list:
        return None, None, []

    cal_train_df = pd.DataFrame(np.vstack(tr_list).T.astype(float), index=df.index)
    cal_future = np.vstack(tf_list).T.astype(float)
    return cal_train_df, cal_future, cal_cols


def _observed_features(columns: pd.DataFrame, rows: pd.Index) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """What was known of these columns when each of the ``rows`` began, the newest values, and warnings.

    A bar's own values are known only when it has closed, so a row has those of the bar before.
    """
    values = columns.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).ffill()
    known, newest = values.shift(1).loc[rows], values.iloc[[-1]]
    complete = len(known.dropna())
    if not complete:
        shortest = known.notna().sum().idxmin()
        raise ValueError(
            f"{shortest} has values on {int(known[shortest].notna().sum())} of {len(known)} bars, so no bar has values for "
            "all features. Raise lookback or shorten the indicator."
        )
    missing = len(known) - complete
    warnings = [
        f"{missing} of {len(known)} bars come before the first value of an indicator, so they teach the method nothing "
        "about the indicators. A longer lookback helps."
    ] if missing > len(known) / 5 else []
    return known, newest, warnings


def prepare_features(
    df: pd.DataFrame,
    features_cfg: Optional[Dict[str, Any]],
    future_times: List[float],
    horizon: int,
    *,
    training_index: Optional[pd.Index] = None,
    target: Optional[pd.Series] = None,
    dimred_method: Optional[str] = None,
    dimred_params: Optional[Dict[str, Any]] = None,
    indicator_columns: Optional[List[str]] = None,
    parse_kv_or_json: ParseKvFn = _parse_kv_or_json,
    parse_ti_specs: ParseTiFn = _parse_ti_specs_util,
    apply_ta_indicators: ApplyTiFn = _apply_ta_indicators,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Dict[str, Any]]:
    """Prepare aligned training and future exogenous features.

    ``target`` is what the method learns, for a reduction that keeps the features that say something about it.
    ``indicator_columns`` names the requested indicators if ``df`` has them already.
    """
    feat_info: Dict[str, Any] = {}
    fcfg = _coerce_feature_config(features_cfg, parse_kv_or_json=parse_kv_or_json)
    if not fcfg:
        return None, None, feat_info

    include_cols = _process_include_specification(df, fcfg)
    ti_cols = indicator_columns if indicator_columns is not None else _add_technical_indicators(
        df,
        fcfg,
        parse_ti_specs=parse_ti_specs,
        apply_ta_indicators=apply_ta_indicators,
    )
    cal_train_df, cal_future, cal_cols = _build_calendar_features(df, fcfg, future_times)

    train_index = training_index if training_index is not None else df.index
    selected_cols = list(dict.fromkeys(include_cols + ti_cols))
    exog_train_arr: Optional[np.ndarray] = None
    exog_future_arr: Optional[np.ndarray] = None
    selected_feature_names: List[str] = []
    dr_method = fcfg.get("dimred_method") or dimred_method

    if dr_method and not selected_cols:
        raise ValueError(
            "dimred reduces the columns of include and indicators, and there are none. Add some, or leave dimred out."
        )
    if selected_cols:
        known, newest, warnings = _observed_features(df[selected_cols], train_index)
        if dr_method:
            learned = known.dropna()
            reducer, settings = fit_reducer(
                dr_method, fcfg.get("dimred_params") or dimred_params, learned,
                (df["close"] if target is None else target).loc[learned.index],
            )
            # Together, because SparsePCA returns a single row in the wrong shape.
            rows = reducer.transform(pd.concat([known.fillna(learned.mean()), newest]))
            known, newest = rows.iloc[:-1], rows.iloc[[-1]]
            feat_info.update(
                dimred_method=str(dr_method).strip().lower(), dimred_params=settings, dimred_n_features=known.shape[1],
            )
        else:
            known = known.fillna(known.dropna().mean())
        selected_feature_names.extend(known.columns)
        exog_train_arr = known.to_numpy(dtype=float)
        exog_future_arr = np.repeat(newest.to_numpy(dtype=float), int(horizon), axis=0)
        feat_info.update(observed_feature_lag_bars=1, observed_future_policy=HOLD_LATEST)
        if int(horizon) > 1 and not fcfg.get("observed_future_policy"):
            warnings.append(
                f"{', '.join(selected_cols)}: unknown for the bars to forecast, so their latest values stand in for all."
            )
        if warnings:
            feat_info["warnings"] = warnings

    if cal_train_df is not None:
        cal_train_arr = cal_train_df.loc[train_index].to_numpy(dtype=float)
        if exog_train_arr is None or exog_train_arr.size == 0:
            exog_train_arr = cal_train_arr
        else:
            exog_train_arr = np.hstack([exog_train_arr, cal_train_arr])

        if cal_future is not None:
            if exog_future_arr is None or exog_future_arr.size == 0:
                exog_future_arr = cal_future
            else:
                exog_future_arr = np.hstack([exog_future_arr, cal_future])

    feat_info["include_columns"] = list(include_cols)
    feat_info["indicator_columns"] = list(ti_cols)
    feat_info["calendar_columns"] = list(cal_cols)
    requested_covariates = _normalize_future_covariates(
        fcfg.get("future_covariates")
    )
    if requested_covariates:
        feat_info["requested_future_covariates"] = requested_covariates
        feat_info["built_future_covariates"] = list(requested_covariates)
        feat_info["failed_future_covariates"] = []
    feat_info["selected_columns"] = selected_feature_names + cal_cols
    feat_info["n_features"] = int(exog_train_arr.shape[1]) if exog_train_arr is not None else 0
    return exog_train_arr, exog_future_arr, feat_info


__all__ = [
    "_prepare_base_data",
    "add_indicator_features",
    "_process_include_specification",
    "_create_fourier_features",
    "_create_hour_features",
    "_create_dow_features",
    "prepare_features",
]

