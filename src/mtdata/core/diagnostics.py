"""Time-series diagnostic MCP tools."""

from __future__ import annotations

import logging
import math
import warnings
from datetime import datetime, timezone
from typing import Annotated, Any, Dict, List, Literal, Optional

import numpy as np
import pandas as pd
from pydantic import Field
from scipy.signal import find_peaks, periodogram

from mtdata.shared.error_envelope import build_error_payload
from mtdata.shared.output_contract import normalize_output_verbosity_detail
from mtdata.shared.runtime_metadata import run_mt5_logged_operation

from ..forecast.common import annualization_context, trades_on_weekends
from ..services.data_service.query import (
    _parse_candle_calendar_bound,
    bar_completion_cutoff,
)
from ..shared.constants import MAX_HISTORY_BARS, TIMEFRAME_MAP, TIMEFRAME_SECONDS
from ..shared.schema import DetailLiteral, TimeframeLiteral
from ..shared.symbols import is_probably_forex_symbol
from ..utils.bar_completion import closed_bar_count
from ..utils.coercion import exact_integer, finite_real
from ..utils.mt5 import (
    _mt5_copy_rates_from,
    broker_now,
    ensure_mt5_connection_or_raise,
    mt5,
    resolve_public_symbol,
    symbol_history_guard,
    symbol_price_digits_optional,
)
from ..utils.ohlcv import (
    observed_bar_range,
    observed_real,
    paired_returns,
    select_bar_volume,
)
from ..utils.stationarity import kpss_is_stationary as _kpss_is_stationary  # noqa: F401
from ..utils.stationarity import stationarity_result
from ..utils.statistics import centered_observations
from ..utils.time import bar_close_epoch, format_datetime_utc
from ..utils.utils import _parse_end_datetime, names_a_period
from ._mcp_instance import mcp
from .mt5_gateway import create_mt5_gateway

logger = logging.getLogger(__name__)
_CALENDAR_ALIAS_RELATIVE_TOLERANCE = 0.01


def _fetch_diagnostic_bars(
    symbol: str,
    timeframe: str,
    lookback: int,
    *,
    include_incomplete: bool = False,
    as_of: Optional[str] = None,
    operation: str = "diagnostic_analysis",
) -> tuple[pd.DataFrame, str | Dict[str, Any] | None]:
    tf = TIMEFRAME_MAP.get(str(timeframe or "").strip().upper())
    if tf is None:
        return pd.DataFrame(), f"Invalid timeframe '{timeframe}'."
    now = broker_now()
    try:
        anchor = (
            _parse_candle_calendar_bound(as_of, timeframe=timeframe, end_bound=True)
            or _parse_end_datetime(as_of)
        ) if as_of else now
    except ValueError as exc:
        return pd.DataFrame(), str(exc)
    if anchor is None:
        return pd.DataFrame(), "as_of must be a valid date or ISO 8601 timestamp."
    if anchor.tzinfo is None:
        anchor = anchor.replace(tzinfo=timezone.utc)
    else:
        anchor = anchor.astimezone(timezone.utc)
    supported_boundary = datetime(1970, 1, 1, tzinfo=timezone.utc)
    if anchor < supported_boundary:
        return pd.DataFrame(), build_error_payload(
            (
                f"as_of {as_of!r} is before MT5's supported history boundary "
                "(1970-01-01T00:00:00Z)."
            ),
            code="diagnostic_unsupported_date_range",
            operation=operation,
            remediation=(
                "Use an as_of date or timestamp on or after "
                "1970-01-01T00:00:00Z."
            ),
            details={
                "as_of": as_of,
                "supported_start": "1970-01-01T00:00:00Z",
            },
        )
    if anchor > now:
        if not names_a_period(as_of) or anchor.date() != now.date():
            return pd.DataFrame(), "as_of cannot be in the future."
        anchor = now
    completion_epoch = bar_completion_cutoff(as_of, anchor).timestamp()
    symbol, symbol_input = resolve_public_symbol(symbol)
    with symbol_history_guard(symbol) as (symbol_error, _):
        if symbol_error:
            return pd.DataFrame(), symbol_error
        rates = _mt5_copy_rates_from(
            symbol,
            tf,
            anchor,
            max(2, int(lookback)) + (0 if include_incomplete else 1),
        )
    if rates is None or len(rates) == 0:
        return pd.DataFrame(), f"Failed to fetch data for {symbol}."
    try:
        frame = pd.DataFrame(rates)
    except Exception:
        frame = pd.DataFrame(list(rates))
    required = {"time", "close"}
    if frame.empty or not required.issubset(frame.columns):
        return pd.DataFrame(), "Fetched bars do not contain time and close fields."
    frame["time"] = observed_real(frame["time"])
    frame = frame.loc[frame["time"].between(0, anchor.timestamp())]
    frame = frame.sort_values("time", kind="stable").drop_duplicates("time", keep="last")
    closed = closed_bar_count(frame["time"], str(timeframe), completion_epoch)
    forming = closed < len(frame)
    forming_status = "none_detected"
    if forming:
        forming_status = "included" if include_incomplete else "excluded"
        if include_incomplete and as_of and closed_bar_count(frame["time"], str(timeframe), now.timestamp()) > closed:
            return pd.DataFrame(), build_error_payload(
                "Historical partial-candle values cannot be recovered from completed bars.",
                code="historical_partial_candle_unavailable",
                operation=operation,
                remediation="Use include_incomplete=false for historical analysis.",
            )
    if not include_incomplete:
        frame = frame.iloc[:closed]
    if frame.empty:
        return frame, build_error_payload(
            "No usable bars are available at the requested cutoff.",
            code="insufficient_data", operation=operation,
        )
    frame = frame.tail(max(2, int(lookback))).reset_index(drop=True)
    frame.attrs["history_policy"] = (
        "includes_current_forming_bar" if include_incomplete else "completed_bars_only"
    )
    frame.attrs["forming_candle_status"] = forming_status
    frame.attrs["requested_as_of"] = as_of
    frame.attrs["resolved_as_of"] = format_datetime_utc(anchor)
    frame.attrs["symbol"] = symbol
    if symbol_input is not None:
        frame.attrs["symbol_input"] = symbol_input
    return frame, None


def _diagnostic_history_metadata(
    frame: pd.DataFrame,
    *,
    timeframe: str,
    include_incomplete: bool,
) -> Dict[str, Any]:
    times = (
        pd.to_numeric(frame["time"], errors="coerce").dropna()
        if "time" in frame.columns
        else pd.Series(dtype=float)
    )
    period_start = (
        format_datetime_utc(datetime.fromtimestamp(float(times.iloc[0]), tz=timezone.utc))
        if len(times)
        else None
    )
    last_bar_open = (
        format_datetime_utc(datetime.fromtimestamp(float(times.iloc[-1]), tz=timezone.utc))
        if len(times)
        else None
    )
    forming_included = frame.attrs.get("forming_candle_status") == "included"
    data_as_of = (
        frame.attrs.get("resolved_as_of")
        if forming_included
        else format_datetime_utc(
            datetime.fromtimestamp(
                bar_close_epoch(float(times.iloc[-1]), timeframe), tz=timezone.utc
            )
        ) if len(times) else None
    )
    return {
        **{key: frame.attrs[key] for key in ("symbol", "symbol_input") if key in frame.attrs},
        "history_policy": frame.attrs.get(
            "history_policy",
            "includes_current_forming_bar"
            if include_incomplete
            else "completed_bars_only",
        ),
        "forming_candle_status": frame.attrs.get(
            "forming_candle_status", "not_reported"
        ),
        "last_bar_open": last_bar_open,
        "data_as_of": data_as_of,
        "data_as_of_basis": (
            "forming_bar_snapshot" if forming_included else "completed_bar_close"
        ),
        "analysis_window": {
            "requested_as_of": frame.attrs.get("requested_as_of"),
            "resolved_as_of": frame.attrs.get("resolved_as_of"),
            "period_start": period_start,
            "period_end": data_as_of,
            "period_end_basis": (
                "forming_bar_snapshot" if forming_included else "completed_bar_close"
            ),
            "timezone": "UTC",
            "bar_timestamp_basis": "open_time",
            "bars_used": int(len(frame)),
        },
    }


def _diagnostic_series(frame: pd.DataFrame, target: str, *, allow_gaps: bool = False) -> pd.Series:
    target_value = str(target or "close").strip().lower()
    close = observed_real(frame["close"]).astype(float)
    if target_value == "close":
        values = close
    elif target_value == "log_price":
        values = np.log(close.where(close > 0))
    elif target_value in {"return", "log_return"}:
        values = pd.Series(
            paired_returns(close.to_numpy(), close.shift().to_numpy(), log=target_value == "log_return"),
            index=close.index,
        )
    elif target_value == "diff":
        values = close.diff()
    else:
        raise ValueError("target must be one of: close, log_price, return, log_return, diff.")
    values = pd.Series(values, dtype=float).replace([np.inf, -np.inf], np.nan)
    if target_value in {"return", "log_return", "diff"}:
        values = values.iloc[1:]  # No lag exists for the baseline price.
    if not allow_gaps and values.isna().any():
        raise ValueError(
            f"Missing or invalid {target_value} observations would change the bar spacing. "
            "Choose a contiguous window of valid prices."
        )
    return values.dropna()


_SEASONALITY_QUALITY_THRESHOLDS = {
    "very_weak": "score < 0.05",
    "weak": "0.05 <= score < 0.10",
    "moderate": "0.10 <= score < 0.25",
    "strong": "score >= 0.25",
}
_SEASONALITY_SMALL_SAMPLE = 100


def _seasonality_normalized_score(
    acf: float,
    spectral_strength: float,
    *,
    samples: int,
    positive_frequency_bins: int,
) -> float:
    """Composite seasonality score with sample-size-aware components."""
    n = max(1, int(samples))
    acf_se = 1.0 / math.sqrt(n)
    acf_excess = max(0.0, float(acf) - acf_se)
    acf_strength = min(1.0, acf_excess / max(1e-12, 1.0 - acf_se))
    bins = max(1, int(positive_frequency_bins))
    expected_share = 1.0 / float(bins)
    spectral_excess = max(0.0, float(spectral_strength) - expected_share)
    spectral_strength_adj = min(
        1.0,
        spectral_excess / max(1e-12, 1.0 - expected_share),
    )
    return 0.55 * acf_strength + 0.45 * spectral_strength_adj


def _seasonality_signal_quality(
    score: float,
    acf: float = 0.0,
    spectral_strength: float = 0.0,
    *,
    samples: int = 0,
) -> str:
    del spectral_strength
    signal = float(score)
    if signal < 0.05:
        label = "very_weak"
    elif signal < 0.10:
        label = "weak"
    elif signal < 0.25:
        label = "moderate"
    else:
        label = "strong"
    n = int(samples or 0)
    if n > 0 and n < _SEASONALITY_SMALL_SAMPLE and label in {"moderate", "strong"}:
        acf_critical = 1.96 / math.sqrt(n)
        if float(acf) <= acf_critical:
            return "weak"
    return label


def _format_period_duration(duration_seconds: float) -> str:
    if duration_seconds % 86_400 == 0:
        return f"{duration_seconds / 86_400:g} days"
    if duration_seconds >= 86_400:
        return f"{duration_seconds / 86_400:.2f} days"
    if duration_seconds % 3_600 == 0:
        return f"{duration_seconds / 3_600:g} hours"
    if duration_seconds >= 3_600:
        return f"{duration_seconds / 3_600:.2f} hours"
    return f"{duration_seconds / 60:g} minutes"


def _seasonality_period_context(
    period_bars: int,
    timeframe: str,
    *,
    observed_times: Any = None,
) -> Dict[str, Any]:
    seconds_per_bar = int(TIMEFRAME_SECONDS.get(str(timeframe).upper(), 0) or 0)
    nominal_seconds = max(0, int(period_bars) * seconds_per_bar)
    if nominal_seconds <= 0:
        return {}
    observed_durations = np.asarray([], dtype=float)
    try:
        epochs = pd.to_numeric(pd.Series(observed_times), errors="coerce").to_numpy(
            dtype=float
        )
        epochs = epochs[np.isfinite(epochs)]
        if len(epochs) > int(period_bars):
            observed_durations = epochs[int(period_bars) :] - epochs[: -int(period_bars)]
            observed_durations = observed_durations[
                np.isfinite(observed_durations) & (observed_durations > 0)
            ]
    except Exception:
        observed_durations = np.asarray([], dtype=float)

    if observed_durations.size:
        duration_seconds = float(np.median(observed_durations))
        basis = "median_observed_timestamp_lag"
    else:
        duration_seconds = float(nominal_seconds)
        basis = "nominal_timeframe_seconds"
    duration_seconds_out: int | float = (
        int(round(duration_seconds))
        if math.isclose(duration_seconds, round(duration_seconds), abs_tol=1e-9)
        else round(duration_seconds, 3)
    )
    aliases = {
        86_400: "calendar_day",
        604_800: "calendar_week",
        2_592_000: "30_day_month",
    }
    nearest = min(aliases, key=lambda value: abs(value - duration_seconds))
    out: Dict[str, Any] = {
        "period_duration": _format_period_duration(duration_seconds),
        "period_duration_seconds": duration_seconds_out,
        "period_duration_basis": basis,
        "nominal_period_duration": _format_period_duration(float(nominal_seconds)),
        "nominal_period_duration_seconds": nominal_seconds,
    }
    if observed_durations.size:
        minimum = float(np.min(observed_durations))
        maximum = float(np.max(observed_durations))
        out["period_duration_observed_range"] = {
            "min_seconds": int(round(minimum)),
            "max_seconds": int(round(maximum)),
            "min": _format_period_duration(minimum),
            "max": _format_period_duration(maximum),
            "pairs": int(observed_durations.size),
        }
    if (
        abs(nearest - duration_seconds) / nearest
        <= _CALENDAR_ALIAS_RELATIVE_TOLERANCE
    ):
        out["calendar_alias"] = aliases[nearest]
    return out


def _critical_values(values: Any) -> Dict[str, float]:
    if not isinstance(values, dict):
        return {}
    return {
        str(key): round(number, 6)
        for key, value in values.items()
        if (number := finite_real(value)) is not None
    }


def _clean_stationarity_warning(text: Any) -> str:
    """Translate raw statsmodels/scipy stationarity warnings into plain guidance."""
    raw = str(getattr(text, "message", text)).strip()
    low = raw.lower()
    if "p-value" in low and ("look-up table" in low or "lookup table" in low or "outside of the range" in low):
        if "smaller" in low:
            direction = "smaller than the reported value"
        elif "greater" in low or "larger" in low:
            direction = "greater than the reported value"
        else:
            direction = "outside the reported range"
        return (
            "KPSS p-value is approximate: the test statistic falls outside the "
            f"lookup table, so the actual p-value is {direction}."
        )
    return raw


@mcp.tool()
def stationarity_test(
    symbol: str,
    timeframe: TimeframeLiteral = "H1",
    lookback: Annotated[int, Field(ge=20, le=MAX_HISTORY_BARS)] = 500,
    target: Literal["close", "log_price", "return", "log_return", "diff"] = "log_return",
    tests: str = "adf,kpss,pp",
    trend: Literal["c", "ct"] = "c",
    significance: Annotated[float, Field(gt=0.0, lt=1.0)] = 0.05,
    include_incomplete: bool = False,
    as_of: Optional[str] = None,
    detail: DetailLiteral = "compact",
) -> Dict[str, Any]:
    """Test an MT5 time series for stationarity using ADF, KPSS, and optional PP."""

    def _run() -> Dict[str, Any]:
        minimum_lookback = (
            21 if target in {"return", "log_return", "diff"} else 20
        )
        try:
            bars = exact_integer(lookback)
        except ValueError:
            return build_error_payload("lookback must be an integer.", code="invalid_parameter", operation="stationarity_test")
        if bars < minimum_lookback:
            return {
                "error": (
                    f"lookback must be at least {minimum_lookback} for "
                    f"target={target}; this leaves 20 observations after preprocessing."
                )
            }
        alpha = finite_real(significance)
        if alpha is None or not 0.0 < alpha < 1.0:
            return build_error_payload(
                "significance must be strictly between 0 and 1.",
                code="invalid_parameter",
                operation="stationarity_test",
                details={"parameter": "significance", "received": significance},
                remediation="Set significance to a decimal such as 0.05.",
                valid_values={"significance": "0 < value < 1"},
                example="--significance 0.05",
            )
        requested = [part.strip().lower() for part in str(tests or "").split(",") if part.strip()]
        requested = list(dict.fromkeys(requested))
        invalid = [name for name in requested if name not in {"adf", "kpss", "pp"}]
        if not requested or invalid:
            return {"error": "tests must contain one or more of: adf, kpss, pp."}
        detail_mode = normalize_output_verbosity_detail(detail, default="compact")
        gateway = create_mt5_gateway(adapter=mt5, ensure_connection_impl=ensure_mt5_connection_or_raise)
        gateway.ensure_connection()
        frame, fetch_error = _fetch_diagnostic_bars(
            symbol,
            timeframe,
            bars,
            include_incomplete=include_incomplete,
            as_of=as_of,
            operation="stationarity_test",
        )
        if fetch_error:
            return fetch_error if isinstance(fetch_error, dict) else {"error": fetch_error}
        try:
            series = _diagnostic_series(frame, target)
        except ValueError as exc:
            return build_error_payload(str(exc), code="invalid_series", operation="stationarity_test")
        if len(series) < 20 or series.min() == series.max():
            return {"error": "At least 20 non-constant finite observations are required."}
        values = centered_observations(series.to_numpy())

        rows: List[Dict[str, Any]] = []
        warnings_out: List[str] = []
        if "adf" in requested:
            from statsmodels.tsa.stattools import adfuller

            regression = "ct" if trend == "ct" else "c"
            result = adfuller(values, regression=regression, autolag="AIC")
            rows.append(
                {
                    **stationarity_result(
                        "adf", result[0], result[1], result[3], alpha, lags=result[2], observations=len(series),
                    ),
                    **({"critical_values": _critical_values(result[4])} if detail_mode == "full" else {}),
                }
            )
            if rows[-1]["status"] == "insufficient_sample":
                warnings_out.append(
                    "ADF was excluded from the combined conclusion because lag "
                    f"selection left only {rows[-1]['samples']} effective observations; "
                    "at least 20 are required."
                )
        if "kpss" in requested:
            from statsmodels.tsa.stattools import kpss

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                # What later versions of statsmodels will change is no news for users.
                warnings.simplefilter("ignore", FutureWarning)
                result = kpss(values, regression=trend, nlags="auto")
            kpss_warnings = [_clean_stationarity_warning(item) for item in caught]
            rows.append(
                {
                    **stationarity_result(
                        "kpss", result[0], result[1], len(series), alpha,
                        lags=result[2], observations=len(series),
                        critical_values=result[3], bound_warning=" ".join(kpss_warnings),
                    ),
                    **({"critical_values": _critical_values(result[3])} if detail_mode == "full" else {}),
                }
            )
            warnings_out.extend(kpss_warnings)
        if "pp" in requested:
            try:
                from arch.unitroot import PhillipsPerron
            except ImportError:
                warnings_out.append("Phillips-Perron skipped because optional package 'arch' is not installed.")
            else:
                result = PhillipsPerron(values, trend=trend)
                rows.append(
                    {
                        **stationarity_result(
                            "pp", result.stat, result.pvalue, result.nobs, alpha,
                            lags=result.lags, observations=len(series),
                        ),
                        **({"critical_values": _critical_values(result.critical_values)} if detail_mode == "full" else {}),
                    }
                )
                if rows[-1]["status"] == "insufficient_sample":
                    warnings_out.append(
                        "Phillips-Perron was excluded from the combined conclusion because "
                        f"only {rows[-1]['samples']} effective observations were available; "
                        "at least 20 are required."
                    )

        warnings_out.extend(
            f"{row['test'].upper()} was excluded because its statistic, p-value, lag or sample count was invalid."
            for row in rows if row["status"] == "invalid_result"
        )
        votes = [
            bool(row["stationary"])
            for row in rows
            if row.get("stationary") is not None
        ]
        stationary_votes = int(sum(votes))
        conclusion = (
            "inconclusive"
            if not votes
            else "stationary"
            if stationary_votes == len(votes)
            else "non_stationary"
            if stationary_votes == 0
            else "mixed"
        )
        out: Dict[str, Any] = {
            "success": True,
            "symbol": symbol,
            "timeframe": timeframe,
            "target": target,
            "significance": alpha,
            "conclusion": conclusion,
            "stationary_votes": stationary_votes,
            "tests_completed": len(rows),
            "items": rows,
            "samples": int(len(series)),
            **_diagnostic_history_metadata(
                frame, timeframe=timeframe, include_incomplete=include_incomplete
            ),
        }
        if warnings_out:
            out["warnings"] = list(dict.fromkeys(warnings_out))
        if detail_mode == "full":
            out["interpretation"] = (
                "ADF and PP reject a unit-root null when stationary; KPSS fails to reject a stationarity null when stationary."
            )
        return out

    return run_mt5_logged_operation(
        logger,
        operation="stationarity_test",
        symbol=symbol,
        timeframe=timeframe,
        lookback=lookback,
        target=target,
        func=_run,
    )


@mcp.tool()
def seasonality_detect(
    symbol: str,
    timeframe: TimeframeLiteral = "H1",
    lookback: Annotated[int, Field(ge=31, le=MAX_HISTORY_BARS)] = 1000,
    target: Literal["close", "log_price", "return", "log_return", "diff"] = "log_return",
    min_period: Annotated[int, Field(ge=2)] = 2,
    max_period: Annotated[Optional[int], Field(ge=2)] = None,
    min_cycles: Annotated[int, Field(ge=2)] = 3,
    top_n: Annotated[int, Field(ge=1)] = 5,
    include_incomplete: bool = False,
    as_of: Optional[str] = None,
    detail: DetailLiteral = "compact",
) -> Dict[str, Any]:
    """Detect dominant seasonal periods using autocorrelation and spectral power."""

    def _run() -> Dict[str, Any]:
        try:
            bars = exact_integer(lookback)
            lower = exact_integer(min_period)
            upper = exact_integer(max_period) if max_period is not None else None
            cycles = exact_integer(min_cycles)
            count = exact_integer(top_n)
        except ValueError:
            return build_error_payload(
                "lookback, min_period, max_period, min_cycles and top_n must be integers.",
                code="invalid_parameter", operation="seasonality_detect",
            )
        if bars < 31:
            return {
                "error": (
                    "lookback must be at least 31; seasonality preprocessing "
                    "requires 30 analyzed observations."
                )
            }
        if lower < 2 or cycles < 2 or count < 1:
            return {"error": "min_period >= 2, min_cycles >= 2, and top_n >= 1 are required."}
        if upper is not None and upper < lower:
            return build_error_payload(
                "max_period must be at least min_period.", code="invalid_parameter", operation="seasonality_detect",
            )
        gateway = create_mt5_gateway(adapter=mt5, ensure_connection_impl=ensure_mt5_connection_or_raise)
        gateway.ensure_connection()
        frame, fetch_error = _fetch_diagnostic_bars(
            symbol,
            timeframe,
            bars,
            include_incomplete=include_incomplete,
            as_of=as_of,
            operation="seasonality_detect",
        )
        if fetch_error:
            return fetch_error if isinstance(fetch_error, dict) else {"error": fetch_error}
        preprocessing = "none"
        analyzed_target = target
        if target in {"close", "log_price"}:
            preprocessing = "first_difference_for_stationarity"
            analyzed_target = "diff" if target == "close" else "log_return"
        try:
            series = _diagnostic_series(frame, analyzed_target)
        except ValueError as exc:
            return build_error_payload(str(exc), code="invalid_series", operation="seasonality_detect")
        n = int(len(series))
        upper = min(upper, n // cycles) if upper is not None else n // cycles
        if upper < lower or n < 30:
            return {"error": "Insufficient samples for the requested period and cycle constraints."}
        centered = centered_observations(series.to_numpy(dtype=float))
        variance = float(np.dot(centered, centered))
        if variance == 0.0:
            return {"error": "Cannot detect seasonality in a constant series."}
        periods = np.arange(lower, upper + 1, dtype=int)
        acf_scores = np.asarray(
            [float(np.dot(centered[lag:], centered[:-lag]) / variance) for lag in periods],
            dtype=float,
        )
        frequencies, powers = periodogram(centered, detrend="linear", scaling="spectrum")
        spectral_by_period: Dict[int, float] = {}
        positive = frequencies > 0
        for frequency, power in zip(
            frequencies[positive],
            powers[positive],
            strict=False,
        ):
            period = int(round(1.0 / float(frequency)))
            if lower <= period <= upper:
                spectral_by_period[period] = max(spectral_by_period.get(period, 0.0), float(power))
        total_spectral_power = float(np.sum(powers[positive]))
        positive_bin_count = int(np.count_nonzero(positive))
        positive_acf = np.maximum(acf_scores, 0.0)
        peak_idx, _ = find_peaks(positive_acf)
        candidates = set(int(periods[index]) for index in peak_idx)
        # The output limit must not change which periods compete on the
        # composite score. A lower-power bin may have much stronger ACF.
        candidates.update(spectral_by_period)
        if not candidates:
            candidates.update(map(int, periods))
        rows: List[Dict[str, Any]] = []
        for period in candidates:
            acf_value = float(acf_scores[period - lower])
            spectral_strength = (
                float(spectral_by_period.get(period, 0.0) / total_spectral_power)
                if total_spectral_power > 0
                else 0.0
            )
            score = _seasonality_normalized_score(
                acf_value,
                spectral_strength,
                samples=n,
                positive_frequency_bins=positive_bin_count,
            )
            row: Dict[str, Any] = {
                "period_bars": int(period),
                "score": score,
                "acf": round(acf_value, 6),
                "spectral_strength": round(spectral_strength, 6),
                "signal_quality": _seasonality_signal_quality(
                    score,
                    acf_value,
                    spectral_strength,
                    samples=n,
                ),
                "cycles_observed": round(n / float(period), 2),
            }
            if spectral_strength == 0.0:
                row["spectral_strength_note"] = (
                    "no_periodogram_power_at_this_rounded_period"
                )
            rows.append(row)
        rows.sort(key=lambda row: (-float(row["score"]), int(row["period_bars"])))
        rows = rows[:count]
        observed_times = frame.loc[series.index, "time"]
        for row in rows:
            row["quality_statistic"] = row["score"] = round(row["score"], 6)
            row.update(_seasonality_period_context(
                row["period_bars"], timeframe, observed_times=observed_times,
            ))
        out: Dict[str, Any] = {
            "success": True,
            "symbol": symbol,
            "timeframe": timeframe,
            "target": target,
            "analyzed_target": analyzed_target,
            "preprocessing": preprocessing,
            "samples": n,
            "search_range_bars": {"min": lower, "max": upper},
            "items": rows,
            "count": len(rows),
            "dominant_period_bars": rows[0]["period_bars"] if rows else None,
            "score_formula": (
                "0.55*max(0, acf - 1/sqrt(n))/(1 - 1/sqrt(n)) + "
                "0.45*max(0, spectral_share - 1/bins)/(1 - 1/bins); "
                "range 0-1, higher = stronger seasonality"
            ),
            "quality_statistic": "score",
            "quality_formula": (
                "0.55*max(0, acf - 1/sqrt(n))/(1 - 1/sqrt(n)) + "
                "0.45*max(0, spectral_share - 1/bins)/(1 - 1/bins); "
                "range 0-1, higher = stronger seasonality"
            ),
            "quality_thresholds": dict(_SEASONALITY_QUALITY_THRESHOLDS),
            **_diagnostic_history_metadata(
                frame, timeframe=timeframe, include_incomplete=include_incomplete
            ),
        }
        if rows:
            out["signal_quality"] = rows[0].get("signal_quality")
            if out["signal_quality"] in {"very_weak", "weak"}:
                out["detection_status"] = "not_detected"
                out["dominant_period_bars"] = None
                out["quality_note"] = (
                    "The highest-scoring period is weak; treat it as exploratory, not confirmed seasonality."
                )
            elif rows[0].get("signal_quality") == "strong":
                out["detection_status"] = "detected"
            else:
                out["detection_status"] = "candidate"
            if all("spectral_strength_note" in row for row in rows):
                out["spectral_strength_note"] = (
                    "All returned periods have zero spectral strength; ranking is driven by autocorrelation only."
                )
            if n < _SEASONALITY_SMALL_SAMPLE:
                out["small_sample"] = True
                out["small_sample_note"] = (
                    f"Only {n} observations; labels are capped unless "
                    "autocorrelation exceeds the 95% sampling bound."
                )
        else:
            out["detection_status"] = "not_detected"
            out["dominant_period_bars"] = None
        if normalize_output_verbosity_detail(detail, default="compact") == "full":
            out["method"] = {
                "acf_weight": 0.55,
                "periodogram_weight": 0.45,
                "spectral_component": (
                    "excess of candidate_power / total_positive_frequency_power "
                    "over the equal-bin share 1/bins"
                ),
                "acf_component": "max(0, acf - 1/sqrt(n)) scaled to [0, 1]",
                "minimum_cycles": cycles,
                "signal_quality": (
                    "Labels use the sample-size-normalized composite score. "
                    "Moderate/strong require a significant positive "
                    "autocorrelation when samples < 100."
                ),
            }
        return out

    return run_mt5_logged_operation(
        logger,
        operation="seasonality_detect",
        symbol=symbol,
        timeframe=timeframe,
        lookback=lookback,
        target=target,
        func=_run,
    )


def _robust_scores(values: pd.Series, method: str) -> pd.Series:
    numeric = observed_real(values).astype(float)
    method_value = str(method or "mad").strip().lower()
    if method_value not in {"mad", "iqr", "zscore"}:
        raise ValueError("method must be one of: mad, iqr, zscore.")
    observed = numeric.dropna()
    if observed.empty:
        return numeric
    if method_value == "zscore":
        centered = centered_observations(observed.to_numpy())
        scale = float(centered.std(ddof=0))
        scores = np.abs(centered) / scale if scale else centered
        return pd.Series(scores, index=observed.index, name=values.name).reindex(values.index)

    # Leave headroom for interpolating quantiles and subtracting opposite
    # extremes without scaling the central sample down to a single outlier.
    exponent = math.frexp(float(observed.abs().max()))[1]
    shift = min(0, 1020 - exponent) if exponent > 0 else -exponent
    numeric = np.ldexp(numeric, shift)

    def _zero_scale_scores(center: float) -> pd.Series:
        deviations = (numeric - center).abs()
        return deviations.mask(deviations > 0.0, np.inf)

    if method_value == "iqr":
        q1, q3 = numeric.quantile([0.25, 0.75])
        iqr = float(q3 - q1)
        center = float(numeric.median())
        scale = iqr / 1.3489795003921634
        return (numeric - center).abs() / scale if scale > 0 else _zero_scale_scores(center)
    center = float(numeric.median())
    mad = float((numeric - center).abs().median())
    return 0.67448975 * (numeric - center).abs() / mad if mad > 0 else _zero_scale_scores(center)


def _outlier_price_precision(gateway: Any, symbol: str) -> Optional[int]:
    try:
        return symbol_price_digits_optional(gateway.symbol_info(symbol))
    except Exception:
        return None


def _outlier_prices(frame: pd.DataFrame, index: Any, precision: Optional[int]) -> Dict[str, Optional[float]]:
    # Read each column separately: iterrows coerces a whole bar to a common
    # dtype, so a malformed unrelated field could invalidate good prices.
    prices = {}
    for name in ("open", "high", "low", "close"):
        number = finite_real(frame.at[index, name]) if name in frame else None
        prices[name] = round(number, precision) if number is not None and precision is not None else number
    return prices


def _outlier_field_scores(
    frame: pd.DataFrame, data: Dict[str, pd.Series], requested: List[str], method: str,
) -> pd.DataFrame:
    scores = pd.DataFrame(index=frame.index)
    for field in requested:
        values = data[field]
        scores[field] = _robust_scores(values, method) if values.count() >= 2 else np.nan
    return scores


@mcp.tool()
def outliers_detect(
    symbol: str,
    timeframe: TimeframeLiteral = "H1",
    lookback: Annotated[int, Field(ge=20, le=MAX_HISTORY_BARS)] = 500,
    score_fields: str = "return,volume,range",
    method: Literal["mad", "iqr", "zscore"] = "mad",
    threshold: Annotated[float, Field(gt=0.0, allow_inf_nan=False)] = 3.5,
    limit: Annotated[int, Field(ge=1)] = 10,
    include_incomplete: bool = False,
    as_of: Optional[str] = None,
    detail: DetailLiteral = "compact",
) -> Dict[str, Any]:
    """Detect anomalous MT5 bars using MAD, IQR, or mean/std z-score scores."""

    def _run() -> Dict[str, Any]:
        try:
            bars, row_limit = exact_integer(lookback), exact_integer(limit)
        except ValueError:
            return build_error_payload(
                "lookback and limit must be integers.", code="invalid_parameter", operation="outliers_detect",
            )
        cutoff = finite_real(threshold)
        if bars < 20 or row_limit < 1 or cutoff is None or cutoff <= 0:
            return build_error_payload(
                "lookback >= 20, limit >= 1, and a finite threshold > 0 are required.",
                code="invalid_parameter", operation="outliers_detect",
            )
        requested = [
            part.strip().lower()
            for part in str(score_fields or "").split(",")
            if part.strip()
        ]
        requested = list(dict.fromkeys(requested))
        if not requested or any(field not in {"return", "volume", "range"} for field in requested):
            return {
                "error": (
                    "score_fields must contain one or more of: "
                    "return, volume, range."
                )
            }
        gateway = create_mt5_gateway(adapter=mt5, ensure_connection_impl=ensure_mt5_connection_or_raise)
        gateway.ensure_connection()
        frame, fetch_error = _fetch_diagnostic_bars(
            symbol,
            timeframe,
            bars,
            include_incomplete=include_incomplete,
            as_of=as_of,
            operation="outliers_detect",
        )
        if fetch_error:
            return fetch_error if isinstance(fetch_error, dict) else {"error": fetch_error}
        price_precision = _outlier_price_precision(gateway, frame.attrs.get("symbol", symbol))
        data: Dict[str, pd.Series] = {"return": _diagnostic_series(frame, "return", allow_gaps=True).abs()}
        epochs = pd.to_numeric(frame["time"], errors="coerce") if "time" in frame.columns else None
        expected_bar_seconds = TIMEFRAME_SECONDS.get(str(timeframe).strip().upper())
        session_gap_mask = pd.Series(False, index=frame.index)
        if epochs is not None and expected_bar_seconds:
            session_gap_mask = epochs.diff() > (float(expected_bar_seconds) * 1.5)
        volume_col: Optional[str] = None
        if "volume" in requested:
            volume_col, volumes = select_bar_volume(
                frame, ("real_volume", "tick_volume"), allow_flat_ticks=True,
            )
            if volumes is None:
                return build_error_payload(
                    "Fetched bars do not contain usable volume data.",
                    code="insufficient_data", operation="outliers_detect",
                )
            data["volume"] = volumes
        if "range" in requested:
            if not {"high", "low"}.issubset(frame.columns):
                return {"error": "Fetched bars do not contain high and low fields."}
            data["range"] = observed_bar_range(frame)
        try:
            score_frame = _outlier_field_scores(frame, data, requested, method)
        except ValueError as exc:
            return build_error_payload(str(exc), code="invalid_parameter", operation="outliers_detect")
        field_samples = {field: int(score_frame[field].count()) for field in requested}
        if not any(field_samples.values()):
            return build_error_payload(
                "At least two usable observations are needed to compare bars.",
                code="insufficient_data", operation="outliers_detect",
            )
        max_scores = score_frame.max(axis=1, skipna=True)
        flag_mask = max_scores >= cutoff
        total = int(flag_mask.sum())
        flagged = max_scores.loc[flag_mask].sort_values(ascending=False, kind="stable").head(row_limit)
        rows: List[Dict[str, Any]] = []
        full = normalize_output_verbosity_detail(detail, default="compact") == "full"

        for index, raw_score in flagged.items():
            raw_field_scores = {
                field: float(score_frame.at[index, field])
                for field in requested
            }
            field_scores = {
                field: round(score, 4) if math.isfinite(score) else None
                for field, score in raw_field_scores.items()
                if not math.isnan(score)
            }
            item: Dict[str, Any] = {
                "time": format_datetime_utc(
                    datetime.fromtimestamp(float(frame.at[index, "time"]), tz=timezone.utc),
                    timespec="auto",
                ),
                "score": round(raw_score, 4) if math.isfinite(raw_score) else None,
                "fields": [
                    field
                    for field, score in raw_field_scores.items()
                    if not math.isnan(score) and score >= cutoff
                ],
            }
            if math.isinf(raw_score):
                item["unbounded_fields"] = [
                    field for field, score in raw_field_scores.items() if math.isinf(score)
                ]
            if bool(session_gap_mask.get(index, False)):
                item["session_gap"] = True
            if full:
                item["field_scores"] = field_scores
                item.update(_outlier_prices(frame, index, price_precision))
                if volume_col is not None:
                    item["volume"] = finite_real(data["volume"].at[index])
            rows.append(item)
        method_value = str(method or "mad").strip().lower()
        if method_value == "zscore":
            score_meaning = (
                f"mean/std z-score magnitude per bar; score >= threshold "
                f"({cutoff}) flags an outlier"
            )
            score_units = "mean_std_zscore"
        elif method_value == "iqr":
            score_meaning = (
                f"IQR robust-z magnitude per bar (Gaussian-consistent IQR scale); "
                f"score >= threshold ({cutoff}) flags an outlier"
            )
            score_units = "robust_iqr_zscore"
        else:
            score_meaning = (
                f"robust MAD deviation magnitude per bar; score >= threshold "
                f"({cutoff}) flags an outlier"
            )
            score_units = "robust_mad_deviation"
        result: Dict[str, Any] = {
            "success": True,
            "symbol": symbol,
            "timeframe": timeframe,
            "method": method,
            "threshold": cutoff,
            "score_meaning": score_meaning,
            "fields_analyzed": [field for field in requested if field_samples[field]],
            "scored_observations": field_samples,
            "samples": int(len(frame)),
            "outliers_total": total,
            "items": rows,
            "count": len(rows),
            "truncated": total > len(rows),
            **_diagnostic_history_metadata(
                frame, timeframe=timeframe, include_incomplete=include_incomplete
            ),
        }
        result["units"] = {"score": score_units, "field_scores": score_units}
        if price_precision is not None:
            result["price_precision"] = price_precision
        if volume_col is not None:
            result["volume_source"] = volume_col
            result["volume_type"] = (
                "traded_volume" if volume_col == "real_volume" else "tick_count"
            )
            result["units"]["volume"] = (
                "broker_reported_real_volume"
                if volume_col == "real_volume"
                else "bid_update_count"
            )
            result["units"]["field_scores.volume"] = score_units
        gap_flagged = int((flag_mask & session_gap_mask).sum())
        if gap_flagged:
            result["session_gap_outliers"] = int(gap_flagged)
            warnings_out = list(result.get("warnings") or [])
            warnings_out.append(
                f"{gap_flagged} flagged bar(s) follow a possible session gap. "
                "Check for market closures or missing history when interpreting these bars."
            )
            result["warnings"] = warnings_out
        return result

    return run_mt5_logged_operation(
        logger,
        operation="outliers_detect",
        symbol=symbol,
        timeframe=timeframe,
        lookback=lookback,
        method=method,
        func=_run,
    )


def _display_volatility(value: float) -> float:
    """Keep sub-resolution volatility distinct from an observed flat window."""
    rounded = round(value, 8)
    return value if rounded == 0 else rounded


@mcp.tool()
def volatility_term_structure(
    symbol: str,
    timeframe: TimeframeLiteral = "H1",
    lookback: Annotated[int, Field(ge=1, le=MAX_HISTORY_BARS)] = 1000,
    horizons: str = "5,10,20,60",
    percentiles: str = "10,25,50,75,90",
    annualize: bool = True,
    include_incomplete: bool = False,
    as_of: Optional[str] = None,
    detail: DetailLiteral = "compact",
) -> Dict[str, Any]:
    """Compute current realized volatility and historical cones at multiple horizons."""

    def _run() -> Dict[str, Any]:
        try:
            horizon_values = sorted(
                set(int(part.strip()) for part in str(horizons).split(",") if part.strip())
            )
            percentile_values = sorted(
                set(float(part.strip()) for part in str(percentiles).split(",") if part.strip())
            )
        except Exception:
            return {"error": "horizons and percentiles must be comma-separated numbers."}
        if not horizon_values or any(value < 1 for value in horizon_values):
            return {"error": "horizons must contain positive integers."}
        if not percentile_values:
            return build_error_payload(
                "percentiles must contain at least one value strictly between 0 and 100.",
                code="invalid_parameter",
                operation="volatility_term_structure",
                details={"parameter": "percentiles", "received": percentiles},
                remediation="Pass a comma-separated list such as 10,25,50,75,90.",
                valid_values={"percentiles": "0 < p < 100"},
                example="--percentiles 10,25,50,75,90",
            )
        if any(not 0.0 < value < 100.0 for value in percentile_values):
            return build_error_payload(
                "percentiles must be strictly between 0 and 100.",
                code="invalid_parameter",
                operation="volatility_term_structure",
                details={"parameter": "percentiles", "received": percentiles},
                remediation="Pass values such as 10,25,50,75,90.",
                valid_values={"percentiles": "0 < p < 100"},
                example="--percentiles 10,25,50,75,90",
            )
        maximum_horizon = max(horizon_values)
        minimum_lookback = max(30, maximum_horizon + 1)
        try:
            bars = exact_integer(lookback)
        except ValueError:
            return build_error_payload(
                "lookback must be an integer.", code="invalid_parameter", operation="volatility_term_structure",
            )
        if bars < minimum_lookback:
            return build_error_payload(
                (
                    f"lookback must be at least {minimum_lookback} for the requested "
                    f"horizons; the largest horizon ({maximum_horizon}) must be "
                    "smaller than lookback."
                ),
                code="incompatible_parameters",
                operation="volatility_term_structure",
                details={
                    "parameter": "lookback",
                    "received": bars,
                    "required_minimum": minimum_lookback,
                    "largest_horizon": maximum_horizon,
                },
                remediation=(
                    f"Increase lookback to at least {minimum_lookback}, or reduce "
                    "the largest requested horizon."
                ),
                example=f"--lookback {minimum_lookback} --horizons {horizons}",
            )
        gateway = create_mt5_gateway(adapter=mt5, ensure_connection_impl=ensure_mt5_connection_or_raise)
        gateway.ensure_connection()
        frame, fetch_error = _fetch_diagnostic_bars(
            symbol,
            timeframe,
            bars,
            include_incomplete=include_incomplete,
            as_of=as_of,
            operation="volatility_term_structure",
        )
        if fetch_error:
            return fetch_error if isinstance(fetch_error, dict) else {"error": fetch_error}
        close = observed_real(frame["close"]).astype(float)
        returns = pd.Series(paired_returns(close.to_numpy(), close.shift().to_numpy(), log=True), index=close.index)
        observed_times = frame["time"] if "time" in frame else None
        resolved_symbol = frame.attrs.get("symbol", symbol)
        timeframe_seconds = TIMEFRAME_SECONDS.get(str(timeframe).strip().upper())
        intraday = bool(timeframe_seconds and float(timeframe_seconds) < 86400.0)
        bpy, annualization_basis = (
            annualization_context(timeframe, resolved_symbol, observed_times=observed_times)
            if annualize
            else (float("nan"), "not_annualized")
        )
        if annualize:
            bpy = finite_real(bpy)
            if bpy is None or bpy <= 0:
                return build_error_payload(
                    "Annualized volatility requires a positive finite number of bars per year.",
                    code="invalid_annualization", operation="volatility_term_structure",
                    remediation="Use annualize=false for per-bar volatility.",
                )
        factor = math.sqrt(bpy) if annualize else 1.0
        rows: List[Dict[str, Any]] = []
        low_sample_horizons: List[int] = []
        unavailable_horizons: List[int] = []
        # The first price supplies a baseline, not a return. A missing return
        # also breaks the run: partial windows cannot be pooled across a gap.
        gaps = np.flatnonzero(np.r_[True, returns.isna().to_numpy(), True])
        run_lengths = np.diff(gaps) - 1
        for horizon in horizon_values:
            if run_lengths[-1] < horizon:
                unavailable_horizons.append(horizon)
                continue
            realized = returns.pow(2).rolling(window=int(horizon), min_periods=int(horizon)).mean().pow(0.5) * factor
            distribution = realized.dropna()
            current = float(realized.iloc[-1])
            samples = int(len(distribution))
            effective_samples = int((run_lengths // horizon).sum())
            sufficient = effective_samples >= 20
            if sufficient:
                percentile_rank: Optional[float] = float(
                    (distribution <= current).mean() * 100.0
                )
                cone: Optional[Dict[str, float]] = {
                    f"p{int(value) if value.is_integer() else value}": _display_volatility(
                        float(np.percentile(distribution.to_numpy(dtype=float), value))
                    )
                    for value in percentile_values
                }
            else:
                percentile_rank = None
                cone = None
                low_sample_horizons.append(int(horizon))
            rows.append(
                {
                    "horizon_bars": int(horizon),
                    "current_volatility": _display_volatility(current),
                    "current_volatility_basis": (
                        "latest_bar_abs_log_return"
                        if int(horizon) == 1
                        else f"rolling_rms_{int(horizon)}_bar"
                    ),
                    "per_bar_volatility": _display_volatility(current / factor),
                    "stability": (
                        "insufficient_sample"
                        if not sufficient
                        else
                        "very_low"
                        if horizon < 5
                        else "low"
                        if horizon < 10
                        else "moderate"
                    ),
                    "percentile_rank": (
                        round(percentile_rank, 2)
                        if percentile_rank is not None
                        else None
                    ),
                    "cone": cone,
                    "samples": samples,
                    "effective_samples": effective_samples,
                    "sample_sufficiency": (
                        "sufficient" if sufficient else "insufficient"
                    ),
                    "minimum_samples_for_percentiles": 20,
                }
            )
        if not rows:
            return build_error_payload(
                "Insufficient finite returns ending at the latest bar for the requested horizons.",
                code="insufficient_data", operation="volatility_term_structure",
                details={"unavailable_horizons": unavailable_horizons},
            )
        out: Dict[str, Any] = {
            "success": True,
            "symbol": symbol,
            "timeframe": timeframe,
            "annualized": bool(annualize),
            "analysis_kind": "historical_realized_volatility_cones",
            "comparable_to_options_iv": False,
            "unit": "annualized_decimal_volatility" if annualize else "per_bar_decimal_volatility",
            "unit_note": (
                "Volatility values are decimal return fractions; 0.01 means 1%. "
                "Multiply by 100 for percent-point tools such as "
                "labels_triple_barrier and forecast_barrier_prob "
                "(0.0465 decimal = 4.65 percent-points)."
            ),
            "units": {
                "current_volatility": "decimal_return_fraction",
                "per_bar_volatility": "per_bar_decimal_return_fraction",
                "cone": "decimal_return_fraction",
                "percentile_rank": "percentile_rank (0=lowest, 100=highest)",
            },
            "cone_methodology": (
                "percentiles of overlapping rolling realized-volatility windows; "
                "sufficiency counts non-overlapping complete return windows, "
                "not the overlapping window count; overlapping windows understate "
                "dispersion; this is not an options implied-volatility term structure"
            ),
            "items": rows,
            **_diagnostic_history_metadata(
                frame, timeframe=timeframe, include_incomplete=include_incomplete
            ),
            "count": len(rows),
        }
        if low_sample_horizons:
            out["warnings"] = [
                "Percentile ranks and cones were suppressed for horizons with "
                "fewer than 20 non-overlapping complete return windows."
            ]
            out["low_sample_horizons"] = low_sample_horizons
        if unavailable_horizons:
            out["unavailable_horizons"] = unavailable_horizons
            out.setdefault("warnings", []).append(
                "Omitted horizons without a complete return window ending at the latest bar."
            )
        if annualize:
            out["bars_per_year"] = round(float(bpy), 4) if math.isfinite(bpy) else None
            sessions_per_year = (
                365 if trades_on_weekends(resolved_symbol, observed_times)
                else 260 if is_probably_forex_symbol(resolved_symbol)
                else 252
            )
            if intraday and math.isfinite(bpy):
                out["bars_per_session"] = round(float(bpy) / sessions_per_year, 4)
                out["sessions_per_year"] = sessions_per_year
            out["annualization_basis"] = annualization_basis
        if normalize_output_verbosity_detail(detail, default="compact") == "full":
            out["method"] = "rolling_root_mean_square_log_return"
            out["lookback"] = bars
        return out

    return run_mt5_logged_operation(
        logger,
        operation="volatility_term_structure",
        symbol=symbol,
        timeframe=timeframe,
        lookback=lookback,
        func=_run,
    )
