import errno
import json
import logging
import math
import re
import time
import warnings
from datetime import datetime, timedelta
from datetime import timezone as dt_timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from mtdata.shared.error_envelope import build_error_payload

from ...bootstrap.settings import mt5_config
from ...shared.constants import (
    CALENDAR_TIMEFRAMES,
    DEFAULT_ROW_LIMIT,
    FETCH_RETRY_ATTEMPTS,
    FETCH_RETRY_DELAY,
    HISTORY_SYNC_POLL,
    HISTORY_SYNC_TIMEOUT,
    MAX_HISTORY_BARS,
    SANITY_BARS_TOLERANCE,
    TI_NAN_WARMUP_FACTOR,
    TI_NAN_WARMUP_MIN_ADD,
    TIMEFRAME_MAP,
    TIMEFRAME_SECONDS,
)
from ...shared.schema import DenoiseSpec, IndicatorSpec, SimplifySpec, TimeframeLiteral
from ...shared.symbols import is_probably_crypto_symbol
from ...shared.validators import invalid_timeframe_error
from ...utils.bar_completion import (
    _drop_incomplete_tail,
    _is_last_bar_forming,
)
from ...utils.bar_completion import (
    _drop_incomplete_tail_frame as _drop_incomplete_tail_df,
)
from ...utils.coercion import (
    coerce_finite_float,
    coerce_scalar,
    exact_integer,
    finite_real,
    round_finite,
)
from ...utils.denoise import (
    DenoiseCausalityError,
    DenoiseColumnError,
    consume_denoise_warnings,
)
from ...utils.denoise import (
    apply_denoise as apply_denoise_util,
)
from ...utils.denoise import (
    normalize_denoise_spec as _normalize_denoise_spec,
)
from ...utils.denoise.base import DenoiseExecutionError, DenoiseParameterError
from ...utils.denoise.filters.moving_average import ema_alpha
from ...utils.denoise.parameters import require_filter_inputs
from ...utils.freshness import (
    closed_session_context,
    freshness_hole_explained_by_session,
    round_age_seconds,
)
from ...utils.indicators import (
    _apply_ta_indicators,
    _estimate_warmup_bars,
    _find_unknown_ta_indicators,
    _parse_ti_specs,
    indicator_engine_provenance,
)
from ...utils.market_metadata import (
    FRESHNESS_ANCHOR_QUERY_EXPECTED_END,
    FRESHNESS_ANCHOR_WALL_CLOCK,
    FRESHNESS_METRIC_LAST_COMPLETED_BAR_AGE,
    FRESHNESS_METRIC_REQUESTED_RANGE_END_GAP,
    TICK_FUTURE_TOLERANCE_SECONDS,
    TICK_VOLUME_COMPARISON_NOTE,
    TICK_VOLUME_EVENT_BASIS,
    TICK_VOLUME_TAPE_EQUIVALENT,
    TICK_VOLUME_UNIT,
)
from ...utils.mt5 import (
    MT5TimestampNormalizationError,
    _mt5_copy_rates_from,
    _mt5_copy_rates_range,
    _rates_to_df,
    _symbol_info_from_source,
    attach_clock_warning,
    describe_mt5_time_normalization,
    get_cached_mt5_time_alignment,
    get_symbol_info_cached,
    mt5,
    resolve_broker_symbol_name,
    terminal_clock_warning,
)
from ...utils.mt5 import (
    symbol_candle_price_basis as _symbol_candle_price_basis,
)
from ...utils.mt5 import (
    symbol_history_guard as _symbol_ready_guard,
)
from ...utils.mt5 import (
    symbol_price_currency as _symbol_price_currency,
)
from ...utils.mt5 import (
    symbol_price_digits as _symbol_price_digits,
)
from ...utils.mt5 import (
    symbol_price_point as _symbol_price_point,
)
from ...utils.ohlcv import validate_and_clean_ohlcv_frame
from ...utils.quote import tick_epoch
from ...utils.simplify import _normalize_simplify_spec, _simplify_dataframe_rows_ext
from ...utils.time import (
    _format_datetime_minute_explicit,
    _format_time_minimal,
    _format_time_minimal_local,
    _resolve_client_tz,
    _timezone_uses_zulu_suffix,
    bar_close_epoch,
    display_timezone_label,
    format_epoch_utc,
    timeframe_bar_open_epoch,
)
from ...utils.utils import (
    _normalize_ohlcv_arg,
    _parse_end_datetime,
    _parse_start_datetime,
    _utc_epoch_seconds,
)
from .errors import (
    _build_no_data_error_with_context,
    _describe_rate_fetch_error,
    _future_start_error,
)
from .query import (
    _broker_calendar_timezone,
    _candle_query_applied,
    _is_calendar_query_bound,
    _parse_candle_calendar_bound,
    _parse_fetch_datetime_arg,
    bar_completion_cutoff,
)

logger = logging.getLogger(__name__)

_MT5_HISTORY_QUERY_MIN = datetime(1970, 1, 1, tzinfo=dt_timezone.utc)
_MT5_RATE_FIELD_ORDER = (
    "time",
    "open",
    "high",
    "low",
    "close",
    "tick_volume",
    "spread",
    "real_volume",
)


class _RateDataShapeError(ValueError):
    """Provider rates are missing the fields required to filter or display them."""

    def __init__(self, payload: Dict[str, Any]) -> None:
        super().__init__(str(payload.get("error") or "data_shape_invalid"))
        self.payload = payload


def _provider_rates_missing_time_error() -> Dict[str, Any]:
    return build_error_payload(
        "Provider candle rows are missing the required 'time' field.",
        code="data_shape_invalid",
        operation="data_fetch_candles",
        remediation=(
            "Retry the request. If it persists, the broker history payload is "
            "not in the expected MT5 rate shape."
        ),
        details={"missing_fields": ["time"], "required_fields": ["time"]},
    )


def _rate_row_as_mapping(row: Any) -> Optional[Dict[str, Any]]:
    """Normalize one copy_rates_* row to a mapping with named MT5 fields."""
    if isinstance(row, dict):
        return dict(row)
    names = getattr(getattr(row, "dtype", None), "names", None)
    if names:
        try:
            return {str(name): row[name] for name in names}
        except Exception:
            return None
    if isinstance(row, (tuple, list)):
        if not row:
            return None
        return {
            name: row[index]
            for index, name in enumerate(_MT5_RATE_FIELD_ORDER)
            if index < len(row)
        }
    try:
        return {"time": row["time"]}
    except Exception:
        return None


def _rate_row_epoch(row: Any) -> Optional[float]:
    mapped = row if isinstance(row, dict) else _rate_row_as_mapping(row)
    if not mapped or "time" not in mapped:
        return None
    return finite_real(mapped["time"])


def _normalize_provider_rate_rows(
    rates: Any,
) -> tuple[Optional[List[Dict[str, Any]]], Optional[Dict[str, Any]]]:
    """Convert provider rates to validated mappings before time filtering."""
    if rates is None:
        return None, None
    try:
        if len(rates) == 0:
            return [], None
    except TypeError:
        return None, _provider_rates_missing_time_error()

    if isinstance(rates, pd.DataFrame):
        if "time" not in rates.columns:
            return None, _provider_rates_missing_time_error()
        return rates.to_dict("records"), None

    names = getattr(getattr(rates, "dtype", None), "names", None)
    if names:
        if "time" not in names:
            return None, _provider_rates_missing_time_error()
        try:
            frame = _rates_to_df(rates)
        except Exception:
            return None, _provider_rates_missing_time_error()
        if "time" not in frame.columns:
            return None, _provider_rates_missing_time_error()
        return frame.to_dict("records"), None

    rows: List[Dict[str, Any]] = []
    for row in rates:
        mapped = _rate_row_as_mapping(row)
        if mapped is None or "time" not in mapped:
            return None, _provider_rates_missing_time_error()
        rows.append(mapped)
    return rows, None


_MT5_INVALID_DATE_RANGE_ERROR = (
    "MT5 rejected the requested candle date range because one or more bounds "
    "are outside its supported history window."
)


_CANDLE_PRICE_COLUMNS = frozenset({"open", "high", "low", "close", "spread"})


def _round_price_value(value: Any, digits: int) -> Any:
    if digits < 0:
        return value
    rounded = round_finite(value, digits, on_invalid="passthrough")
    if isinstance(rounded, float) and rounded == 0.0 and float(value) != 0.0:
        return float(value)
    return rounded


def _round_row_price_columns(
    rows: List[List[Any]],
    headers: List[str],
    *,
    digits: int,
    price_columns: frozenset[str],
) -> List[List[Any]]:
    if digits < 0:
        return rows
    price_indexes = [
        idx for idx, header in enumerate(headers) if str(header) in price_columns
    ]
    if not price_indexes:
        return rows
    rounded_rows: List[List[Any]] = []
    for row in rows:
        rounded = list(row)
        for idx in price_indexes:
            if idx < len(rounded):
                rounded[idx] = _round_price_value(rounded[idx], digits + int(headers[idx] == "mid"))
        rounded_rows.append(rounded)
    return rounded_rows


def _round_price_series_vectorized(
    series: pd.Series,
    digits: int,
) -> pd.Series:
    """Round numeric prices in bulk while matching Python's half-even result."""
    if digits < 0:
        return series

    def _scalar_fallback() -> pd.Series:
        return pd.Series(
            [
                _round_price_value(value, digits)
                for value in series.tolist()
            ],
            index=series.index,
            dtype=object,
        )

    if not pd.api.types.is_numeric_dtype(series.dtype) or digits > 15:
        return _scalar_fallback()

    values = series.to_numpy(dtype=float, copy=True)
    finite = np.isfinite(values)
    if not bool(finite.any()):
        return pd.Series(values, index=series.index)

    factor = 10.0 ** digits
    scaled = np.abs(values[finite]) * factor
    if (
        not math.isfinite(factor)
        or not bool(np.isfinite(scaled).all())
        or bool((scaled >= float(2**52)).any())
    ):
        return _scalar_fallback()

    rounded = values.copy()
    rounded[finite] = np.round(values[finite], digits)

    # NumPy's fast decimal scaling differs from Python's correctly rounded
    # ``round`` at exact half-way values (for example 2.675 at two digits).
    # Those values are sparse in provider/indicator columns, so repair only
    # that subset with the scalar reference behavior.
    fractions = scaled - np.floor(scaled)
    tie_tolerance = np.maximum(np.spacing(scaled) * 2.0, 1e-12)
    tie_positions = np.flatnonzero(np.abs(fractions - 0.5) <= tie_tolerance)
    finite_positions = np.flatnonzero(finite)
    for position in tie_positions:
        source_position = int(finite_positions[position])
        rounded[source_position] = _round_price_value(
            values[source_position],
            digits,
        )
    below_resolution = (rounded == 0) & (values != 0)
    rounded[below_resolution] = values[below_resolution]
    return pd.Series(rounded, index=series.index)


def _candle_table_from_frame(
    df: pd.DataFrame,
    headers: List[str],
    *,
    digits: int,
    price_columns: frozenset[str],
) -> Dict[str, Any]:
    """Build public candle records with one columnar rounding/conversion pass."""
    public_frame = df.loc[:, headers].copy()
    if digits >= 0:
        for column in headers:
            if column in price_columns:
                public_frame[column] = _round_price_series_vectorized(
                    public_frame[column],
                    digits,
                )
    records = public_frame.to_dict("records")
    return {
        "data": records,
        "row_key": "data",
        "success": True,
        "count": len(records),
    }


_PRICE_INDICATOR_PREFIXES = (
    "ALMA_",
    "BBL_",
    "BBM_",
    "BBU_",
    "DEMA_",
    "EMA_",
    "HMA_",
    "KAMA_",
    "SMA_",
    "TEMA_",
    "VWAP",
    "VWMA_",
    "WMA_",
)


def _price_indicator_columns(columns: List[str]) -> List[str]:
    out: List[str] = []
    for column in columns:
        name = str(column or "").strip().upper()
        if name.startswith(_PRICE_INDICATOR_PREFIXES):
            out.append(str(column))
    return out


def _indicator_param_syntax_error(ti_spec: Optional[str]) -> Optional[str]:
    if not ti_spec:
        return None
    for name, _args, _kwargs in _parse_ti_specs(ti_spec):
        if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", str(name or "").strip()):
            return "Indicator params must use parentheses, e.g. sma(20), not sma,20."
    return None


def _indicator_validation_error(
    message: str,
    *,
    received: Any = None,
    parameter: str = "indicators",
) -> Dict[str, Any]:
    details: Dict[str, Any] = {"parameter": parameter}
    if received is not None:
        details["received"] = received
    return build_error_payload(
        message,
        code="invalid_indicator_parameter",
        operation="data_fetch_candles",
        details=details,
        remediation=(
            "Use name(params) syntax such as rsi(14) or rsi(talib=false). "
            "Use true/false for boolean settings. "
            "Keep rolling-window periods greater than 0 and within the "
            "available bar count."
        ),
        related_tools=["indicators_list"],
        valid_values={"catalog": "indicators_list"},
        example="rsi(14)",
    )


def _resolve_live_bar_reference_epoch(symbol: Optional[str], timeframe: str) -> float:
    """Use wall-clock time when classifying whether the latest bar is live."""
    del symbol, timeframe
    system_epoch = _utc_epoch_seconds(datetime.now(dt_timezone.utc))
    return float(system_epoch)


def _build_candle_freshness_diagnostics(
    *,
    last_bar_epoch: Any,
    expected_end_epoch: Any,
    freshness_cutoff_epoch: Any,
    data_freshness_reference_epoch: Any = None,
    timestamp_reference_epoch: Any = None,
) -> Dict[str, Any]:
    def _coerce_epoch(value: Any) -> Optional[float]:
        return coerce_finite_float(value)

    last_epoch = _coerce_epoch(last_bar_epoch)
    expected_epoch = _coerce_epoch(expected_end_epoch)
    reference_epoch = _coerce_epoch(data_freshness_reference_epoch)
    if reference_epoch is None:
        reference_epoch = expected_epoch
    timestamp_reference = _coerce_epoch(timestamp_reference_epoch)
    if timestamp_reference is None:
        timestamp_reference = reference_epoch
    cutoff_epoch = _coerce_epoch(freshness_cutoff_epoch)
    data_freshness_seconds: Optional[float] = None
    last_bar_within_policy_window: Optional[bool] = None

    if last_epoch is not None and reference_epoch is not None:
        data_freshness_seconds = round(
            max(0.0, float(reference_epoch - last_epoch)),
            3,
        )
    if last_epoch is not None and cutoff_epoch is not None:
        last_bar_within_policy_window = bool(last_epoch >= cutoff_epoch)

    diagnostics = {
        "last_bar_epoch": last_epoch,
        "expected_end_epoch": expected_epoch,
        "freshness_cutoff_epoch": cutoff_epoch,
        "data_freshness_seconds": data_freshness_seconds,
        "last_bar_within_policy_window": last_bar_within_policy_window,
    }
    if last_epoch is not None and timestamp_reference is not None:
        _attach_candle_timestamp_skew(
            diagnostics,
            observed_epoch=last_epoch,
            reference_epoch=timestamp_reference,
            basis="latest_completed_bar_close",
        )
    if reference_epoch != expected_epoch:
        diagnostics["data_freshness_reference_epoch"] = reference_epoch
    return diagnostics


def _attach_candle_timestamp_skew(
    diagnostics: Dict[str, Any],
    *,
    observed_epoch: Any,
    reference_epoch: Any,
    basis: str,
) -> None:
    observed = coerce_finite_float(observed_epoch)
    reference = coerce_finite_float(reference_epoch)
    if observed is None or reference is None:
        return
    signed_skew = float(observed - reference)
    if signed_skew <= 0:
        return
    diagnostics["timestamp_ahead_of_wall_clock"] = True
    diagnostics["timestamp_skew_seconds"] = round(signed_skew, 3)
    diagnostics["timestamp_skew_tolerance_seconds"] = int(
        TICK_FUTURE_TOLERANCE_SECONDS
    )
    diagnostics["timestamp_skew_basis"] = basis
    if signed_skew >= float(TICK_FUTURE_TOLERANCE_SECONDS):
        diagnostics["timestamp_in_future"] = True
        diagnostics["last_bar_within_policy_window"] = False
        diagnostics["timestamp_warning"] = (
            "Latest candle timestamp is ahead of the wall clock; the bar is not "
            "safe for live decisions until MT5 time alignment is corrected."
        )


def _latest_candle_freshness_cutoff(
    *,
    reference_epoch: float,
    timeframe: TimeframeLiteral,
    seconds_per_bar: int,
) -> float:
    """Return the close expected for the latest completed broker-grid bar."""
    del seconds_per_bar
    return timeframe_bar_open_epoch(float(reference_epoch), timeframe)


def _relax_live_completed_bar_freshness(
    *,
    symbol: str,
    rates: Any,
    timeframe: TimeframeLiteral,
    expected_end_ts: float,
    start_datetime: Optional[str],
    end_datetime: Optional[str],
    freshness_meta: Dict[str, Any],
    symbol_info: Any = None,
) -> bool:
    if start_datetime or end_datetime:
        return False
    if _is_last_bar_forming(
        rates,
        timeframe,
        current_time_epoch=float(expected_end_ts),
    ):
        return False
    if freshness_meta.get("timestamp_in_future") is True:
        return False
    closed_session = closed_session_context(
        symbol,
        now_epoch=expected_end_ts,
        item="bar",
        data_age_seconds=freshness_meta.get("data_freshness_seconds"),
        symbol_info=symbol_info,
    )
    if not closed_session or not bool(
        closed_session.get("freshness_policy_relaxed")
    ):
        return False
    freshness_meta["freshness_policy_relaxed"] = True
    freshness_meta["market_session_status"] = closed_session.get(
        "market_status"
    )
    freshness_meta["market_session_reason"] = closed_session.get(
        "market_status_reason"
    )
    freshness_meta["market_session_source"] = closed_session.get(
        "market_status_source"
    )
    freshness_meta["freshness_note"] = closed_session.get("note")
    for source_key, target_key in (
        ("market_venue", "market_venue"),
        ("session_calendar", "session_calendar"),
        ("holiday", "market_session_holiday"),
        ("assumed_closure_start", "assumed_closure_start"),
        ("assumed_closure_end", "assumed_closure_end"),
    ):
        if closed_session.get(source_key) is not None:
            freshness_meta[target_key] = closed_session[source_key]
    return True


def _session_break_explains_latest_n_freshness(
    *,
    symbol: str,
    timeframe: TimeframeLiteral,
    last_completed_epoch: Optional[float],
    last_completed_open: Optional[float],
    freshness_cutoff: Optional[float],
    next_bar_open_epoch: Optional[float],
    start_datetime: Optional[str],
    end_datetime: Optional[str],
    freshness_meta: Dict[str, Any],
    symbol_info: Any = None,
) -> bool:
    """True when an unbounded latest-N hole is a weekend/session break, not a feed gap."""
    if start_datetime or end_datetime:
        return False
    if (
        is_probably_crypto_symbol(symbol)
        or freshness_meta.get("timestamp_in_future") is True
    ):
        return False
    if last_completed_epoch is None or freshness_cutoff is None:
        return False
    try:
        last_epoch = float(last_completed_epoch)
        cutoff_epoch = float(freshness_cutoff)
    except (TypeError, ValueError):
        return False
    if last_epoch >= cutoff_epoch:
        return False
    bar_seconds = float(TIMEFRAME_SECONDS.get(timeframe, 0) or 0)
    if bar_seconds <= 0:
        return False
    if not freshness_hole_explained_by_session(
        symbol,
        last_completed_epoch=last_epoch,
        cutoff_epoch=cutoff_epoch,
        bar_seconds=bar_seconds,
        symbol_info=symbol_info,
    ):
        return False
    previous_open = (
        float(last_completed_open)
        if last_completed_open is not None
        else last_epoch
    )
    next_open = (
        float(next_bar_open_epoch)
        if next_bar_open_epoch is not None
        else cutoff_epoch
    )
    gap = _describe_session_gap(
        previous_open,
        next_open,
        expected_bar_seconds=bar_seconds,
        use_client_tz=False,
    )
    if gap is None:
        return False
    freshness_meta["session_gap_explains_freshness"] = True
    if gap.get("context"):
        freshness_meta["session_gap_context"] = gap.get("context")
    return True


def _quote_after_last_bar(
    symbol: str,
    timeframe: TimeframeLiteral,
    last_bar_open: Any,
    *,
    symbol_info: Any = None,
    gateway: Any = None,
) -> Optional[float]:
    """Return the time of the latest quote if it is newer than the last bar.

    MT5 answers from its local history and only then downloads missing bars, so its first
    answer can end hours ago. Every quote belongs to a bar, so a later quote means that
    bars are missing. In a closed market, quotes and bars stop together.
    """
    if _symbol_candle_price_basis(symbol_info) == "last_trade":
        return None  # These bars come from trades, which can pause while quotes go on.
    try:
        quoted = tick_epoch((mt5 if gateway is None else gateway).symbol_info_tick(symbol))
        return quoted if quoted is not None and quoted >= bar_close_epoch(last_bar_open, timeframe) else None
    except Exception:
        return None


def _fetch_rates_with_warmup(  # noqa: C901
    symbol: str,
    mt5_timeframe: int,
    timeframe: TimeframeLiteral,
    candles: int,
    warmup_bars: int,
    start_datetime: Optional[str],
    end_datetime: Optional[str],
    *,
    include_incomplete: bool = False,
    retry: bool = True,
    sanity_check: bool = True,
    diagnostics: Optional[Dict[str, Any]] = None,
    range_selection: Optional[str] = None,
    symbol_info: Any = None,
    gateway: Any = None,
    snapshot: Optional[datetime] = None,
):
    """Fetch MT5 rates with optional warmup, retry, and end-bar sanity checks."""

    def _copy_rates_from(
        to_date: datetime,
        count: int,
    ) -> Any:
        if gateway is None:
            return _mt5_copy_rates_from(
                symbol,
                mt5_timeframe,
                to_date,
                count,
            )
        copy_rates_from = getattr(gateway, "copy_rates_from", None)
        if callable(copy_rates_from):
            return copy_rates_from(
                symbol,
                mt5_timeframe,
                to_date,
                count,
            )
        return gateway.copy_rates_from_pos(
            symbol,
            mt5_timeframe,
            0,
            count,
        )

    def _copy_rates_range(
        from_date: datetime,
        to_date: datetime,
    ) -> Any:
        if gateway is None:
            return _mt5_copy_rates_range(
                symbol,
                mt5_timeframe,
                from_date,
                to_date,
            )
        return gateway.copy_rates_range(
            symbol,
            mt5_timeframe,
            from_date,
            to_date,
        )

    trailing_range = bool(
        (start_datetime or end_datetime)
        and (
            str(range_selection or "").strip().lower() == "last_n"
            or (end_datetime and not start_datetime)
        )
    )
    # The inclusive provider cutoff can return a bar that closes after end.
    # Keep another row beyond that boundary to prove whether a page has more.
    extra_bars = 2 if trailing_range else 0 if include_incomplete else 1

    def _fetch_trailing(upper: datetime, lower: Optional[datetime] = None):
        budget = max(1, candles + warmup_bars + extra_bars)
        max_budget = max(100_000, budget * 2)
        lower_epoch = _utc_epoch_seconds(lower) if lower is not None else 0.0
        upper_epoch = _utc_epoch_seconds(upper)
        while True:
            trailing = _copy_rates_from(upper, budget)
            if trailing is None:
                return None
            rows, shape_error = _normalize_provider_rate_rows(trailing)
            if shape_error:
                raise _RateDataShapeError(shape_error)
            filtered = [
                row for row in (rows or [])
                if (epoch := _rate_row_epoch(row)) is not None
                and lower_epoch <= epoch <= upper_epoch
            ]
            qualifying = _eligible_range_count(
                filtered, timeframe, start_datetime, end_datetime,
                include_incomplete=include_incomplete, snapshot=snapshot,
            )
            # Duplicate revisions, bad corrections and a cutoff bar can fill
            # the entire provider budget without proving another page exists.
            exhausted = len(trailing) < budget or any(
                (epoch := _rate_row_epoch(row)) is not None and epoch <= lower_epoch
                for row in (rows or [])
            )
            if qualifying > candles or exhausted:
                break
            if budget >= max_budget:
                raise _RateDataShapeError(build_error_payload(
                    "Could not establish candle pagination within the provider row budget.",
                    code="candle_history_window_exhausted", operation="data_fetch_candles",
                    remediation="Narrow the requested range or reduce the candle limit.",
                ))
            budget = min(max_budget, budget * 2)
        if diagnostics is not None:
            diagnostics.setdefault("range_fetch", {}).update({
                "provider_bounded": qualifying > candles,
                "provider_row_budget": budget,
                "provider_end": _format_time_minimal(upper_epoch),
                "provider_end_bounded": True,
                "selection_anchor": "end",
            })
        return filtered

    page_filled = False

    def _fetch_forward(candidate_end: datetime, upper: datetime, anchor: datetime):
        nonlocal page_filled
        # A public page needs one actual lookahead bar. Analytical history
        # callers without pagination only need the requested sample.
        required = candles + int(diagnostics is not None)
        while True:
            result = _copy_rates_range(from_date_internal, candidate_end)
            if result is None:
                return None
            bounded = candidate_end < upper
            qualifying = 0
            if bounded or not end_datetime:
                qualifying = _eligible_range_count(
                    result, timeframe, start_datetime, end_datetime,
                    include_incomplete=include_incomplete, snapshot=snapshot,
                )
            page_filled = qualifying >= required
            if page_filled or not bounded:
                if diagnostics is not None:
                    diagnostics["range_fetch"].update({
                        # Two-sided windows retain the full provider prefix;
                        # only a one-sided trim hides its lookahead row.
                        "provider_bounded": not end_datetime and qualifying > candles,
                        "provider_end": _format_time_minimal(_utc_epoch_seconds(candidate_end)),
                        "provider_end_bounded": bounded,
                    })
                return result
            # Closed sessions and rejected corrections consume calendar time.
            # Expand to the frozen cutoff even for long, sparse ranges.
            elapsed = max(seconds_per_bar, (candidate_end - anchor).total_seconds())
            remaining = (upper - anchor).total_seconds()
            candidate_end = upper if 2 * elapsed >= remaining else anchor + timedelta(seconds=2 * elapsed)

    if diagnostics is not None:
        diagnostics.pop("freshness", None)
    if start_datetime and end_datetime:
        seconds_per_bar, timeframe_error = _resolve_fetch_timeframe_seconds(timeframe)
        if timeframe_error:
            return None, timeframe_error
        from_date, from_date_error = _parse_fetch_datetime_arg(
            start_datetime,
            timeframe=timeframe,
        )
        to_date, to_date_error = _parse_fetch_datetime_arg(
            end_datetime,
            end_bound=True,
            timeframe=timeframe,
        )
        if from_date_error or to_date_error:
            return None, from_date_error or to_date_error
        if snapshot is not None:
            to_date = min(to_date, snapshot)
        if from_date > to_date:
            return None, "start must be before or equal to end."
        if from_date < _MT5_HISTORY_QUERY_MIN:
            return None, (
                f"start datetime {start_datetime} is before MT5's supported history "
                "boundary (1970-01-01T00:00:00Z)."
            )
        if to_date < _MT5_HISTORY_QUERY_MIN:
            return None, (
                f"end datetime {end_datetime} is before MT5's supported history "
                "boundary (1970-01-01T00:00:00Z)."
            )
        future_error = _future_start_error(start_datetime, from_date, seconds_per_bar)
        if future_error:
            return None, future_error
        overlap_periods = int(
            timeframe in {"W1", "MN1"}
            and _is_calendar_query_bound(start_datetime)
        )
        from_date_internal = _mt5_history_start_with_warmup(
            from_date,
            seconds_per_bar * (warmup_bars + extra_bars + overlap_periods),
        )
        expected_end_ts = _utc_epoch_seconds(to_date)
        requested_rows = max(1, candles + warmup_bars + extra_bars)
        available_span_seconds = max(
            0.0,
            float((to_date - from_date_internal).total_seconds()),
        )
        initial_span_seconds = min(
            available_span_seconds,
            seconds_per_bar * max(requested_rows * 2, requested_rows + 7),
        )
        if diagnostics is not None:
            diagnostics["range_fetch"] = {
                "provider_bounded": False,
                "provider_start": _format_time_minimal(
                    _utc_epoch_seconds(from_date_internal)
                ),
                "requested_start": _format_time_minimal(
                    _utc_epoch_seconds(from_date)
                ),
                "provider_row_budget": requested_rows,
            }

        def _fetch():
            if str(range_selection or "").strip().lower() == "last_n":
                return _fetch_trailing(to_date, from_date_internal)
            candidate_end = min(
                to_date,
                from_date_internal + timedelta(seconds=initial_span_seconds),
            )
            return _fetch_forward(candidate_end, to_date, from_date_internal)

    elif start_datetime:
        from_date, from_date_error = _parse_fetch_datetime_arg(
            start_datetime,
            timeframe=timeframe,
        )
        if from_date_error:
            return None, from_date_error
        seconds_per_bar, timeframe_error = _resolve_fetch_timeframe_seconds(timeframe)
        if timeframe_error:
            return None, timeframe_error
        if from_date < _MT5_HISTORY_QUERY_MIN:
            return None, (
                f"start datetime {start_datetime} is before MT5's supported history "
                "boundary (1970-01-01T00:00:00Z)."
            )
        future_error = _future_start_error(start_datetime, from_date, seconds_per_bar)
        if future_error:
            return None, future_error
        now_utc = snapshot or datetime.now(dt_timezone.utc)
        scan_start = max(from_date, _MT5_HISTORY_QUERY_MIN)
        overlap_periods = int(
            timeframe in {"W1", "MN1"}
            and _is_calendar_query_bound(start_datetime)
        )
        from_date_internal = _mt5_history_start_with_warmup(
            scan_start,
            seconds_per_bar * (warmup_bars + extra_bars + overlap_periods),
        )
        requested_rows = candles + extra_bars
        last_n_requested = str(range_selection or "").strip().lower() == "last_n"
        # A start-only query defaults to "the first N bars from start".
        # `--selection last_n` instead keeps the latest N bars since start.
        span_seconds = seconds_per_bar * max(requested_rows * 3, requested_rows + 7)
        to_date = now_utc
        if not last_n_requested and span_seconds < (now_utc - scan_start).total_seconds():
            to_date = scan_start + timedelta(seconds=span_seconds)
        expected_end_ts = _utc_epoch_seconds(now_utc)
        if diagnostics is not None:
            diagnostics["range_fetch"] = {
                "provider_bounded": False,
                "provider_start": _format_time_minimal(
                    _utc_epoch_seconds(from_date_internal)
                ),
                "requested_start": _format_time_minimal(
                    _utc_epoch_seconds(from_date)
                ),
                "requested_end": _format_time_minimal(expected_end_ts),
                "requested_end_source": "wall_clock_now",
                "provider_row_budget": requested_rows,
            }

        def _fetch():
            if last_n_requested:
                return _fetch_trailing(now_utc, from_date_internal)
            return _fetch_forward(to_date, now_utc, scan_start)

    elif end_datetime:
        to_date, to_date_error = _parse_fetch_datetime_arg(
            end_datetime,
            end_bound=True,
            timeframe=timeframe,
        )
        if to_date_error:
            return None, to_date_error
        if snapshot is not None:
            to_date = min(to_date, snapshot)
        if to_date < _MT5_HISTORY_QUERY_MIN:
            return None, (
                f"end datetime {end_datetime} is before MT5's supported history "
                "boundary (1970-01-01T00:00:00Z)."
            )
        seconds_per_bar, timeframe_error = _resolve_fetch_timeframe_seconds(timeframe)
        if timeframe_error:
            return None, timeframe_error
        expected_end_ts = _utc_epoch_seconds(to_date)

        def _fetch():
            return _fetch_trailing(to_date)

    else:
        utc_now = datetime.now(dt_timezone.utc)
        seconds_per_bar, timeframe_error = _resolve_fetch_timeframe_seconds(timeframe)
        if timeframe_error:
            return None, timeframe_error
        expected_end_ts = _utc_epoch_seconds(utc_now)

        def _fetch():
            return _copy_rates_from(
                utc_now,
                candles + warmup_bars + extra_bars,
            )

    wall_clock_ts = _utc_epoch_seconds(datetime.now(dt_timezone.utc))
    range_query = bool(start_datetime or end_datetime)
    explicit_now_end = str(end_datetime or "").strip().casefold() == "now"
    live_range = bool(
        range_query
        and (
            expected_end_ts >= wall_clock_ts
            or explicit_now_end
            or (start_datetime and not end_datetime)
        )
    )
    freshness_reference_ts = wall_clock_ts if live_range else expected_end_ts

    def _fetch_synchronized() -> Any:
        deadline = time.monotonic() + HISTORY_SYNC_TIMEOUT
        while True:
            rows = _fetch()
            newer_quote = None
            # The first N bars after a start date are complete without the newest ones.
            wants_newest = not page_filled and (live_range or not range_query)
            if retry and wants_newest and rows is not None and len(rows) > 0:
                newer_quote = _quote_after_last_bar(
                    symbol, timeframe, rows[-1]["time"], symbol_info=symbol_info, gateway=gateway,
                )
            if diagnostics is not None:
                diagnostics["newer_quote_epoch"] = newer_quote
            if newer_quote is None or time.monotonic() >= deadline:
                return rows
            time.sleep(HISTORY_SYNC_POLL)

    attempts = FETCH_RETRY_ATTEMPTS if retry else 1
    rates = None
    stale_last_t: Optional[float] = None
    stale_forming_t: Optional[float] = None
    freshness_cutoff: Optional[float] = None
    for idx in range(attempts):
        try:
            rates = _fetch_synchronized()
        except _RateDataShapeError as exc:
            return None, exc.payload
        except OSError as exc:
            if exc.errno == errno.EINVAL:
                return None, _MT5_INVALID_DATE_RANGE_ERROR
            raise
        if rates is not None and len(rates) > 0:
            last_t = rates[-1]["time"]
            freshness_policy_bars = (
                SANITY_BARS_TOLERANCE + int(not include_incomplete) if range_query else 1
            )
            if range_query:
                freshness_cutoff = (
                    freshness_reference_ts
                    - seconds_per_bar * freshness_policy_bars
                )
            else:
                freshness_cutoff = _latest_candle_freshness_cutoff(
                    reference_epoch=freshness_reference_ts,
                    timeframe=timeframe,
                    seconds_per_bar=seconds_per_bar,
                )
            tail_is_forming = _is_last_bar_forming(
                rates, timeframe, current_time_epoch=wall_clock_ts
            )
            if tail_is_forming and include_incomplete:
                # The forming bar itself proves the feed reached its open
                # time; completed-bar freshness is attached after it is
                # excluded, while live output gets last-tick freshness.
                last_completed_epoch = float(last_t)
                last_completed_open = float(last_t)
            elif tail_is_forming and len(rates) >= 2:
                last_completed_epoch = bar_close_epoch(
                    rates[-2]["time"], timeframe
                )
                last_completed_open = float(rates[-2]["time"])
            elif tail_is_forming:
                last_completed_epoch = None
                last_completed_open = None
            else:
                last_completed_epoch = bar_close_epoch(last_t, timeframe)
                last_completed_open = float(last_t)
            freshness_meta = _build_candle_freshness_diagnostics(
                last_bar_epoch=last_completed_epoch,
                expected_end_epoch=expected_end_ts,
                freshness_cutoff_epoch=freshness_cutoff,
                data_freshness_reference_epoch=freshness_reference_ts,
                timestamp_reference_epoch=wall_clock_ts,
            )
            freshness_meta["last_bar_open_epoch"] = last_completed_open
            _attach_candle_timestamp_skew(
                freshness_meta,
                observed_epoch=last_t,
                reference_epoch=wall_clock_ts,
                basis="latest_bar_open",
            )
            if live_range:
                if last_completed_epoch is not None:
                    freshness_meta["query_end_gap_seconds"] = round(
                        max(0.0, expected_end_ts - last_completed_epoch),
                        3,
                    )
                freshness_meta["query_end_gap_anchor"] = (
                    FRESHNESS_ANCHOR_QUERY_EXPECTED_END
                )
                freshness_meta["query_end_gap_metric"] = (
                    FRESHNESS_METRIC_REQUESTED_RANGE_END_GAP
                )
            if live_range:
                freshness_meta["data_freshness_anchor"] = FRESHNESS_ANCHOR_WALL_CLOCK
                freshness_meta["data_freshness_metric"] = (
                    FRESHNESS_METRIC_LAST_COMPLETED_BAR_AGE
                )
            elif range_query:
                freshness_meta["data_freshness_anchor"] = (
                    FRESHNESS_ANCHOR_QUERY_EXPECTED_END
                )
                freshness_meta["data_freshness_metric"] = (
                    FRESHNESS_METRIC_REQUESTED_RANGE_END_GAP
                )
            else:
                freshness_meta["data_freshness_anchor"] = FRESHNESS_ANCHOR_WALL_CLOCK
                freshness_meta["data_freshness_metric"] = (
                    FRESHNESS_METRIC_LAST_COMPLETED_BAR_AGE
                )
            if diagnostics is not None:
                diagnostics["freshness"] = freshness_meta
            if not sanity_check:
                break
            if bool(freshness_meta.get("last_bar_within_policy_window")):
                stale_last_t = None
                stale_forming_t = None
                break
            if _relax_live_completed_bar_freshness(
                symbol=symbol,
                rates=rates,
                timeframe=timeframe,
                expected_end_ts=expected_end_ts,
                start_datetime=start_datetime,
                end_datetime=end_datetime,
                freshness_meta=freshness_meta,
                symbol_info=symbol_info,
            ):
                stale_last_t = None
                stale_forming_t = None
                break
            if _session_break_explains_latest_n_freshness(
                symbol=symbol,
                timeframe=timeframe,
                last_completed_epoch=last_completed_epoch,
                last_completed_open=last_completed_open,
                freshness_cutoff=freshness_cutoff,
                next_bar_open_epoch=float(last_t) if tail_is_forming else None,
                start_datetime=start_datetime,
                end_datetime=end_datetime,
                freshness_meta=freshness_meta,
                symbol_info=symbol_info,
            ):
                stale_last_t = None
                stale_forming_t = None
                break
            stale_last_t = (
                last_completed_open
                if last_completed_open is not None
                else float(last_t)
            )
            stale_forming_t = float(last_t) if tail_is_forming else None
        if retry and idx < (attempts - 1):
            time.sleep(FETCH_RETRY_DELAY)
    if (
        sanity_check
        and stale_last_t is not None
        and freshness_cutoff is not None
        and rates is not None
        and len(rates) > 0
    ):
        message = (
            f"Data appears stale for {symbol} {timeframe}: latest completed bar is "
            f"from {_format_time_minimal(stale_last_t)}. Market may be closed; "
            "set allow_stale=true to retrieve the latest "
            "available completed historical bars."
        )
        freshness_meta = (
            diagnostics.get("freshness")
            if isinstance(diagnostics, dict)
            else None
        )
        if (
            isinstance(freshness_meta, dict)
            and freshness_meta.get("timestamp_in_future") is True
        ):
            message = (
                f"Data appears stale for {symbol} {timeframe}: the latest candle "
                f"timestamp is {freshness_meta.get('timestamp_skew_seconds')}s ahead "
                "of the wall clock. Correct MT5 time alignment before using the feed; "
                "set allow_stale=true only to inspect the anomalous history."
            )
        if stale_forming_t is not None:
            message += (
                f" A forming bar at {_format_time_minimal(stale_forming_t)} was "
                "observed and skipped; pass include_incomplete=true to include it."
            )
        return None, message
    return rates, None


def _mt5_history_start_with_warmup(
    start: datetime,
    warmup_seconds: int,
) -> datetime:
    """Subtract warmup without crossing MT5's Unix-time query boundary."""
    if start <= _MT5_HISTORY_QUERY_MIN:
        return _MT5_HISTORY_QUERY_MIN
    available_seconds = (start - _MT5_HISTORY_QUERY_MIN).total_seconds()
    bounded_warmup = min(max(0.0, float(warmup_seconds)), available_seconds)
    return start - timedelta(seconds=bounded_warmup)


def _resolve_fetch_timeframe_seconds(timeframe: TimeframeLiteral) -> tuple[Optional[int], Optional[str]]:
    seconds_per_bar = TIMEFRAME_SECONDS.get(timeframe)
    if not seconds_per_bar:
        return None, f"Unable to determine timeframe seconds for {timeframe}"
    return int(seconds_per_bar), None


def _collect_candle_time_alignment(
    symbol: str,
    *,
    timeframe: TimeframeLiteral,
    start_datetime: Optional[str],
    end_datetime: Optional[str],
) -> Optional[Dict[str, Any]]:
    broker_time_check_enabled = bool(
        getattr(mt5_config, "broker_time_check_enabled", False)
    )
    if not broker_time_check_enabled or start_datetime or end_datetime:
        return None
    broker_time_check_ttl_seconds = int(
        getattr(mt5_config, "broker_time_check_ttl_seconds", 60) or 60
    )
    probe_timeframe = "M1" if timeframe != "M1" else timeframe
    try:
        return get_cached_mt5_time_alignment(
            symbol=symbol,
            probe_timeframe=probe_timeframe,
            ttl_seconds=broker_time_check_ttl_seconds,
        )
    except Exception as exc:
        return {
            "symbol": str(symbol),
            "probe_timeframe": probe_timeframe,
            "status": "unavailable",
            "reason": "inspection_failed",
            "error": str(exc),
        }


def _format_rate_times(epoch_series: pd.Series, *, use_client_tz: bool) -> pd.Series:
    epochs = pd.to_numeric(epoch_series, errors="coerce")
    dt_series = pd.to_datetime(epochs, unit="s", utc=True, errors="coerce")

    if use_client_tz:
        try:
            target_tz = mt5_config.get_client_tz()
            if target_tz is None:
                target_tz = datetime.now().astimezone().tzinfo
            if target_tz is not None:
                dt_series = dt_series.dt.tz_convert(target_tz)
        except Exception:
            pass

    formatted = dt_series.map(
        lambda value: (
            _format_datetime_minute_explicit(value.to_pydatetime(warn=False))
            if pd.notna(value)
            else None
        )
    )
    if bool(formatted.isna().any()):
        formatter = _format_time_minimal_local if use_client_tz else _format_time_minimal
        fallback = epochs.map(lambda value: formatter(float(value)) if pd.notna(value) else None)
        formatted = formatted.where(~formatted.isna(), fallback)
    return formatted


def _build_rates_df(
    rates: Any,
    use_client_tz: bool,
    *,
    format_time: bool = True,
) -> pd.DataFrame:
    """Normalize raw MT5 rates into a DataFrame with epoch and display time columns."""
    df = _rates_to_df(rates)
    df['__epoch'] = df['time']
    if format_time:
        df["time"] = _format_rate_times(
            df["time"],
            use_client_tz=use_client_tz,
        )
    if 'volume' not in df.columns and 'tick_volume' in df.columns:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            df['volume'] = df['tick_volume']
            df.attrs['volume_source'] = 'tick_volume'
    return df


def _trim_df_to_target(
    df: pd.DataFrame,
    start_datetime: Optional[str],
    end_datetime: Optional[str],
    candles: int,
    *,
    copy_rows: bool = True,
    timeframe: Optional[str] = None,
    range_selection: Optional[str] = None,
) -> pd.DataFrame:
    keep_latest = str(range_selection or "").strip().lower() == "last_n"
    if timeframe in CALENDAR_TIMEFRAMES and (
        _is_calendar_query_bound(start_datetime)
        or _is_calendar_query_bound(end_datetime)
    ):
        out = _trim_calendar_bars_to_session_dates(
            df,
            start_datetime=start_datetime,
            end_datetime=end_datetime,
            timeframe=str(timeframe),
        )
        if start_datetime and not end_datetime and len(out) > candles:
            out = out.iloc[-candles:] if keep_latest else out.iloc[:candles]
        elif end_datetime and not start_datetime and len(out) > candles:
            out = out.iloc[-candles:]
        return out.copy() if copy_rows else out
    if start_datetime and end_datetime:
        from_dt = _parse_start_datetime(start_datetime)
        to_dt = _parse_end_datetime(end_datetime)
        if not from_dt or not to_dt:
            out = df.iloc[0:0]
            return out.copy() if copy_rows else out
        target_from = _utc_epoch_seconds(from_dt)
        target_to = _utc_epoch_seconds(to_dt)
        end_epochs = df["__epoch"]
        if timeframe and not _is_calendar_query_bound(end_datetime):
            end_epochs = df["__epoch"].map(
                lambda value: bar_close_epoch(float(value), str(timeframe))
            )
        out = df.loc[
            (df["__epoch"] >= target_from) & (end_epochs <= target_to)
        ]
    elif start_datetime:
        from_dt = _parse_start_datetime(start_datetime)
        if not from_dt:
            out = df.iloc[0:0]
            return out.copy() if copy_rows else out
        target_from = _utc_epoch_seconds(from_dt)
        out = df.loc[df['__epoch'] >= target_from]
        if len(out) > candles:
            out = out.iloc[-candles:] if keep_latest else out.iloc[:candles]
    elif end_datetime:
        to_dt = _parse_end_datetime(end_datetime)
        if not to_dt:
            out = df.iloc[0:0]
            return out.copy() if copy_rows else out
        target_to = _utc_epoch_seconds(to_dt)
        end_epochs = df["__epoch"]
        if timeframe and not _is_calendar_query_bound(end_datetime):
            end_epochs = df["__epoch"].map(
                lambda value: bar_close_epoch(float(value), str(timeframe))
            )
        out = df.loc[end_epochs <= target_to]
        if len(out) > candles:
            out = out.iloc[-candles:]
    else:
        out = df.iloc[-candles:] if len(df) > candles else df
    return out.copy() if copy_rows else out


def _eligible_range_count(
    rates: Any,
    timeframe: str,
    start: Optional[str],
    end: Optional[str],
    *,
    include_incomplete: bool,
    snapshot: Optional[datetime] = None,
) -> int:
    """Count distinct, valid target bars before a one-sided range trims to limit."""
    if not len(rates):
        return 0
    frame = _build_rates_df(rates, False, format_time=False)
    try:
        frame, _ = validate_and_clean_ohlcv_frame(frame, epoch_col="__epoch")
    except ValueError as exc:
        raise _RateDataShapeError(build_error_payload(
            str(exc), code="data_shape_invalid", operation="data_fetch_candles",
        )) from exc
    if frame.empty:
        return 0
    eligible = _trim_df_to_target(
        frame, start, end, len(frame),
        copy_rows=False, timeframe=timeframe, range_selection="last_n",
    )
    if not include_incomplete:
        clock = _resolve_live_bar_reference_epoch(None, timeframe)
        eligible, _ = _drop_incomplete_tail_df(
            eligible, timeframe,
            current_time_epoch=min(clock, snapshot.timestamp()) if snapshot is not None else clock,
        )
    return len(eligible)


def _next_calendar_period_date(value: Any, timeframe: str):
    if timeframe == "D1":
        return value + timedelta(days=1)
    if timeframe == "W1":
        return value + timedelta(days=7)
    if value.month == 12:
        return value.replace(year=value.year + 1, month=1, day=1)
    return value.replace(month=value.month + 1, day=1)


def _trim_calendar_bars_to_session_dates(
    df: pd.DataFrame,
    *,
    start_datetime: Optional[str],
    end_datetime: Optional[str],
    timeframe: str,
) -> pd.DataFrame:
    """Match date-only D1/W1/MN1 bounds to broker calendar periods.

    MT5 stamps these bars at the broker session open, which commonly falls on
    the previous UTC date. Instant-bearing bounds retain their UTC semantics;
    ISO date-only and natural calendar-period bounds use this overlap rule.
    """
    broker_tz = _broker_calendar_timezone()
    if broker_tz is None:
        return df.iloc[0:0]

    mask = pd.Series(True, index=df.index, dtype=bool)
    epoch_column = "__epoch" if "__epoch" in df.columns else "time"
    session_dates = df[epoch_column].map(
        lambda epoch: datetime.fromtimestamp(
            float(epoch), tz=dt_timezone.utc
        ).astimezone(broker_tz).date()
    )
    period_end_dates = session_dates.map(
        lambda value: _next_calendar_period_date(value, timeframe)
    )

    if start_datetime:
        if _is_calendar_query_bound(start_datetime):
            requested_start_bound = _parse_candle_calendar_bound(
                start_datetime,
                timeframe=timeframe,
                end_bound=False,
            )
            if requested_start_bound is None:
                return df.iloc[0:0]
            requested_start = requested_start_bound.astimezone(broker_tz).date()
            mask &= period_end_dates > requested_start
        else:
            parsed_start = _parse_start_datetime(start_datetime)
            if parsed_start is None:
                return df.iloc[0:0]
            mask &= df[epoch_column] >= _utc_epoch_seconds(parsed_start)
    if end_datetime:
        if _is_calendar_query_bound(end_datetime):
            requested_end_bound = _parse_candle_calendar_bound(
                end_datetime,
                timeframe=timeframe,
                end_bound=True,
            )
            if requested_end_bound is None:
                return df.iloc[0:0]
            requested_end = requested_end_bound.astimezone(broker_tz).date()
            mask &= session_dates <= requested_end
        else:
            parsed_end = _parse_end_datetime(end_datetime)
            if parsed_end is None:
                return df.iloc[0:0]
            target_end = _utc_epoch_seconds(parsed_end)
            close_epochs = df[epoch_column].map(
                lambda value: bar_close_epoch(float(value), timeframe)
            )
            mask &= close_epochs <= target_end
    return df.loc[mask]


def _normalize_indicator_spec(indicators: Optional[List[IndicatorSpec]]) -> Optional[str]:
    """Normalize indicator input into the compact internal string format."""
    if indicators is None:
        return None

    source: Any = indicators
    if isinstance(source, str):
        payload = source.strip()
        if payload.startswith('[') or payload.startswith('{'):
            try:
                source = json.loads(payload)
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid indicator JSON: {exc}") from exc

    if isinstance(source, (list, tuple)):
        parts: List[str] = []
        for item in source:
            if isinstance(item, dict) and 'name' in item:
                name = str(item.get('name'))
                params = item.get('params') or []
                if isinstance(params, (list, tuple)) and len(params) > 0:
                    args_str = ",".join(str(coerce_scalar(str(param))) for param in params)
                    parts.append(f"{name}({args_str})")
                elif isinstance(params, dict) and len(params) > 0:
                    args_str = ",".join(
                        f"{str(key).strip()}={coerce_scalar(str(param))}"
                        for key, param in params.items()
                        if str(key).strip()
                    )
                    parts.append(f"{name}({args_str})" if args_str else name)
                else:
                    parts.append(name)
            else:
                parts.append(str(item))
        return ",".join(parts)

    return str(source)


def _normalize_indicator_spec_for_display(ti_spec: Optional[str]) -> str:
    text = str(ti_spec or "").strip()
    if not text:
        return ""
    return re.sub(r"(?<![\d.])([+-]?\d+)\.0(?!\d)", r"\1", text)


def _display_indicator_column_name(column: str) -> str:
    text = str(column or "")
    if text.startswith("ATRr_"):
        text = "ATR_" + text[len("ATRr_") :]
    text = re.sub(r"^MACD([a-z])_", r"MACD_\1_", text)
    text = _normalize_indicator_spec_for_display(text)
    return text.replace(".", "_").lower()


def _normalize_indicator_columns_for_display(
    df: pd.DataFrame,
    columns: List[str],
) -> List[str]:
    if not columns:
        return []

    rename_map: Dict[str, str] = {}
    normalized: List[str] = []
    for column in columns:
        old_name = str(column)
        new_name = _display_indicator_column_name(old_name)
        normalized_name = old_name
        if new_name != old_name:
            if old_name in df.columns and new_name not in df.columns and new_name not in rename_map.values():
                rename_map[old_name] = new_name
                normalized_name = new_name
        normalized.append(normalized_name)

    if rename_map:
        df.rename(columns=rename_map, inplace=True)
    return normalized


def _extend_unique_headers(headers: List[str], columns: List[str]) -> None:
    for column in columns:
        if column not in headers:
            headers.append(column)


def _build_candle_headers(
    rates: Any,
    ohlcv: Optional[str],
    *,
    include_spread: bool = False,
) -> List[str]:
    """Build the initial candle header set before transforms add derived columns."""
    def _volume_values(field: str) -> List[int]:
        values: List[int] = []
        for rate in rates:
            try:
                value = rate[field]
            except (IndexError, KeyError, TypeError, ValueError):
                value = 0
            try:
                values.append(int(value))
            except (TypeError, ValueError, OverflowError):
                values.append(0)
        return values

    tick_volumes = _volume_values("tick_volume")
    real_volumes = _volume_values("real_volume")

    has_tick_volume = len(set(tick_volumes)) > 1 or any(value != 0 for value in tick_volumes)
    has_real_volume = len(set(real_volumes)) > 1 or any(value != 0 for value in real_volumes)
    requested = _normalize_ohlcv_arg(ohlcv)

    headers = ["time"]
    if requested is not None:
        if "O" in requested:
            headers.append("open")
        if "H" in requested:
            headers.append("high")
        if "L" in requested:
            headers.append("low")
        if "C" in requested:
            headers.append("close")
        if "V" in requested:
            headers.append("tick_volume")
        if include_spread:
            headers.append("spread_points")
        return headers

    headers.extend(["open", "high", "low", "close"])
    if has_tick_volume:
        headers.append("tick_volume")
    if has_real_volume:
        headers.append("real_volume")
    if include_spread:
        headers.append("spread_points")
    return headers


def _candle_volume_metadata(headers: List[str]) -> Dict[str, Any]:
    meta: Dict[str, Any] = {}
    units: Dict[str, str] = {}
    if "tick_volume" in headers:
        meta["volume_type"] = TICK_VOLUME_UNIT
        meta["volume_note"] = (
            "MT5 tick_volume counts bid-price updates for the bar, not every "
            "quote update and not exchange traded volume."
        )
        meta["tick_volume_event_basis"] = TICK_VOLUME_EVENT_BASIS
        meta["tick_volume_tape_equivalent"] = TICK_VOLUME_TAPE_EQUIVALENT
        meta["tick_volume_comparison_note"] = TICK_VOLUME_COMPARISON_NOTE
        units["tick_volume"] = TICK_VOLUME_UNIT
    if "real_volume" in headers:
        meta["real_volume_type"] = "traded_volume"
        units["real_volume"] = "traded_volume"
    if "spread" in headers:
        units["spread"] = "absolute_price"
    if "spread_points" in headers:
        units["spread_points"] = "broker_points"
    if units:
        meta["units"] = units
    return meta


def _normalize_candle_spread_columns(
    df: pd.DataFrame,
    headers: List[str],
    *,
    price_point: Optional[float],
) -> None:
    """Expose MT5 candle spread with explicit price and point units."""
    if "spread_points" not in df.columns and "spread" in df.columns:
        df.rename(columns={"spread": "spread_points"}, inplace=True)
    if "spread_points" not in df.columns:
        return
    spread_points = pd.to_numeric(df["spread_points"], errors="coerce")
    spread_available = spread_points.notna() & spread_points.gt(0.0)
    df["spread_available"] = spread_available
    df["spread_points"] = spread_points.astype(object).where(
        spread_available,
        None,
    )
    if "spread_points" not in headers:
        headers.append("spread_points")
    if "spread_available" not in headers:
        headers.append("spread_available")
    if price_point is None or price_point <= 0.0:
        return
    df["spread"] = (spread_points * float(price_point)).astype(object).where(
        spread_available,
        None,
    )
    if "spread" not in headers:
        headers.insert(headers.index("spread_points"), "spread")


def _candle_time_convention_metadata(timeframe: str) -> Dict[str, str]:
    tf = str(timeframe or "").strip().upper()
    if tf in CALENDAR_TIMEFRAMES:
        return {
            "bar_time_convention": "bar_open_time",
            "bar_time_note": (
                "MT5 daily, weekly, and monthly candle time is the broker/server "
                "bar open time; it may not be UTC midnight."
            ),
        }
    return {"bar_time_convention": "bar_open_time"}


def _validate_ohlcv_selection(ohlcv: Optional[str]) -> Optional[str]:
    if ohlcv is None or str(ohlcv).strip() == "":
        return None
    try:
        if _normalize_ohlcv_arg(ohlcv) is not None:
            return None
    except ValueError as exc:
        return str(exc)
    return (
        "Invalid ohlcv value. Use all, ohlcv, ohlc, close/price, compact "
        "letters from o/h/l/c/v, or comma-separated names such as "
        "open,high,low,close,volume."
    )


def _append_denoise_application(
    denoise_apps: List[Dict[str, Any]],
    source_spec: Any,
    *,
    default_when: str,
    default_causality: str,
    default_keep_original: bool,
    added_columns: List[str],
    overwritten_columns: List[str],
    ohlc_geometry_repaired: int = 0,
) -> None:
    if not added_columns and not overwritten_columns:
        return
    try:
        denoise_meta = dict(source_spec or {})
        columns = denoise_meta.get('columns', 'close')
        keep_original = bool(denoise_meta.get('keep_original', default_keep_original))
        application = {
            'method': str(denoise_meta.get('method', 'none')).lower(),
            'when': str(denoise_meta.get('when', default_when)).lower(),
            'causality': str(denoise_meta.get('causality', default_causality)),
            'keep_original': keep_original,
            'columns': columns,
            'params': denoise_meta.get('params') or {},
            'added_columns': added_columns,
            'overwrote_columns': overwritten_columns,
        }
        if ohlc_geometry_repaired > 0:
            application['ohlc_geometry_repaired'] = int(ohlc_geometry_repaired)
        denoise_apps.append(application)
    except Exception:
        pass


def _denoise_history_context(
    denoise: Optional[DenoiseSpec],
) -> Optional[Dict[str, Any]]:
    """Return method-specific history needed for stable denoise output."""
    normalized = _normalize_denoise_spec(denoise, default_when="pre_ti")
    if not normalized:
        return None
    method = str(normalized.get("method") or "none").strip().lower()
    params = dict(normalized.get("params") or {})
    require_filter_inputs(method, params)
    causality = str(normalized.get("causality") or "causal").strip().lower()
    context: Dict[str, Any] = {
        "method": method,
        "causality": causality,
        "warmup_bars": 0,
    }
    if method == "ema":
        alpha = ema_alpha(params)
        tolerance = 1e-8
        settling_bars = math.ceil(math.log(tolerance) / math.log1p(-alpha)) if alpha < 1 else 0
        context.update({
            "alpha": alpha,
            "seed_weight_tolerance": tolerance,
            "initialization": "first_fetched_value",
            "warmup_bars": min(settling_bars, 100_000),
            "recommended_bars": settling_bars + 1,
        })
    elif method == "butterworth" and causality == "zero_phase":
        order = max(1, int(params.get("order", 4)))
        btype = str(params.get("btype") or "low").strip().lower()
        coefficient_count = (
            2 * order + 1
            if btype in {"band", "bandpass", "bandstop"}
            else order + 1
        )
        configured_padlen = params.get("padlen")
        padlen = (
            max(0, int(configured_padlen))
            if configured_padlen is not None
            else 3 * coefficient_count
        )
        context["minimum_bars"] = padlen + 1
        context["warmup_bars"] = padlen + 1
    elif method in {"kalman", "kalman_robust"}:
        context["recommended_bars"] = 20
        context["warmup_bars"] = 20
    elif method in {"sma", "median", "hampel", "beta"}:
        window = params["window"]
        context["warmup_bars"] = window // 2 if causality == "zero_phase" else window - 1
        context["recommended_bars"] = window
    elif method in {"gaussian", "bilateral"}:
        scale = params["sigma"] if method == "gaussian" else params["sigma_s"]
        radius = scale * params["truncate"]
        context["warmup_bars"] = int(radius + 0.5) if method == "gaussian" else max(1, round(radius))
    elif method in {"lms", "rls", "whittaker"}:
        # The adaptive predictor needs a full lag vector before its first
        # estimate. An order-d difference also needs d+1 observations.
        context["warmup_bars"] = params["order"]
        context["minimum_bars"] = params["order"] + 1
    elif method in {"stl", "ssa"}:
        width = params["period"] if method == "stl" else params["window"]
        # Aim for two cycles (STL) or a full-width trajectory (SSA). Both
        # backends need more history than the requested period/window.
        context["minimum_bars"] = max(4 if method == "ssa" else 3, width + 1)
        context["recommended_bars"] = 2 * width
        context["warmup_bars"] = min(100_000, 2 * width - 1)
    elif method == "savgol" and causality == "zero_phase":
        width = params["window"] | 1
        context["minimum_bars"] = width
        context["warmup_bars"] = width - 1
    elif method in {"savgol", "kama", "preaverage"}:
        window = params["window"]
        context["warmup_bars"] = window
        context["recommended_bars"] = window
    elif method == "supersmoother":
        period = max(2, int(params.get("period", 10)))
        context["warmup_bars"] = period
        context["recommended_bars"] = period
    return context


def _latest_indicator_values_missing(df: pd.DataFrame, columns: List[str]) -> bool:
    return bool(len(df) and (any(c not in df for c in columns) or _indicator_gaps(df.tail(1), columns)))


def _apply_stage_denoise(
    df: pd.DataFrame,
    headers: List[str],
    denoise: Optional[DenoiseSpec],
    denoise_apps: List[Dict[str, Any]],
    *,
    when: str,
    require_explicit_when: bool = False,
) -> None:
    if not denoise:
        return
    if require_explicit_when and not (
        isinstance(denoise, dict) and denoise.get("when") not in (None, "")
    ):
        return

    normalized = _normalize_denoise_spec(denoise, default_when=when)
    if not normalized or str(normalized.get("when", when)).lower() != when:
        return
    added_columns = apply_denoise_util(df, normalized)
    last_application = df.attrs.get("denoise_last_application")
    overwritten_columns = (
        list(last_application.get("overwrote_columns") or [])
        if isinstance(last_application, dict)
        else []
    )
    ohlc_geometry_repaired = (
        int(last_application.get("ohlc_geometry_repaired") or 0)
        if isinstance(last_application, dict)
        else 0
    )
    _extend_unique_headers(headers, added_columns)
    _append_denoise_application(
        denoise_apps,
        normalized,
        default_when=when,
        default_causality="causal",
        default_keep_original=True,
        added_columns=added_columns,
        overwritten_columns=overwritten_columns,
        ohlc_geometry_repaired=ohlc_geometry_repaired,
    )


def _apply_indicator_stage(
    df: pd.DataFrame,
    headers: List[str],
    ti_spec: Optional[str],
    denoise: Optional[DenoiseSpec],
) -> List[str]:
    ti_cols: List[str] = []
    if not ti_spec:
        return ti_cols
    if any(name == "vwap" for name, _, _ in _parse_ti_specs(ti_spec)):
        df.attrs["require_vwap_session_start"] = True

    # A suffix alone is not evidence that this stage created a column.
    # The pre-TI application records its outputs only after a successful run.
    spec = _normalize_denoise_spec(denoise, default_when="pre_ti")
    application = df.attrs.get("denoise_last_application") or {}
    pre_ti = spec and spec["method"] != "none" and spec["when"] == "pre_ti"
    added = set(application.get("added_columns", ())) if pre_ti else set()
    overwritten = set(application.get("overwrote_columns", ())) if pre_ti else set()
    suffix = str((spec or {}).get("suffix") or "_dn")
    denoised_sources = {
        column: df[f"{column}{suffix}"].copy()
        for column in ("open", "high", "low", "close", "real_volume", "volume", "tick_volume")
        if column in df.columns and f"{column}{suffix}" in added
    }
    original_sources = {
        column: df[column].copy() for column in denoised_sources
    }
    filtered = set(denoised_sources) | overwritten
    # An explicitly transformed volume alias is now its own input. Otherwise
    # the broker tick series takes precedence over its stale synthetic copy.
    filtered_alias = "volume" in filtered and df.attrs.get("volume_source") == "tick_volume"
    try:
        if filtered_alias:
            df.attrs.pop("volume_source")
        for column, values in denoised_sources.items():
            df[column] = values
        columns_before = {str(column) for column in df.columns}
        reported_columns = [
            str(column) for column in _apply_ta_indicators(df, ti_spec)
        ]
    finally:
        if filtered_alias and "volume" not in overwritten:
            df.attrs["volume_source"] = "tick_volume"
        for column, values in original_sources.items():
            df[column] = values
    created_columns = [
        str(column) for column in df.columns if str(column) not in columns_before
    ]
    ti_cols = list(dict.fromkeys([*reported_columns, *created_columns]))
    raw_columns = ti_cols
    inputs = df.attrs.get("indicator_inputs", {})
    display_names = _normalize_indicator_columns_for_display(df, ti_cols)
    affected = {
        display for column, display in zip(ti_cols, display_names)
        if filtered.intersection(inputs.get(column, filtered))
    }
    df.attrs["indicator_inputs_denoised"] = bool(affected)
    ti_cols = display_names
    if denoised_sources and affected:
        rename_map: Dict[str, str] = {}
        renamed_columns: List[str] = []
        for column in ti_cols:
            denoised_name = (
                column if column not in affected or column.endswith(suffix) else f"{column}{suffix}"
            )
            if (
                denoised_name != column
                and column in df.columns
                and denoised_name not in df.columns
                and denoised_name not in rename_map.values()
            ):
                rename_map[column] = denoised_name
                renamed_columns.append(denoised_name)
            else:
                renamed_columns.append(column)
        if rename_map:
            df.rename(columns=rename_map, inplace=True)
        ti_cols = renamed_columns
    for attribute in ("rsi_scales", "indicator_backends"):
        metadata = df.attrs.get(attribute)
        if metadata:
            df.attrs[attribute] = {
                display: metadata[raw] for raw, display in zip(raw_columns, ti_cols, strict=True)
                if raw in metadata
            }
    _extend_unique_headers(headers, ti_cols)

    return ti_cols


def _indicator_gaps(df: pd.DataFrame, columns: List[str]) -> Dict[str, pd.Series]:
    """Locate missing calculations, excluding intentionally inactive signal legs."""
    gaps = {}
    names = {str(column).lower(): column for column in columns if column in df}
    for column in columns:
        if column not in df:
            continue
        name = str(column).lower()
        family, _, suffix = name.partition("_")
        # These bands have a separate continuous indicator. TD Sequential
        # can legitimately signal neither up nor down on the same candle.
        if name.startswith("td_seq_"):
            if "td_first_epoch" in df.attrs:
                warmup = df["__epoch"] < df.attrs["td_first_epoch"]
                if warmup.any():
                    gaps[column] = warmup
            continue
        if family in {"supertl", "superts", "hilol", "hilos", "qqel", "qqes"}:
            continue
        missing = df[column].isna()
        if family in {"psarl", "psars"}:
            # PSAR has no continuous price column; one side must be present.
            peer = names.get(f"{'psarl' if family == 'psars' else 'psars'}_{suffix}")
            if peer is not None:
                missing &= df[peer].isna()
        if missing.any():
            gaps[column] = missing
    return gaps


def _drop_incomplete_indicator_rows(
    df: pd.DataFrame,
    ti_cols: List[str],
) -> Tuple[pd.DataFrame, int, List[str]]:
    gaps = _indicator_gaps(df, ti_cols)
    if not gaps:
        return df, 0, []
    missing_mask = pd.DataFrame(gaps).any(axis=1)
    return df.loc[~missing_mask].copy(), int(missing_mask.sum()), list(gaps)


def _prepare_candle_window(
    rates: Any,
    *,
    use_client_tz: bool,
    headers: List[str],
    include_spread: bool,
    price_point: Optional[float],
    timeframe: str,
    completion_epoch: Optional[float],
    start: Optional[str],
    end: Optional[str],
    limit: int,
    range_selection: Optional[str],
) -> Tuple[pd.DataFrame, List[str], int, int]:
    """Resolve revisions and bar completion before any stateful transform."""
    df = _build_rates_df(rates, use_client_tz, format_time=False)
    if include_spread:
        _normalize_candle_spread_columns(df, headers, price_point=price_point)
    original_count = len(df)
    df, notices = validate_and_clean_ohlcv_frame(df, epoch_col="__epoch")
    clean_count = len(df)
    if completion_epoch is not None:
        df, trimmed = _drop_incomplete_tail_df(df, timeframe, current_time_epoch=completion_epoch)
        if trimmed:
            df = df.copy()
    unfinished = clean_count - len(df)
    if start or end:
        # Keep left-hand warmup, but never let a zero-phase filter use
        # a bar outside the right edge of the requested historical window.
        target = _trim_df_to_target(
            df, start, end, limit, copy_rows=False, timeframe=timeframe, range_selection=range_selection,
        )
        if target.empty:
            df = df.iloc[:0]
        elif target.index[-1] != df.index[-1]:
            df = df.loc[:target.index[-1]].copy()
    return df, notices, original_count - clean_count, unfinished


def _rebuild_candle_indicator_window(
    df: pd.DataFrame,
    *,
    denoise: Optional[DenoiseSpec],
    ti_spec: Optional[str],
    headers: List[str],
    applications: List[Dict[str, Any]],
) -> List[str]:
    """Run both filter stages against the cleaned retry snapshot."""
    _apply_stage_denoise(df, headers, denoise, applications, when="pre_ti")
    ti_cols = _apply_indicator_stage(df, headers, ti_spec, denoise)
    _apply_stage_denoise(df, headers, denoise, applications, when="post_ti", require_explicit_when=True)
    return ti_cols


def _describe_session_gap(
    previous_epoch: float,
    current_epoch: float,
    *,
    expected_bar_seconds: float,
    use_client_tz: bool,
) -> Optional[Dict[str, Any]]:
    """Describe a discontinuity between two observed broker bars."""
    prev_t = float(previous_epoch)
    curr_t = float(current_epoch)
    if not (math.isfinite(prev_t) and math.isfinite(curr_t)):
        return None
    gap_seconds = float(curr_t - prev_t)
    if expected_bar_seconds <= 0 or gap_seconds <= expected_bar_seconds * 1.5:
        return None

    if use_client_tz:
        from_disp = _format_time_minimal_local(prev_t)
        to_disp = _format_time_minimal_local(curr_t)
    else:
        from_disp = _format_time_minimal(prev_t)
        to_disp = _format_time_minimal(curr_t)

    missing_bars_est = max(1, int(round(gap_seconds / expected_bar_seconds)) - 1)
    prev_dt = datetime.fromtimestamp(prev_t, tz=dt_timezone.utc)
    curr_dt = datetime.fromtimestamp(curr_t, tz=dt_timezone.utc)
    crosses_weekend = (
        prev_dt.weekday() >= 5
        or curr_dt.weekday() >= 5
        or gap_seconds >= (36.0 * 3600.0)
    )
    return {
        "from": from_disp,
        "to": to_disp,
        "gap_seconds": gap_seconds,
        "expected_bar_seconds": expected_bar_seconds,
        "missing_bars_est": int(missing_bars_est),
        "context": "weekend/session break" if crosses_weekend else "session break",
    }


def _collect_session_gaps(
    df: pd.DataFrame,
    *,
    timeframe: TimeframeLiteral,
    use_client_tz: bool,
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    session_gaps: List[Dict[str, Any]] = []
    expected_bar_seconds = float(TIMEFRAME_SECONDS.get(timeframe, 0) or 0)
    if expected_bar_seconds <= 0 or '__epoch' not in df.columns or len(df) <= 1:
        return session_gaps, None

    try:
        epochs = pd.to_numeric(df['__epoch'], errors='coerce').to_numpy(dtype=float)
        for index in range(1, len(epochs)):
            gap = _describe_session_gap(
                float(epochs[index - 1]),
                float(epochs[index]),
                expected_bar_seconds=expected_bar_seconds,
                use_client_tz=use_client_tz,
            )
            if gap is not None:
                session_gaps.append(gap)
    except Exception as exc:
        logger.warning("Session gap diagnostics unavailable: %s", exc)
        return session_gaps, "Session gap diagnostics unavailable."

    return session_gaps, None


def _spacing_interval_measurements(
    epochs: pd.Series,
    *,
    expected: float,
) -> Optional[tuple[pd.Series, float, float]]:
    """Return positive interval diffs plus median and matching-interval percent."""
    diffs = epochs.diff().dropna()
    diffs = diffs[diffs > 0]
    if diffs.empty:
        return None
    median_seconds = float(diffs.median())
    matching_pct = round(
        float(diffs.between(expected * 0.75, expected * 1.5).mean()) * 100.0,
        2,
    )
    return diffs, median_seconds, matching_pct


def _candle_spacing_quality(
    df: pd.DataFrame,
    *,
    timeframe: TimeframeLiteral,
) -> Optional[Dict[str, Any]]:
    """Describe whether the dominant spacing resembles the requested timeframe."""
    expected = float(TIMEFRAME_SECONDS.get(timeframe, 0) or 0)
    if expected <= 0 or "__epoch" not in df.columns or df.empty:
        return None
    measured = _spacing_interval_measurements(
        pd.to_numeric(df["__epoch"], errors="coerce"),
        expected=expected,
    )
    if measured is None:
        return {
            "requested_bar_seconds": expected,
            "observed_median_bar_seconds": None,
            "intervals_checked": 0,
            "matching_interval_pct": None,
            "spacing_matches_timeframe": None,
            "status": "insufficient_sample",
        }
    diffs, median_seconds, matching_pct = measured
    spacing_matches = not (
        median_seconds > expected * 1.5 and matching_pct < 20.0
    )
    return {
        "requested_bar_seconds": expected,
        "observed_median_bar_seconds": round(median_seconds, 3),
        "intervals_checked": int(len(diffs)),
        "matching_interval_pct": matching_pct,
        "spacing_matches_timeframe": spacing_matches,
        "status": "ok" if spacing_matches else "timeframe_mismatch",
    }


def _annotate_candle_gap_rows(
    payload: Dict[str, Any],
    session_gaps: List[Dict[str, Any]],
) -> None:
    rows = payload.get("data")
    if not isinstance(rows, list) or not session_gaps:
        return
    gaps_by_to = {
        str(gap.get("to")): {
            "gap_seconds": gap.get("gap_seconds"),
            "missing_bars_est": gap.get("missing_bars_est"),
            "context": gap.get("context"),
        }
        for gap in session_gaps
        if isinstance(gap, dict) and gap.get("to") not in (None, "")
    }
    if not gaps_by_to:
        return
    for row in rows:
        if not isinstance(row, dict):
            continue
        gap = gaps_by_to.get(str(row.get("time")))
        if gap:
            row["gap_before"] = {
                key: value for key, value in gap.items() if value not in (None, "")
            }


def _format_candle_times(
    df: pd.DataFrame,
    headers: List[str],
    *,
    time_as_epoch: bool,
    use_client_tz: bool,
    client_tz: Any,
) -> None:
    if 'time' not in headers or len(df) <= 0:
        return

    epochs = pd.to_numeric(df['__epoch'], errors='coerce').astype(float)
    if time_as_epoch:
        df['time'] = epochs
        df.attrs['_tz_used_name'] = 'UTC'
        return

    tz_used_name = 'UTC'
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        time_values = pd.to_datetime(
            epochs,
            unit='s',
            utc=True,
            errors="coerce",
        )
        if use_client_tz:
            tz_used_name = getattr(client_tz, 'zone', None) or str(client_tz)
            time_values = time_values.dt.tz_convert(client_tz)
        formatted = time_values.dt.strftime("%Y-%m-%dT%H:%M%z")
        if _timezone_uses_zulu_suffix(time_values.dt.tz):
            formatted = formatted.str.replace(r"\+0000$", "Z", regex=True)
        else:
            formatted = formatted.str.replace(
                r"([+-]\d{2})(\d{2})$",
                r"\1:\2",
                regex=True,
            )
        missing = formatted.isna()
        if bool(missing.any()):
            formatter = (
                _format_time_minimal_local
                if use_client_tz
                else _format_time_minimal
            )
            formatted.loc[missing] = epochs.loc[missing].map(
                lambda value: (
                    formatter(float(value))
                    if pd.notna(value)
                    else None
                )
            )
        df['time'] = formatted
    df.attrs['_tz_used_name'] = tz_used_name


def _public_simplify_meta(meta: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(meta, dict):
        return None
    out: Dict[str, Any] = {}
    for key in (
        "method",
        "mode",
        "points",
        "ratio",
        "non_ohlc_numeric_aggregation",
        "segment_mean_columns",
        "original_rows",
        "returned_rows",
    ):
        value = meta.get(key)
        if value is not None:
            out[key] = value
    return out or None


def _history_spacing_quality(
    df: pd.DataFrame,
    *,
    timeframe: str,
) -> Optional[Dict[str, Any]]:
    """Detect a materially coarser provider cadence before analysis."""
    expected = float(TIMEFRAME_SECONDS.get(str(timeframe).upper(), 0) or 0)
    if expected <= 0 or "time" not in df.columns or len(df) < 6:
        return None
    measured = _spacing_interval_measurements(
        pd.to_numeric(df["time"], errors="coerce"),
        expected=expected,
    )
    if measured is None or len(measured[0]) < 5:
        return None
    diffs, median_seconds, matching_pct = measured
    return {
        "requested_bar_seconds": int(expected),
        "observed_median_bar_seconds": round(median_seconds, 3),
        "matching_interval_pct": matching_pct,
        "intervals_checked": int(len(diffs)),
        "spacing_matches_timeframe": not (
            median_seconds > expected * 1.5 and matching_pct < 20.0
        ),
    }


class NoHistory(ValueError):
    """The broker has no bars in the requested range."""


def too_many_bars(what: str) -> RuntimeError:
    """Refuse a request for more bars than it may load."""
    return RuntimeError(
        f"{what} more than {MAX_HISTORY_BARS:,} bars, the most that one request may load. "
        "Use a shorter period or a longer timeframe."
    )


def _bars_between(
    fetch: Callable[..., pd.DataFrame], timeframe: str, start: str, end: str
) -> pd.DataFrame:
    first, _ = _parse_fetch_datetime_arg(start, timeframe=timeframe, end_bound=False)
    last, _ = _parse_fetch_datetime_arg(end, timeframe=timeframe, end_bound=True)
    if first is None or last is None:
        return fetch(1, start=start, end=end)  # says what is wrong with the date
    if (last - first).total_seconds() <= MAX_HISTORY_BARS * TIMEFRAME_SECONDS[timeframe]:
        return fetch(1, start=start, end=end)
    # Markets close at night or on weekends, so the bars may still be few enough.
    newest = fetch(MAX_HISTORY_BARS, end=end)
    inside = newest["time"] >= first.timestamp() if len(newest) else pd.Series(dtype=bool)
    if len(newest) >= MAX_HISTORY_BARS and inside.all():
        raise too_many_bars("The period has")
    frame = newest[inside].reset_index(drop=True)
    frame.attrs = dict(newest.attrs)
    return frame


def history_with_warmup(
    fetch: Callable[..., pd.DataFrame],
    count: int,
    warmup: int,
    *,
    timeframe: str,
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> Tuple[pd.DataFrame, int]:
    """Load bars to evaluate and up to ``warmup`` bars before them.

    ``fetch(count, start=..., end=...)`` loads closed bars. Returns the frame and
    the position of the first bar to evaluate. A start without an end runs to the
    latest complete bar and ignores ``count``.
    """
    if not start:
        if count + warmup > MAX_HISTORY_BARS:
            raise too_many_bars("The test needs")
        frame = fetch(count + warmup, end=end)
        return frame, max(0, len(frame) - count)
    frame = _bars_between(fetch, timeframe, start, end or "now")
    if frame.empty:
        return frame, 0
    first = float(frame["time"].iloc[0])
    try:
        earlier = fetch(warmup, end=format_epoch_utc(first)) if warmup else frame.iloc[:0]
    except NoHistory:
        return frame, 0
    if earlier.empty:
        return frame, 0
    earlier = earlier[earlier["time"] < first]
    joined = pd.concat([earlier, frame], ignore_index=True)
    joined.attrs = dict(frame.attrs)
    return joined, len(earlier)


def fetch_history_frame(  # noqa: C901
    symbol: str,
    timeframe: str,
    count: int,
    as_of: Optional[str] = None,
    *,
    start: Optional[str] = None,
    end: Optional[str] = None,
    include_incomplete: bool = False,
    retry: bool = True,
    gateway: Any = None,
    range_selection: Optional[str] = None,
) -> pd.DataFrame:
    """Return analysis-ready MT5 candles with native UTC epoch timestamps.

    ``range_selection="last_n"`` loads and returns only the newest ``count`` bars
    of the window that starts at ``start``.

    History-quality diagnostics and any cleanup warnings are attached to the
    returned frame's ``attrs`` without changing the DataFrame return contract.
    """
    if timeframe not in TIMEFRAME_MAP:
        raise RuntimeError(f"Invalid timeframe: {timeframe}")
    if as_of and (start or end):
        raise RuntimeError("as_of cannot be combined with start/end.")
    requested_count = exact_integer(count)
    if requested_count <= 0:
        raise ValueError("History count must be a positive integer.")
    if as_of:
        parsed_as_of = _parse_start_datetime(as_of)
        if parsed_as_of is None:
            raise RuntimeError("Invalid as_of time.")
        parsed_as_of = (
            parsed_as_of.replace(tzinfo=dt_timezone.utc)
            if parsed_as_of.tzinfo is None
            else parsed_as_of.astimezone(dt_timezone.utc)
        )
        if parsed_as_of.timestamp() > time.time() + 1.0:
            raise RuntimeError("as_of must not be in the future.")

    resolved_symbol = (
        resolve_broker_symbol_name(symbol)
        if gateway is None
        else resolve_broker_symbol_name(symbol, gateway=gateway)
    )
    resolved_end = as_of or end
    parsed_start = parsed_end = None
    for value, end_bound in ((start, False), (resolved_end, True)):
        if not value:
            continue
        parsed, bound_error = _parse_fetch_datetime_arg(value, timeframe=timeframe, end_bound=end_bound)
        if bound_error or parsed is None:
            raise RuntimeError(bound_error or "Invalid history time bound.")
        if end_bound:
            # A date includes its last closing boundary, but not the first
            # open of the following day when forming bars are requested.
            parsed_end = parsed if include_incomplete else bar_completion_cutoff(value, parsed)
            if str(value).strip().casefold() == "now":
                # The loader waits for bars that the terminal is still downloading only if the end is yet to come.
                parsed_end += timedelta(minutes=1)
            resolved_end = parsed_end.isoformat().replace("+00:00", "Z")
        else:
            parsed_start = parsed
            start = parsed.isoformat().replace("+00:00", "Z")
    fetch_count = requested_count
    newest_only = range_selection == "last_n"
    if parsed_start is not None and parsed_end is not None and not newest_only:
        span_seconds = max(0.0, (parsed_end - parsed_start).total_seconds())
        seconds_per_bar = int(TIMEFRAME_SECONDS[timeframe])
        fetch_count = max(
            requested_count,
            int(math.ceil(span_seconds / max(1, seconds_per_bar))) + 2,
        )

    info_before = (
        get_symbol_info_cached(resolved_symbol)
        if gateway is None
        else _symbol_info_from_source(gateway, resolved_symbol)
    )
    ready_kwargs: Dict[str, Any] = {"info_before": info_before}
    if gateway is not None:
        ready_kwargs["gateway"] = gateway
    diagnostics: Dict[str, Any] = {}
    with _symbol_ready_guard(resolved_symbol, **ready_kwargs) as (error, info):
        if error:
            raise RuntimeError(error)
        fetch_kwargs: Dict[str, Any] = {
            "include_incomplete": include_incomplete,
            "retry": retry,
            "sanity_check": False,
            "diagnostics": diagnostics,
            "symbol_info": info or info_before,
            "range_selection": range_selection,
        }
        if gateway is not None:
            fetch_kwargs["gateway"] = gateway
        rates, rates_error = _fetch_rates_with_warmup(
            resolved_symbol,
            TIMEFRAME_MAP[timeframe],
            timeframe,
            fetch_count,
            0,
            start,
            resolved_end,
            **fetch_kwargs,
        )
    if rates_error:
        if isinstance(rates_error, dict):
            raise RuntimeError(str(rates_error.get("error") or "data_shape_invalid"))
        raise RuntimeError(rates_error)
    if rates is None:
        if gateway is not None:
            last_error = getattr(gateway, "last_error", lambda: None)()
            raise RuntimeError(
                f"Failed to get candle history for {resolved_symbol}: {last_error}"
            )
        raise RuntimeError(
            _describe_rate_fetch_error(resolved_symbol, info_before=info_before)
        )
    if len(rates) < 1:
        raise NoHistory(
            f"No data is available for {resolved_symbol} {timeframe} in the "
            "requested range. Widen or correct the historical range."
        )

    df = _rates_to_df(rates)
    if "volume" not in df.columns and "tick_volume" in df.columns:
        df["volume"] = df["tick_volume"]
        df.attrs["volume_source"] = "tick_volume"
    rows_before_quality = int(len(df))
    df, history_warnings = validate_and_clean_ohlcv_frame(df, epoch_col="time")
    rows_after_quality = int(len(df))
    if (clock_warning := terminal_clock_warning()) is not None:
        history_warnings.append(clock_warning)
    newer_quote, last_open = diagnostics.get("newer_quote_epoch"), float(rates[-1]["time"])
    # A few missing bars are normal for a symbol that is quoted but rarely changes, a missing day is not.
    tolerated_bars = SANITY_BARS_TOLERANCE if TIMEFRAME_SECONDS[timeframe] < 86_400 else 1
    if newer_quote is not None and newer_quote - last_open > (
        (tolerated_bars + 1) * TIMEFRAME_SECONDS[timeframe]
    ):
        history_warnings.append(
            f"MT5 has quotes for {resolved_symbol} up to {format_epoch_utc(newer_quote)}, but its latest "
            f"{timeframe} bar opened at {format_epoch_utc(last_open)}. Recent bars may still be loading. "
            "Try again in a few seconds."
        )

    if parsed_start is not None:
        df = df.loc[df["time"] >= parsed_start.timestamp()]
    if parsed_end is not None:
        cutoff = min(parsed_end.timestamp(), time.time())
        if include_incomplete:
            df = df.loc[df["time"] <= cutoff]
        else:
            df = df.loc[df["time"].map(lambda value: bar_close_epoch(value, timeframe) <= cutoff)]

    if not include_incomplete and not resolved_end:
        df, _trimmed = _drop_incomplete_tail_df(df, timeframe)

    if start and not resolved_end and not newest_only and len(df) > requested_count:
        df = df.iloc[:requested_count]
    elif (newest_only or not start) and len(df) > requested_count:
        df = df.iloc[-requested_count:]
    df = df.reset_index(drop=True)

    # Retain evidence of rejected bars within the requested observation window.
    # A normal gap in trading hours is not evidence of a dropped observation.
    if df.attrs.get("invalid_candle_epochs") and len(df):
        lower = float(df["time"].iloc[0])
        upper = min(parsed_end.timestamp(), time.time()) if parsed_end else time.time()
        if start and not resolved_end and not newest_only and len(df) == requested_count:
            upper = float(df["time"].iloc[-1]) if include_incomplete else bar_close_epoch(df["time"].iloc[-1], timeframe)
        df.attrs["invalid_candle_epochs"] = tuple(
            epoch for epoch in df.attrs["invalid_candle_epochs"]
            if lower < epoch <= upper and (include_incomplete or bar_close_epoch(epoch, timeframe) <= upper)
        )

    spacing = _history_spacing_quality(df, timeframe=timeframe)
    if spacing is not None and not spacing["spacing_matches_timeframe"]:
        raise RuntimeError(
            "Observed candle cadence does not match the requested timeframe: "
            f"requested_bar_seconds={spacing['requested_bar_seconds']}, "
            f"observed_median_bar_seconds={spacing['observed_median_bar_seconds']}, "
            f"matching_interval_pct={spacing['matching_interval_pct']}. "
            "The broker returned materially coarser history; retry with the "
            "observed timeframe or verify the symbol/timeframe feed."
        )
    history_quality = {
        "raw_bars_fetched": rows_before_quality,
        "bars_after_quality": rows_after_quality,
        "quality_rows_removed": max(0, rows_before_quality - rows_after_quality),
        "returned_bars": int(len(df)),
        "warnings": list(history_warnings),
    }
    df.attrs["history_quality"] = history_quality
    df.attrs["warnings"] = list(history_warnings)
    return df


def fetch_candles(  # noqa: C901
    symbol: str,
    timeframe: TimeframeLiteral = "H1",
    limit: int = DEFAULT_ROW_LIMIT,
    start: Optional[str] = None,
    end: Optional[str] = None,
    ohlcv: Optional[str] = None,
    indicators: Optional[List[IndicatorSpec]] = None,
    denoise: Optional[DenoiseSpec] = None,
    simplify: Optional[SimplifySpec] = None,
    time_as_epoch: bool = False,
    force_utc: bool = False,
    *,
    include_spread: bool = False,
    include_incomplete: bool = False,
    allow_stale: bool = False,
    range_selection: Optional[str] = None,
    snapshot: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Return historical candles as tabular data."""
    warmup_bars = 0
    ti_spec = None
    rate_fetch_diagnostics: Dict[str, Any] = {}
    try:
        denoise_history_context = None
        if denoise:
            try:
                denoise_history_context = _denoise_history_context(denoise)
            except DenoiseCausalityError as exc:
                return {
                    "success": False,
                    "error_code": "denoise_non_causal_requires_opt_in",
                    "error": (
                        f"Denoise method '{exc.method}' requires explicit zero-phase "
                        "opt-in because it uses future bars."
                    ),
                    "operation": "data_fetch_candles",
                    "remediation": (
                        "Set denoise causality to zero_phase only for retrospective "
                        "analysis (CLI: --denoise-params causality=zero_phase). "
                        "Do not use zero-phase output for live signals or forward tests."
                    ),
                    "details": {
                        "method": exc.method,
                        "required_causality": "zero_phase",
                        "uses_future_bars": True,
                    },
                }
        query_started_at = time.perf_counter()
        # Backward/compat mappings to internal variable names used in implementation
        try:
            candles = exact_integer(limit)
        except ValueError:
            return {"error": "limit must be a whole number of candles."}
        if candles <= 0:
            return {"error": "limit must be greater than 0."}
        start_datetime = start
        end_datetime = end
        ti = indicators
        # Validate timeframe using the shared map
        if timeframe not in TIMEFRAME_MAP:
            return {"error": invalid_timeframe_error(timeframe, TIMEFRAME_MAP)}
        mt5_timeframe = TIMEFRAME_MAP[timeframe]
        ohlcv_error = _validate_ohlcv_selection(ohlcv)
        if ohlcv_error is not None:
            return {"error": ohlcv_error}
        
        # Ensure symbol is ready; remember original visibility to restore later
        symbol = resolve_broker_symbol_name(symbol)
        _info_before = get_symbol_info_cached(symbol)
        with _symbol_ready_guard(symbol, info_before=_info_before) as (err, _info):
            if err:
                return {"error": err}
            price_digits = _symbol_price_digits(_info, _info_before, default=-1)
            price_currency = _symbol_price_currency(_info, _info_before)
            price_point = _symbol_price_point(_info, _info_before)
            price_basis = _symbol_candle_price_basis(_info, _info_before)

            try:
                ti_spec = _normalize_indicator_spec(ti)
            except ValueError as exc:
                return _indicator_validation_error(str(exc), received=ti)
            indicator_syntax_error = _indicator_param_syntax_error(ti_spec)
            if indicator_syntax_error:
                return _indicator_validation_error(
                    indicator_syntax_error,
                    received=ti,
                )
            # Determine warmup bars if technical indicators requested
            unknown_indicators = _find_unknown_ta_indicators(ti_spec or "")
            if unknown_indicators:
                return build_error_payload(
                    (
                        "Unknown indicator(s): "
                        + ", ".join(unknown_indicators)
                        + ". Parameters use name(params) syntax, e.g. rsi(14) or "
                        "macd(12,26,9); use indicators_list to view valid indicator names."
                    ),
                    code="indicator_not_found",
                    operation="data_fetch_candles",
                    remediation=(
                        "Use indicators_list to inspect canonical names, then retry "
                        "--indicators with name(params) syntax."
                    ),
                    related_tools=["indicators_list"],
                    valid_values={"catalog": "indicators_list"},
                    example="rsi(14)",
                    details={"unknown_indicators": unknown_indicators},
                )
            indicator_warmup_bars = _estimate_warmup_bars(ti_spec)
            if ti_spec and any(name == "vwap" for name, _, _ in _parse_ti_specs(ti_spec)):
                # A broker-local day may gain an hour at the DST transition.
                # Even a one-row M1 display needs the entire session prefix.
                bar_seconds = TIMEFRAME_SECONDS.get(timeframe)
                if bar_seconds and bar_seconds < 86400:
                    indicator_warmup_bars = max(indicator_warmup_bars, math.ceil(25 * 3600 / bar_seconds))
            denoise_warmup_bars = int(
                (denoise_history_context or {}).get("warmup_bars") or 0
            )
            # Each stage needs usable values from its predecessor. In
            # particular, post-TI smoothing cannot count indicator NaNs as
            # part of its history, and pre-TI windows need their own seed.
            warmup_bars = indicator_warmup_bars + denoise_warmup_bars
            rate_fetch_diagnostics: Dict[str, Any] = {}
            freshness_diagnostics: Optional[Dict[str, Any]] = None
            historical_bounds_requested = bool(start_datetime or end_datetime)

            rates, rates_error = _fetch_rates_with_warmup(
                symbol,
                mt5_timeframe,
                timeframe,
                candles,
                warmup_bars,
                start_datetime,
                end_datetime,
                include_incomplete=include_incomplete,
                retry=True,
                sanity_check=not bool(allow_stale) and not historical_bounds_requested,
                diagnostics=rate_fetch_diagnostics,
                range_selection=range_selection,
                snapshot=snapshot,
                symbol_info=_info or _info_before,
            )
            freshness_diagnostics = rate_fetch_diagnostics.get("freshness")
            time_normalization = describe_mt5_time_normalization()
            if rates_error:
                if isinstance(rates_error, dict):
                    return rates_error
                error_payload: Dict[str, Any] = {"error": rates_error}
                if isinstance(freshness_diagnostics, dict):
                    error_payload["details"] = {
                        "diagnostics": {
                            "freshness": dict(freshness_diagnostics),
                        },
                    }
                return error_payload
        # visibility handled by _symbol_ready_guard
        
        if rates is None:
            return {"error": _describe_rate_fetch_error(symbol, info_before=_info_before)}

        # Generate tabular format with dynamic column filtering
        if len(rates) == 0:
            return _build_no_data_error_with_context(
                symbol, timeframe, mt5_timeframe, start_datetime, end_datetime
            )
        raw_bars_fetched = int(len(rates))
        live_bar_reference_epoch = _resolve_live_bar_reference_epoch(symbol, timeframe)
        if snapshot is not None:
            live_bar_reference_epoch = min(live_bar_reference_epoch, snapshot.timestamp())
        # Requested bounds only clip the returned window. Bar completion is a
        # live fact and must never be advanced by a future range end.
        completion_reference_epoch = live_bar_reference_epoch
        initial_incomplete_trimmed = 0
        trailing_gap_epochs: Optional[Tuple[float, float]] = None
        if not include_incomplete:
            rates_before_trim = int(len(rates))
            if not historical_bounds_requested and rates_before_trim >= 2:
                try:
                    raw_previous_epoch = float(rates[-2]["time"])
                    raw_tail_epoch = float(rates[-1]["time"])
                    raw_gap = _describe_session_gap(
                        raw_previous_epoch,
                        raw_tail_epoch,
                        expected_bar_seconds=float(
                            TIMEFRAME_SECONDS.get(timeframe, 0) or 0
                        ),
                        use_client_tz=False,
                    )
                    if raw_gap is not None:
                        trailing_gap_epochs = (raw_previous_epoch, raw_tail_epoch)
                except (
                    KeyError,
                    TypeError,
                    ValueError,
                    IndexError,
                    OverflowError,
                    OSError,
                ):
                    trailing_gap_epochs = None
            rates = _drop_incomplete_tail(
                rates,
                timeframe,
                current_time_epoch=completion_reference_epoch,
            )
            initial_incomplete_trimmed = rates_before_trim - int(len(rates))
            if not initial_incomplete_trimmed:
                trailing_gap_epochs = None
        if len(rates) == 0:
            return _build_no_data_error_with_context(
                symbol, timeframe, mt5_timeframe, start_datetime, end_datetime
            )
        headers = _build_candle_headers(
            rates,
            ohlcv,
            include_spread=include_spread,
        )
        
        # Construct DataFrame to support indicators and consistent output
        client_tz = None if force_utc else _resolve_client_tz()
        _use_ctz = client_tz is not None
        window_options = dict(
            use_client_tz=_use_ctz,
            include_spread=include_spread,
            price_point=price_point,
            timeframe=timeframe,
            completion_epoch=None if include_incomplete else completion_reference_epoch,
            start=start_datetime if denoise or ti_spec else None,
            end=end_datetime if denoise or ti_spec else None,
            limit=candles,
            range_selection=range_selection,
        )
        try:
            df, ohlcv_warnings, quality_rows_removed, extra_trimmed = _prepare_candle_window(
                rates, headers=headers, **window_options,
            )
        except ValueError as exc:
            return {"error": str(exc)}
        initial_incomplete_trimmed += extra_trimmed
        if len(df) == 0:
            return {"error": f"No valid candle data available for {symbol}"}

        # Track denoise metadata if applied
        denoise_apps: List[Dict[str, Any]] = []
        denoise_warnings: List[str] = []
        ti_warnings: List[str] = []
        minimum_denoise_bars = int(
            (denoise_history_context or {}).get("minimum_bars") or 0
        )
        if minimum_denoise_bars and len(df) < minimum_denoise_bars:
            method = str((denoise_history_context or {}).get("method") or "denoise")
            return {
                "success": False,
                "error_code": "denoise_insufficient_history",
                "error": (
                    f"Denoise method '{method}' requires at least "
                    f"{minimum_denoise_bars} bars, but only {len(df)} were fetched."
                ),
                "operation": "data_fetch_candles",
                "details": {
                    "method": method,
                    "required_bars": minimum_denoise_bars,
                    "fetched_bars": int(len(df)),
                },
                "remediation": (
                    f"Increase --limit or the requested history window so at least "
                    f"{minimum_denoise_bars} bars are available, or omit --denoise."
                ),
            }
        recommended_denoise_bars = int(
            (denoise_history_context or {}).get("recommended_bars") or 0
        )
        if recommended_denoise_bars and len(df) < recommended_denoise_bars:
            denoise_warnings.append(
                "denoise_warmup_insufficient: "
                f"{(denoise_history_context or {}).get('method')} received {len(df)} "
                f"bars; request at least {recommended_denoise_bars} bars to reduce "
                "initial-state effects."
            )
        _apply_stage_denoise(df, headers, denoise, denoise_apps, when="pre_ti")
        denoise_warnings.extend(consume_denoise_warnings(df))
        try:
            ti_cols = _apply_indicator_stage(df, headers, ti_spec, denoise)
        except ValueError as exc:
            return _indicator_validation_error(str(exc), received=ti_spec)
        denoise_warnings.extend(consume_denoise_warnings(df))

        # Post-indicator filters need the fetched warmup rows just as the
        # indicators do.  Apply them before selecting the requested target
        # window so their initial state is not anchored at the first returned
        # candle.
        _apply_stage_denoise(
            df,
            headers,
            denoise,
            denoise_apps,
            when="post_ti",
            require_explicit_when=True,
        )
        denoise_warnings.extend(consume_denoise_warnings(df))

        # Filter out warmup region to return the intended target window only
        df = _trim_df_to_target(
            df,
            start_datetime,
            end_datetime,
            candles,
            copy_rows=True,
            timeframe=timeframe,
            range_selection=range_selection,
        )
        rows_after_target_trim = int(len(df))
        warmup_retry_meta: Dict[str, Any] = {
            "applied": False,
            "warmup_bars": int(warmup_bars),
        }
        indicator_rows_dropped = 0

        # If TI requested, check for NaNs and retry once with increased warmup
        if ti_spec and ti_cols:
            try:
                if _indicator_gaps(df, ti_cols):
                    # Increase warmup and refetch once
                    warmup_bars_retry = max(int(warmup_bars * TI_NAN_WARMUP_FACTOR), warmup_bars + TI_NAN_WARMUP_MIN_ADD)
                    retry_diagnostics: Dict[str, Any] = {}
                    with _symbol_ready_guard(symbol, info_before=_info_before) as (err, retry_info):
                        if err:
                            raise ValueError(err)
                        rates_retry, rates_retry_error = _fetch_rates_with_warmup(
                            symbol,
                            mt5_timeframe,
                            timeframe,
                            candles,
                            warmup_bars_retry,
                            start_datetime,
                            end_datetime,
                            include_incomplete=include_incomplete,
                            retry=True,
                            sanity_check=not bool(allow_stale) and not historical_bounds_requested,
                            diagnostics=retry_diagnostics,
                            range_selection=range_selection,
                            snapshot=snapshot,
                            symbol_info=retry_info or _info_before,
                        )
                    retry_applied = not rates_retry_error and rates_retry is not None and len(rates_retry) > 0
                    warmup_retry_meta = {
                        "applied": bool(retry_applied),
                        "window_used": False,
                        "warmup_bars": int(warmup_bars_retry),
                        "raw_bars_fetched": int(len(rates_retry)) if rates_retry is not None else 0,
                    }
                    if rates_retry_error:
                        if isinstance(rates_retry_error, dict):
                            return rates_retry_error
                        warmup_retry_meta["error"] = str(rates_retry_error)
                        ti_warnings.append(
                            "Indicator warmup retry failed: "
                            f"{rates_retry_error}. Indicator values may be incomplete."
                        )
                    # Publish the retry only once every stage, including the
                    # final range selection, has completed successfully.
                    if retry_applied:
                        retry_headers = _build_candle_headers(rates_retry, ohlcv, include_spread=include_spread)
                        retry_df, retry_notices, retry_removed, retry_trimmed = _prepare_candle_window(
                            rates_retry, headers=retry_headers, **window_options,
                        )
                        if retry_df.empty or len(retry_df) < minimum_denoise_bars:
                            raise ValueError("Insufficient valid candle history on warmup retry.")
                        retry_apps: List[Dict[str, Any]] = []
                        retry_cols = _rebuild_candle_indicator_window(
                            retry_df, denoise=denoise, ti_spec=ti_spec,
                            headers=retry_headers, applications=retry_apps,
                        )
                        retry_warnings = consume_denoise_warnings(retry_df)
                        retry_df = _trim_df_to_target(
                            retry_df,
                            start_datetime,
                            end_datetime,
                            candles,
                            copy_rows=True,
                            timeframe=timeframe,
                            range_selection=range_selection,
                        )
                        if retry_df.empty or set(retry_cols) != set(ti_cols) or any(c not in retry_df for c in ti_cols):
                            raise ValueError("Warmup retry did not return the requested indicator window.")
                        df, headers, ti_cols = retry_df, retry_headers, retry_cols
                        denoise_apps, denoise_warnings = retry_apps, retry_warnings
                        ohlcv_warnings, quality_rows_removed = retry_notices, retry_removed
                        initial_incomplete_trimmed = retry_trimmed
                        rate_fetch_diagnostics = retry_diagnostics
                        freshness_diagnostics = retry_diagnostics.get("freshness")
                        warmup_retry_meta["window_used"] = True
                        raw_bars_fetched = len(rates_retry)
                        rows_after_target_trim = int(len(df))
            except Exception as exc:
                warmup_retry_meta["error"] = str(exc)
                logger.warning("Indicator warmup retry failed", exc_info=True)
                ti_warnings.append(
                    f"Indicator warmup retry failed: {exc}. Indicator values may be incomplete."
                )

        if ti_spec and ti_cols:
            df, dropped_rows, missing_indicator_cols = _drop_incomplete_indicator_rows(df, ti_cols)
            if dropped_rows:
                indicator_rows_dropped += int(dropped_rows)
                warmup_retry_meta["incomplete_rows_dropped"] = int(dropped_rows)
                warmup_retry_meta["incomplete_indicator_columns"] = list(missing_indicator_cols)
                if any(col.startswith("vwap_d") for col in missing_indicator_cols):
                    ti_warnings.append(
                        "Daily VWAP unavailable for rows without the broker session start or positive volume."
                    )
                if len(df) == 0:
                    warning_text = (
                        f"Dropped {dropped_rows} candle rows with incomplete indicator values; "
                        "no complete indicator rows remain."
                    )
                    if warning_text not in ti_warnings:
                        ti_warnings.append(warning_text)
                    return {
                        "success": False,
                        "error_code": "data_fetch_candles_incomplete_indicators",
                        "error": (
                            f"No complete indicator rows available for {symbol} {timeframe}; "
                            "increase limit, reduce indicator lookback, or allow a larger "
                            "historical warmup window."
                        ),
                        "symbol": symbol,
                        "timeframe": timeframe,
                        "indicator_columns": list(missing_indicator_cols),
                        "warnings": list(ti_warnings),
                        "meta": {
                            "diagnostics": {
                                "query": {
                                    "warmup_retry": warmup_retry_meta,
                                },
                            },
                        },
                    }
                ti_warnings.append(
                    f"Dropped {dropped_rows} candle rows with incomplete indicator values after warmup."
                )
                rows_after_target_trim = int(len(df))

        # Ensure headers are unique and exist in df
        headers = [h for h in headers if h in df.columns]

        # Detect large time discontinuities (e.g., closed session windows) and
        # surface them explicitly so users can interpret forecast/analysis gaps.
        session_gaps, session_gap_warning = _collect_session_gaps(
            df,
            timeframe=timeframe,
            use_client_tz=_use_ctz,
        )
        spacing_quality = _candle_spacing_quality(df, timeframe=timeframe)
        expected_bar_seconds = float(TIMEFRAME_SECONDS.get(timeframe, 0) or 0)
        gap_after_last_bar: Optional[Dict[str, Any]] = None
        if trailing_gap_epochs is not None and "__epoch" in df.columns and len(df):
            try:
                returned_tail_epoch = float(df["__epoch"].iloc[-1])
                previous_epoch, forming_epoch = trailing_gap_epochs
                if math.isclose(returned_tail_epoch, previous_epoch, abs_tol=0.001):
                    gap_after_last_bar = _describe_session_gap(
                        previous_epoch,
                        forming_epoch,
                        expected_bar_seconds=expected_bar_seconds,
                        use_client_tz=_use_ctz,
                    )
            except (TypeError, ValueError, OverflowError, OSError):
                gap_after_last_bar = None
        if gap_after_last_bar is not None:
            gap_after_last_bar.update(
                {
                    "position": "after_last_closed_bar",
                    "next_bar_state": "forming_excluded",
                }
            )
            session_gaps.append(gap_after_last_bar)
        if spacing_quality is not None:
            spacing_quality["spacing_complete"] = not bool(session_gaps)
            spacing_quality["session_gap_count"] = len(session_gaps)
            if session_gaps and spacing_quality.get("status") == "ok":
                spacing_quality["status"] = "session_gaps_detected"

        # Reformat time consistently across rows for display, unless caller
        # explicitly requests numeric UTC epoch seconds.
        _format_candle_times(
            df,
            headers,
            time_as_epoch=time_as_epoch,
            use_client_tz=_use_ctz,
            client_tz=client_tz,
        )

        # Optionally reduce number of rows for readability/output size
        uses_talib = df.attrs.get("indicator_uses_talib") is True
        rsi_scales = df.attrs.get("rsi_scales", {})
        indicator_backends = df.attrs.get("indicator_backends")
        indicator_volume_source = df.attrs.get("indicator_volume_source")
        indicator_inputs_denoised = df.attrs.get("indicator_inputs_denoised") is True
        original_rows = len(df)
        simplify_eff = _normalize_simplify_spec(simplify, limit=candles, fallback_rows=original_rows)
        df, simplify_meta = _simplify_dataframe_rows_ext(df, headers, simplify_eff if simplify_eff is not None else simplify)
        if simplify_meta is not None and len(df) < original_rows:
            source_spacing_quality = spacing_quality
            spacing_quality = _candle_spacing_quality(df, timeframe=timeframe)
            if spacing_quality is not None:
                spacing_quality["spacing_complete"] = bool(
                    spacing_quality.get("spacing_matches_timeframe") is True
                )
                spacing_quality["session_gap_count"] = len(session_gaps)
                if spacing_quality.get("spacing_matches_timeframe") is not True:
                    spacing_quality["status"] = "simplified_irregular"
        # If simplify changed representation, respect returned headers
        if simplify_meta is not None and 'headers' in simplify_meta and isinstance(simplify_meta['headers'], list):
            headers = [h for h in simplify_meta['headers'] if isinstance(h, str)]

        # Assemble rows from (possibly reduced) DataFrame for selected headers
        tail_is_forming = _is_last_bar_forming(
            df,
            timeframe,
            current_time_epoch=completion_reference_epoch,
        )
        ti_added_cols = [str(c) for c in ti_cols if isinstance(c, str)]
        price_indicator_cols = _price_indicator_columns(ti_added_cols)
        payload = _candle_table_from_frame(
            df,
            headers,
            digits=price_digits,
            price_columns=frozenset([*_CANDLE_PRICE_COLUMNS, *price_indicator_cols]),
        )
        as_of_epoch = time.time()
        query_latency_ms = round((time.perf_counter() - query_started_at) * 1000.0, 3)
        query_mode = "range" if (start_datetime or end_datetime) else "latest"
        broker_time_check_result = _collect_candle_time_alignment(
            symbol,
            timeframe=timeframe,
            start_datetime=start_datetime,
            end_datetime=end_datetime,
        )
        # `candles` is the domain-specific row count for this tool; avoid
        # duplicating the generic `count` field in public output.
        payload.pop("count", None)
        if time_as_epoch:
            for row in payload.get("data", []) or []:
                if isinstance(row, dict) and "time" in row:
                    try:
                        row["time"] = float(row["time"])
                    except Exception:
                        pass
        
        candles_returned = int(len(df))
        source_rows_returned = int(original_rows)
        candles_requested = int(candles)
        candles_excluded = max(0, candles_requested - candles_returned)
        simplification_excluded = max(0, source_rows_returned - candles_returned)
        incomplete_candles_skipped = initial_incomplete_trimmed
        has_forming_candle = bool(incomplete_candles_skipped or tail_is_forming)
        forming_candle_included = bool(include_incomplete and tail_is_forming)
        forming_candle_skipped = bool(incomplete_candles_skipped and not include_incomplete)
        latest_indicator_missing = _latest_indicator_values_missing(df, ti_added_cols)
        if forming_candle_included:
            forming_candle_status = "included"
        elif forming_candle_skipped:
            forming_candle_status = "skipped"
        elif has_forming_candle:
            forming_candle_status = "detected"
        else:
            forming_candle_status = "none"
        data_rows = payload.get("data")
        if isinstance(data_rows, list):
            for index, row in enumerate(data_rows):
                if not isinstance(row, dict):
                    continue
                is_forming_row = bool(
                    forming_candle_included and index == len(data_rows) - 1
                )
                row["bar_state"] = "forming" if is_forming_row else "closed"
            if forming_candle_included and ti_added_cols:
                payload["indicator_uses_incomplete_bar"] = True

            if str(timeframe).upper() in CALENDAR_TIMEFRAMES:
                broker_tz = mt5_config.get_server_tz()
                if broker_tz is not None and "__epoch" in df.columns:
                    for row, epoch_value in zip(
                        data_rows,
                        df["__epoch"].tolist(),
                        strict=False,
                    ):
                        if not isinstance(row, dict):
                            continue
                        try:
                            session_date = datetime.fromtimestamp(
                                float(epoch_value),
                                tz=broker_tz,
                            ).date().isoformat()
                        except Exception:
                            continue
                        row["broker_session_date"] = session_date
                        if str(timeframe).upper() == "D1":
                            row["broker_trading_day"] = session_date
                    payload["broker_timezone"] = (
                        getattr(broker_tz, "key", None)
                        or getattr(broker_tz, "zone", None)
                        or str(broker_tz)
                    )
        source_rows_excluded = max(0, candles_requested - source_rows_returned)
        remaining_after_forming = max(
            0,
            source_rows_excluded - incomplete_candles_skipped,
        )
        indicator_excluded = min(int(indicator_rows_dropped), remaining_after_forming)
        remaining_after_indicator = max(0, remaining_after_forming - indicator_excluded)
        quality_excluded = min(int(quality_rows_removed), remaining_after_indicator)
        remaining_excluded = max(0, remaining_after_indicator - quality_excluded)
        window_shortfall = remaining_excluded if (start_datetime or end_datetime) else 0
        source_shortfall = max(0, remaining_excluded - window_shortfall)
        candle_excluded_total = (
            incomplete_candles_skipped
            + indicator_excluded
            + quality_excluded
            + window_shortfall
            + source_shortfall
            + simplification_excluded
        )
        candle_counts = {
            "requested": candles_requested,
            "returned": candles_returned,
            "source_rows_returned": source_rows_returned,
            "excluded": {
                "forming_bar": incomplete_candles_skipped,
                "indicator_warmup": indicator_excluded,
                "quality_filtered": quality_excluded,
                "simplification": simplification_excluded,
                "window_or_source_shortfall": window_shortfall + source_shortfall,
                "total": candle_excluded_total,
            },
        }
        volume_metadata = _candle_volume_metadata(headers)
        latest_bar_epoch = None
        first_bar_time = None
        latest_bar_time = None
        data_rows = payload.get("data")
        if isinstance(data_rows, list) and data_rows:
            first_row = data_rows[0]
            latest_row = data_rows[-1]
            if isinstance(first_row, dict):
                first_bar_time = first_row.get("time")
            if isinstance(latest_row, dict):
                latest_bar_time = latest_row.get("time")
        try:
            if len(df) > 0 and "__epoch" in df.columns:
                latest_bar_epoch = float(df["__epoch"].iloc[-1])
        except Exception:
            latest_bar_epoch = None

        payload.update({
            "success": True,
            "symbol": symbol,
            "timeframe": timeframe,
            "candles": candles_returned,
            "requested_limit": candles_requested,
            "returned_count": candles_returned,
            "as_of": format_epoch_utc(as_of_epoch),
            "price_precision": int(price_digits) if price_digits >= 0 else None,
            "price_point": price_point,
            **time_normalization,
            **volume_metadata,
            **_candle_time_convention_metadata(timeframe),
            "candles_requested": candles_requested,
            "candles_excluded": candles_excluded,
            "candle_counts": candle_counts,
            "incomplete_candles_skipped": incomplete_candles_skipped,
            "has_forming_candle": has_forming_candle,
            "forming_candle_status": forming_candle_status,
            "forming_candle_included": forming_candle_included,
            "forming_candle_skipped": forming_candle_skipped,
            "meta": {
                "diagnostics": {
                    "query": {
                        "mode": query_mode,
                        "include_spread": bool(include_spread),
                        "include_incomplete": bool(include_incomplete),
                        "latency_ms": query_latency_ms,
                        "requested_bars": candles_requested,
                        "warmup_bars": int(warmup_bars),
                        "indicator_warmup_bars": int(indicator_warmup_bars),
                        "denoise_warmup_bars": int(denoise_warmup_bars),
                        "raw_bars_fetched": raw_bars_fetched,
                        "rows_after_target_trim": rows_after_target_trim,
                        "indicator_rows_dropped": int(indicator_rows_dropped),
                        "quality_rows_removed": int(quality_rows_removed),
                        "cache_status": "unknown",
                        "warmup_retry": warmup_retry_meta,
                        **(
                            dict(rate_fetch_diagnostics.get("range_fetch"))
                            if isinstance(
                                rate_fetch_diagnostics.get("range_fetch"), dict
                            )
                            else {}
                        ),
                    },
                    "indicators": {
                        "requested": bool(ti_spec),
                        "spec": _normalize_indicator_spec_for_display(ti_spec),
                        "added_columns": ti_added_cols,
                        **({"rsi_scales": rsi_scales} if rsi_scales else {}),
                        "volume_source": indicator_volume_source,
                        "index_time_basis": "utc_epoch" if ti_spec else None,
                    },
                    "session_gaps": {
                        "expected_bar_seconds": float(expected_bar_seconds) if expected_bar_seconds > 0 else None,
                    },
                    "time_normalization": dict(time_normalization),
                },
            },
        })
        attach_clock_warning(payload)
        if spacing_quality is not None:
            payload["bar_spacing"] = spacing_quality
            simplified_rows_reduced = simplify_meta is not None and len(df) < original_rows
            if simplified_rows_reduced:
                payload["source_bar_spacing"] = source_spacing_quality
            if spacing_quality.get("spacing_matches_timeframe") is False:
                if simplified_rows_reduced:
                    payload["returned_spacing_irregular"] = True
                else:
                    payload["timeframe_spacing_mismatch"] = True
                    payload.setdefault("warnings", []).append(
                        "Observed candle spacing does not match the requested "
                        f"{timeframe} timeframe; treat this history as partial or "
                        "coarser broker data."
                    )
        if broker_time_check_result is not None:
            payload["meta"]["diagnostics"]["mt5_time_alignment"] = (
                dict(broker_time_check_result)
            )
        if ti_added_cols:
            payload["indicator_columns"] = list(ti_added_cols)
            spec_text = _normalize_indicator_spec_for_display(ti_spec)
            if spec_text:
                payload["indicators_spec"] = spec_text
        if ti_spec:
            payload["indicator_engine"] = indicator_engine_provenance(uses_talib=uses_talib)
            if indicator_backends:
                payload["indicator_engine"]["by_column"] = indicator_backends
        if price_indicator_cols and price_digits >= 0:
            rounding_meta = {
                "price_columns": price_indicator_cols,
                "price_precision": int(price_digits),
                "policy": "symbol_price_precision",
            }
            payload["indicator_rounding"] = rounding_meta
            payload["meta"]["diagnostics"]["indicators"]["rounding"] = rounding_meta
        data_window = {
            "start": first_bar_time,
            "end": latest_bar_time,
            "requested_limit": candles_requested,
            "returned_count": candles_returned,
            "latest_bar_complete": not tail_is_forming,
        }
        if latest_bar_epoch is not None and query_mode != "range":
            latest_bar_age_epoch = float(latest_bar_epoch)
            latest_bar_age_metric = "latest_bar_open_age_seconds"
            if not forming_candle_included and expected_bar_seconds > 0:
                latest_bar_age_epoch = bar_close_epoch(latest_bar_epoch, timeframe)
                latest_bar_age_metric = "latest_completed_bar_close_age_seconds"
            data_window["latest_bar_age_seconds"] = round_age_seconds(
                max(0.0, float(as_of_epoch) - latest_bar_age_epoch)
            )
            data_window["latest_bar_age_metric"] = latest_bar_age_metric
        payload["data_window"] = {
            key: value
            for key, value in data_window.items()
            if value is not None
        }
        if ohlcv not in (None, ""):
            payload["ohlcv_filter_applied"] = True
            payload["ohlcv_filter"] = str(ohlcv).strip()
        if forming_candle_included:
            data_rows = payload.get("data")
            if isinstance(data_rows, list) and data_rows:
                payload["forming_candle_index"] = len(data_rows) - 1
        if query_mode == "range":
            payload["query_applied"] = _candle_query_applied(
                timeframe=timeframe,
                start=start_datetime,
                end=end_datetime,
                limit=candles_requested,
            )
        if price_currency:
            payload["price_currency"] = price_currency
        payload["price_basis"] = price_basis
        if incomplete_candles_skipped and not include_incomplete:
            if ti_spec and latest_indicator_missing:
                payload["hint"] = (
                    "Latest forming candle was skipped. Set include_incomplete=true only if you need "
                    "that bar; increase limit if requested indicators need more warmup context."
                )
            else:
                payload["hint"] = "Set include_incomplete=true to include the latest forming candle."
        if isinstance(freshness_diagnostics, dict):
            payload["meta"]["diagnostics"]["freshness"] = dict(freshness_diagnostics)
        if include_spread:
            payload["spread_historical_source"] = "mt5_candle"
            payload["spread_historical_available"] = True
            payload["spread_mode"] = "per_bar"
        if session_gap_warning:
            payload["meta"]["diagnostics"]["session_gaps"]["warning"] = session_gap_warning
        payload["timezone"] = display_timezone_label(
            use_client_tz=_use_ctz,
            client_tz=client_tz,
            fallback="local",
        )
        if simplify_meta is not None:
            payload["simplified"] = True
            public_simplify = _public_simplify_meta(simplify_meta) or {"applied": True}
            public_simplify["original_rows"] = int(original_rows)
            public_simplify["returned_rows"] = int(len(df))
            payload["simplify"] = public_simplify
            simplify_method = str(simplify_meta.get("method") or "").strip().lower()
            simplify_mode = str(simplify_meta.get("mode") or "").strip().lower()
            segment_mean_columns = list(simplify_meta.get("segment_mean_columns") or [])
            simplify_reduced_rows = int(original_rows) > int(len(df))
            visualization_only = simplify_method in {"lttb", "rdp", "pla", "apca"}
            approximate_derived_values = bool(
                simplify_mode == "approximate" and segment_mean_columns
            )
            if simplify_reduced_rows and (visualization_only or approximate_derived_values):
                payload["series_type"] = "downsampled_visualization"
                payload["equal_interval"] = False
                payload["analysis_compatible"] = False
                if approximate_derived_values:
                    payload.setdefault("warnings", []).append(
                        "Approximate simplification reports non-OHLC numeric columns as "
                        "segment means, not recomputed analytical values; do not use them "
                        "for indicator thresholds or forecasts."
                    )
                else:
                    payload.setdefault("warnings", []).append(
                        "Simplified candle rows are visualization samples with irregular time gaps; "
                        "do not use them as equal-interval OHLC input for indicators or forecasts."
                    )
        # Attach denoise applications metadata if any
        if denoise_apps:
            payload['denoise'] = {'applications': denoise_apps}
            if denoise_history_context:
                payload['denoise']['history_context'] = {
                    **denoise_history_context,
                    "history_bars_fetched": raw_bars_fetched,
                }
            payload['denoise_status'] = 'applied'
        elif denoise:
            payload['denoise_status'] = 'skipped'
            payload['denoise_applied'] = False
            if denoise_warnings:
                payload['denoise_status_reason'] = denoise_warnings[0]
        projection_requested = bool(str(ohlcv or "").strip())
        if denoise_apps or ti_spec or projection_requested:
            denoise_stages = {
                str(app.get("when") or "").lower()
                for app in denoise_apps
                if isinstance(app, dict)
            }
            pipeline = ["fetch_ohlcv"]
            if "pre_ti" in denoise_stages:
                pipeline.append("denoise_pre_ti")
            if ti_spec:
                pipeline.append("indicators")
                payload["indicator_input"] = (
                    "pre_ti_denoised_ohlcv"
                    if indicator_inputs_denoised
                    else "raw_ohlcv"
                )
                suffix = str((denoise or {}).get("suffix") or "_dn")
                if indicator_inputs_denoised and any(str(column).endswith(suffix) for column in ti_cols):
                    payload["indicator_column_suffix"] = suffix
            if "post_ti" in denoise_stages:
                pipeline.append("denoise_post_ti")
            if projection_requested:
                pipeline.append("project_returned_ohlcv")
            payload["processing_pipeline"] = pipeline
        if denoise_warnings:
            warns = payload.get('warnings')
            if not isinstance(warns, list):
                warns = []
            for warning_text in denoise_warnings:
                if warning_text not in warns:
                    warns.append(warning_text)
            payload['warnings'] = warns
        if ohlcv_warnings:
            warns = payload.get('warnings')
            if not isinstance(warns, list):
                warns = []
            for warning_text in ohlcv_warnings:
                if warning_text not in warns:
                    warns.append(warning_text)
            payload['warnings'] = warns
        if ti_warnings:
            warns = payload.get('warnings')
            if not isinstance(warns, list):
                warns = []
            for warning_text in ti_warnings:
                if warning_text not in warns:
                    warns.append(warning_text)
            payload['warnings'] = warns
        if session_gaps:
            payload['session_gaps'] = session_gaps
            if gap_after_last_bar is not None:
                payload['gap_after_last_bar'] = gap_after_last_bar
            _annotate_candle_gap_rows(payload, session_gaps)
            warns = payload.get('warnings')
            if not isinstance(warns, list):
                warns = []
            warns.append(
                "Detected session gaps larger than expected bar spacing ({secs:.0f}s).".format(
                    secs=expected_bar_seconds,
                )
            )
            try:
                first_gap = session_gaps[0]
                warns.append(
                    "Example gap: {from_} -> {to} ({missing} missing bars, likely {context}).".format(
                        from_=str(first_gap.get("from")),
                        to=str(first_gap.get("to")),
                        missing=int(first_gap.get("missing_bars_est") or 0),
                        context=str(first_gap.get("context") or "session break"),
                    )
                )
            except Exception:
                pass
            payload['warnings'] = warns
        elif session_gap_warning:
            warns = payload.get('warnings')
            if not isinstance(warns, list):
                warns = []
            warns.append(session_gap_warning)
            payload['warnings'] = warns

        # If include_spread requested but spread data is missing or all zero, try fallback estimate from recent ticks.
        if include_spread:
            data_rows = payload.get("data", []) or []
            spread_row_count = len(data_rows)
            spread_available_count = 0
            for row in data_rows:
                if isinstance(row, dict):
                    if row.get("spread_available") is True:
                        spread_available_count += 1

            spread_missing_count = max(0, spread_row_count - spread_available_count)
            coverage_pct = (
                (spread_available_count / float(spread_row_count)) * 100.0
                if spread_row_count
                else 0.0
            )
            payload["spread_historical_available"] = bool(
                spread_row_count and spread_missing_count == 0
            )
            payload["spread_historical_coverage_pct"] = round(coverage_pct, 2)
            payload["spread_missing_count"] = spread_missing_count
            payload["spread_source"] = (
                "mt5_candle"
                if spread_missing_count == 0 and spread_row_count
                else "mt5_candle_partial"
                if spread_available_count
                else "unavailable"
            )
            if spread_missing_count:
                payload["spread_mode"] = (
                    "partial_per_bar" if spread_available_count else "unavailable"
                )
                payload.setdefault("warnings", []).append(
                    "Historical candle spread is unavailable for "
                    f"{spread_missing_count} of {spread_row_count} row(s); those "
                    "spread values are null and must not be treated as zero cost."
                )
            if spread_available_count == 0:
                try:
                    live_spread, reference_freshness = _live_tick_spread_reference(
                        symbol,
                        symbol_info=_info or _info_before,
                    )
                    if live_spread is not None:
                        estimate = float(live_spread)
                        payload.setdefault("warnings", []).append(
                            "include_spread requested but historical per-bar spread is "
                            "unavailable; a single current live ticker reference "
                            f"({estimate:g}) is returned "
                            "at payload level and is not per-bar historical spread."
                        )
                        payload["spread_reference"] = {
                            "value": estimate,
                            "unit": "price",
                            "source": "live_ticker",
                            "basis": "single_reference_not_per_bar_historical",
                            **reference_freshness,
                        }
                        payload["spread_mode"] = "single_reference"
                        payload["spread_source"] = "live_ticker"
                        payload.setdefault("meta", {}).setdefault("diagnostics", {}).setdefault("spread_estimate", {})["estimated_mean"] = estimate
                        payload["meta"]["diagnostics"]["spread_estimate"]["source"] = "live_ticker"
                        payload["meta"]["diagnostics"]["spread_estimate"]["unit"] = "price"
                except Exception:
                    payload.setdefault("warnings", []).append("include_spread requested but spread unavailable; no fallback available.")
                if payload.get("spread_mode") == "unavailable" and not any(
                    "include_spread requested" in str(item)
                    for item in payload.get("warnings", [])
                ):
                    payload.setdefault("warnings", []).append(
                        "include_spread requested but historical per-bar spread and a "
                        "live/tick reference are unavailable."
                    )

        return payload
    except MT5TimestampNormalizationError as exc:
        return build_error_payload(
            str(exc), code="timestamp_normalization_failed", operation="data_fetch_candles",
            details={
                **exc.details, "symbol": symbol, "timeframe": timeframe,
                "requested_start": start, "requested_end": end, "requested_limit": limit,
                "warmup_bars": warmup_bars, "indicators_spec": ti_spec,
                "history_fetch": rate_fetch_diagnostics,
            },
            remediation=exc.remediation,
        )
    except DenoiseParameterError as exc:
        return build_error_payload(
            str(exc), code="invalid_denoise_parameter", operation="data_fetch_candles",
            details=exc.details,
            remediation="Correct the denoise parameter using the stated allowed range; see denoise_describe.",
        )
    except DenoiseExecutionError as exc:
        return build_error_payload(
            str(exc), code="denoise_failed", operation="data_fetch_candles",
            remediation="Inspect the denoise parameters and available history; use denoise_describe for supported settings.",
        )
    except DenoiseColumnError as exc:
        return {
            "success": False,
            "error_code": "denoise_column_not_found",
            "error": str(exc),
            "operation": "data_fetch_candles",
            "remediation": (
                "Use lowercase indicator column names from the candle "
                "response or indicators_describe, for example rsi_14."
            ),
            "details": {
                "missing_columns": list(exc.columns),
                "available_columns": list(exc.available),
            },
        }
    except ValueError as e:
        message = str(e)
        lowered = message.lower()
        if indicators and ("indicator" in lowered or "vwap" in lowered):
            return _indicator_validation_error(message, received=indicators)
        return {
            "error": f"Error getting rates: {type(e).__name__}: {e}",
            "error_detail": {
                "operation": "fetch_candles",
                "symbol": symbol,
                "timeframe": timeframe,
                "start": str(start) if start else None,
                "end": str(end) if end else None,
            },
        }
    except Exception as e:
        return {
            "error": f"Error getting rates: {type(e).__name__}: {e}",
            "error_detail": {
                "operation": "fetch_candles",
                "symbol": symbol,
                "timeframe": timeframe,
                "start": str(start) if start else None,
                "end": str(end) if end else None,
            },
        }


def _live_tick_spread_reference(symbol: str, *, symbol_info: Any = None):
    from .ticks import _live_tick_spread_reference as resolve_live_tick_spread

    return resolve_live_tick_spread(symbol, symbol_info=symbol_info)
