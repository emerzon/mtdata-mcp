import errno
import json
import logging
import math
import re
import time
import warnings
from datetime import datetime, timedelta
from datetime import timezone as dt_timezone
from functools import partial
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from mtdata.shared.error_envelope import build_error_payload

from ...bootstrap.settings import mt5_config
from ...shared.constants import (
    CALENDAR_TIMEFRAMES,
    DEFAULT_ROW_LIMIT,
    HISTORY_SYNC_POLL,
    HISTORY_SYNC_TIMEOUT,
    LONGEST_CLOSURE_SECONDS,
    MAX_BARS_PER_READ,
    MAX_HISTORY_BARS,
    SANITY_BARS_TOLERANCE,
    TIMEFRAME_MAP,
    TIMEFRAME_SECONDS,
)
from ...shared.schema import DenoiseSpec, IndicatorSpec, SimplifySpec, TimeframeLiteral
from ...shared.symbol_catalog import _symbol_category
from ...shared.validators import invalid_timeframe_error
from ...utils.bar_completion import (
    _drop_incomplete_tail_frame as _drop_incomplete_tail_df,
)
from ...utils.bar_completion import (
    _is_last_bar_forming,
    closed_bar_count,
)
from ...utils.coercion import (
    coerce_finite_float,
    coerce_scalar,
    exact_integer,
    round_finite,
    round_significant,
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
from ...utils.denoise.history import filter_history
from ...utils.denoise.parameters import require_filter_inputs
from ...utils.freshness import (
    QUOTE_STALE_SECONDS,
    closed_session_context,
    find_holes,
    freshness_hole_explained_by_session,
    quote_beats_calendar,
    round_age_seconds,
)
from ...utils.indicators import (
    RUNNING_TOTAL_NOTE,
    RUNNING_TOTALS,
    _apply_ta_indicators,
    _estimate_warmup_bars,
    _find_unknown_ta_indicators,
    _parse_ti_specs,
    indicator_engine_provenance,
    prices_read,
    shown_column,
    without_decimals,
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
    _mt5_copy_rates_from,
    _mt5_copy_rates_range,
    _mt5_error_code,
    _rates_to_df,
    _symbol_info_from_source,
    _terminal_was_unreachable,
    broker_connection_warning,
    broker_now,
    broker_now_epoch,
    describe_mt5_time_normalization,
    get_cached_mt5_time_alignment,
    get_symbol_info_cached,
    mt5,
    resolve_broker_symbol_name,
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
from ...utils.ohlcv import (
    rescale,
    select_bar_volume,
    undo_splits,
    validate_and_clean_ohlcv_frame,
)
from ...utils.quote import tick_epoch
from ...utils.simplify import complete_simplify_spec, nothing_left_out, simplify_rows
from ...utils.time import (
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
    _parse_start_datetime,
    _utc_epoch_seconds,
    names_a_period,
)
from .errors import (
    _build_no_data_error_with_context,
    _build_rate_fetch_error,
    _describe_rate_fetch_error,
    _future_start_error,
)
from .query import (
    _candle_query_applied,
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


def _rates_frame(rates: Any) -> pd.DataFrame:
    """Return bars as a table, whatever kind of rows a gateway gives."""
    frame = _rates_to_df(rates)
    if len(frame) and "time" not in frame:
        if not isinstance(frame.columns, pd.RangeIndex) or len(frame.columns) > len(_MT5_RATE_FIELD_ORDER):
            raise _RateDataShapeError(_provider_rates_missing_time_error())
        frame.columns = _MT5_RATE_FIELD_ORDER[:len(frame.columns)]
    return frame


_MT5_INVALID_DATE_RANGE_ERROR = (
    "MT5 rejected the requested candle date range because one or more bounds "
    "are outside its supported history window."
)


_CANDLE_PRICE_COLUMNS = frozenset({"open", "high", "low", "close", "spread_low"})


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


def _round_prices(values: pd.Series, digits: int) -> pd.Series:
    """Round to the symbol's digits. A value below their precision stays as it is, rather than becoming zero."""
    numbers = pd.to_numeric(values, errors="coerce")
    rounded = numbers.round(digits)
    return rounded.mask((rounded == 0) & (numbers != 0), numbers)


def _candle_table_from_frame(
    df: pd.DataFrame,
    headers: List[str],
    *,
    digits: int,
    price_columns: frozenset[str],
    measures: frozenset[str] = frozenset(),
) -> Dict[str, Any]:
    """Build the rows of an answer. Prices get the symbol's digits, and ``measures`` six significant ones."""
    public_frame = df.loc[:, headers].copy()
    for column in headers:
        if column in price_columns and digits >= 0:
            public_frame[column] = _round_prices(public_frame[column], digits)
        elif column in measures and pd.api.types.is_float_dtype(public_frame[column]):
            public_frame[column] = public_frame[column].map(round_significant, na_action="ignore")
    records = public_frame.astype(object).where(public_frame.notna(), None).to_dict("records")
    return {
        "data": records,
        "row_key": "data",
        "success": True,
        "count": len(records),
    }


# Indicators whose values are prices. A test finds them in the whole catalog: if all prices are shifted, so are they.
_PRICE_INDICATOR = re.compile(
    r"(?:(?:al|de|e|fa|fw|h|hw|j|ka|ma|pw|r|s|sinw|sw|te|tri|vw|w)ma|mcgd|ssf|t3|vidya|vwap|zl|"
    r"(?:avg|med|mid|typ)price|hl2|hlc3|ohlc4|wcp|midpoint|median|qtl|ha_(?:open|high|low|close)|"
    r"aber_[zsx]g|accb[lmu]|bb[lmu]|ce_[ls]|cksp[ls]|dc[lmu]|hilo[ls]?|hw[mul]|i(?:sa|sb|ts|ks)|kc[lbu]\w?|"
    r"[el]decay|ht_trendline|lrb?|tsf|mmar|rainbow|pmax_[a-z]|psar[ls]|sarext|supert[ls]?)(?:_|$)"
)
# Their level depends on where the data begin. Only small changes count, and rounding could swallow them.
_RUNNING_TOTAL = re.compile(r"(?:ad|obve?|nvi|pvi|pvt|wad)(?:_|$)")


def _split_added_columns(columns: List[str], suffix: str) -> Tuple[frozenset[str], frozenset[str]]:
    """Tell which indicators and smoothed columns are prices, and which others may be rounded."""
    prices, measures = set(), set()
    for column in columns:
        name = column.removesuffix(suffix).lower()
        if name in _CANDLE_PRICE_COLUMNS or _PRICE_INDICATOR.match(name):
            prices.add(column)
        elif not _RUNNING_TOTAL.match(name):
            measures.add(column)
    return frozenset(prices), frozenset(measures)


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
            f"The latest bar is {signed_skew:.0f} s ahead of the PC clock. Correct the PC clock before you rely on it."
        )


def _note_closed_market(freshness_meta: Dict[str, Any], closure: Dict[str, Any]) -> None:
    freshness_meta["freshness_policy_relaxed"] = True
    for source_key, target_key in (
        ("market_status", "market_session_status"),
        ("market_status_reason", "market_session_reason"),
        ("market_status_source", "market_session_source"),
        ("note", "freshness_note"),
        ("market_venue", "market_venue"),
        ("session_calendar", "session_calendar"),
        ("holiday", "market_session_holiday"),
        ("assumed_closure_start", "assumed_closure_start"),
        ("assumed_closure_end", "assumed_closure_end"),
    ):
        if closure.get(source_key) is not None:
            freshness_meta[target_key] = closure[source_key]


# The newest bar, and the quote after it, for which waiting was in vain, by symbol and timeframe. A last quote that changes
# only the ask makes no bar, so every request would wait until the market opens again.
_WAITED_IN_VAIN: Dict[Tuple[str, str], Tuple[Optional[float], Optional[float]]] = {}


def _many_bars_are_missing(newer_quote: float, last_open: float, timeframe: str) -> bool:
    """A few missing minutes are normal for a symbol that is quoted but rarely changes, a missing half hour is not."""
    seconds = TIMEFRAME_SECONDS[timeframe]
    tolerated = SANITY_BARS_TOLERANCE if seconds < 1_800 else 1
    return newer_quote - last_open > (tolerated + 1) * seconds


def _late_bars_text(symbol: str, timeframe: str, newer_quote: float, last_open: float) -> str:
    return (
        f"MT5 has quotes for {symbol} up to {format_epoch_utc(newer_quote)}, but its latest {timeframe} bar opened "
        f"at {format_epoch_utc(last_open)}. Recent bars may still be loading. Try again in a few seconds."
    )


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
    rate_age: bool = True,
    diagnostics: Optional[Dict[str, Any]] = None,
    range_selection: Optional[str] = None,
    symbol_info: Any = None,
    gateway: Any = None,
    snapshot: Optional[datetime] = None,
) -> Tuple[Optional[pd.DataFrame], Any]:
    """Read the bars of a request and ``warmup_bars`` bars before them. Returns them, or None and the reason.

    If quotes show that the newest bars are missing, it looks again for a moment. Without ``retry``, it asks once.
    ``sanity_check`` refuses old bars, ``rate_age`` tells whether trading hours explain their age.
    """
    seconds_per_bar, problem = _resolve_fetch_timeframe_seconds(timeframe)
    if problem:
        return None, problem
    now = snapshot or broker_now()
    first, last = None, now
    if start_datetime:
        first, problem = _parse_fetch_datetime_arg(start_datetime, timeframe=timeframe)
    if end_datetime and not problem:
        last, problem = _parse_fetch_datetime_arg(end_datetime, end_bound=True, timeframe=timeframe)
        if snapshot is not None and not problem:
            last = min(last, snapshot)
    if first is not None and not problem:
        problem = _future_start_error(start_datetime, first, seconds_per_bar)
        if end_datetime and not problem and first > last:
            problem = "start must be before or equal to end."
    if problem:
        return None, problem
    # The first day of 1970 can begin some hours earlier at the broker.
    oldest_start = _MT5_HISTORY_QUERY_MIN - timedelta(days=1)
    for name, text, moment, oldest in (
        ("start", start_datetime, first, oldest_start), ("end", end_datetime, last, _MT5_HISTORY_QUERY_MIN),
    ):
        if moment is not None and moment < oldest:
            return None, (
                f"{name} datetime {text} is before MT5's supported history boundary (1970-01-01T00:00:00Z)."
            )
    if first is not None:
        if timeframe in {"W1", "MN1"} and names_a_period(start_datetime):
            # The week or month that contains the first day opened before it.
            first -= timedelta(seconds=seconds_per_bar)
        first = max(first, _MT5_HISTORY_QUERY_MIN)
    expected_end_ts = _utc_epoch_seconds(last)

    def _read_until(moment: datetime, count: int) -> Optional[pd.DataFrame]:
        """Read so many bars, up to the one that had opened by a moment."""
        if gateway is None:
            rates = _mt5_copy_rates_from(symbol, mt5_timeframe, moment, count, **({} if retry else {"attempts": 1}))
        elif callable(getattr(gateway, "copy_rates_from", None)):
            rates = gateway.copy_rates_from(symbol, mt5_timeframe, moment, count)
        else:
            rates = gateway.copy_rates_from_pos(symbol, mt5_timeframe, 0, count)
        return None if rates is None else _rates_frame(rates)

    def _read_between(begin: datetime, until: datetime) -> Optional[pd.DataFrame]:
        if gateway is None:
            rates = _mt5_copy_rates_range(symbol, mt5_timeframe, begin, until)
        else:
            rates = gateway.copy_rates_range(symbol, mt5_timeframe, begin, until)
        return None if rates is None else _rates_frame(rates)

    def _count(rows: pd.DataFrame) -> int:
        return _eligible_range_count(
            rows, timeframe, start_datetime, end_datetime,
            include_incomplete=include_incomplete, live=live, snapshot=snapshot,
        )

    page_filled = False

    def _read_backwards() -> Optional[pd.DataFrame]:
        """Read the page before the end, the warm-up, and one more bar if there is another page."""
        budget = candles + warmup_bars + 2  # One of them may close after the end.
        largest = max(budget, min(MAX_BARS_PER_READ, max(MAX_HISTORY_BARS, 2 * budget)))
        while True:
            rows = _read_until(last, budget)
            if rows is None:
                return None
            reached_start = len(rows) < budget or first is not None and rows["time"].min() <= first.timestamp()
            if len(rows):
                rows = rows[rows["time"] <= expected_end_ts]
            found = _count(rows)
            # Revisions and rejected bars can fill the whole read without showing that another page exists.
            if found > candles or reached_start:
                break
            if budget >= largest:
                raise _RateDataShapeError(build_error_payload(
                    "Could not establish candle pagination within the provider row budget.",
                    code="candle_history_window_exhausted", operation="data_fetch_candles",
                    remediation="Narrow the requested range or reduce the candle limit.",
                ))
            budget = min(largest, 2 * budget)
        if diagnostics is not None:
            diagnostics["range_fetch"] = {"more_bars": found > candles, "bars_in_range": found if reached_start else None}
        if first is not None and len(rows) and rows["time"].max() < first.timestamp():
            return rows.iloc[:0]
        return rows

    def _opened_by(moment: datetime) -> Optional[datetime]:
        """Return when the last bar up to a moment opened. Before its history, MT5 has none, or reports an error."""
        rows = _read_until(moment, 1)
        if rows is None:
            error = getattr(mt5 if gateway is None else gateway, "last_error", lambda: None)()
            if _terminal_was_unreachable(_mt5_error_code(error)):
                raise ConnectionError("MT5 did not answer, so nobody knows whether it has older bars.")
        opened = [] if rows is None or not len(rows) else [at for at in rows["time"] if at <= moment.timestamp()]
        return datetime.fromtimestamp(opened[-1], dt_timezone.utc) if opened else None

    def _skip_to_bars(begin: datetime, within: timedelta) -> Optional[datetime]:
        """Move a moment without bars close before the next one, or return None if there is none until the end.

        The history can begin years after the start. Halving the time finds that place without loading what follows.
        """
        bar = _opened_by(last)
        if bar is None or bar < begin:
            return None
        while bar - begin > within:
            middle = begin + (bar - begin) / 2
            opened = _opened_by(middle)
            if opened is None or opened < begin:
                begin = middle
            else:
                bar = opened
        return begin

    def _read_forwards() -> Optional[pd.DataFrame]:
        """Read the page after the start, one more bar if there is another page, and the warm-up before it."""
        nonlocal page_filled
        longest = timedelta(seconds=seconds_per_bar * MAX_HISTORY_BARS)
        span = min(longest, timedelta(seconds=seconds_per_bar * max(3 * candles, candles + 7)))
        begin, rows = first, None
        while True:
            until = last if last - begin <= span else begin + span
            part = _read_between(begin, until) if begin <= last else pd.DataFrame()
            if until < last and (part is None or not len(part)):
                # The market was closed, or the history begins later. Before it, MT5 has no bars, or reports an error.
                span = max(span, timedelta(days=10))
                near = _skip_to_bars(begin, span)
                until = last if near is None or last - near <= span else near + span
                if near is not None:
                    part = _read_between(near, until)
            if part is None:
                return None
            if rows is None or not len(rows):
                rows = part
            elif len(part):
                rows = pd.concat([rows, part[part["time"] > begin.timestamp()]], ignore_index=True)
            found = _count(rows)
            # One bar more than wanted shows that there is another page, or too much for an analysis.
            page_filled = found > candles
            if page_filled or until >= last:
                break
            begin, span = until, min(longest, 2 * span)
        if diagnostics is not None:
            diagnostics["range_fetch"] = {
                "more_bars": found > candles, "bars_in_range": found if until >= last else None,
            }
        if warmup_bars and len(rows) and first > _MT5_HISTORY_QUERY_MIN:
            # The start of a later page lies a moment after the last bar of the page before it.
            earlier = _read_until(first, warmup_bars + 1)
            if earlier is not None and len(earlier):
                rows = pd.concat([earlier[earlier["time"] < first.timestamp()], rows], ignore_index=True)
        return rows

    def _fetch() -> Optional[pd.DataFrame]:
        if first is None and not end_datetime:
            return _read_until(now, candles + warmup_bars + int(not include_incomplete))
        if first is None or range_selection == "last_n":
            return _read_backwards()
        return _read_forwards()

    # The first page of a period decides when it ends. Later pages are rated by that time, too.
    wall_clock_ts = _utc_epoch_seconds(now)
    range_query = bool(start_datetime or end_datetime)
    # A request that ends "now" is live, although that moment is over by the time of this line.
    live = expected_end_ts >= (wall_clock_ts - 60 if snapshot is None else _utc_epoch_seconds(snapshot))
    freshness_reference_ts = wall_clock_ts if live and range_query else expected_end_ts

    def _describe_newest_bar(rates: pd.DataFrame, newer_quote: Optional[float]) -> Dict[str, Any]:
        """Rate the age of the newest complete bar. ``stale_reason`` is set if it is older than trading hours explain."""
        last_open = float(rates["time"].iloc[-1])
        if live:
            # The newest bar that can be complete ended here.
            cutoff = timeframe_bar_open_epoch(freshness_reference_ts, timeframe)
        else:
            cutoff = freshness_reference_ts - seconds_per_bar * (SANITY_BARS_TOLERANCE + int(not include_incomplete))
        forming = _is_last_bar_forming(rates, timeframe, current_time_epoch=wall_clock_ts)
        if forming and include_incomplete:
            complete_open = complete_at = last_open  # The forming bar itself shows that quotes arrive.
        else:
            # Two bars can share a time after clocks have gone forward.
            opens = rates["time"].tail(3).astype(float)
            complete = [opened for opened in opens if opened < last_open or not forming]
            complete_open = complete[-1] if complete else None
            complete_at = bar_close_epoch(complete_open, timeframe) if complete else None
        meta = _build_candle_freshness_diagnostics(
            last_bar_epoch=complete_at,
            expected_end_epoch=expected_end_ts,
            freshness_cutoff_epoch=cutoff,
            data_freshness_reference_epoch=freshness_reference_ts,
            timestamp_reference_epoch=wall_clock_ts,
        )
        meta["last_bar_open_epoch"] = complete_open
        _attach_candle_timestamp_skew(
            meta, observed_epoch=last_open, reference_epoch=wall_clock_ts, basis="latest_bar_open",
        )
        if live and range_query:
            if complete_at is not None:
                meta["query_end_gap_seconds"] = round(max(0.0, expected_end_ts - complete_at), 3)
            meta["query_end_gap_anchor"] = FRESHNESS_ANCHOR_QUERY_EXPECTED_END
            meta["query_end_gap_metric"] = FRESHNESS_METRIC_REQUESTED_RANGE_END_GAP
        if live:
            meta["data_freshness_anchor"] = FRESHNESS_ANCHOR_WALL_CLOCK
            meta["data_freshness_metric"] = FRESHNESS_METRIC_LAST_COMPLETED_BAR_AGE
        else:
            meta["data_freshness_anchor"] = FRESHNESS_ANCHOR_QUERY_EXPECTED_END
            meta["data_freshness_metric"] = FRESHNESS_METRIC_REQUESTED_RANGE_END_GAP
        if not live or page_filled or meta["last_bar_within_policy_window"]:
            return meta
        closure = closed_session_context(
            symbol,
            now_epoch=expected_end_ts,
            item="bar",
            data_age_seconds=meta["data_freshness_seconds"],
            symbol_info=symbol_info,
        )
        # A quote or bar from inside a closure shows that the calendar does not fit this symbol.
        closed_at = datetime.fromisoformat(closure["assumed_closure_start"]).timestamp() if closure else math.inf
        calendar_is_wrong = (
            quote_beats_calendar(newer_quote, closed_at, expected_end_ts) or last_open > closed_at + QUOTE_STALE_SECONDS
        )
        if not calendar_is_wrong and meta.get("timestamp_in_future") is not True:
            if closure is not None and not forming and closure.get("freshness_policy_relaxed"):
                _note_closed_market(meta, closure)
                return meta
            if complete_at is not None and freshness_hole_explained_by_session(
                symbol, last_completed_epoch=complete_at, cutoff_epoch=cutoff, bar_seconds=seconds_per_bar,
                symbol_info=symbol_info,
            ):
                meta["last_bar_within_policy_window"] = True
                return meta
        meta["stale_reason"] = (
            f"There is no bar between {format_epoch_utc(complete_at)} and {format_epoch_utc(last_open)}. "
            "The market was probably closed or paused then."
            if forming and complete_at is not None
            else "Nothing newer than the last bar has arrived. The market is probably closed or paused."
        )
        return meta

    needed_until = min(expected_end_ts, wall_clock_ts)
    was_hidden = getattr(symbol_info, "visible", None) is False
    # Bars that come from trades can pause while quotes go on.
    quotes_make_bars = _symbol_candle_price_basis(symbol_info) != "last_trade"

    def _newest_bar() -> Optional[float]:
        """When the newest bar opened that the terminal has, which can be long after the period."""
        try:
            opened = _opened_by(broker_now())
        except ConnectionError:
            return newest
        return opened.timestamp() if opened else None

    def _reaches_the_end(opened: Optional[float]) -> bool:
        return opened is not None and bar_close_epoch(opened, timeframe) >= needed_until

    def _last_quote() -> Optional[float]:
        try:
            return tick_epoch((mt5 if gateway is None else gateway).symbol_info_tick(symbol)) if quotes_make_bars else None
        except Exception:
            return None

    # The terminal answers from its own files first and then downloads what is missing, so its first answer can end hours
    # ago. Every quote belongs to a bar. So a quote after the newest bar shows that bars are missing, and it is worth to
    # look again for a moment. In a closed market, quotes and bars stop together.
    deadline: Optional[float] = None
    newest: Optional[float] = None
    has_more = True
    while True:
        try:
            if has_more:
                rates = _fetch()
                if rates is None:
                    return None, None
                newest = float(rates["time"].iloc[-1]) if len(rates) else None
                ends_now = live and snapshot is None and newest is not None
                if not ends_now and not page_filled and not _reaches_the_end(newest) and (retry or newest is not None):
                    newest = _newest_bar()  # One after the period shows that the terminal has loaded everything before it.
        except _RateDataShapeError as exc:
            return None, exc.payload
        except ConnectionError:
            return None, None
        except OSError as exc:
            if exc.errno == errno.EINVAL:
                return None, _MT5_INVALID_DATE_RANGE_ERROR
            raise
        newer_quote, nothing_known = None, newest is None
        # The first N bars after a start date are complete without the newest ones.
        if not page_filled and newest is not None and not _reaches_the_end(newest):
            quoted = _last_quote()
            if quoted is not None and quoted >= bar_close_epoch(newest, timeframe):
                newer_quote = quoted
            # A symbol that was hidden has no quote for a moment after it was switched on.
            nothing_known = quoted is None and was_hidden and quotes_make_bars
        freshness: Dict[str, Any] = {}
        if len(rates):
            if rate_age:
                freshness = _describe_newest_bar(rates, newer_quote)
            if diagnostics is not None:
                diagnostics.update(live=live, freshness=freshness)
        if newer_quote is None and not nothing_known and not (sanity_check and "stale_reason" in freshness):
            return rates, None
        if deadline is None:
            deadline = time.monotonic() + (HISTORY_SYNC_TIMEOUT if retry else 0.0)
        in_vain = not nothing_known and _WAITED_IN_VAIN.get((symbol, timeframe)) == (newest, newer_quote)
        if in_vain or time.monotonic() >= deadline:
            break
        time.sleep(HISTORY_SYNC_POLL)
        # One bar is enough to see that there are more, so the period is read again only then.
        has_more = _newest_bar() != newest

    if retry and not nothing_known:
        _WAITED_IN_VAIN[symbol, timeframe] = newest, newer_quote
    if nothing_known and len(rates) and diagnostics is not None:
        diagnostics["newest_bars_missing"] = "few"
    many_are_missing = newer_quote is not None and _many_bars_are_missing(newer_quote, newest, timeframe)
    if newer_quote is not None:
        late = _late_bars_text(symbol, timeframe, newer_quote, newest)
        if "stale_reason" in freshness:
            freshness["stale_reason"] = late
        if diagnostics is not None:
            diagnostics["newest_bars_missing"] = "many" if many_are_missing else "few"
            if many_are_missing:
                diagnostics["late_bars"] = late
    if range_query and diagnostics is not None:
        diagnostics["range_fetch"]["newest_bars_missing"] = many_are_missing
    if not sanity_check or "stale_reason" not in freshness:
        return rates, None
    if freshness.get("timestamp_in_future") is True:
        return None, (
            f"Data appears stale for {symbol} {timeframe}: the latest candle "
            f"timestamp is {freshness.get('timestamp_skew_seconds')}s ahead "
            "of the wall clock. Correct MT5 time alignment before using the feed; "
            "set allow_stale=true only to inspect the anomalous history."
        )
    problem = freshness["stale_reason"] if many_are_missing else broker_connection_warning()
    if problem is not None:
        return None, f"Data appears stale: {problem} Set allow_stale=true to get the bars that MT5 has."
    return rates, None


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


def _build_rates_df(rates: Any) -> pd.DataFrame:
    """Return bars as a table with their times in ``__epoch``. ``volume`` is another name for the tick volume."""
    df = _rates_frame(rates)
    df['__epoch'] = df['time']
    if 'volume' not in df.columns and 'tick_volume' in df.columns:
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
    include_forming: bool = False,
) -> pd.DataFrame:
    """Select the page that a request names. ``include_forming`` is for one that ends now and wants the forming bar."""
    out = df
    if end_datetime:
        last, _ = _parse_fetch_datetime_arg(end_datetime, end_bound=True, timeframe=timeframe)
        out = out.iloc[:0] if last is None else _bars_until(
            out, _utc_epoch_seconds(last), timeframe, end_datetime, include_forming=include_forming,
        )
    if start_datetime:
        first, _ = _parse_fetch_datetime_arg(start_datetime, timeframe=timeframe)
        if first is None:
            out = out.iloc[:0]
        elif timeframe in CALENDAR_TIMEFRAMES and names_a_period(start_datetime):
            # MT5 stamps these bars at broker midnight. One that is still open on the first day belongs to the period.
            out = out.iloc[closed_bar_count(out["__epoch"], timeframe, _utc_epoch_seconds(first)):]
        else:
            out = out.loc[out["__epoch"] >= _utc_epoch_seconds(first)]
    if len(out) > candles:
        out = out.iloc[:candles] if start_datetime and range_selection != "last_n" else out.iloc[-candles:]
    return out.copy() if copy_rows else out


def _bars_until(
    df: pd.DataFrame, end_epoch: float, timeframe: Optional[str], end: Optional[str], *, include_forming: bool = False,
) -> pd.DataFrame:
    """Keep the bars that closed by an instant. A date as the end includes every bar that opened on it."""
    if timeframe and not include_forming and not names_a_period(end):
        return df.iloc[:closed_bar_count(df["__epoch"], str(timeframe), end_epoch)]
    return df.loc[df["__epoch"] <= end_epoch]


def _eligible_range_count(
    rates: Any,
    timeframe: str,
    start: Optional[str],
    end: Optional[str],
    *,
    include_incomplete: bool,
    live: bool,
    snapshot: Optional[datetime] = None,
) -> int:
    """Count distinct, valid target bars before a one-sided range trims to limit."""
    if not len(rates):
        return 0
    frame = _build_rates_df(rates)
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
        include_forming=include_incomplete and live,
    )
    if not include_incomplete:
        clock = broker_now_epoch()
        eligible, _ = _drop_incomplete_tail_df(
            eligible, timeframe,
            current_time_epoch=min(clock, snapshot.timestamp()) if snapshot is not None else clock,
        )
    return len(eligible)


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
        new_name = shown_column(old_name)
        normalized_name = old_name
        if new_name != old_name:
            if old_name in df.columns and new_name not in df.columns and new_name not in rename_map.values():
                rename_map[old_name] = new_name
                normalized_name = new_name
        normalized.append(normalized_name)

    df.columns = [rename_map.get(column, column) for column in df.columns]
    return normalized


def _extend_unique_headers(headers: List[str], columns: List[str]) -> None:
    for column in columns:
        if column not in headers:
            headers.append(column)


def _build_candle_headers(rates: pd.DataFrame, ohlcv: Optional[str]) -> List[str]:
    """Name the columns of the answer before indicators and filters add theirs."""
    requested = _normalize_ohlcv_arg(ohlcv)
    if requested is None:
        ticks, _ = select_bar_volume(rates, ("tick_volume",))
        traded, _ = select_bar_volume(rates, ("real_volume", "tick_volume"))
        headers = ["time", "open", "high", "low", "close", *dict.fromkeys(name for name in (ticks, traded) if name)]
    else:
        names = {"O": "open", "H": "high", "L": "low", "C": "close", "V": "tick_volume"}
        headers = ["time", *(name for letter, name in names.items() if letter in requested)]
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
    if "spread_low" in headers:
        units["spread_low"] = "absolute_price"
    if "spread_low_points" in headers:
        units["spread_low_points"] = "broker_points"
    if units:
        meta["units"] = units
    return meta


def _add_spread_columns(df: pd.DataFrame, headers: List[str], *, price_point: Optional[float]) -> None:
    """Add the lowest spread inside each bar, which is what MT5 stores. Raw-spread accounts do record zeros."""
    if "spread" not in df.columns:
        return
    if price_point is not None and price_point > 0.0:
        df["spread_low"] = df["spread"] * float(price_point)
        headers.append("spread_low")
    df["spread_low_points"] = df["spread"]
    headers.append("spread_low_points")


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


_BAR_COLUMNS = {
    "open", "high", "low", "close", "volume", "tick_volume", "real_volume", "spread", "spread_low", "spread_low_points",
}


def _read_filter(denoise: Optional[DenoiseSpec], ti_spec: Optional[str]) -> Optional[Dict[str, Any]]:
    """Settle when a filter runs and what it smooths, where the request leaves that open. ``columns`` None stands for
    the indicators."""
    spec = _normalize_denoise_spec(denoise, default_when="pre_ti")
    if not spec or spec["method"] == "none":
        return None
    given = denoise if isinstance(denoise, dict) else {}
    if given.get("columns") is not None:
        names = {str(name).lower() for name in spec["columns"]} if isinstance(spec["columns"], list) else set()
        if ti_spec and given.get("when") is None and not names <= _BAR_COLUMNS:
            spec["when"] = "post_ti"  # Bars have no such column, but the indicators may.
    elif spec["when"] == "post_ti":
        if not ti_spec:
            raise DenoiseParameterError(
                spec["method"], "when", "post_ti",
                "pre_ti. With post_ti it smooths indicators, and none is requested",
            )
        spec["columns"] = None
    elif ti_spec and prices_read(ti_spec) != {"close"}:
        # An ATR from raw highs and lows around a smoothed close, which trails behind, was 40% too large.
        spec["columns"] = "ohlc"
    return spec


def _denoise_history_context(spec: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Say how many bars a filter needs before the first returned candle, how many at all, and whether always the same
    number up to the last one."""
    if not spec:
        return None
    method, params, causality = spec["method"], spec["params"], spec["causality"]
    require_filter_inputs(method, params)
    history = filter_history(method, params, causality)
    return {
        "method": method,
        "causality": causality,
        "warmup_bars": min(history.before, MAX_HISTORY_BARS),
        "minimum_bars": history.least,
        **({"window_bars": min(history.window, MAX_HISTORY_BARS)} if history.window else {}),
    }


def _filter_start_warning(context: Dict[str, Any], bars_before: int) -> Optional[Dict[str, Any]]:
    """Say if smoothed values depend on where the loaded data begin."""
    method, needed = context["method"], context["warmup_bars"]
    if bars_before >= needed:
        return None
    return {
        "code": "denoise_warmup_insufficient",
        "scope": "candles",
        "message": (
            f"{method} needs {needed} bars before the first candle to settle, and MT5 has {bars_before}. "
            "The first smoothed values depend on where the data begin."
        ),
    }


def _keep_window(
    df: pd.DataFrame, page: pd.DataFrame, context: Dict[str, Any], bars_before: int,
) -> pd.DataFrame:
    """Keep as many bars as a filter wants that judges them as a whole, or as the page needs with ``bars_before`` it.

    Always the same number up to the last one gives a candle the same smoothed price at every limit.
    """
    if "window_bars" not in context or page.empty:
        return df
    needed = len(df) - df.index.get_loc(page.index[0]) + bars_before
    return df.iloc[-max(context["window_bars"], needed):].copy()


def _mixed_prices_warning(columns: Sequence[str]) -> Dict[str, Any]:
    return {
        "code": "indicator_of_mixed_prices",
        "scope": "candles",
        "message": (
            f"{', '.join(columns)}: calculated from smoothed and raw prices of the same bar, so the values are "
            "distorted. An atr is too large, for example. Smooth columns=ohlc, or leave columns out."
        ),
    }


def _running_total_warning(ti_spec: Optional[str]) -> Optional[Dict[str, Any]]:
    names = dict.fromkeys(name.lower() for name, _args, _kwargs in _parse_ti_specs(ti_spec or ""))
    totals = [name for name in names if name in RUNNING_TOTALS]
    if not totals:
        return None
    return {
        "code": "indicator_running_total",
        "scope": "candles",
        "message": f"{', '.join(totals)}: {RUNNING_TOTAL_NOTE}",
    }


def _apply_stage_denoise(
    df: pd.DataFrame,
    headers: List[str],
    spec: Optional[Dict[str, Any]],
    denoise_apps: List[Dict[str, Any]],
    *,
    when: str,
    ti_cols: Sequence[str] = (),
    named: bool = True,
) -> None:
    """Run the filter if this is its stage. Unless the request ``named`` the columns, only the smoothed close is shown."""
    if not spec or spec["when"] != when:
        return
    if spec["columns"] is None:
        spec = {**spec, "columns": [
            name for name in ti_cols
            if pd.api.types.is_numeric_dtype(df[name]) and not pd.api.types.is_bool_dtype(df[name])
            # One leg of supertrend is empty at any time, and lines through its gaps mean nothing.
            and df[name].loc[df[name].first_valid_index():].notna().all()
        ]}
        if not spec["columns"]:
            raise DenoiseParameterError(
                spec["method"], "when", when,
                f"pre_ti. {', '.join(ti_cols)} cannot be smoothed, because some bars have no value",
            )
    added = apply_denoise_util(df, spec)
    done = df.attrs.get("denoise_last_application") or {}
    overwritten = list(done.get("overwrote_columns") or [])
    shown = added if named or when == "post_ti" else [name for name in added if name == f"close{spec['suffix']}"]
    _extend_unique_headers(headers, shown)
    if added or overwritten:
        keys = ("method", "when", "causality", "keep_original", "suffix", "columns", "params")
        application = {key: spec[key] for key in keys}
        application.update(added_columns=added, overwrote_columns=overwritten)
        if done.get("ohlc_geometry_repaired") and (overwritten or f"high{spec['suffix']}" in shown):
            application["ohlc_geometry_repaired"] = done["ohlc_geometry_repaired"]
            df.attrs.setdefault("denoise_warnings", []).append(
                "On some candles, the smoothed open or close lay above the high or below the low. There, the high or low "
                "was moved to it."
            )
        denoise_apps.append(application)


def _apply_indicator_stage(
    df: pd.DataFrame,
    headers: List[str],
    ti_spec: Optional[str],
    spec: Optional[Dict[str, Any]],
) -> List[str]:
    ti_cols: List[str] = []
    if not ti_spec:
        return ti_cols
    if any(name == "vwap" for name, _, _ in _parse_ti_specs(ti_spec)):
        df.attrs["require_vwap_session_start"] = True

    # A suffix alone is not evidence that this stage created a column.
    # The pre-TI application records its outputs only after a successful run.
    application = df.attrs.get("denoise_last_application") or {}
    pre_ti = spec and spec["when"] == "pre_ti"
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
    # Highs and lows that only moved to a smoothed close are overwritten, but not smoothed.
    prices, smoothed = {"open", "high", "low", "close"}, set(application.get("smoothed_columns", ())) if pre_ti else set()
    mixed = {
        display for column, display in zip(ti_cols, display_names)
        if prices & smoothed & set(inputs.get(column, ())) and prices & set(inputs.get(column, ())) - smoothed
    }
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
        df.columns = [rename_map.get(column, column) for column in df.columns]
        ti_cols = renamed_columns
    df.attrs["indicators_of_mixed_prices"] = [new for old, new in zip(display_names, ti_cols) if old in mixed]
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


def _missing_values_warning(df: pd.DataFrame, columns: List[str]) -> Optional[Dict[str, Any]]:
    """Say which indicators have no value on some candles, and whether the newest candle is one of them."""
    gaps = _indicator_gaps(df, columns)
    if not gaps:
        return None
    counts = ", ".join(f"{column} on {int(missing.sum())}" for column, missing in gaps.items())
    newest = ", ".join(column for column, missing in gaps.items() if missing.iloc[-1])
    return {
        "code": "indicator_values_missing",
        "scope": "candles",
        "message": (
            f"Of {len(df)} candles, some have no value: {counts}. MT5 has too few bars before them, or the bars do not "
            "allow the calculation." + (f" The newest candle has no {newest}." if newest else "")
        ),
    }


def _prepare_candle_window(
    df: pd.DataFrame,
    *,
    headers: List[str],
    include_spread: bool,
    price_point: Optional[float],
    timeframe: str,
    completion_epoch: Optional[float],
    start: Optional[str],
    end: Optional[str],
    limit: int,
    range_selection: Optional[str],
    include_forming: bool = False,
) -> Tuple[pd.DataFrame, List[str], int, int]:
    """Resolve revisions and bar completion before any stateful transform."""
    if include_spread:
        _add_spread_columns(df, headers, price_point=price_point)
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
            include_forming=include_forming,
        )
        if target.empty:
            df = df.iloc[:0]
        elif target.index[-1] != df.index[-1]:
            df = df.loc[:target.index[-1]].copy()
    return df, notices, original_count - clean_count, unfinished


def _describe_pauses(
    epochs: np.ndarray, *, bar_seconds: float, symbol: str, symbol_info: Any, use_client_tz: bool,
) -> Tuple[List[Dict[str, Any]], List[Tuple[int, float, float]]]:
    """List every pause between two bars, and separately the holes, which the usual trading hours do not explain."""
    holes = find_holes(epochs, bar_seconds, symbol, symbol_info)
    first_missing = {start for _bars, start, _end in holes}
    show = _format_time_minimal_local if use_client_tz else _format_time_minimal
    pauses = [
        {
            "from": show(before),
            "to": show(after),
            "gap_seconds": after - before,
            "missing_bars_est": max(1, round((after - before) / bar_seconds) - 1),
            "explained_by_trading_hours": before + bar_seconds not in first_missing,
        }
        for before, after in (epochs[at:at + 2].tolist() for at in np.flatnonzero(np.diff(epochs) > 1.5 * bar_seconds))
    ]
    return pauses, holes


def _worth_naming(holes: List[Tuple[int, float, float]], bar_seconds: float) -> List[Tuple[int, float, float]]:
    """Leave out holes of up to three bars and less than an hour. Minutes without a quote have no bar."""
    return [hole for hole in holes if hole[0] > SANITY_BARS_TOLERANCE or hole[0] * bar_seconds >= 3600]


def _missing_bars_warning(holes: List[Tuple[int, float, float]]) -> Optional[Dict[str, Any]]:
    if not holes:
        return None
    bars, start, end = max(holes)
    span = f"from {format_epoch_utc(start, timespec='minutes')} to {format_epoch_utc(end, timespec='minutes')}"
    if len(holes) == 1:
        missing = f"{bars} bar{'s are' if bars > 1 else ' is'} missing {span}."
    else:
        missing = f"{sum(hole[0] for hole in holes)} bars are missing in {len(holes)} places. The longest gap is {span}."
    return {
        "code": "missing_bars",
        "scope": "candles",
        "message": f"{missing} The usual trading hours do not explain this. It can be a holiday or a hole in the data.",
    }


def _bar_spacing(epochs: pd.Series, timeframe: str, row_seconds: Optional[int] = None) -> Dict[str, Any]:
    """Tell whether loaded bars are as far apart as their timeframe says, or the rows that simplify made of them as
    ``row_seconds`` says. Of fewer than five intervals, one can be a weekend."""
    expected = row_seconds or TIMEFRAME_SECONDS[timeframe]
    intervals = pd.to_numeric(epochs, errors="coerce").diff()
    intervals = intervals[intervals > 0]
    median = share = matches = None
    if len(intervals) >= 5:
        median = round(float(intervals.median()), 3)
        share = round(float(intervals.between(expected * 0.75, expected * 1.5).mean()) * 100.0, 2)
        matches = not (median > expected * 1.5 and share < 20.0)
        if not matches and not row_seconds and timeframe in ("H8", "H12") and median == TIMEFRAME_SECONDS["D1"]:
            # A stock trades for less than eight hours, so it has one such bar a day. Daily bars open with the day.
            newest = float(epochs.iloc[-1])
            matches = timeframe_bar_open_epoch(newest, "D1") != newest
    return {
        "requested_bar_seconds": expected,
        "observed_median_bar_seconds": median,
        "intervals_checked": len(intervals),
        "matching_interval_pct": share,
        "spacing_matches_timeframe": matches,
        "status": {None: "insufficient_sample", True: "ok", False: "timeframe_mismatch"}[matches],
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
        return

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        time_values = pd.to_datetime(
            epochs,
            unit='s',
            utc=True,
            errors="coerce",
        )
        if use_client_tz:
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


class NoHistory(ValueError):
    """The broker has no bars in the requested range."""


class RunningBar(NamedTuple):
    """The bar after the last closed one, as it was at the moment ``seen``."""

    opened: float
    price: float
    seen: float


def too_many_bars(what: str) -> RuntimeError:
    """Refuse a request for more bars than it may load."""
    return RuntimeError(
        f"{what} more than {MAX_HISTORY_BARS:,} bars. mtdata loads at most that many for one request, because the "
        "terminal answers no program while it downloads old ones. Use a shorter period or a longer timeframe."
    )


def history_with_warmup(
    fetch: Callable[..., pd.DataFrame],
    count: int,
    warmup: int,
    *,
    start: Optional[str] = None,
    end: Optional[str] = None,
    only_first: bool = False,
) -> Tuple[pd.DataFrame, int]:
    """Load bars to evaluate and up to ``warmup`` bars before them.

    ``fetch(count, start=..., end=...)`` loads closed bars. Returns the frame and
    the position of the first bar to evaluate. A period with a start ignores ``count``,
    unless ``only_first`` asks for so many bars after the start.
    """
    if not start:
        if count + warmup > MAX_HISTORY_BARS:
            raise too_many_bars("The test needs")
        frame = fetch(count + warmup, end=end)
        return frame, max(0, len(frame) - count)
    frame = fetch(count, start=start, end=end, range_selection="first_n") if only_first else fetch(1, start=start, end=end)
    if frame.empty:
        return frame, 0
    first = float(frame["time"].iloc[0])
    try:
        earlier = fetch(warmup, end=format_epoch_utc(first)) if warmup else frame.iloc[:0]
    except NoHistory:
        return frame, 0
    if earlier.empty:
        return frame, 0
    notes, rejected = (
        [*earlier.attrs.get(name, ()), *frame.attrs.get(name, ())] for name in ("warnings", "invalid_candle_epochs")
    )
    earlier, attrs = earlier[earlier["time"] < first], frame.attrs
    if (factor := attrs.get("split_factor")) is None:  # Only stocks have one.
        joined = pd.concat([earlier, frame], ignore_index=True)
    else:
        # A split can also lie between the two parts.
        joined, _, splits = undo_splits(pd.concat([rescale(earlier, factor), frame], ignore_index=True))
        notes += splits
    joined.attrs = {
        **attrs, "warnings": list(dict.fromkeys(notes)), "invalid_candle_epochs": tuple(dict.fromkeys(rejected)),
    }
    return joined, len(earlier)


def note_late_start(bars: pd.DataFrame, start: Optional[str], timeframe: str) -> None:
    """Add a warning to the bars of a test if the broker has none from the beginning of its period."""
    wanted = _parse_fetch_datetime_arg(start, timeframe=timeframe)[0] if start and len(bars) else None
    if wanted is None:
        return
    first = float(bars["time"].iloc[0])
    if first > wanted.timestamp() + max(LONGEST_CLOSURE_SECONDS, 2 * TIMEFRAME_SECONDS[timeframe]):
        text = f"The broker's first bar is from {format_epoch_utc(first)[:10]}, so the test does not begin on {wanted:%Y-%m-%d}."
        bars.attrs["warnings"] = [*bars.attrs.get("warnings", ()), text]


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

    Without ``start``, these are the newest ``count`` bars before ``end`` or ``as_of``. With it, they are all bars of
    the period, whatever ``count`` is. A period without an end runs to the newest bar.
    ``range_selection`` "last_n" loads and returns only the newest ``count`` bars of the period, "first_n" the oldest.
    A period that cannot have more bars than wanted is read by its time, so nothing before it is loaded.
    Without ``retry``, MetaTrader is asked only once, although it downloads missing bars after the first request.

    History-quality diagnostics and any cleanup warnings are attached to the
    returned frame's ``attrs`` without changing the DataFrame return contract. ``newest_bars_missing`` is "few" or
    "many" if a quote is newer than the newest bar. A symbol that is quoted but rarely changes can lack a few, and one
    that was hidden and has no quote yet, too.
    ``asked_at`` is the moment for which they were asked: now, or the end of the period. It is left out if many bars are
    missing, so that nobody takes them for hours without trading.
    If closed bars up to now were asked for, ``running_bar`` is the bar after them, unless the market is closed.
    For stocks, ``splits`` has those of the warnings that name a jump of the price which may be a split.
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
        if parsed_as_of.timestamp() > broker_now_epoch() + 1.0:
            raise RuntimeError("as_of must not be in the future.")

    resolved_symbol = (
        resolve_broker_symbol_name(symbol)
        if gateway is None
        else resolve_broker_symbol_name(symbol, gateway=gateway)
    )
    resolved_end = as_of or end or ("now" if start else None)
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
            resolved_end = parsed_end.isoformat().replace("+00:00", "Z")
        else:
            parsed_start = parsed
            start = parsed.isoformat().replace("+00:00", "Z")
    newest_only = parsed_start is None or range_selection == "last_n"
    oldest_only = parsed_start is not None and range_selection == "first_n"
    all_bars = not newest_only and not oldest_only
    fetch_count = MAX_HISTORY_BARS if all_bars else requested_count
    if all_bars or newest_only and parsed_start is not None:
        # Markets close at night and on weekends, so a longer period may still have few enough bars. Count from its end.
        bars_at_most = (parsed_end - parsed_start).total_seconds() / TIMEFRAME_SECONDS[timeframe]
        range_selection = "last_n" if bars_at_most >= fetch_count else None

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
            "rate_age": False,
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
    if all_bars and diagnostics.get("range_fetch", {}).get("more_bars"):
        raise too_many_bars("The period has")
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
        late = diagnostics.get("late_bars")
        raise NoHistory(
            f"No data is available {'yet ' if late else ''}for {resolved_symbol} {timeframe} in the requested range. "
            f"{late or 'Widen or correct the historical range.'}"
        )

    df = _build_rates_df(rates).drop(columns="__epoch")
    rows_before_quality = int(len(df))
    df, history_warnings = validate_and_clean_ohlcv_frame(df, epoch_col="time")
    rows_after_quality = int(len(df))
    if _symbol_category(info or info_before) in ("stocks", "etfs"):
        # Before the forming bar is left out: on the day of a split, only that one has the new price.
        attrs = df.attrs
        df, split_factor, splits = undo_splits(df)
        df.attrs = {**attrs, "split_factor": split_factor, "splits": splits}
        history_warnings += splits
    newest_bars_missing = diagnostics.get("newest_bars_missing")
    if "late_bars" in diagnostics:
        history_warnings.append(diagnostics["late_bars"])

    if parsed_start is not None:
        df = df.loc[df["time"] >= parsed_start.timestamp()]
    now, running_bar = broker_now_epoch(), None
    up_to_now = not (as_of or end or include_incomplete or oldest_only)
    if up_to_now and _is_last_bar_forming(df, timeframe, current_time_epoch=now):
        opened, price = df[["time", "close"]].iloc[-1]
        running_bar = RunningBar(float(opened), float(price), now) if opened <= now else None
    if parsed_end is not None:
        cutoff = min(parsed_end.timestamp(), now)
        if include_incomplete:
            df = df.loc[df["time"] <= cutoff]
        else:
            df = df.iloc[:closed_bar_count(df["time"], timeframe, cutoff)]

    if not include_incomplete and not resolved_end:
        df, _trimmed = _drop_incomplete_tail_df(df, timeframe, current_time_epoch=now)

    if newest_only and len(df) > requested_count:
        df = df.iloc[-requested_count:]
    elif oldest_only:
        df = df.iloc[:requested_count]
    df = df.reset_index(drop=True)

    # Retain evidence of rejected bars within the requested observation window.
    # A normal gap in trading hours is not evidence of a dropped observation.
    if df.attrs.get("invalid_candle_epochs") and len(df):
        lower = float(df["time"].iloc[0])
        upper = min(parsed_end.timestamp(), broker_now_epoch()) if parsed_end else broker_now_epoch()
        df.attrs["invalid_candle_epochs"] = tuple(
            epoch for epoch in df.attrs["invalid_candle_epochs"]
            if lower < epoch <= upper and (include_incomplete or bar_close_epoch(epoch, timeframe) <= upper)
        )

    spacing = _bar_spacing(df["time"], timeframe)
    if spacing["spacing_matches_timeframe"] is False:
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
    df.attrs["newest_bars_missing"] = newest_bars_missing
    if newest_bars_missing != "many":
        df.attrs["asked_at"] = now if parsed_end is None else min(parsed_end.timestamp(), now)
    df.attrs["running_bar"] = running_bar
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
        columns_named = isinstance(denoise, dict) and denoise.get("columns") is not None
        try:
            filter_spec = _read_filter(denoise, ti_spec)
            denoise_history_context = _denoise_history_context(filter_spec)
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

            denoise_warmup_bars = 0
            if denoise_history_context:
                denoise_warmup_bars = denoise_history_context.get("window_bars", denoise_history_context["warmup_bars"])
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
            return _build_rate_fetch_error(
                symbol, timeframe, info_before=_info_before, dated=historical_bounds_requested,
            )

        # Generate tabular format with dynamic column filtering
        if len(rates) == 0:
            return _build_no_data_error_with_context(
                symbol, timeframe, mt5_timeframe, start_datetime, end_datetime,
                late_bars=rate_fetch_diagnostics.get("late_bars"),
            )
        rates = _build_rates_df(rates)
        raw_bars_fetched = int(len(rates))
        last_opens = rates["time"].tail(2).astype(float).tolist()
        ends_now = bool(rate_fetch_diagnostics.get("live"))
        include_forming = include_incomplete and ends_now
        ends = _parse_fetch_datetime_arg(end_datetime, end_bound=True, timeframe=timeframe)[0] if end_datetime else None
        ends_at = math.inf if ends is None else _utc_epoch_seconds(ends)
        # An exact moment in the past leaves out the bar that was forming then. No option can bring it back.
        ends_at_past_moment = not ends_now and not names_a_period(end_datetime)
        past_partial_bar = (
            include_incomplete and ends_at_past_moment
            and last_opens[-1] < ends_at < bar_close_epoch(last_opens[-1], timeframe)
        )
        live_bar_reference_epoch = broker_now_epoch()
        if snapshot is not None:
            live_bar_reference_epoch = min(live_bar_reference_epoch, snapshot.timestamp())
        # Requested bounds only clip the returned window. Bar completion is a
        # live fact and must never be advanced by a future range end.
        completion_reference_epoch = live_bar_reference_epoch
        headers = _build_candle_headers(rates, ohlcv)
        client_tz = None if force_utc else _resolve_client_tz()
        _use_ctz = client_tz is not None
        try:
            df, ohlcv_warnings, quality_rows_removed, incomplete_candles_skipped = _prepare_candle_window(
                rates,
                headers=headers,
                include_spread=include_spread,
                price_point=price_point,
                timeframe=timeframe,
                completion_epoch=None if include_incomplete else completion_reference_epoch,
                start=start_datetime if denoise or ti_spec else None,
                end=end_datetime if denoise or ti_spec else None,
                limit=candles,
                range_selection=range_selection,
                include_forming=include_forming,
            )
        except ValueError as exc:
            return {"error": str(exc)}
        if ends_at_past_moment or last_opens[-1] >= ends_at:
            incomplete_candles_skipped = 0  # The bar that is forming now does not belong to the period.
        if df.empty and quality_rows_removed < raw_bars_fetched:
            return _build_no_data_error_with_context(
                symbol, timeframe, mt5_timeframe, start_datetime, end_datetime,
                bar_is_forming=incomplete_candles_skipped > 0,
            )
        if df.empty:
            return {"error": f"No valid candle data available for {symbol}"}

        # Track denoise metadata if applied
        denoise_apps: List[Dict[str, Any]] = []
        denoise_warnings: List[str] = []
        ti_warnings: List[Dict[str, Any]] = []
        minimum_denoise_bars = denoise_history_context["minimum_bars"] if denoise_history_context else 0
        if len(df) < minimum_denoise_bars:
            method = denoise_history_context["method"]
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
        page = partial(
            _trim_df_to_target, start_datetime=start_datetime, end_datetime=end_datetime, candles=candles,
            timeframe=timeframe, range_selection=range_selection, include_forming=include_forming,
        )
        # Both stages need the bars before the first candle of the answer, so these go last.
        if filter_spec and filter_spec["when"] == "pre_ti":
            df = _keep_window(df, page(df, copy_rows=False), denoise_history_context, indicator_warmup_bars)
            _apply_stage_denoise(df, headers, filter_spec, denoise_apps, when="pre_ti", named=columns_named)
        try:
            ti_cols = _apply_indicator_stage(df, headers, ti_spec, filter_spec)
        except ValueError as exc:
            return _indicator_validation_error(str(exc), received=ti_spec)
        if mixed := df.attrs.get("indicators_of_mixed_prices"):
            ti_warnings.append(_mixed_prices_warning(mixed))
        if running_total := _running_total_warning(ti_spec):
            ti_warnings.append(running_total)
        if filter_spec and filter_spec["when"] == "post_ti":
            df = _keep_window(df, page(df, copy_rows=False), denoise_history_context, 0)
            _apply_stage_denoise(df, headers, filter_spec, denoise_apps, when="post_ti", ti_cols=ti_cols)
        denoise_warnings.extend(consume_denoise_warnings(df))
        loaded_epochs = df["__epoch"]
        df = page(df)
        rows_after_target_trim = int(len(df))
        page_opens = df["__epoch"].iloc[[0, -1]].tolist() if len(df) else None
        if missing_values := _missing_values_warning(df, ti_cols):
            ti_warnings.append(missing_values)
        if denoise_apps and page_opens:
            bars_before = int((loaded_epochs < page_opens[0]).sum())
            if unsettled := _filter_start_warning(denoise_history_context, bars_before):
                ti_warnings.append(unsettled)

        # Ensure headers are unique and exist in df
        headers = [h for h in headers if h in df.columns]

        expected_bar_seconds = float(TIMEFRAME_SECONDS[timeframe])
        describe_pauses = partial(
            _describe_pauses, bar_seconds=expected_bar_seconds, symbol=symbol, symbol_info=_info or _info_before,
            use_client_tz=_use_ctz,
        )
        source_epochs = df["__epoch"].to_numpy(dtype=float)
        session_gaps, holes = describe_pauses(source_epochs)
        after_pauses = np.diff(source_epochs) > 1.5 * expected_bar_seconds
        gap_before = dict(zip(source_epochs[1:][after_pauses].tolist(), session_gaps))
        history_starts_later = False
        range_fetch = rate_fetch_diagnostics.get("range_fetch") or {}
        if start_datetime and page_opens and not (range_selection == "last_n" and range_fetch.get("more_bars")):
            starts, _ = _parse_fetch_datetime_arg(start_datetime, timeframe=timeframe)
            # Later pages start a moment after the last bar of the page before them.
            before_start = max(0.0, (starts - timedelta(microseconds=1)).timestamp())
            opened_before = max(0.0, timeframe_bar_open_epoch(before_start, timeframe))
            missing_first = describe_pauses(np.array([opened_before, page_opens[0]]))[1]
            if _worth_naming(missing_first, expected_bar_seconds):
                # Holidays and outages leave hours empty, too. Only MT5 can tell whether it has older bars.
                with _symbol_ready_guard(symbol, info_before=_info_before):
                    older = _mt5_copy_rates_from(symbol, mt5_timeframe, starts, 1)
                history_starts_later = older is None or not len(older)
                if not history_starts_later:
                    holes += missing_first
        spacing_quality = _bar_spacing(df["__epoch"], timeframe)
        gap_after_last_bar: Optional[Dict[str, Any]] = None
        if incomplete_candles_skipped and not historical_bounds_requested and len(last_opens) == 2:
            if source_epochs[-1] == last_opens[0]:
                gap_after_last_bar = next(iter(describe_pauses(np.array(last_opens, dtype=float))[0]), None)
        if gap_after_last_bar is not None:
            gap_after_last_bar.update(
                {
                    "position": "after_last_closed_bar",
                    "next_bar_state": "forming_excluded",
                }
            )
            session_gaps.append(gap_after_last_bar)
        spacing_quality["spacing_complete"] = not session_gaps
        spacing_quality["session_gap_count"] = len(session_gaps)
        if session_gaps and spacing_quality["status"] == "ok":
            spacing_quality["status"] = "session_gaps_detected"

        # Optionally reduce number of rows for readability/output size
        uses_talib = df.attrs.get("indicator_uses_talib") is True
        rsi_scales = df.attrs.get("rsi_scales", {})
        indicator_backends = df.attrs.get("indicator_backends")
        indicator_volume_source = df.attrs.get("indicator_volume_source")
        indicator_inputs_denoised = df.attrs.get("indicator_inputs_denoised") is True
        original_rows = len(df)
        tail_is_forming = _is_last_bar_forming(df, timeframe, current_time_epoch=completion_reference_epoch)
        simplify_meta = None
        if simplify is not None:
            try:
                simplify_spec = complete_simplify_spec(simplify, original_rows)
                df, simplify_meta = simplify_rows(df, simplify_spec, bar_seconds=int(expected_bar_seconds))
            except ValueError as exc:
                return build_error_payload(
                    str(exc), code="invalid_input", operation="data_fetch_candles", details={"parameter": "simplify"},
                )
        # The modes encode and symbolic return a text instead of candles.
        if "__epoch" in df:
            _format_candle_times(
                df, headers, time_as_epoch=time_as_epoch, use_client_tz=_use_ctz, client_tz=client_tz,
            )
        else:
            headers = list(df)
        thinned = simplify_meta is not None and len(df) < original_rows and "__epoch" in df
        if thinned:
            source_spacing_quality = spacing_quality
            spacing_quality = _bar_spacing(
                df["__epoch"], timeframe, simplify_meta.get("bucket_seconds", TIMEFRAME_SECONDS[timeframe]),
            )
            spacing_quality["spacing_complete"] = spacing_quality["spacing_matches_timeframe"] is True
            spacing_quality["session_gap_count"] = len(session_gaps)
            if not spacing_quality["spacing_complete"]:
                spacing_quality["status"] = "simplified_irregular"
        # Assemble rows from (possibly reduced) DataFrame for selected headers
        ti_added_cols = [str(c) for c in ti_cols if isinstance(c, str)]
        smoothed = [column for application in denoise_apps for column in application["added_columns"]]
        added_prices, measures = _split_added_columns(
            [*ti_added_cols, *smoothed], filter_spec["suffix"] if filter_spec else "_dn",
        )
        payload = _candle_table_from_frame(
            df,
            headers,
            digits=price_digits,
            price_columns=_CANDLE_PRICE_COLUMNS | added_prices,
            measures=measures,
        )
        as_of_epoch = broker_now_epoch()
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
        candles_requested = int(candles)
        has_forming_candle = bool(incomplete_candles_skipped or tail_is_forming)
        forming_candle_included = bool(include_incomplete and tail_is_forming)
        forming_candle_skipped = bool(incomplete_candles_skipped and not include_incomplete)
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
            cut_ends = set((simplify_meta or {}).get("partial_rows", ()))
            for index, row in enumerate(data_rows):
                ends = [name for name, at in (("first", 0), ("last", len(data_rows) - 1)) if index == at]
                row["bar_state"] = "partial" if cut_ends.intersection(ends) else "closed"
                if forming_candle_included and "last" in ends:
                    row["bar_state"] = "forming"
            if gap_before and "__epoch" in df:
                for row, opened in zip(data_rows, df["__epoch"].tolist()):
                    if pause := gap_before.get(opened):
                        row["gap_before"] = {name: value for name, value in pause.items() if name not in ("from", "to")}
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
                    payload["broker_timezone"] = (
                        getattr(broker_tz, "key", None)
                        or getattr(broker_tz, "zone", None)
                        or str(broker_tz)
                    )
        quality_excluded = min(quality_rows_removed, max(0, candles_requested - original_rows - incomplete_candles_skipped))
        # Dates say how many candles there are. Without them, the limit does, and the history can be shorter.
        shortfall = 0 if historical_bounds_requested else max(
            0, candles_requested - original_rows - incomplete_candles_skipped - quality_excluded,
        )
        excluded = {
            "forming_bar": incomplete_candles_skipped,
            "quality_filtered": quality_excluded,
            "simplification": max(0, original_rows - candles_returned),
            "window_or_source_shortfall": shortfall,
        }
        excluded["total"] = sum(excluded.values())
        candle_counts = {
            "requested": candles_requested,
            "returned": candles_returned,
            "source_rows_returned": original_rows,
            "excluded": excluded,
        }
        volume_metadata = _candle_volume_metadata(headers)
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
        latest_bar_epoch = float(source_epochs[-1]) if len(source_epochs) else None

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
                        "quality_rows_removed": int(quality_rows_removed),
                        "page_opens": page_opens,
                        "history_starts_later": history_starts_later,
                        **range_fetch,
                    },
                    "indicators": {
                        "requested": bool(ti_spec),
                        "spec": without_decimals(ti_spec),
                        "added_columns": ti_added_cols,
                        **({"rsi_scales": rsi_scales} if rsi_scales else {}),
                        "volume_source": indicator_volume_source,
                        "index_time_basis": "utc_epoch" if ti_spec else None,
                    },
                    "time_normalization": dict(time_normalization),
                },
            },
        })
        payload["bar_spacing"] = spacing_quality
        if thinned:
            payload["source_bar_spacing"] = source_spacing_quality
            if spacing_quality["spacing_matches_timeframe"] is False:
                payload["returned_spacing_irregular"] = True
        elif spacing_quality["spacing_matches_timeframe"] is False:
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
        if indicator_volume_source:
            payload["indicator_volume_source"] = indicator_volume_source
        if ti_added_cols:
            payload["indicator_columns"] = list(ti_added_cols)
            spec_text = without_decimals(ti_spec)
            if spec_text:
                payload["indicators_spec"] = spec_text
        if ti_spec:
            payload["indicator_engine"] = indicator_engine_provenance(uses_talib=uses_talib)
            if indicator_backends:
                payload["indicator_engine"]["by_column"] = indicator_backends
        data_window = {
            "start": first_bar_time,
            "end": latest_bar_time,
            "requested_limit": candles_requested,
            "returned_count": candles_returned,
            "latest_bar_complete": not tail_is_forming if candles_returned else None,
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
        if past_partial_bar:
            payload.setdefault("warnings", []).append(
                "include_incomplete has no effect here: the values that the last candle had at the end of this period "
                "cannot be recovered."
            )
        if incomplete_candles_skipped and not include_incomplete:
            payload["hint"] = "Set include_incomplete=true to include the latest forming candle."
        if isinstance(freshness_diagnostics, dict):
            payload["meta"]["diagnostics"]["freshness"] = dict(freshness_diagnostics)
        payload["timezone"] = display_timezone_label(
            use_client_tz=_use_ctz,
            client_tz=client_tz,
            fallback="local",
        )
        if simplify is not None and simplify_meta is None:
            payload.update(nothing_left_out(simplify_spec, original_rows))
        if simplify_meta is not None:
            payload["simplified"] = True
            averages = [name for name in simplify_meta.pop("segment_mean_columns", ()) if name in headers]
            if averages:
                simplify_meta["segment_mean_columns"] = averages
            payload["simplify"] = simplify_meta
            if simplify_meta["mode"] in {"select", "approximate", "segment"} and len(df) < original_rows:
                payload["series_type"] = "downsampled_visualization"
                payload["equal_interval"] = False
                payload["analysis_compatible"] = False
                if simplify_meta.get("segment_mean_columns"):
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
                suffix = filter_spec["suffix"] if filter_spec else "_dn"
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
                if "duplicate candle" in warning_text:  # Bars of the answer were removed, so a program may have to react.
                    warning_text = {"code": "duplicate_candles_removed", "scope": "candles", "message": warning_text}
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
            payload["session_gaps"] = session_gaps
            if gap_after_last_bar is not None:
                payload["gap_after_last_bar"] = gap_after_last_bar
        if missing_bars := _missing_bars_warning(_worth_naming(holes, expected_bar_seconds)):
            payload.setdefault("warnings", []).append(missing_bars)
        if not ends_now and (late := rate_fetch_diagnostics.get("late_bars")):  # Else the candles are stale.
            payload.setdefault("warnings", []).append(
                {"code": "newest_bars_missing", "scope": "candles", "message": late}
            )

        return payload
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
                "Name columns of the answer, such as close or rsi_14. Indicators can be smoothed "
                "with when=post_ti only, which is the default for their columns."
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
