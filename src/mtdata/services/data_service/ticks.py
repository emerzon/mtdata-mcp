import math
import time
from contextlib import nullcontext, suppress
from datetime import datetime, timedelta
from datetime import timezone as dt_timezone
from decimal import Decimal
from numbers import Real
from typing import Any, Dict, Iterable, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd

from ...shared.constants import (
    DEFAULT_ROW_LIMIT,
    FETCH_RETRY_ATTEMPTS,
    FETCH_RETRY_DELAY,
    SIMPLIFY_DEFAULT_METHOD,
    SIMPLIFY_DEFAULT_MODE,
    TICKS_LOOKBACK_DAYS,
)
from ...shared.market_units import forex_points_per_pip
from ...shared.schema import SimplifySpec
from ...utils.coercion import exact_integer
from ...utils.coercion import finite_real as _finite_or_none
from ...utils.market_metadata import build_tick_freshness_context
from ...utils.mt5 import (
    _mt5_copy_ticks_range,
    _symbol_info_from_source,
    broker_now_epoch,
    describe_mt5_time_normalization,
    get_symbol_info_cached,
    mt5,
    resolve_broker_symbol_name,
)
from ...utils.mt5 import (
    symbol_history_guard as _symbol_ready_guard,
)
from ...utils.mt5 import (
    symbol_path as _symbol_path,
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
from ...utils.ohlcv import observed_real
from ...utils.quote import (
    canonical_quote_midpoint,
    canonical_quote_spread,
    enforce_quote_execution_readiness,
    positive_quote_value,
    tick_epoch,
)
from ...utils.quote import tick_value as _tick_field_value
from ...utils.simplify import (
    _choose_simplify_points,
    _lttb_select_indices,
    _normalize_simplify_spec,
    _select_indices_for_timeseries,
    _simplify_dataframe_rows_ext,
)
from ...utils.statistics import (
    centered_observations,
    decimal_weighted_mean,
    population_std,
    sample_mean,
    sample_median,
)
from ...utils.tick_flags import (
    _mt5_flag_value,
    bid_ask_flags,
    mt5_trade_event_mask,
    tick_flag_bits,
)
from ...utils.time import (
    _resolve_client_tz,
    as_utc,
    display_timezone_label,
    format_epoch_utc,
)
from ...utils.utils import (
    _iana_timezone_datetime_issue,
    _parse_end_datetime,
    _parse_start_datetime,
    _table_from_rows,
    _utc_epoch_seconds,
)
from .candles import (
    _round_price_value,
    _round_row_price_columns,
)
from .errors import _future_start_error, attach_empty_range_weekend_context
from .query import _DATE_FORMAT_HINT

_TICK_COUNT_EVENT_BASIS = "mt5_copy_ticks_all_records"


_QUOTE_UPDATE_COUNT_EVENT_BASIS = "records_with_bid_or_ask_update_flag"


_INCOMPLETE_TICK_WARNING_RATIO = 0.50


# This many bars in a row without a tick mean that the stored ticks end here.
_MAX_MISSED_QUOTES = 3
_SLOW_QUOTE_SECONDS = 2.0


# The fields of a tick, in the units of MetaTrader. Times are milliseconds in UTC.
TICK_FIELDS = np.dtype([
    ("time_msc", "<i8"), ("bid", "<f8"), ("ask", "<f8"), ("last", "<f8"), ("volume", "<f8"), ("volume_real", "<f8"),
    ("flags", "<i8"), ("time_ambiguous", "?"),
])
_FIRST_SPAN_MS = 60_000
_LONGEST_SEARCH_SECONDS = 8.0


_TICK_PRICE_COLUMNS = frozenset({"bid", "ask", "mid", "spread", "last"})


_TICK_PRICE_STAT_KEYS = frozenset(
    {
        "first",
        "last",
        "low",
        "high",
        "mean",
        "std",
        "stderr",
        "change",
        "median",
        "q25",
        "q75",
    }
)


_TICK_ROW_UNITS = {
    "time_epoch": "unix_seconds",
    "bid": "absolute_price",
    "ask": "absolute_price",
    "last": "absolute_price",
    "mid": "absolute_price",
    "spread": "absolute_price",
    "spread_points": "broker_points",
    "spread_pips": "pips (forex_only; null when not applicable)",
    "spread_pct": "percent (1.0 = 1%)",
    "tick_gap_ms": "milliseconds",
    "volume": "last_trade_volume",
    "volume_real": "last_trade_volume_real",
}


def _round_tick_price_payload(out: Dict[str, Any], digits: int) -> None:
    if digits < 0:
        return
    stats = out.get("stats")
    if isinstance(stats, dict):
        for name in ("bid", "ask", "spread", "last"):
            values = stats.get(name)
            if not isinstance(values, dict):
                continue
            for key in _TICK_PRICE_STAT_KEYS:
                if key in values:
                    stat_digits = digits + 2 if name == "spread" else digits
                    values[key] = _round_price_value(values[key], stat_digits)
    last_quote = out.get("last_quote")
    if isinstance(last_quote, dict):
        for key in ("bid", "ask", "spread"):
            if key in last_quote:
                last_quote[key] = _round_price_value(last_quote[key], digits)
    if isinstance(stats, dict):
        for volume_key in ("volume", "volume_real"):
            volume_stats = stats.get(volume_key)
            if isinstance(volume_stats, dict):
                for key in ("vwap_mid", "vwap_last"):
                    if key in volume_stats:
                        volume_stats[key] = _round_price_value(volume_stats[key], digits + int(key == "vwap_mid"))


def _tick_units_for_headers(headers: List[str]) -> Dict[str, str]:
    return {
        key: unit
        for key, unit in _TICK_ROW_UNITS.items()
        if key in headers
    }


def _tick_spread_points(spread: Any, price_point: Optional[float]) -> Optional[float]:
    if price_point is None or price_point <= 0.0:
        return None
    spread_value = _finite_or_none(spread)
    if spread_value is None:
        return None
    return round(spread_value / price_point, 4)


def _ticks_lookback_days() -> int:
    return max(1, int(TICKS_LOOKBACK_DAYS))


def _tick_volume(value: Any) -> float:
    volume = _finite_or_none(value)
    return volume if volume is not None and volume >= 0 else float("nan")


def _tick_spread_pct(spread: Any, mid: Any) -> Optional[float]:
    spread_value = _finite_or_none(spread)
    mid_value = _finite_or_none(mid)
    if spread_value is None or mid_value is None or mid_value <= 0.0:
        return None
    return round((spread_value / mid_value) * 100.0, 6)


def _newest_tick_bound(symbol: str) -> datetime:
    """End a query for the newest ticks no earlier than the newest quote, whatever the PC clock says."""
    quoted = None
    with suppress(Exception):
        quoted = tick_epoch(mt5.symbol_info_tick(symbol))
    return datetime.fromtimestamp(max(broker_now_epoch(), quoted or 0.0), tz=dt_timezone.utc)


def _fetch_ticks_range_with_retry(
    symbol: str,
    from_date: datetime,
    to_date: datetime,
    *,
    gateway: Any = None,
    retry: bool = True,
) -> Any:
    ticks = None
    attempts = FETCH_RETRY_ATTEMPTS if retry else 1
    tick_source = gateway if gateway is not None else mt5
    for attempt in range(attempts):
        if gateway is None:
            ticks = _mt5_copy_ticks_range(
                symbol,
                from_date,
                to_date,
                mt5.COPY_TICKS_ALL,
            )
        else:
            ticks = gateway.copy_ticks_range(
                symbol,
                from_date,
                to_date,
                getattr(tick_source, "COPY_TICKS_ALL", 0),
            )
        if ticks is not None and len(ticks) > 0:
            break
        if attempt < attempts - 1:
            time.sleep(FETCH_RETRY_DELAY)
    return ticks


def tick_array(rows: Any) -> np.ndarray:
    """Copy ticks into one array with TICK_FIELDS, in the order of time. Ticks of the same millisecond keep their order."""
    names = getattr(getattr(rows, "dtype", None), "names", None)
    if names:
        ticks = np.zeros(len(rows), TICK_FIELDS)
        for name in TICK_FIELDS.names:
            if name in names:
                ticks[name] = rows[name]
        unknown = ticks["time_msc"] <= 0
        if unknown.any() and "time" in names:
            ticks["time_msc"][unknown] = rows["time"][unknown] * 1000
    else:
        ticks = np.array([_tick_fields(row) for row in rows], dtype=TICK_FIELDS)
    ticks = ticks[ticks["time_msc"] > 0]
    if (np.diff(ticks["time_msc"]) < 0).any():
        ticks = ticks[np.argsort(ticks["time_msc"], kind="stable")]
    return ticks


def _tick_fields(row: Any) -> tuple:
    prices = (_finite_or_none(_tick_field_value(row, name)) for name in ("bid", "ask", "last", "volume", "volume_real"))
    return (
        round((tick_epoch(row) or 0.0) * 1000), *(math.nan if value is None else value for value in prices),
        tick_flag_bits(_tick_field_value(row, "flags")), bool(_tick_field_value(row, "time_ambiguous")),
    )


def read_ticks(source: Any, symbol: str, first: int, last: int) -> np.ndarray:
    """Read the ticks between two times in milliseconds, both included. Raises LookupError if MetaTrader fails."""
    # MetaTrader is not reliable for parts of a second, so ask for whole ones and cut.
    begin, end = (datetime.fromtimestamp(second, dt_timezone.utc) for second in (first // 1000, -(-last // 1000)))
    rows = source.copy_ticks_range(symbol, begin, end, getattr(source, "COPY_TICKS_ALL", -1))
    if rows is None:
        raise LookupError(f"MetaTrader did not return the ticks of {symbol}.")
    ticks = tick_array(rows)
    return ticks[(ticks["time_msc"] >= first) & (ticks["time_msc"] <= last)]


def newest_ticks(source: Any, symbol: str, last: int, count: int, first: int) -> tuple[np.ndarray, int]:
    """Return the last ``count`` ticks until a time, and from when on they were looked for.

    The span grows until there are enough ticks, because a day of a busy symbol has millions. The terminal searches for a
    long time where the broker has no ticks, and answers no other program meanwhile. So this stops after a slow answer
    without ticks, and after some seconds in all.
    """
    parts: List[np.ndarray] = []
    span, until, found = _FIRST_SPAN_MS, last, 0
    deadline = time.monotonic() + _LONGEST_SEARCH_SECONDS
    while True:
        asked, begin = time.monotonic(), max(first, until - span)
        parts.append(read_ticks(source, symbol, begin, until))
        answered = time.monotonic()
        found += len(parts[-1])
        nothing_older = not len(parts[-1]) and answered - asked > _SLOW_QUOTE_SECONDS
        if found >= count or begin <= first or nothing_older or answered > deadline:
            return np.concatenate(parts[::-1])[-count:], begin
        until, span = begin - 1, span * 4


def _empty_analysis_tick_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            column: pd.Series(dtype=float)
            for column in (
                "epoch",
                "bid",
                "ask",
                "last",
                "volume",
                "volume_real",
                "flags",
                "spread_valid",
                "spread_quality",
                "mid",
                "spread",
            )
        }
    )


def _provider_tick_bounds(start: datetime, end: datetime) -> tuple[datetime, datetime]:
    """Enclose the exact window in whole seconds supported by MT5."""
    upper = end.replace(microsecond=0)
    if end.microsecond:
        upper += timedelta(seconds=1)
    return start.replace(microsecond=0), upper


def fetch_tick_frame(
    symbol: str,
    start: datetime,
    end: datetime,
    max_ticks: int,
    *,
    gateway: Any = None,
    retry: bool = True,
) -> Tuple[pd.DataFrame, bool]:
    """Return validated, chronological ticks for analytics engines."""
    try:
        requested_limit = exact_integer(max_ticks)
    except ValueError as exc:
        raise ValueError("max_ticks must be a whole number.") from exc
    if requested_limit <= 0:
        raise ValueError("max_ticks must be greater than 0.")
    start, end = as_utc(start), as_utc(end)
    if start > end:
        raise ValueError("start must be before or equal to end.")
    start_epoch = start.timestamp()
    end_epoch = min(end.timestamp(), broker_now_epoch())

    resolved_symbol = (
        resolve_broker_symbol_name(symbol)
        if gateway is None
        else resolve_broker_symbol_name(symbol, gateway=gateway)
    )
    info_before = (
        get_symbol_info_cached(resolved_symbol)
        if gateway is None
        else _symbol_info_from_source(gateway, resolved_symbol)
    )
    ready_kwargs: Dict[str, Any] = {"info_before": info_before}
    if gateway is not None:
        ready_kwargs["gateway"] = gateway
    with _symbol_ready_guard(resolved_symbol, **ready_kwargs) as (error, _info):
        if error:
            raise RuntimeError(error)
        rows = _fetch_ticks_range_with_retry(
            resolved_symbol,
            *_provider_tick_bounds(start, end),
            gateway=gateway,
            retry=retry,
        )

    if rows is None:
        tick_source = gateway if gateway is not None else mt5
        last_error = getattr(tick_source, "last_error", lambda: None)()
        raise RuntimeError(
            f"Failed to get tick history for {resolved_symbol}: {last_error}"
        )
    if isinstance(rows, pd.DataFrame):
        frame = rows.copy()
    else:
        # In heterogeneous records one complex field must not promote every
        # otherwise real observation in that column to a complex scalar.
        frame = pd.DataFrame(rows, dtype=None if isinstance(rows, np.ndarray) else object)
    if frame.empty:
        return _empty_analysis_tick_frame(), False

    time_msc = observed_real(frame.get("time_msc", pd.Series(index=frame.index, dtype=float)))
    epoch = observed_real(frame.get("time", pd.Series(index=frame.index, dtype=float)))
    valid_ms = (time_msc >= 1) & (time_msc < 253_402_300_800_000)
    frame["epoch"] = epoch.where(epoch > 0).where(~valid_ms, time_msc / 1000.0)
    frame = frame.loc[
        np.isfinite(frame["epoch"])
        & (frame["epoch"] >= start_epoch)
        & (frame["epoch"] <= end_epoch)
    ]
    if frame.empty:
        return _empty_analysis_tick_frame(), False

    frame = frame.copy()
    frame["flags"] = frame["flags"].map(tick_flag_bits) if "flags" in frame else 0
    fields = ("bid", "ask", "last", "volume", "volume_real")
    for column in fields:
        if column in frame:
            values = observed_real(frame[column]).astype(float)
            frame[column] = values.where(values >= 0, 0.0)
        else:
            frame[column] = 0.0
    frame = frame.sort_values("epoch", kind="stable").drop_duplicates(
        subset=["epoch", *fields, "flags"],
        keep="last",
    )
    truncated = len(frame) > requested_limit
    if truncated:
        frame = frame.tail(requested_limit).copy()

    tick_source = gateway if gateway is not None else mt5
    bid_flag, ask_flag = bid_ask_flags(tick_source)
    flag_values = frame["flags"].astype(np.int64)
    one_sided_update = ((flag_values & bid_flag) != 0) != (
        (flag_values & ask_flag) != 0
    )
    two_sided_quote = (frame["bid"] > 0) & (frame["ask"] > frame["bid"])
    incomplete_one_sided_update = one_sided_update & ~two_sided_quote
    locked_quote = (frame["bid"] > 0) & (frame["ask"] == frame["bid"])
    inverted_quote = (
        (frame["bid"] > 0)
        & (frame["ask"] > 0)
        & (frame["ask"] < frame["bid"])
    )
    frame["spread_quality"] = np.select(
        [incomplete_one_sided_update, locked_quote, inverted_quote],
        ["one_sided_update", "locked", "inverted"],
        default="two_sided",
    )
    frame.loc[
        (frame["bid"] <= 0) | (frame["ask"] <= 0),
        "spread_quality",
    ] = "one_sided"
    frame["spread_valid"] = two_sided_quote
    frame["spread_sample_eligible"] = two_sided_quote
    frame["mid"] = np.where(
        two_sided_quote,
        frame["bid"] + (frame["ask"] - frame["bid"]) / 2.0,
        np.nan,
    )
    frame["spread"] = np.where(
        np.isfinite(frame["mid"]),
        frame["ask"] - frame["bid"],
        np.nan,
    )
    frame.attrs["resolved_symbol"] = resolved_symbol
    return frame.reset_index(drop=True), truncated


def fetch_first_quotes(
    symbol: str,
    windows: Iterable[Tuple[float, float]],
    *,
    gateway: Any = None,
    time_limit_seconds: float = 8.0,
) -> Dict[float, Tuple[float, float]]:
    """Read the first real bid and ask inside each ``(start, end)`` UTC window.

    Returns ``{start: (bid, ask)}`` for the windows that hold a quote. They are
    read newest first, until the time limit or the start of the stored ticks. A
    single answer can take many seconds if the terminal has to download the ticks.
    """
    pending = sorted(set(windows), reverse=True)
    if not pending:
        return {}
    source = mt5 if gateway is None else gateway
    flags = getattr(source, "COPY_TICKS_INFO", 1)
    resolved_symbol = resolve_broker_symbol_name(symbol, gateway=source)
    info = _symbol_info_from_source(source, resolved_symbol)
    # A symbol shown in Market Watch needs no selection, so the terminal-wide
    # lock doesn't have to keep other readers waiting during the lookups.
    ready = (
        nullcontext((None, info))
        if getattr(info, "visible", False) is True
        else _symbol_ready_guard(resolved_symbol, info_before=info, gateway=source)
    )
    deadline = time.monotonic() + time_limit_seconds
    quotes: Dict[float, Tuple[float, float]] = {}
    with ready as (error, _info):
        if error:
            return {}
        missed = 0
        for start, end in pending:
            asked = time.monotonic()
            rows = source.copy_ticks_from(
                resolved_symbol, datetime.fromtimestamp(start, tz=dt_timezone.utc), 1, flags
            )
            answered = time.monotonic()
            tick = rows[0] if rows is not None and len(rows) else {}
            epoch = tick_epoch(tick)
            bid = positive_quote_value(_tick_field_value(tick, "bid"))
            ask = positive_quote_value(_tick_field_value(tick, "ask"))
            if epoch is not None and start <= epoch < end and bid and ask and ask >= bid:
                quotes[start] = (bid, ask)
                missed = 0
            else:
                missed += 1
            # The terminal searches for a long time where the broker has no ticks.
            nothing_older = missed and answered - asked > _SLOW_QUOTE_SECONDS
            if nothing_older or missed >= _MAX_MISSED_QUOTES or answered > deadline:
                break
    return quotes


def _fetch_recent_ticks_backwards(
    symbol: str,
    *,
    to_date: datetime,
    limit: int,
    min_from_date: Optional[datetime] = None,
) -> Any:
    """Fetch the most recent ticks in bounded backward ranges to avoid huge queries."""
    if limit <= 0:
        return []
    if min_from_date is not None:
        min_is_aware = min_from_date.tzinfo is not None and min_from_date.utcoffset() is not None
        to_is_aware = to_date.tzinfo is not None and to_date.utcoffset() is not None
        if min_is_aware != to_is_aware:
            to_date = to_date.replace(tzinfo=min_from_date.tzinfo if min_is_aware else None)

    chunk_days = 1
    max_lookback_days = _ticks_lookback_days()
    budget_floor = to_date - timedelta(days=max_lookback_days)
    effective_floor = (
        max(min_from_date, budget_floor)
        if min_from_date is not None
        else budget_floor
    )
    cursor_end = to_date
    lookback_days_used = 0
    collected: List[Any] = []

    while True:
        chunk_from = cursor_end - timedelta(days=chunk_days)
        if chunk_from < effective_floor:
            chunk_from = effective_floor

        overlaps_newer_range = cursor_end != to_date
        exact_bounded_window = min_from_date is not None
        # MT5 range retrieval is unreliable for fractional datetime bounds.
        # For an explicitly bounded window, query the enclosing whole seconds,
        # then enforce the advertised inclusive millisecond bounds.
        provider_start, provider_end = (
            _provider_tick_bounds(chunk_from, cursor_end)
            if exact_bounded_window else (chunk_from, cursor_end)
        )
        ticks_candidate = _fetch_ticks_range_with_retry(
            symbol,
            provider_start,
            provider_end,
        )
        if ticks_candidate is None:
            # A missing chunk makes both the page and its event offset unknown.
            return None
        candidate_rows = list(ticks_candidate)
        if exact_bounded_window:
            chunk_start_epoch = float(_utc_epoch_seconds(chunk_from))
            chunk_end_epoch = float(_utc_epoch_seconds(cursor_end))
            candidate_rows = [
                tick
                for tick in candidate_rows
                if (tick_epoch_value := tick_epoch(tick)) is not None
                and chunk_start_epoch <= tick_epoch_value <= chunk_end_epoch
            ]
        if overlaps_newer_range and candidate_rows:
            boundary_epoch = float(_utc_epoch_seconds(cursor_end))
            candidate_rows = [
                tick
                for tick in candidate_rows
                if (
                    (tick_epoch_value := tick_epoch(tick)) is None
                    or tick_epoch_value < boundary_epoch
                )
            ]
        if candidate_rows:
            # The provider can return unordered records. Select the latest
            # after stable ordering, so ties retain their broker event order.
            candidate_rows.sort(key=lambda tick: tick_epoch(tick) or float("-inf"))
            collected = candidate_rows[-(limit - len(collected)):] + collected
            if len(collected) >= limit:
                break

        chunk_span_days = max(
            1,
            int(math.ceil((cursor_end - chunk_from).total_seconds() / 86_400.0)),
        )
        lookback_days_used += chunk_span_days
        if chunk_from <= effective_floor or lookback_days_used >= max_lookback_days:
            break

        cursor_end = chunk_from
        chunk_days = min(
            chunk_days * 2,
            max(1, max_lookback_days - lookback_days_used),
        )

    return collected


def _fetch_ticks_forward(
    symbol: str,
    *,
    from_date: datetime,
    to_date: datetime,
    limit: int,
) -> Any:
    """Fetch the earliest ticks from an inclusive start without loading a huge range."""
    if limit <= 0 or from_date > to_date:
        return []
    from_is_aware = from_date.tzinfo is not None and from_date.utcoffset() is not None
    to_is_aware = to_date.tzinfo is not None and to_date.utcoffset() is not None
    if from_is_aware != to_is_aware:
        to_date = to_date.replace(tzinfo=from_date.tzinfo if from_is_aware else None)

    cursor_start = from_date
    chunk_seconds = 3600.0
    collected: List[Any] = []
    while cursor_start <= to_date and len(collected) < limit:
        cursor_end = min(to_date, cursor_start + timedelta(seconds=chunk_seconds))
        # MT5 range retrieval is not reliable for fractional datetime bounds.
        # Query an enclosing whole-second superset, then enforce the exact
        # advertised inclusive bounds from each tick's millisecond epoch.
        ticks_candidate = _fetch_ticks_range_with_retry(
            symbol,
            *_provider_tick_bounds(cursor_start, cursor_end),
        )
        if ticks_candidate is None:
            return None
        boundary_epoch = float(_utc_epoch_seconds(cursor_start))
        chunk_end_epoch = float(_utc_epoch_seconds(cursor_end))
        # The provider's enclosing second can overlap the next chunk. Assign
        # the boundary to the earlier chunk, preserving every same-ms event.
        candidate_rows = [
            tick
            for tick in ticks_candidate
            if (tick_epoch_value := tick_epoch(tick)) is not None
            and boundary_epoch <= tick_epoch_value <= chunk_end_epoch
            and (cursor_start == from_date or tick_epoch_value > boundary_epoch)
        ]
        collected.extend(candidate_rows)
        if len(collected) >= limit:
            break
        if cursor_end >= to_date:
            break
        cursor_start = cursor_end
        if not collected:
            chunk_seconds = min(chunk_seconds * 2.0, 7 * 86_400.0)

    collected.sort(key=lambda tick: tick_epoch(tick) or float("-inf"))
    return collected[:limit]


def _mt5_tick_flag_value(name: str, default: int) -> int:
    return _mt5_flag_value(mt5, name, default)


def _tick_flag_definitions() -> tuple[tuple[int, str, str], ...]:
    return (
        (
            _mt5_tick_flag_value("TICK_FLAG_BID", 2),
            "bid",
            "Bid price changed in this snapshot.",
        ),
        (
            _mt5_tick_flag_value("TICK_FLAG_ASK", 4),
            "ask",
            "Ask price changed in this snapshot.",
        ),
        (
            _mt5_tick_flag_value("TICK_FLAG_LAST", 8),
            "last",
            "Last traded price changed in this snapshot.",
        ),
        (
            _mt5_tick_flag_value("TICK_FLAG_VOLUME", 16),
            "volume",
            "Last-trade volume changed in this snapshot.",
        ),
        (
            _mt5_tick_flag_value("TICK_FLAG_BUY", 32),
            "buy",
            "Last trade was buyer-initiated.",
        ),
        (
            _mt5_tick_flag_value("TICK_FLAG_SELL", 64),
            "sell",
            "Last trade was seller-initiated.",
        ),
    )


def _decode_tick_flags(flag_value: int) -> List[str]:
    remaining = tick_flag_bits(flag_value)
    labels: List[str] = []
    for bit, label, _description in _tick_flag_definitions():
        if bit > 0 and remaining & bit:
            labels.append(label)
            remaining &= ~bit
    while remaining > 0:
        bit = remaining & -remaining
        labels.append(f"unknown_{bit}")
        remaining &= ~bit
    return labels


def _observed_tick_flags_decoded(flags: List[int]) -> Dict[str, List[str]]:
    return {
        str(flag): _decode_tick_flags(flag)
        for flag in sorted(set(int(value) for value in flags if int(value) != 0))
    }


def _normalize_tick_missing_values(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _normalize_tick_missing_values(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_normalize_tick_missing_values(item) for item in value]
    if isinstance(value, tuple):
        return [_normalize_tick_missing_values(item) for item in value]
    if value is None or isinstance(value, (bool, str, bytes)):
        return value
    if isinstance(value, Real) and not isinstance(value, bool):
        number = float(value)
        if not math.isfinite(number):
            return None
        return value
    try:
        if pd.isna(value) and not isinstance(value, (str, bytes)):
            return None
    except Exception:
        pass
    return value


def _trade_volume_statistics(
    volumes: pd.Series,
    frame: pd.DataFrame,
    *,
    duration_seconds: float,
    trade_count: int,
    has_last: bool,
) -> Dict[str, Any]:
    """Summarize one observed trade unit without counting missing sizes as zero."""
    observed = volumes.dropna()
    values = observed.to_numpy(dtype=float)
    sizes = [Decimal(str(value)) for value in values]
    total = sum(sizes, Decimal(0))
    # The selected unit always has at least one positive observation. Keep
    # ratios in range even if the total cannot be represented as a float.
    scaled = np.ldexp(values, -math.frexp(float(values.max()))[1])
    cutoff = float(np.quantile(values, 0.95))
    spikes = [size for size, value in zip(sizes, values, strict=True) if value >= cutoff]
    complete = len(values) == trade_count
    result: Dict[str, Any] = {
        "sum": _finite_or_none(total),
        "observed_trade_events": len(values),
        "missing_trade_events": trade_count - len(values),
        "per_second": (
            _finite_or_none(total / Decimal(str(duration_seconds)))
            if duration_seconds > 0 and complete else None
        ),
        "per_trade_event": float(total / trade_count) if complete else None,
        "nonzero_share": float(np.count_nonzero(values) / len(values)),
        "cv": population_std(scaled) / sample_mean(scaled),
        "top10_share": float(sum(sorted(sizes, reverse=True)[:10]) / total),
        "spike95_count": len(spikes),
        "spike95_share": float(sum(spikes) / total),
    }
    if len(values) >= 4:
        half = len(values) // 2
        first = sum(sizes[:half])
        second = sum(sizes[half:])
        result["half_ratio"] = _finite_or_none(second * half / (first * (len(values) - half))) if first else None
    for field in ("mid", "last"):
        if field == "last" and not has_last:
            continue
        # A trade can have a last price but no valid quote, or vice versa.
        paired = (volumes > 0) & frame[field].notna()
        result[f"vwap_{field}"] = (
            float(decimal_weighted_mean(frame.loc[paired, field], volumes[paired]))
            if paired.any() else None
        )
    changes = frame["mid"].diff().abs()
    paired = volumes.notna() & changes.notna()
    if paired.sum() >= 3:
        x = centered_observations(volumes[paired].to_numpy(dtype=float))
        y = centered_observations(changes[paired].to_numpy(dtype=float))
        if np.any(x) and np.any(y):
            result["corr_abs_mid_change"] = float(np.corrcoef(x, y)[0, 1])
    return result


def _compact_tick_summary(out: Dict[str, Any]) -> Dict[str, Any]:
    spread = out.get("stats", {}).get("spread")
    compact_spread: Dict[str, Any] = {}
    if isinstance(spread, dict):
        available = spread.get("available")
        try:
            spread_unavailable = available is not None and not bool(available)
        except Exception:
            spread_unavailable = False
        if spread_unavailable:
            compact_spread["available"] = False
        else:
            for source_key, target_key in (
                ("low", "low"),
                ("high", "high"),
                ("mean", "mean"),
            ):
                value = spread.get(source_key)
                if value is not None:
                    compact_spread[target_key] = value
    compact: Dict[str, Any] = {
        "success": bool(out.get("success")),
        "symbol": out.get("symbol"),
        "count": out.get("count"),
        "start": out.get("start"),
        "end": out.get("end"),
        "duration_seconds": out.get("duration_seconds"),
        "tick_rate_per_second": out.get("tick_rate_per_second"),
        "tick_count": out.get("tick_count", out.get("count")),
        "tick_count_event_basis": out.get("tick_count_event_basis"),
        "trade_event_count": out.get("trade_event_count"),
        "quote_update_count": out.get("quote_update_count"),
        "quote_update_count_event_basis": out.get(
            "quote_update_count_event_basis"
        ),
        "bid_update_count": out.get("bid_update_count"),
        "ask_update_count": out.get("ask_update_count"),
        "timezone": out.get("timezone"),
        "stats": {"spread": compact_spread},
    }
    if isinstance(out.get("_tick_page"), dict):
        compact["_tick_page"] = dict(out["_tick_page"])
    if out.get("price_precision") is not None:
        compact["price_precision"] = out.get("price_precision")
    if out.get("price_point") is not None:
        compact["price_point"] = out.get("price_point")
    if out.get("price_currency") is not None:
        compact["price_currency"] = out.get("price_currency")
    for key in (
        "time_basis",
        "raw_time_basis",
        "time_normalization",
        "broker_server_tz",
        "session_utc_offset_seconds",
        "spread_statistics_basis",
        "feed_tier",
        "history_window_truncated",
        "history_window_limit_days",
        "history_window_floor",
        "data_window",
        "query_applied",
        "warnings",
    ):
        if out.get(key) is not None:
            compact[key] = out.get(key)
    for key in (
        "freshness",
        "freshness_state",
        "data_age_seconds",
        "data_stale",
        "market_status",
        "market_status_reason",
        "market_status_source",
        "freshness_policy_relaxed",
        "usable_for_live_trading",
        "usable_for_live_trading_basis",
        "execution_blockers",
        "note",
    ):
        if out.get(key) not in (None, "", [], {}):
            compact[key] = out.get(key)
    if isinstance(out.get("last_quote"), dict):
        compact["last_quote"] = dict(out["last_quote"])
    if isinstance(out.get("data_quality"), dict):
        compact["data_quality"] = dict(out["data_quality"])
    return compact


def fetch_ticks(  # noqa: C901
    symbol: str,
    limit: int = DEFAULT_ROW_LIMIT,
    start: Optional[str] = None,
    end: Optional[str] = None,
    simplify: Optional[SimplifySpec] = None,
    time_as_epoch: bool = False,
    format: Literal["summary", "stats", "rows", "full_rows"] = "summary",
    range_selection: Optional[Literal["first_n", "last_n"]] = None,
    page_offset: int = 0,
    probe_more: bool = False,
    force_utc: bool = False,
) -> Dict[str, Any]:
    """Fetch tick data and return either a summary (default) or raw rows.

    Parameters
    ----------
    format : {"summary","stats","rows","full_rows"}
        - "summary" (default): spread range and mean, latest quote and event counts.
        - "stats": more detailed stats (includes extra distribution moments and
          quantiles).
        - "rows": return tick rows as structured data.
        - "full_rows": return rows with per-tick epoch, mid, spread, and gap fields.
    """
    try:
        try:
            effective_limit = exact_integer(limit)
            effective_offset = exact_integer(page_offset)
        except ValueError:
            return {"error": "limit and page_offset must be whole numbers of ticks."}
        if effective_offset < 0:
            return {"error": "page_offset must be nonnegative."}
        fetch_limit = effective_limit + effective_offset + int(bool(probe_more))
        normalized_range_selection = str(
            range_selection or ("last_n" if end else "first_n")
        ).strip().lower()
        if normalized_range_selection not in {"first_n", "last_n"}:
            return {"error": "range_selection must be first_n or last_n."}
        if end and not start and normalized_range_selection == "first_n":
            return {
                "error": "range_selection=first_n is not supported for end-only tick queries."
            }
        history_window_truncated = False
        history_window_floor: Optional[datetime] = None
        if effective_limit <= 0:
            return {"error": "limit must be greater than 0."}
        # Ensure symbol is ready; remember original visibility to restore later
        symbol = resolve_broker_symbol_name(symbol)
        _info_before = get_symbol_info_cached(symbol)
        with _symbol_ready_guard(symbol, info_before=_info_before) as (err, _info):
            if err:
                return {"error": err}
            price_digits = _symbol_price_digits(_info, _info_before, default=-1)
            price_currency = _symbol_price_currency(_info, _info_before)
            price_point = _symbol_price_point(_info, _info_before)
            points_per_pip = (
                forex_points_per_pip(
                    symbol,
                    path=_symbol_path(_info, _info_before),
                    point=price_point,
                    digits=price_digits,
                )
                if price_point is not None
                else None
            )
            time_normalization = describe_mt5_time_normalization()

            # Normalized params only. This is an output shape selector, not the
            # shared compact/full detail enum.
            output_mode = str(format or "summary").strip().lower()
            output_mode = {
                "raw": "rows",
                "ticks": "rows",
            }.get(output_mode, output_mode)
            if start:
                from_date = _parse_start_datetime(start)
                if not from_date:
                    issue = _iana_timezone_datetime_issue(start)
                    if issue is not None:
                        return {"error": f"{issue['error']} {issue['remediation']}"}
                    return {"error": f"Could not parse start date {start!r}. {_DATE_FORMAT_HINT}"}
                future_error = _future_start_error(start, from_date, 0)
                if future_error:
                    return {"error": future_error}
                if end:
                    to_date = _parse_end_datetime(end)
                    if not to_date:
                        issue = _iana_timezone_datetime_issue(end)
                        if issue is not None:
                            return {"error": f"{issue['error']} {issue['remediation']}"}
                        return {"error": f"Could not parse end date {end!r}. {_DATE_FORMAT_HINT}"}
                    if from_date > to_date:
                        return {"error": "start must be before or equal to end."}
                    max_lookback_days = _ticks_lookback_days()
                    history_window_floor = to_date - timedelta(days=max_lookback_days)
                    history_window_truncated = from_date < history_window_floor
                    effective_from_date = max(from_date, history_window_floor)
                    if normalized_range_selection == "last_n":
                        ticks = _fetch_recent_ticks_backwards(
                            symbol,
                            to_date=to_date,
                            limit=fetch_limit,
                            min_from_date=effective_from_date,
                        )
                    else:
                        ticks = _fetch_ticks_forward(
                            symbol,
                            from_date=effective_from_date,
                            to_date=to_date,
                            limit=fetch_limit,
                        )
                else:
                    max_lookback_days = _ticks_lookback_days()
                    history_to_date = _newest_tick_bound(symbol)
                    if from_date.tzinfo is None or from_date.utcoffset() is None:
                        history_to_date = history_to_date.replace(tzinfo=None)
                    history_window_floor = history_to_date - timedelta(
                        days=max_lookback_days
                    )
                    history_window_truncated = from_date < history_window_floor
                    effective_from_date = max(from_date, history_window_floor)
                    if normalized_range_selection == "last_n":
                        ticks = _fetch_recent_ticks_backwards(
                            symbol,
                            to_date=history_to_date,
                            limit=fetch_limit,
                            min_from_date=effective_from_date,
                        )
                    else:
                        ticks = _fetch_ticks_forward(
                            symbol,
                            from_date=effective_from_date,
                            to_date=history_to_date,
                            limit=fetch_limit,
                        )
            else:
                # End-only requests are historical backward queries anchored
                # at the supplied endpoint, not aliases for "latest".
                if end:
                    to_date = _parse_end_datetime(end)
                    if not to_date:
                        issue = _iana_timezone_datetime_issue(end)
                        if issue is not None:
                            return {"error": f"{issue['error']} {issue['remediation']}"}
                        return {
                            "error": (
                                f"Could not parse end date {end!r}. "
                                f"{_DATE_FORMAT_HINT}"
                            )
                        }
                else:
                    to_date = _newest_tick_bound(symbol)
                ticks = _fetch_recent_ticks_backwards(
                    symbol,
                    to_date=to_date,
                    limit=fetch_limit,
                    min_from_date=to_date - timedelta(days=_ticks_lookback_days()) if end else None,
                )
        # visibility handled by _symbol_ready_guard
        
        if ticks is None:
            return {"error": f"Failed to get ticks for {symbol}: {mt5.last_error()}"}
        
        page_has_more = False
        page_source_returned = len(ticks)
        if probe_more:
            fetched_ticks = list(ticks)
            if normalized_range_selection == "last_n":
                page_end = max(0, len(fetched_ticks) - effective_offset)
                page_start = max(0, page_end - effective_limit)
                page_has_more = page_start > 0
                ticks = fetched_ticks[page_start:page_end]
            else:
                page_start = effective_offset
                page_end = page_start + effective_limit
                page_has_more = len(fetched_ticks) > page_end
                ticks = fetched_ticks[page_start:page_end]
            page_source_returned = len(ticks)

        # Generate tabular format with dynamic column filtering
        if len(ticks) == 0:
            empty_payload: Dict[str, Any] = {
                "success": True,
                "symbol": symbol,
                "count": 0,
                "tick_count": 0,
                "tick_count_event_basis": _TICK_COUNT_EVENT_BASIS,
                "quote_update_count": 0,
                "quote_update_count_event_basis": _QUOTE_UPDATE_COUNT_EVENT_BASIS,
                "bid_update_count": 0,
                "ask_update_count": 0,
                "data": [],
                "empty": True,
                "empty_reason": "no_ticks_in_range",
                "timezone": "UTC",
                "query_applied": {
                    "mode": "historical" if start or end else "latest",
                    "start": start,
                    "end": end,
                    "selection": (
                        normalized_range_selection
                        if start and end
                        else "first_n"
                        if start
                        else "last_n"
                    ),
                },
                "_tick_page": {
                    "offset": effective_offset,
                    "source_returned": 0,
                    "has_more": page_has_more,
                },
            }
            if history_window_truncated:
                empty_payload["history_window_truncated"] = True
                empty_payload["history_window_limit_days"] = _ticks_lookback_days()
                if history_window_floor is not None:
                    effective_start = format_epoch_utc(
                        _utc_epoch_seconds(history_window_floor), timespec="microseconds"
                    )
                    empty_payload["history_window_floor"] = effective_start
                    empty_payload["effective_start"] = effective_start
                    empty_payload["query_applied"]["requested_start"] = str(start)
                    empty_payload["query_applied"]["start"] = effective_start
                    empty_payload["query_applied"]["effective_start"] = effective_start
                empty_payload["warnings"] = [
                    "Tick history retrieval stopped at the configured lookback "
                    "budget before reaching the requested start."
                ]
            return attach_empty_range_weekend_context(
                empty_payload,
                symbol=symbol,
                start=start,
                end=end,
                item="ticks",
            )

        if output_mode not in ("summary", "stats", "rows", "full_rows"):
            return {
                "error": (
                    f"Invalid format: {format}. "
                    "Use 'summary', 'stats', 'rows', or 'full_rows'."
                )
            }

        # Extract shared tick columns once so summary/stats, simplification,
        # and row rendering can all reuse the same values.
        _epochs: List[float] = []
        bids: List[float] = []
        asks: List[float] = []
        effective_bids: List[Optional[float]] = []
        effective_asks: List[Optional[float]] = []
        lasts: List[float] = []
        flags: List[int] = []
        volumes: List[float] = []
        volumes_real: List[float] = []
        trade_events: List[bool] = []
        trade_flag_mask = mt5_trade_event_mask(mt5)
        quote_types: List[str] = []
        for tick in ticks:
            tick_time = tick_epoch(tick)
            if tick_time is None:
                raise ValueError("tick timestamp unavailable")
            _epochs.append(tick_time)
            bid_value = positive_quote_value(_tick_field_value(tick, "bid"))
            ask_value = positive_quote_value(_tick_field_value(tick, "ask"))
            bid = float("nan") if bid_value is None else bid_value
            ask = float("nan") if ask_value is None else ask_value
            flag_value = tick_flag_bits(_tick_field_value(tick, "flags"))
            bids.append(bid)
            asks.append(ask)
            last_value = positive_quote_value(_tick_field_value(tick, "last"))
            lasts.append(float("nan") if last_value is None else last_value)
            flags.append(flag_value)
            effective_bids.append(None if bid_value is None else bid)
            effective_asks.append(None if ask_value is None else ask)
            if bid_value is None and ask_value is not None:
                quote_types.append("ask_only")
            elif ask_value is None and bid_value is not None:
                quote_types.append("bid_only")
            elif bid_value is None and ask_value is None:
                quote_types.append("no_quote")
            else:
                quote_types.append("bid_ask")
            volume_value = _tick_volume(_tick_field_value(tick, "volume"))
            volume_real_value = _tick_volume(_tick_field_value(tick, "volume_real"))
            volumes.append(volume_value)
            volumes_real.append(volume_real_value)
            trade_events.append(
                bool(flag_value & trade_flag_mask)
                and (
                    (last_value is not None and last_value > 0.0)
                    or (math.isfinite(volume_value) and volume_value > 0.0)
                    or (
                        math.isfinite(volume_real_value)
                        and volume_real_value > 0.0
                    )
                )
            )

        has_last = any(math.isfinite(value) for value in lasts)
        finite_volumes = [v for v in volumes if math.isfinite(v)]
        has_volume = bool(finite_volumes) and (
            len(set(finite_volumes)) > 1 or any(v != 0.0 for v in finite_volumes)
        )
        has_flags = len(set(flags)) > 1 or any(v != 0 for v in flags)
        has_real_volume = any(math.isfinite(v) and v != 0.0 for v in volumes_real)
        trade_event_count = int(sum(trade_events))
        quote_only_feed = not has_last and trade_event_count == 0
        incomplete_quote_count = sum(
            1
            for bid, ask in zip(effective_bids, effective_asks, strict=False)
            if bid is None or ask is None
        )
        bid_update_flag = _mt5_tick_flag_value("TICK_FLAG_BID", 2)
        ask_update_flag = _mt5_tick_flag_value("TICK_FLAG_ASK", 4)
        quote_update_mask = bid_update_flag | ask_update_flag
        quote_update_types: List[str] = []
        bid_changed_flags: List[bool] = []
        ask_changed_flags: List[bool] = []
        for flag in flags:
            bid_updated = bool(flag & bid_update_flag)
            ask_updated = bool(flag & ask_update_flag)
            bid_changed_flags.append(bid_updated)
            ask_changed_flags.append(ask_updated)
            if bid_updated and ask_updated:
                update_type = "bid_ask_update"
            elif bid_updated:
                update_type = "bid_only_update"
            elif ask_updated:
                update_type = "ask_only_update"
            else:
                update_type = "update_flags_unavailable"
            quote_update_types.append(update_type)
        one_sided_update_count = sum(
            update_type in {"bid_only_update", "ask_only_update"}
            for update_type in quote_update_types
        )
        bid_update_count = int(sum(bid_changed_flags))
        ask_update_count = int(sum(ask_changed_flags))
        quote_update_count = int(
            sum(flag & quote_update_mask != 0 for flag in flags)
        )
        zero_spread_count = sum(
            quote_type == "bid_ask"
            and bid is not None
            and ask is not None
            and float(ask) == float(bid)
            for quote_type, bid, ask in zip(
                quote_types,
                effective_bids,
                effective_asks,
                strict=False,
            )
        )

        full_rows = output_mode == "full_rows"

        # Keep row schemas stable; compact public output prunes unused fields.
        headers = ["time"]
        if full_rows:
            headers.append("time_epoch")
        headers.extend(["bid", "ask"])
        include_quote_type = any(value != "bid_ask" for value in quote_types)
        if include_quote_type:
            headers.append("quote_type")
        if full_rows:
            headers.extend(
                [
                    "quote_update_type",
                    "bid_changed",
                    "ask_changed",
                    "spread_valid",
                    "spread_basis",
                    "spread_sample_eligible",
                ]
            )
            headers.extend(["mid", "spread"])
            if price_point is not None:
                headers.append("spread_points")
            if points_per_pip is not None:
                headers.append("spread_pips")
            headers.extend(["spread_pct", "tick_gap_ms"])
        headers.extend(["last", "volume", "volume_real", "flags", "flags_decoded"])

        # Choose a consistent millisecond time format for tick rows.
        # Low-level tick fetch helpers have already normalized epochs to UTC.
        client_tz = None if force_utc else _resolve_client_tz()
        _use_ctz = client_tz is not None

        def _format_tick_time(epoch: float) -> str:
            if time_as_epoch:
                return int(epoch) if float(epoch).is_integer() else float(epoch)
            try:
                dt = datetime.fromtimestamp(float(epoch), tz=dt_timezone.utc)
            except Exception:
                return str(epoch)
            if _use_ctz:
                try:
                    dt = dt.astimezone(client_tz)
                except Exception:
                    dt = dt.astimezone()
            millis = int(round(float(dt.microsecond) / 1000.0))
            if millis >= 1000:
                dt = dt + timedelta(seconds=1)
                millis = 0
            offset = dt.strftime("%z")
            if offset == "+0000":
                offset = "Z"
            elif len(offset) == 5 and offset[0] in {"+", "-"}:
                offset = f"{offset[:3]}:{offset[3:]}"
            return f"{dt.strftime('%Y-%m-%dT%H:%M:%S')}.{millis:03d}{offset}"

        original_count = len(ticks)
        simplify_eff = _normalize_simplify_spec(simplify)
        simplify_present = (simplify_eff is not None) or (simplify is not None)
        simplify_used = simplify_eff if simplify_eff is not None else simplify
        simplify_mode = (
            str((simplify_used or {}).get("mode", SIMPLIFY_DEFAULT_MODE)).lower().strip()
            if simplify_present
            else SIMPLIFY_DEFAULT_MODE
        )
        simplify_target_points: Optional[int] = None
        if simplify_present and simplify_mode != "resample":
            try:
                simplify_target_points = _choose_simplify_points(
                    original_count, simplify_used
                )
            except Exception:
                simplify_target_points = None

        # Update flags identify changes, not missing sides. Use the same
        # coherent snapshots for rows, summary statistics and resampling.
        spread_sample_eligible_flags = [
            bid is not None and ask is not None and ask > bid
            for bid, ask in zip(effective_bids, effective_asks, strict=True)
        ]
        midpoints = [
            canonical_quote_midpoint(bid, ask) if valid else np.nan
            for bid, ask, valid in zip(bids, asks, spread_sample_eligible_flags, strict=True)
        ]
        spreads = [
            canonical_quote_spread(bid, ask) if valid else np.nan
            for bid, ask, valid in zip(bids, asks, spread_sample_eligible_flags, strict=True)
        ]
        df_ticks = pd.DataFrame({
            "__epoch": _epochs,
            "bid": bids,
            "ask": asks,
            "mid": midpoints,
            "spread": spreads,
        })
        # Subtract the broker's decimal clocks before converting the elapsed
        # interval to float. Two nearby Unix floats can lose part of a millisecond.
        duration_seconds = float(Decimal(str(_epochs[-1])) - Decimal(str(_epochs[0])))
        tick_rate_per_second = original_count / duration_seconds if duration_seconds > 0 else None
        if full_rows:
            tick_gap_ms: List[Optional[float]] = [None]
            previous = Decimal(str(_epochs[0]))
            for epoch in _epochs[1:]:
                current = Decimal(str(epoch))
                tick_gap_ms.append(float((current - previous) * 1000))
                previous = current
            df_ticks["time_epoch"] = [
                int(epoch) if float(epoch).is_integer() else float(epoch)
                for epoch in _epochs
            ]
            if price_point is not None:
                df_ticks["spread_points"] = df_ticks["spread"] / price_point
            if price_point is not None and points_per_pip is not None:
                df_ticks["spread_pips"] = (
                    df_ticks["spread"] / price_point / points_per_pip
                )
            df_ticks["spread_pct"] = (df_ticks["spread"] / df_ticks["mid"]) * 100.0
            df_ticks["tick_gap_ms"] = tick_gap_ms
        df_ticks["last"] = lasts
        df_ticks["volume"] = volumes
        df_ticks["volume_real"] = volumes_real
        df_ticks["flags"] = flags
        df_ticks["trade_event"] = trade_events
        df_ticks["spread_valid"] = spread_sample_eligible_flags
        df_ticks["spread_sample_eligible"] = spread_sample_eligible_flags
        df_ticks["spread_basis"] = [
            "quote_snapshot" if valid else "unavailable"
            for valid in df_ticks["spread_valid"].tolist()
        ]
        df_ticks["bid_changed"] = bid_changed_flags
        df_ticks["ask_changed"] = ask_changed_flags
        df_ticks["quote_update_type"] = quote_update_types
        if include_quote_type:
            df_ticks["quote_type"] = quote_types
        df_ticks["flags_decoded"] = [
            _decode_tick_flags(flag_value) for flag_value in flags
        ]
        df_ticks["time"] = [_format_tick_time(e) for e in _epochs]

        def _add_tick_data_quality(payload: Dict[str, Any]) -> None:
            if (
                incomplete_quote_count <= 0
                and one_sided_update_count <= 0
                and zero_spread_count <= 0
            ):
                return
            incomplete_ratio = incomplete_quote_count / max(1, original_count)
            quote_type_counts = {
                kind: quote_types.count(kind)
                for kind in sorted(set(quote_types))
            }
            complete_ticks = int(quote_type_counts.get("bid_ask", 0))
            incomplete_ticks = int(original_count - complete_ticks)
            payload["data_quality"] = {
                "incomplete_quote_ticks": int(incomplete_quote_count),
                "complete_ticks": complete_ticks,
                "incomplete_ticks": incomplete_ticks,
                "total_ticks": int(original_count),
                "incomplete_quote_ratio": round(incomplete_ratio, 4),
                "spread_ticks_excluded": int(
                    original_count - sum(spread_sample_eligible_flags)
                ),
                "one_sided_updates": int(one_sided_update_count),
                "valid_spread_sample_count": int(sum(spread_sample_eligible_flags)),
                "spread_sample_basis": "valid_two_sided_quote_snapshots",
                "zero_spread_ticks": int(zero_spread_count),
                "incomplete_quote_warning_threshold": _INCOMPLETE_TICK_WARNING_RATIO,
                "quote_type_counts": quote_type_counts,
            }
            if one_sided_update_count > 0:
                payload["data_quality"]["one_sided_update_status"] = "expected"
            if incomplete_ratio < _INCOMPLETE_TICK_WARNING_RATIO:
                payload["data_quality"]["incomplete_quote_status"] = "info"
                return
            payload["data_quality"]["incomplete_quote_status"] = "warning"
            warnings_list = payload.get("warnings")
            if not isinstance(warnings_list, list):
                warnings_list = []
            warning = (
                "Spread statistics exclude incomplete quote snapshots; "
                "zero-spread counts include complete locked quote snapshots."
            )
            if warning not in warnings_list:
                warnings_list.append(warning)
            payload["warnings"] = warnings_list

        def _add_tick_last_quality(payload: Dict[str, Any]) -> None:
            if has_last:
                return
            payload["last_unavailable"] = True
            if quote_only_feed:
                return
            warnings_list = payload.get("warnings")
            if not isinstance(warnings_list, list):
                warnings_list = []
            warning = "Broker tick data did not provide a usable last price; last is null."
            if warning not in warnings_list:
                warnings_list.append(warning)
            payload["warnings"] = warnings_list

        def _add_tick_context_fields(payload: Dict[str, Any]) -> None:
            payload["_tick_page"] = {
                "offset": effective_offset,
                "source_returned": int(page_source_returned),
                "has_more": bool(page_has_more),
            }
            payload["spread_statistics_basis"] = "valid_two_sided_quote_snapshots"
            if quote_only_feed:
                payload["feed_tier"] = "quote_only"
            if start or end:
                query_applied: Dict[str, Any] = {
                    "mode": "historical",
                    "limit": int(effective_limit),
                    "limit_anchor": (
                        "end"
                        if normalized_range_selection == "last_n"
                        else "start"
                        if start
                        else "end"
                    ),
                    "selection": normalized_range_selection,
                    "order": "ascending",
                }
                if start:
                    query_applied["start"] = str(start)
                if end:
                    query_applied["end"] = str(end)
                payload["query_applied"] = query_applied
            else:
                payload["query_applied"] = {
                    "mode": "latest",
                    "limit": int(effective_limit),
                    "limit_anchor": "latest",
                    "selection": "last_n",
                    "order": "ascending",
                }
            if history_window_truncated:
                payload["history_window_truncated"] = True
                payload["history_window_limit_days"] = _ticks_lookback_days()
                if history_window_floor is not None:
                    effective_start = format_epoch_utc(
                        _utc_epoch_seconds(history_window_floor), timespec="microseconds"
                    )
                    payload["history_window_floor"] = effective_start
                    payload["effective_start"] = effective_start
                    if start:
                        query_applied["requested_start"] = str(start)
                        query_applied["start"] = effective_start
                        query_applied["effective_start"] = effective_start
                warning = (
                    "Tick history retrieval stopped at the configured lookback "
                    "budget before reaching the requested start."
                )
                warnings = payload.setdefault("warnings", [])
                if warning not in warnings:
                    warnings.append(warning)
            last_quote = payload.get("last_quote")
            payload["data_window"] = {
                "start": df_ticks["time"].iloc[0],
                "end": df_ticks["time"].iloc[-1],
            }
            if isinstance(last_quote, dict):
                last_quote["time"] = df_ticks["time"].iloc[-1]
                last_quote["quote_scope"] = (
                    "historical_sample" if start or end else "latest_sample"
                )
            if isinstance(last_quote, dict) and price_point is not None:
                spread_value = _finite_or_none(last_quote.get("spread"))
                if spread_value is not None:
                    last_quote["spread_points"] = round(spread_value / price_point, 4)
                    if points_per_pip is not None:
                        last_quote["spread_pips"] = round(
                            spread_value / price_point / points_per_pip,
                            4,
                        )
            if isinstance(last_quote, dict):
                spread_pct = _tick_spread_pct(
                    last_quote.get("spread"),
                    last_quote.get("mid"),
                )
                if spread_pct is not None:
                    last_quote["spread_pct"] = spread_pct
            payload.update(time_normalization)
            doubtful = sum(
                bool(tick["time_ambiguous"])
                for tick in ticks
                if "time_ambiguous" in (getattr(getattr(tick, "dtype", None), "names", None) or ())
            )
            if doubtful:
                payload.setdefault("warnings", []).append(
                    f"The broker's clock was set back or forward: the times of {doubtful} ticks may be an hour too late."
                )
            if start or end or not _epochs:
                return
            latest_tick_epoch = float(_epochs[-1])
            freshness_context = build_tick_freshness_context(
                symbol,
                tick_epoch=latest_tick_epoch,
                now_epoch=broker_now_epoch(),
                item="tick",
                symbol_info=_info or _info_before,
            )
            payload.update(freshness_context)
            quote_for_gate = last_quote
            if (
                isinstance(quote_for_gate, dict)
                and quote_for_gate.get("spread_valid") is True
            ):
                enforce_quote_execution_readiness(
                    payload,
                    bid=quote_for_gate.get("bid"),
                    ask=quote_for_gate.get("ask"),
                )
            elif (
                isinstance(quote_for_gate, dict)
                and quote_for_gate.get("spread_valid") is not True
            ):
                payload["usable_for_live_trading"] = False
                payload["usable_for_live_trading_basis"] = (
                    "quote_age_market_session_and_positive_spread"
                )
                blockers = list(payload.get("execution_blockers") or [])
                blocker = f"latest_quote_{last_quote.get('spread_quality') or 'invalid'}"
                if blocker not in blockers:
                    blockers.append(blocker)
                payload["execution_blockers"] = blockers
                warning = (
                    "Latest quote is not executable because it lacks a positive "
                    "two-sided spread."
                )
                warnings_list = list(payload.get("warnings") or [])
                if warning not in warnings_list:
                    warnings_list.append(warning)
                payload["warnings"] = warnings_list

        def _last_snapshot_quote(frame: pd.DataFrame) -> Dict[str, Any]:
            bid = _finite_or_none(frame["bid"].iloc[-1])
            ask = _finite_or_none(frame["ask"].iloc[-1])
            spread_valid = bool(
                bid is not None and ask is not None and float(ask) > float(bid)
            )
            two_sided = bid is not None and ask is not None
            spread = (
                canonical_quote_spread(bid, ask)
                if two_sided and float(ask) >= float(bid)
                else None
            )
            mid = (
                canonical_quote_midpoint(bid, ask)
                if two_sided and float(ask) >= float(bid)
                else None
            )
            spread_quality = (
                "two_sided"
                if spread_valid
                else "locked"
                if two_sided and float(ask) == float(bid)
                else "inverted"
                if two_sided
                else "one_sided"
            )
            return {
                "bid": bid,
                "ask": ask,
                "mid": mid,
                "spread": spread,
                "spread_valid": spread_valid,
                "spread_quality": spread_quality,
                "spread_basis": (
                    "quote_snapshot"
                    if spread_valid
                    else "quote_snapshot_locked"
                    if spread_quality == "locked"
                    else "unavailable"
                ),
            }

        def _compact_summary_from_ticks() -> Dict[str, Any]:
            df_stats = df_ticks
            spread = pd.to_numeric(
                df_stats["spread"].where(df_stats["spread_sample_eligible"]),
                errors="coerce",
            ).dropna()
            out: Dict[str, Any] = {
                "success": True,
                "symbol": symbol,
                "count": int(len(df_stats)),
                "start": df_stats["time"].iloc[0],
                "end": df_stats["time"].iloc[-1],
                "duration_seconds": duration_seconds,
                "tick_rate_per_second": tick_rate_per_second,
                "tick_count": int(len(df_stats)),
                "tick_count_event_basis": _TICK_COUNT_EVENT_BASIS,
                "trade_event_count": int(sum(trade_events)),
                "quote_update_count": quote_update_count,
                "quote_update_count_event_basis": _QUOTE_UPDATE_COUNT_EVENT_BASIS,
                "bid_update_count": bid_update_count,
                "ask_update_count": ask_update_count,
                "timezone": display_timezone_label(
                    use_client_tz=_use_ctz,
                    client_tz=client_tz,
                    fallback="local",
                ),
                "stats": {
                    "spread": (
                        {
                            "low": float(spread.min()),
                            "high": float(spread.max()),
                            "mean": sample_mean(spread.to_numpy(dtype=float)),
                        }
                        if not spread.empty
                        else {"available": False}
                    )
                },
                "last_quote": _last_snapshot_quote(df_stats),
            }
            if price_digits >= 0:
                out["price_precision"] = int(price_digits)
                out["bid_ask_precision"] = int(price_digits)
                out["mid_precision"] = int(price_digits) + 1
            if price_point is not None:
                out["price_point"] = price_point
            if price_currency:
                out["price_currency"] = price_currency
            _add_tick_data_quality(out)
            _add_tick_last_quality(out)
            _add_tick_context_fields(out)
            _round_tick_price_payload(out, price_digits)
            return _normalize_tick_missing_values(_compact_tick_summary(out))

        def _add_tick_summary_fields(payload: Dict[str, Any]) -> None:
            summary = _compact_summary_from_ticks()
            for key, value in summary.items():
                if key not in ("success", "symbol", "count", "timezone"):
                    payload[key] = value

        if output_mode == "summary":
            return _compact_summary_from_ticks()

        if output_mode == "stats":
            def _series_stats(s: pd.Series) -> Dict[str, Any]:
                vals = pd.to_numeric(s, errors="coerce")
                vals = vals[pd.notna(vals)].astype(float)
                n = int(vals.shape[0])
                if n <= 0:
                    out = {
                        "available": False,
                        "first": float("nan"),
                        "last": float("nan"),
                        "low": float("nan"),
                        "high": float("nan"),
                        "mean": float("nan"),
                        "std": float("nan"),
                        "stderr": float("nan"),
                        "kurtosis": float("nan"),
                        "change": float("nan"),
                        "change_pct": float("nan"),
                    }
                    out["median"] = float("nan")
                    out["skew"] = float("nan")
                    out["q25"] = float("nan")
                    out["q75"] = float("nan")
                    out["count"] = n
                    return _normalize_tick_missing_values(out)
                first = float(vals.iloc[0])
                last = float(vals.iloc[-1])
                low = float(vals.min())
                high = float(vals.max())
                observed = vals.to_numpy(dtype=float)
                mean = sample_mean(observed)
                std = population_std(observed)
                stderr = std / math.sqrt(n)
                # Pandas' moment estimators use an absolute variance floor.
                # Calculate shape on unit-scale residuals, including for FX spreads.
                centered = pd.Series(centered_observations(observed))
                kurtosis = float(centered.kurtosis()) if n >= 4 else None
                change = float(last - first)
                change_pct = float((change / first) * 100.0) if first != 0.0 else float("nan")
                out = {
                    "first": first,
                    "last": last,
                    "low": low,
                    "high": high,
                    "mean": mean,
                    "std": std,
                    "stderr": stderr,
                    "kurtosis": kurtosis,
                    "change": change,
                    "change_pct": change_pct,
                }
                out["median"] = sample_median(observed)
                out["skew"] = float(centered.skew()) if n >= 3 else float("nan")
                out["q25"] = float(vals.quantile(0.25))
                out["q75"] = float(vals.quantile(0.75))
                out["count"] = n
                return _normalize_tick_missing_values(out)

            df_stats = df_ticks

            timezone = display_timezone_label(
                use_client_tz=_use_ctz,
                client_tz=client_tz,
                fallback="local",
            )

            out: Dict[str, Any] = {
                "success": True,
                "symbol": symbol,
                "output": "stats",
                "count": int(len(df_stats)),
                "start": df_stats["time"].iloc[0],
                "end": df_stats["time"].iloc[-1],
                "duration_seconds": duration_seconds,
                "tick_rate_per_second": tick_rate_per_second,
                "timezone": timezone,
                "stats": {
                    "bid": _series_stats(df_stats["bid"]),
                    "ask": _series_stats(df_stats["ask"]),
                    "mid": _series_stats(df_stats["mid"]),
                    "spread": _series_stats(df_stats["spread"]),
                },
            }
            out["last_quote"] = _last_snapshot_quote(df_stats)
            if duration_seconds <= 0:
                out["tick_rate_note"] = "< 1s window"
            spread_stats = out.get("stats", {}).get("spread")
            if isinstance(spread_stats, dict):
                try:
                    spread_first = float(spread_stats.get("first"))
                    spread_change_pct = spread_stats.get("change_pct")
                    spread_change_pct_f = float(spread_change_pct) if spread_change_pct is not None else float("nan")
                    if spread_first == 0.0 and not math.isfinite(spread_change_pct_f):
                        spread_stats["change_pct"] = None
                        out["spread_change_pct_note"] = "first spread was zero"
                except Exception:
                    pass
            if price_digits >= 0:
                out["price_precision"] = int(price_digits)
                out["bid_ask_precision"] = int(price_digits)
                out["mid_precision"] = int(price_digits) + 1
            if price_point is not None:
                out["price_point"] = price_point
            if price_currency:
                out["price_currency"] = price_currency
            units = _tick_units_for_headers(headers)
            if units:
                out["units"] = units
            if has_last:
                out["stats"]["last"] = _series_stats(df_stats["last"])

            trade_event_mask = df_stats["trade_event"].astype(bool)
            trade_event_count = int(trade_event_mask.sum())
            out["tick_count"] = int(len(df_stats))
            out["tick_count_event_basis"] = _TICK_COUNT_EVENT_BASIS
            out["trade_event_count"] = trade_event_count
            out["quote_update_count"] = quote_update_count
            out["quote_update_count_event_basis"] = _QUOTE_UPDATE_COUNT_EVENT_BASIS
            out["bid_update_count"] = bid_update_count
            out["ask_update_count"] = ask_update_count
            out["stats"]["tick_count"] = {
                "kind": "tick_count",
                "sum": int(len(df_stats)),
                "per_second": tick_rate_per_second,
            }

            for volume_kind in ("volume_real", "volume"):
                volumes_observed = df_stats[volume_kind].where(trade_event_mask)
                if not (volumes_observed > 0).any():
                    continue
                out["stats"][volume_kind] = {
                    "kind": volume_kind,
                    **_trade_volume_statistics(
                        volumes_observed, df_stats, duration_seconds=duration_seconds,
                        trade_count=trade_event_count, has_last=has_last,
                    ),
                    "dist": _series_stats(volumes_observed),
                }
                break

            _add_tick_data_quality(out)
            _add_tick_last_quality(out)
            _add_tick_context_fields(out)
            _round_tick_price_payload(out, price_digits)
            return _normalize_tick_missing_values(out)

        # If simplify mode requests approximation or resampling, use shared path
        if simplify_present and simplify_mode in ('approximate', 'resample'):
            df_for_simplify = df_ticks.copy()
            if simplify_mode == "resample":
                trade_mask = df_for_simplify["trade_event"].astype(bool)
                for volume_column in ("volume", "volume_real"):
                    if volume_column in df_for_simplify:
                        df_for_simplify[volume_column] = df_for_simplify[
                            volume_column
                        ].where(trade_mask, 0.0)
            df_out, simplify_meta = _simplify_dataframe_rows_ext(
                df_for_simplify, headers, simplify_used
            )
            rows = df_out[headers].to_numpy(dtype=object).tolist()
            rows = _round_row_price_columns(
                rows,
                headers,
                digits=price_digits,
                price_columns=_TICK_PRICE_COLUMNS,
            )
            table_payload = _table_from_rows(headers, rows)
            payload = {
                "success": True,
                "symbol": symbol,
                "count": len(rows),
            }
            payload.update(table_payload)
            payload["timezone"] = display_timezone_label(
                use_client_tz=_use_ctz,
                client_tz=client_tz,
                fallback="local",
            )
            if price_point is not None:
                payload["price_point"] = price_point
            if price_currency:
                payload["price_currency"] = price_currency
            units = _tick_units_for_headers(headers)
            if units:
                payload["units"] = units
            payload["tick_count"] = int(original_count)
            payload["trade_event_count"] = int(sum(trade_events))
            payload["quote_update_count"] = quote_update_count
            _add_tick_summary_fields(payload)
            if has_flags:
                payload["flags_legend"] = _observed_tick_flags_decoded(flags)
            if simplify_meta is not None and original_count > len(rows):
                payload["simplified"] = True
                meta = dict(simplify_meta)
                meta["columns"] = [
                    c
                    for c in ["bid", "ask"]
                    + (["last"] if has_last else [])
                    + (["volume"] if has_volume else [])
                    + (["volume_real"] if has_real_volume else [])
                ]
                meta["original_rows"] = int(original_count)
                meta["returned_rows"] = int(len(rows))
                if simplify_target_points is not None:
                    meta["points"] = int(simplify_target_points)
                    meta["target_points"] = int(simplify_target_points)
                payload["simplify"] = meta
            _add_tick_data_quality(payload)
            _add_tick_last_quality(payload)
            _add_tick_context_fields(payload)
            return _normalize_tick_missing_values(payload)
        # Optional simplification based on a chosen y-series
        select_indices = list(range(original_count))
        _simp_method_used: Optional[str] = None
        _simp_params_meta: Optional[Dict[str, Any]] = None
        if simplify_present and original_count > 3:
            try:
                # Always represent available bid/ask/last and volume columns.
                cols: List[str] = ['bid', 'ask']
                if has_last:
                    cols.append('last')
                if has_volume:
                    cols.append('volume')
                if has_real_volume:
                    cols.append('volume_real')
                n_out = (
                    simplify_target_points
                    if simplify_target_points is not None
                    else _choose_simplify_points(original_count, simplify_used)
                )
                per = max(3, int(round(n_out / max(1, len(cols)))))
                idx_set: set = set([0, original_count - 1])
                params_accum: Dict[str, Any] = {}
                method_used_overall = None
                extracted_columns: Dict[str, List[float]] = {
                    "bid": bids,
                    "ask": asks,
                    "last": lasts,
                    "volume": volumes,
                    "volume_real": volumes_real,
                }
                series_by_col: Dict[str, List[float]] = {c: extracted_columns[c] for c in cols}
                for c in cols:
                    series = series_by_col[c]
                    sub_spec = dict(simplify)
                    sub_spec['points'] = per
                    idxs, method_used, params_meta = _select_indices_for_timeseries(_epochs, series, sub_spec)
                    method_used_overall = method_used
                    for i in idxs:
                        if 0 <= int(i) < original_count:
                            idx_set.add(int(i))
                    try:
                        if params_meta:
                            for k2, v2 in params_meta.items():
                                params_accum.setdefault(k2, v2)
                    except Exception:
                        pass
                union_idxs = sorted(idx_set)
                # Build composite metric for refinement/top-up
                mins: Dict[str, float] = {}
                ranges: Dict[str, float] = {}
                for c in cols:
                    vals = series_by_col[c]
                    if vals:
                        mn, mx = min(vals), max(vals)
                        ranges[c] = max(1e-12, mx - mn)
                        mins[c] = mn
                    else:
                        ranges[c] = 1.0
                        mins[c] = 0.0
                comp: List[float] = []
                for i in range(original_count):
                    s = 0.0
                    for c in cols:
                        vv = (series_by_col[c][i] - mins[c]) / ranges[c]
                        s += abs(vv)
                    comp.append(s)
                if len(union_idxs) > n_out:
                    refined = _lttb_select_indices(_epochs, comp, n_out)
                    select_indices = sorted(set(int(i) for i in refined if 0 <= i < original_count))
                elif len(union_idxs) < n_out:
                    refined = _lttb_select_indices(_epochs, comp, n_out)
                    merged = sorted(set(union_idxs).union(refined))
                    if len(merged) > n_out:
                        keep = set([0, original_count - 1])
                        candidates = [(comp[i], i) for i in merged if i not in keep]
                        candidates.sort(reverse=True)
                        for _, i in candidates:
                            keep.add(i)
                            if len(keep) >= n_out:
                                break
                        select_indices = sorted(keep)
                    else:
                        select_indices = merged
                else:
                    select_indices = union_idxs
                _simp_method_used = method_used_overall or str((simplify_used or {}).get('method', SIMPLIFY_DEFAULT_METHOD)).lower()
                _simp_params_meta = params_accum
            except Exception:
                select_indices = list(range(original_count))

        rows = []
        for i in select_indices:
            time_value = _format_tick_time(_epochs[i])
            values = [time_value]
            if full_rows:
                epoch_value = _epochs[i]
                values.append(int(epoch_value) if float(epoch_value).is_integer() else float(epoch_value))
            values.extend(
                [
                    _round_price_value(effective_bids[i], price_digits),
                    _round_price_value(effective_asks[i], price_digits),
                ]
            )
            if include_quote_type:
                values.append(quote_types[i])
            if full_rows:
                snapshot_spread_valid = spread_sample_eligible_flags[i]
                values.extend(
                    [
                        quote_update_types[i],
                        bid_changed_flags[i],
                        ask_changed_flags[i],
                        snapshot_spread_valid,
                        "quote_snapshot" if snapshot_spread_valid else "unavailable",
                        spread_sample_eligible_flags[i],
                    ]
                )
                mid = midpoints[i] if snapshot_spread_valid else None
                spread = spreads[i] if snapshot_spread_valid else None
                spread_points = _tick_spread_points(spread, price_point)
                spread_pct = _tick_spread_pct(spread, mid)
                values.extend(
                    [
                        float(mid) if mid is not None else None,
                        _round_price_value(spread, price_digits),
                    ]
                )
                if price_point is not None:
                    values.append(spread_points)
                if points_per_pip is not None:
                    values.append(
                        round(spread_points / points_per_pip, 4)
                        if spread_points is not None
                        else None
                    )
                values.extend([spread_pct, tick_gap_ms[i]])
            values.append(_round_price_value(_finite_or_none(lasts[i]), price_digits))
            values.append(_finite_or_none(volumes[i]))
            values.append(_finite_or_none(volumes_real[i]))
            values.append(int(flags[i]) if flags[i] is not None else 0)
            values.append(_decode_tick_flags(flags[i]))
            rows.append(values)

        table_payload = _table_from_rows(headers, rows)
        payload = {
            "success": True,
            "symbol": symbol,
            "count": len(rows),
        }
        payload.update(table_payload)
        payload["timezone"] = display_timezone_label(
            use_client_tz=_use_ctz,
            client_tz=client_tz,
            fallback="local",
        )
        if price_point is not None:
            payload["price_point"] = price_point
        if price_currency:
            payload["price_currency"] = price_currency
        units = _tick_units_for_headers(headers)
        if units:
            payload["units"] = units
        payload["tick_count"] = int(original_count)
        payload["trade_event_count"] = int(sum(trade_events))
        payload["quote_update_count"] = quote_update_count
        _add_tick_summary_fields(payload)
        if has_flags:
            payload["flags_legend"] = _observed_tick_flags_decoded(flags)
        _add_tick_data_quality(payload)
        _add_tick_last_quality(payload)
        _add_tick_context_fields(payload)
        if simplify_present and original_count > len(rows):
            payload["simplified"] = True
            meta = {
                "method": (_simp_method_used or str((simplify_used or {}).get('method', SIMPLIFY_DEFAULT_METHOD)).lower()),
                "original_rows": original_count,
                "multi_column": True,
                "columns": [
                    c
                    for c in ["bid", "ask"]
                    + (["last"] if has_last else [])
                    + (["volume"] if has_volume else [])
                    + (["volume_real"] if has_real_volume else [])
                ],
            }
            try:
                if _simp_params_meta:
                    meta.update(_simp_params_meta)
                else:
                    # Return key params if present
                    for key in ("epsilon", "max_error", "segments", "points", "ratio"):
                        if key in (simplify or {}):
                            meta[key] = (simplify or {})[key]
            except Exception:
                pass
            meta["returned_rows"] = int(len(rows))
            if simplify_target_points is not None:
                meta["points"] = int(simplify_target_points)
                meta["target_points"] = int(simplify_target_points)
                meta["per_column_target"] = max(
                    3,
                    int(
                        round(
                            simplify_target_points
                            / max(1, len(meta.get("columns") or []))
                        )
                    ),
                )
            payload["simplify"] = meta
        return _normalize_tick_missing_values(payload)
    except Exception as e:
        return {"error": f"Error getting ticks: {str(e)}"}

