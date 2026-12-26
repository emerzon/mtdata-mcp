import math
from datetime import datetime, timedelta
from datetime import timezone as dt_timezone
from typing import Any, Dict, List, Optional

from mtdata.shared.error_envelope import build_error_payload

from ...shared.schema import TimeframeLiteral
from ...utils.freshness import closed_session_context
from ...utils.mt5 import (
    _mt5_copy_rates_from_pos,
    get_symbol_info_cached,
    mt5,
)
from ...utils.time import (
    PC_CLOCK_TOLERANCE_SECONDS,
    _format_time_minimal,
    format_epoch_utc,
    present,
)
from ...utils.utils import _utc_epoch_seconds
from .query import _candle_query_applied, _parse_fetch_datetime_arg


def _format_mt5_last_error() -> str:
    try:
        err = mt5.last_error()
    except Exception as exc:
        return str(exc)
    if isinstance(err, tuple) and len(err) == 2:
        code, message = err
        return f"({code}, {message!r})"
    return str(err)


def _describe_rate_fetch_error(symbol: str, *, info_before: Any = None) -> str:
    if info_before is None:
        try:
            info_before = get_symbol_info_cached(symbol)
        except Exception:
            info_before = None

    error_text = _format_mt5_last_error()
    if info_before is None:
        return (
            f"Symbol '{symbol}' was not found or is not available in MT5. "
            f"Use symbols_list(search_term='{symbol}') to find broker-specific names and suffixes."
        )
    return f"Failed to get rates for {symbol}: {error_text}"


def _build_rate_fetch_error(symbol: str, timeframe: str, *, info_before: Any, dated: bool) -> Dict[str, Any]:
    """Say that MT5 answered a request for bars with an error."""
    try:
        error = mt5.last_error()
    except Exception:
        error = None
    message = _describe_rate_fetch_error(symbol, info_before=info_before)
    if info_before is None:
        return {"error": message}
    return build_error_payload(
        message,
        code="data_fetch_candles_provider_failure",
        operation="data_fetch_candles",
        details={
            "symbol": symbol,
            "timeframe": timeframe,
            "mt5_error_code": error[0] if isinstance(error, tuple) and error else None,
        },
        remediation=(
            "Check the MT5 connection and broker data feed, then retry."
            + (" MT5 also fails if its history begins after the requested period." if dated else "")
        ),
    )


def _bounded_closed_session_no_data_context(
    symbol: str,
    start_datetime: Optional[str],
    end_datetime: Optional[str],
    *,
    item: str = "candles",
) -> Dict[str, Any]:
    if not start_datetime or not end_datetime:
        return {}
    try:
        start_utc, _ = _parse_fetch_datetime_arg(start_datetime)
        end_utc, _ = _parse_fetch_datetime_arg(end_datetime, end_bound=True)
        if start_utc is None or end_utc is None:
            return {}
        start_utc = (
            start_utc.replace(tzinfo=dt_timezone.utc)
            if start_utc.tzinfo is None
            else start_utc.astimezone(dt_timezone.utc)
        )
        end_utc = (
            end_utc.replace(tzinfo=dt_timezone.utc)
            if end_utc.tzinfo is None
            else end_utc.astimezone(dt_timezone.utc)
        )
        duration = end_utc - start_utc
        if duration.total_seconds() < 0 or duration > timedelta(days=3):
            return {}
        midpoint = start_utc + duration / 2
        item_label = str(item or "data").strip() or "data"
        session = closed_session_context(
            symbol,
            now_epoch=midpoint.timestamp(),
            item=item_label,
            data_age_seconds=0,
        )
        if not session:
            return {}
        closure_start = datetime.fromisoformat(
            str(session["assumed_closure_start"]).replace("Z", "+00:00")
        )
        closure_end = datetime.fromisoformat(
            str(session["assumed_closure_end"]).replace("Z", "+00:00")
        )
        if start_utc < closure_start or end_utc > closure_end:
            return {}
    except Exception:
        return {}

    reason = str(session.get("market_status_reason") or "scheduled_closure")
    source = str(session.get("market_status_source") or "market_session")
    return {
        "no_data_reason": f"market_closed_{reason}",
        "market_status": "closed",
        "market_status_reason": reason,
        "market_status_source": source,
        **{
            key: session[key]
            for key in (
                "market_venue",
                "session_calendar",
                "holiday",
                "assumed_closure_start",
                "assumed_closure_end",
            )
            if session.get(key) is not None
        },
        "note": (
            f"The requested range falls entirely within scheduled {reason.replace('_', ' ')} "
            f"hours for {symbol}; no {item_label} are expected."
        ),
        "suggestion": "Choose a range containing an open trading session.",
    }


def attach_empty_range_weekend_context(
    payload: Dict[str, Any],
    *,
    symbol: str,
    start: Optional[str],
    end: Optional[str],
    item: str = "ticks",
) -> Dict[str, Any]:
    """Copy asset-aware scheduled-closure fields onto an empty range payload."""
    context = _bounded_closed_session_no_data_context(
        symbol,
        start,
        end,
        item=item,
    )
    if not context:
        return payload
    reason = context.get("no_data_reason")
    if reason:
        payload["empty_reason"] = reason
        payload["no_data_reason"] = reason
    for key in (
        "market_status",
        "market_status_reason",
        "market_status_source",
        "market_venue",
        "session_calendar",
        "holiday",
        "assumed_closure_start",
        "assumed_closure_end",
        "note",
        "suggestion",
    ):
        if context.get(key) is not None:
            payload[key] = context[key]
    return payload


def _build_no_data_error_with_context(
    symbol: str,
    timeframe: TimeframeLiteral,
    mt5_timeframe: int,
    start_datetime: Optional[str],
    end_datetime: Optional[str],
    *,
    bar_is_forming: bool = False,
    late_bars: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a detailed error payload when no data is available for the requested range.

    ``late_bars`` says that the terminal has not loaded these bars yet.
    """
    error_msg = "No data available"
    details: Dict[str, Any] = {}

    if start_datetime or end_datetime:
        details["requested_range"] = {
            k: v for k, v in [("start", start_datetime), ("end", end_datetime)]
            if v is not None
        }
    details.update(
        _bounded_closed_session_no_data_context(
            symbol,
            start_datetime,
            end_datetime,
        )
    )
    if bar_is_forming:
        details["no_data_reason"] = "forming_bar_excluded"

    try:
        available_bars = _mt5_copy_rates_from_pos(symbol, mt5_timeframe, 0, 1)

        if available_bars is not None and len(available_bars) > 0:
            times: List[float] = []
            for bar in available_bars:
                try:
                    epoch = float(bar["time"])
                except Exception:
                    continue
                if math.isfinite(epoch):
                    times.append(epoch)
            if not times:
                raise ValueError("available bars have no finite timestamps")
            last_epoch = max(times)
            last_time = datetime.fromtimestamp(last_epoch, tz=dt_timezone.utc)

            details["available_range"] = {
                "latest": _format_time_minimal(last_epoch),
                "earliest": None,
                "earliest_status": "not_scanned",
            }
            ends = _parse_fetch_datetime_arg(end_datetime, end_bound=True, timeframe=timeframe)[0] if end_datetime else None
            begins = mt5.oldest_bar_after(symbol, mt5_timeframe, ends) if ends else None
            if begins:
                first = format_epoch_utc(begins, timespec="minutes")
                details["available_range"].update(earliest=first, earliest_status="found")
                details.update(
                    no_data_reason="history_starts_later", note=f"MT5 has no {timeframe} bars of {symbol} before {first}.",
                )

            if start_datetime:
                try:
                    req_start, _ = _parse_fetch_datetime_arg(
                        start_datetime,
                        timeframe=timeframe,
                    )
                    if req_start is not None and req_start.tzinfo is None:
                        req_start = req_start.replace(tzinfo=dt_timezone.utc)
                    elif req_start is not None:
                        req_start = req_start.astimezone(dt_timezone.utc)
                    if req_start and req_start > last_time:
                        error_msg = f"No data available - requested start date is after latest available data ({_format_time_minimal(last_epoch)})"
                        details["suggestion"] = f"Use start='{_format_time_minimal(last_epoch)}' or earlier"
                except Exception:
                    pass
    except Exception:
        pass

    if late_bars:  # The bars exist, so an earlier start is no way to get them.
        error_msg = f"No data available yet. {late_bars}"
        details.pop("suggestion", None)

    payload = build_error_payload(
        error_msg,
        code="stale_data" if late_bars else "data_fetch_candles_no_data",
        operation="data_fetch_candles",
        details=details or None,
    )
    if start_datetime or end_datetime:
        payload["query_applied"] = _candle_query_applied(
            timeframe=timeframe,
            start=start_datetime,
            end=end_datetime,
            limit=None,
        )
    payload["symbol"] = symbol
    if bar_is_forming:
        payload["hint"] = "Set include_incomplete=true to include the latest forming candle."
    return payload


def _future_start_error(
    start_datetime: str, from_date: datetime, seconds_per_bar: int
) -> Optional[str]:
    """Return an error when the requested start is in the future.

    A future ``start`` yields no historical bars; MT5 silently returns recent
    bars that are then trimmed away, producing an opaque empty success. Reject
    it explicitly (like reversed dates) so callers get an actionable signal.
    A tolerance of one bar, or of a wrong PC clock, avoids false positives near the live bar.
    """
    try:
        from_epoch = _utc_epoch_seconds(from_date)
        if from_epoch > present().timestamp() + max(int(seconds_per_bar), PC_CLOCK_TOLERANCE_SECONDS):
            return (
                f"start datetime {start_datetime} is in the future; "
                "no historical data is available for future dates."
            )
    except Exception:
        return None
    return None
