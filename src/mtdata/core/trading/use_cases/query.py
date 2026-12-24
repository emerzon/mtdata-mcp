"""Open-position and pending-order query use cases."""

from __future__ import annotations

import hashlib
import math
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from mtdata.core.trading import validation
from mtdata.core.trading.requests import TradeGetOpenRequest, TradeGetPendingRequest
from mtdata.core.trading.use_cases.common import (
    _epoch_series_to_utc_and_text,
    _sort_close_positions,
    _text_column,
    _trade_cursor_key,
    _trade_event_seconds,
    _trade_page_identity_error,
    _trade_rows_to_dataframe,
    logger,
    open_result,
)
from mtdata.shared.error_envelope import build_error_payload
from mtdata.shared.execution_logging import run_logged_operation
from mtdata.utils.coercion import coerce_finite_float, exact_integer
from mtdata.utils.continuation import (
    check_cursor_issued_at,
    decode_continuation_cursor,
    encode_continuation_cursor,
)
from mtdata.utils.mt5 import MT5ConnectionError
from mtdata.utils.mt5_enums import mt5_enum_code, trade_direction
from mtdata.utils.time import _format_datetime_second_explicit

_TRADE_QUERY_CURSOR_MAX_AGE_SECONDS = 3_600
_TRADE_QUERY_MAX_LIMIT = 500


def run_trade_get_open(
    request: TradeGetOpenRequest,
    *,
    gateway: Any,
    use_client_tz: Any,
    format_time_minimal: Any,
    format_time_minimal_local: Any,
    mt5_epoch_to_utc: Any,
    normalize_limit: Any,
    comment_row_metadata: Any,
) -> List[Dict[str, Any]]:
    import pandas as pd

    result = run_logged_operation(
        logger,
        operation="trade_get_open",
        symbol=request.symbol,
        ticket=request.ticket,
        limit=request.limit,
        func=lambda: _run_trade_get_open_impl(
            request=request,
            gateway=gateway,
            use_client_tz=use_client_tz,
            format_time_minimal=format_time_minimal,
            format_time_minimal_local=format_time_minimal_local,
            mt5_epoch_to_utc=mt5_epoch_to_utc,
            normalize_limit=normalize_limit,
            comment_row_metadata=comment_row_metadata,
            pd_module=pd,
        ),
    )
    return result


def run_trade_get_pending(
    request: TradeGetPendingRequest,
    *,
    gateway: Any,
    use_client_tz: Any,
    format_time_minimal: Any,
    format_time_minimal_local: Any,
    mt5_epoch_to_utc: Any,
    normalize_limit: Any,
    comment_row_metadata: Any,
) -> List[Dict[str, Any]]:
    import pandas as pd

    result = run_logged_operation(
        logger,
        operation="trade_get_pending",
        symbol=request.symbol,
        ticket=request.ticket,
        limit=request.limit,
        func=lambda: _run_trade_get_pending_impl(
            request=request,
            gateway=gateway,
            use_client_tz=use_client_tz,
            format_time_minimal=format_time_minimal,
            format_time_minimal_local=format_time_minimal_local,
            mt5_epoch_to_utc=mt5_epoch_to_utc,
            normalize_limit=normalize_limit,
            comment_row_metadata=comment_row_metadata,
            pd_module=pd,
        ),
    )
    return result


def _query_trade_types(values: Any, gateway: Any, pd_module: Any, *, pending: bool) -> Any:
    names = ("BUY", "SELL")
    if pending:
        names += ("BUY_LIMIT", "SELL_LIMIT", "BUY_STOP", "SELL_STOP", "BUY_STOP_LIMIT", "SELL_STOP_LIMIT")
    prefix = "ORDER_TYPE_" if pending else "POSITION_TYPE_"
    codes = {validation._safe_int_attr(gateway, prefix + name, i): name for i, name in enumerate(names)}

    def decode(value: Any) -> Optional[str]:
        code = mt5_enum_code(value)
        if code is not None:
            return codes.get(code)
        if isinstance(value, str):
            label = validation._canonical_enum_token(value.strip()).removeprefix(prefix)
            if label in names:
                return label
        return None

    return _text_column(map(decode, values), values.index, pd_module)


def _trade_query_cursor_scope(request: Any, *, snapshot: str) -> Dict[str, Any]:
    return {
        "snapshot": str(snapshot),
        "symbol": getattr(request, "symbol", None),
        "ticket": (
            str(request.ticket)
            if getattr(request, "ticket", None) is not None
            else None
        ),
        "side": getattr(request, "side", None),
        "magic": (
            str(request.magic) if getattr(request, "magic", None) is not None else None
        ),
        "pnl_filter": getattr(request, "pnl_filter", None),
        "close_priority": getattr(request, "close_priority", None),
        "order_type": getattr(request, "order_type", None),
    }


def _encode_trade_query_cursor(
    request: Any,
    *,
    snapshot: str,
    last_milliseconds: float,
    last_ticket: int,
    issued_at: Optional[int] = None,
    priority_prefix: Optional[str] = None,
) -> str:
    payload = {
        "v": 1,
        "scope": _trade_query_cursor_scope(request, snapshot=snapshot),
        "last_milliseconds": repr(float(last_milliseconds)),
        "last_ticket": str(int(last_ticket)),
        "issued_at": int(time.time() if issued_at is None else issued_at),
    }
    if priority_prefix is not None:
        payload["priority_prefix"] = priority_prefix
    return encode_continuation_cursor(payload)


def _decode_trade_query_cursor(
    cursor: str,
    request: Any,
    *,
    snapshot: str,
) -> Dict[str, Any]:
    payload = decode_continuation_cursor(
        cursor,
        invalid_message="cursor is not a valid trade-query continuation token",
        unsupported_version_message="cursor uses an unsupported trade-query continuation version",
        expected_versions=1,
    )
    if payload.get("scope") != _trade_query_cursor_scope(request, snapshot=snapshot):
        raise ValueError("cursor does not match the requested filters")
    try:
        issued_at, last_milliseconds, last_ticket = _trade_cursor_key(
            payload["issued_at"], payload["last_milliseconds"], payload["last_ticket"],
        )
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("cursor contains invalid trade-query continuation state") from exc
    check_cursor_issued_at(
        issued_at,
        max_age_seconds=_TRADE_QUERY_CURSOR_MAX_AGE_SECONDS,
        expired_message=(
            "trade-query cursor expired; start a new query to create a fresh snapshot"
        ),
    )
    return {
        "last_milliseconds": last_milliseconds,
        "last_ticket": last_ticket,
        "issued_at": issued_at,
        "priority_prefix": payload.get("priority_prefix"),
    }


def _trade_query_row_key(time_value: Any, ticket_value: Any) -> Tuple[float, int]:
    try:
        milliseconds = float(time_value) * 1000.0
    except (TypeError, ValueError, OverflowError):
        milliseconds = -1.0
    # Undated rows sort behind dated ones and still need a finite cursor key.
    if not math.isfinite(milliseconds) or milliseconds <= 0:
        milliseconds = -1.0
    ticket = validation._safe_int_ticket(ticket_value) or 0
    return milliseconds, ticket


def _pick_trade_series(df: Any, pd_module: Any, *names: str):
    out = None
    for name in names:
        if name in df.columns:
            out = df[name] if out is None else out.where(out.notna(), df[name])
    if out is None:
        return pd_module.Series([None] * len(df), index=df.index)
    return out


def _filter_trade_query_scope(df: Any, request: Any) -> Any:
    # An adapter can return the full book even on a scoped read. Apply both
    # selectors locally, including when ticket took precedence at the gateway.
    if request.ticket is not None:
        if "ticket" not in df.columns:
            return df.iloc[0:0]
        df = df.loc[df["ticket"].map(lambda value: validation._safe_int_ticket(value) == request.ticket)]
    if request.symbol is not None:
        if "symbol" not in df.columns:
            return df.iloc[0:0]
        df = df.loc[df["symbol"].astype(str).str.upper() == request.symbol.upper()]
    return df


def _filter_trade_query_magic(df: Any, request: Any) -> Any:
    magic = getattr(request, "magic", None)
    if magic is None:
        return df
    magic_value = validation._safe_int_magic(magic)
    if magic_value is None or "magic" not in df.columns:
        return df.iloc[0:0].copy()
    mask = df["magic"].map(lambda value: validation._safe_int_magic(value) == magic_value)
    return df.loc[mask].copy()


def _observed_money(df: Any, field: str, pd_module: Any) -> Any:
    return pd_module.Series(
        [None if isinstance(value, bool) else coerce_finite_float(value)
         for value in _pick_trade_series(df, pd_module, field)],
        index=df.index, dtype=object,
    )


def _net_profit(df: Any, pd_module: Any) -> Any:
    """Profit and swap of each position together, as trade_close counts them."""
    return pd_module.Series([open_result(row) for row in df.itertuples()], index=df.index, dtype=object)


def _filter_trade_query_profit(df: Any, request: Any, pd_module: Any) -> Any:
    profit_only = bool(getattr(request, "profit_only", False))
    loss_only = bool(getattr(request, "loss_only", False))
    if not profit_only and not loss_only:
        return df
    result = _net_profit(df, pd_module)
    if profit_only:
        return df.loc[result > 0.0].copy()
    return df.loc[result < 0.0].copy()


def _filter_trade_query_side_and_type(df: Any, request: Any) -> Any:
    type_field = "order_type" if "order_type" in df.columns else "type"
    if type_field not in df.columns and "side" not in df.columns:
        return df
    out = df
    side = str(getattr(request, "side", "") or "").strip().upper()
    order_type = str(getattr(request, "order_type", "") or "").strip().upper()
    if side in {"BUY", "SELL"}:
        if "side" in out.columns:
            side_text = out["side"].astype(str).str.upper()
            out = out.loc[side_text.eq(side)].copy()
        else:
            type_text = out[type_field].astype(str).str.upper()
            out = out.loc[
                type_text.eq(side) | type_text.str.startswith(f"{side}_")
            ].copy()
    if order_type:
        type_text = out[type_field].astype(str).str.upper()
        out = out.loc[type_text.eq(order_type)].copy()
    return out


def _trade_query_empty_filter_message(request: Any) -> Optional[str]:
    if bool(getattr(request, "profit_only", False)):
        return "No rows matched profit_only=true"
    if bool(getattr(request, "loss_only", False)):
        return "No rows matched loss_only=true"
    magic = getattr(request, "magic", None)
    if magic is not None:
        return f"No rows matched magic={magic}"
    side = getattr(request, "side", None)
    if side not in (None, ""):
        return f"No rows matched side={side}"
    order_type = getattr(request, "order_type", None)
    if order_type not in (None, ""):
        return f"No rows matched order_type={order_type}"
    return None


def _fetch_trade_query_rows(
    request: Any,
    *,
    gateway: Any,
    snapshot: str,
    fetch_rows: Any,
    no_ticket_message: Any,
    no_symbol_message: Any,
    no_rows_message: str,
) -> tuple[Optional[Any], Optional[List[Dict[str, Any]]]]:
    if request.ticket is not None:
        ticket_int = int(request.ticket)
        rows = fetch_rows(ticket=ticket_int)
        if rows is None:
            return None, [
                validation.snapshot_unavailable_error(
                    gateway,
                    snapshot=snapshot,
                    context="read trading state",
                )
            ]
        if len(rows) == 0:
            return None, [{"message": no_ticket_message(request.ticket)}]
    elif request.symbol is not None:
        rows = fetch_rows(symbol=request.symbol)
        if not rows:
            _info, symbol_error = validation._lookup_trading_symbol(gateway, request.symbol)
            if symbol_error:
                return None, [symbol_error]
        if rows is None:
            return None, [
                validation.snapshot_unavailable_error(
                    gateway,
                    snapshot=snapshot,
                    context="read trading state",
                )
            ]
        if len(rows) == 0:
            return None, [{"message": no_symbol_message(request.symbol)}]
    else:
        rows = fetch_rows()
        if rows is None:
            return None, [
                validation.snapshot_unavailable_error(
                    gateway,
                    snapshot=snapshot,
                    context="read trading state",
                )
            ]
        if len(rows) == 0:
            return None, [{"message": no_rows_message}]
    return rows, None


def _build_trade_time_columns(
    df: Any,
    *,
    time_source_fields: tuple[str, ...],
    pd_module: Any,
    mt5_epoch_to_utc: Any,
    fmt_time: Any,
) -> tuple[Any, Any]:
    return _epoch_series_to_utc_and_text(
        _trade_event_seconds(df, *time_source_fields, pd_module=pd_module),
        pd_module=pd_module,
        mt5_epoch_to_utc=mt5_epoch_to_utc,
        fmt_time=fmt_time,
    )


def _append_trade_comment_metadata(
    out_df: Any,
    *,
    comment_series: Any,
    comment_row_metadata: Any,
) -> None:
    comment_lengths: List[Any] = []
    comment_limits: List[Any] = []
    comment_truncation: List[Any] = []
    for comment_value in comment_series.reindex(out_df.index).tolist():
        metadata = comment_row_metadata(comment_value)
        if not isinstance(metadata, dict):
            metadata = {}
        comment_lengths.append(metadata.get("comment_visible_length"))
        comment_limits.append(metadata.get("comment_max_length"))
        comment_truncation.append(metadata.get("comment_may_be_truncated"))
    out_df["comment_visible_length"] = comment_lengths
    out_df["comment_max_length"] = comment_limits
    out_df["comment_may_be_truncated"] = comment_truncation


def _priority_prefix(frame: Any, length: int) -> str:
    # P&L and notionals move between reads. Only membership on the already
    # delivered side of the boundary matters, not the order within that set.
    tickets = sorted(int(ticket) for ticket in frame["ticket"].iloc[:length])
    data = b"".join(ticket.to_bytes(8, "big") for ticket in tickets)
    return hashlib.blake2b(data, digest_size=16).hexdigest()


def _priority_changed_error() -> Dict[str, Any]:
    return build_error_payload(
        "The open-position priority boundary changed between pages.",
        code="trade_query_priority_changed", operation="trade_get_open",
        remediation="Repeat trade_get_open without cursor to refresh the priority order.",
    )


def _trade_query_tail(
    frame: Any, time_utc: Any, state: Dict[str, Any], *, preserve_order: bool,
) -> Any:
    last_key = state["last_milliseconds"], state["last_ticket"]
    if preserve_order:
        for pos, ticket in enumerate(frame["ticket"]):
            if validation._safe_int_ticket(ticket) == last_key[1]:
                prefix = state.get("priority_prefix")
                if prefix is not None and prefix != _priority_prefix(frame, pos + 1):
                    return None
                return frame.iloc[pos + 1:]
        return None
    return frame.loc[[
        idx for idx in frame.index
        if _trade_query_row_key(time_utc.at[idx], frame.at[idx, "ticket"]) < last_key
    ]]


def _apply_trade_query_limit(
    out_df: Any,
    *,
    time_utc: Any,
    limit: Any,
    normalize_limit: Any,
    preserve_order: bool = False,
) -> Any:
    limit_value = normalize_limit(limit)
    if not limit_value or len(out_df) <= limit_value:
        return out_df
    if preserve_order:
        return out_df.head(limit_value).copy()
    sorted_index = sorted(
        out_df.index,
        key=lambda idx: _trade_query_row_key(time_utc.at[idx], out_df.at[idx, "ticket"]),
    )
    return out_df.loc[sorted_index[-limit_value:]].copy()


def _doubtful_times(df: Any) -> Dict[str, Any]:
    """Pass on the mark of rows whose time may be an hour off, because the broker changed its clock."""
    return {"time_ambiguous": df["time_ambiguous"].eq(True)} if "time_ambiguous" in df.columns else {}


def _build_trade_get_open_output(
    *,
    df: Any,
    gateway: Any,
    request: Any,
    time_txt: Any,
    pd_module: Any,
    timezone_label: str = "UTC",
    **_kwargs: Any,
) -> Any:
    open_df = df.drop(
        columns=[
            col
            for col in ("time_msc", "time_update", "time_update_msc")
            if col in df.columns
        ]
    ).copy()
    open_df["side"] = _query_trade_types(
        _pick_trade_series(open_df, pd_module, "type", "side"), gateway, pd_module, pending=False,
    )
    identity = {}
    if "identifier" in open_df or "position_id" in open_df:
        identifiers = _pick_trade_series(open_df, pd_module, "identifier", "position_id")
        identity["position_identifier"] = pd_module.Series(
            [validation._safe_int_ticket(value) for value in identifiers],
            index=open_df.index, dtype=object,
        )
    return pd_module.DataFrame(
        {
            "symbol": _pick_trade_series(open_df, pd_module, "symbol"),
            "ticket": _pick_trade_series(open_df, pd_module, "ticket"),
            **identity,
            "time": time_txt,
            **_doubtful_times(df),
            "side": _pick_trade_series(open_df, pd_module, "side"),
            "volume": _pick_trade_series(open_df, pd_module, "volume"),
            "entry_price": _pick_trade_series(open_df, pd_module, "price_open"),
            "sl": _pick_trade_series(open_df, pd_module, "sl"),
            "tp": _pick_trade_series(open_df, pd_module, "tp"),
            "price_current": _pick_trade_series(open_df, pd_module, "price_current"),
            "swap": _observed_money(open_df, "swap", pd_module),
            "profit": _observed_money(open_df, "profit", pd_module),
            "net_profit": _net_profit(open_df, pd_module),
            "comment": _pick_trade_series(open_df, pd_module, "comment"),
            "magic": _pick_trade_series(open_df, pd_module, "magic"),
            "timezone": timezone_label,
        }
    )


def _build_trade_get_pending_output(
    *,
    df: Any,
    gateway: Any,
    request: Any,
    time_txt: Any,
    pd_module: Any,
    fmt_time: Any,
    mt5_epoch_to_utc: Any,
    timezone_label: str = "UTC",
    **_kwargs: Any,
) -> Any:
    pending_df = df.copy()
    gtc = validation._safe_int_attr(gateway, "ORDER_TIME_GTC", 0)
    day = validation._safe_int_attr(gateway, "ORDER_TIME_DAY", 1)

    def expiration_text(raw: Any, mode: Any) -> Optional[str]:
        try:
            epoch = exact_integer(raw)
            if epoch == 0:
                # Legacy snapshots omit type_time. A day order may also have
                # a zero expiration, but expires at the end of the session.
                code = mt5_enum_code(mode)
                label = validation._canonical_enum_token(mode).removeprefix("ORDER_TIME_") if isinstance(mode, str) else ""
                if mode is None or code == gtc or label == "GTC":
                    return "GTC"
                return "DAY" if code == day or label == "DAY" else None
            if 0 < epoch < 253402300800:
                utc = float(mt5_epoch_to_utc(float(epoch)))
                if 0 < utc < 253402300800:
                    return fmt_time(utc)
        except (ValueError, TypeError, OverflowError, OSError):
            pass
        return None

    expiration = [
        expiration_text(raw, mode)
        for raw, mode in zip(
            _pick_trade_series(pending_df, pd_module, "time_expiration"),
            _pick_trade_series(pending_df, pd_module, "type_time"),
        )
    ]

    pending_df = pending_df.drop(
        columns=[
            col
            for col in (
                "time_setup",
                "time_setup_msc",
                "time_done",
                "time_done_msc",
                "time_expiration",
                "time_msc",
            )
            if col in pending_df.columns
        ]
    ).copy()
    pending_df["order_type"] = _query_trade_types(
        _pick_trade_series(pending_df, pd_module, "type", "order_type"), gateway, pd_module, pending=True,
    )
    pending_df["side"] = _text_column(
        (trade_direction(value, orders=True) for value in pending_df["order_type"]), pending_df.index, pd_module,
    )
    return pd_module.DataFrame(
        {
            "symbol": _pick_trade_series(pending_df, pd_module, "symbol"),
            "ticket": _pick_trade_series(pending_df, pd_module, "ticket"),
            "time": time_txt,
            **_doubtful_times(df),
            "expiration": _text_column(expiration, pending_df.index, pd_module),
            "side": _pick_trade_series(pending_df, pd_module, "side"),
            "order_type": _pick_trade_series(pending_df, pd_module, "order_type"),
            "volume": _pick_trade_series(
                pending_df,
                pd_module,
                "volume",
                "volume_current",
                "volume_initial",
            ),
            "trigger_price": _pick_trade_series(pending_df, pd_module, "price_open"),
            "stop_limit_price": _pick_trade_series(
                pending_df,
                pd_module,
                "price_stoplimit",
            ),
            "sl": _pick_trade_series(pending_df, pd_module, "sl"),
            "tp": _pick_trade_series(pending_df, pd_module, "tp"),
            "price_current": _pick_trade_series(pending_df, pd_module, "price_current"),
            "comment": _pick_trade_series(pending_df, pd_module, "comment"),
            "magic": _pick_trade_series(pending_df, pd_module, "magic"),
            "timezone": timezone_label,
        }
    )


def _run_trade_query_impl(
    *,
    request: Any,
    gateway: Any,
    use_client_tz: Any,
    format_time_minimal: Any,
    format_time_minimal_local: Any,
    mt5_epoch_to_utc: Any,
    normalize_limit: Any,
    comment_row_metadata: Any,
    pd_module: Any,
    snapshot: str,
    fetch_rows: Any,
    no_ticket_message: Any,
    no_symbol_message: Any,
    no_rows_message: str,
    time_source_fields: tuple[str, ...],
    build_output: Any,
) -> Any:
    try:
        gateway.ensure_connection()
    except MT5ConnectionError as exc:
        return [
            build_error_payload(
                str(exc),
                code="mt5_connection_error",
                operation="trade_query",
            )
        ]

    try:
        cursor_state: Optional[Dict[str, Any]] = None
        if getattr(request, "cursor", None):
            try:
                cursor_state = _decode_trade_query_cursor(
                    str(request.cursor),
                    request,
                    snapshot=snapshot,
                )
            except TimeoutError as exc:
                return {
                    "error": str(exc),
                    "error_code": "trade_query_cursor_expired",
                    "remediation": (
                        "Repeat the original trade_get_open/trade_get_pending "
                        "query without cursor."
                    ),
                }
            except ValueError as exc:
                return {
                    "error": str(exc),
                    "error_code": "trade_query_invalid_cursor",
                    "remediation": (
                        "Use pagination.next_cursor from the preceding page "
                        "with unchanged filters."
                    ),
                }
        use_client_tz_value = bool(use_client_tz())
        fmt_time = format_time_minimal_local if use_client_tz_value else format_time_minimal
        timezone_label = "client_local" if use_client_tz_value else "UTC"
        rows, empty_response = _fetch_trade_query_rows(
            request,
            gateway=gateway,
            snapshot=snapshot,
            fetch_rows=fetch_rows,
            no_ticket_message=no_ticket_message,
            no_symbol_message=no_symbol_message,
            no_rows_message=no_rows_message,
        )
        priority = getattr(request, "close_priority", None)
        continuing_priority = cursor_state is not None and bool(priority)
        if empty_response is not None:
            if continuing_priority and "message" in empty_response[0]:
                return _priority_changed_error()
            return empty_response

        if bool(getattr(request, "profit_only", False)) and bool(
            getattr(request, "loss_only", False)
        ):
            return [
                build_error_payload(
                    "profit_only and loss_only cannot both be true.",
                    code="trade_query_error",
                    operation="trade_query",
                )
            ]

        df = _trade_rows_to_dataframe(rows, pd_module=pd_module)
        df = _filter_trade_query_scope(df, request)
        if df.empty:
            if continuing_priority:
                return _priority_changed_error()
            return [{"message": no_ticket_message(request.ticket) if request.ticket else no_symbol_message(request.symbol)}]
        df = _filter_trade_query_magic(df, request)
        df = _filter_trade_query_profit(df, request, pd_module)
        if df.empty:
            return _priority_changed_error() if continuing_priority else [{"message": _trade_query_empty_filter_message(request)}]
        time_utc, time_txt = _build_trade_time_columns(
            df,
            time_source_fields=time_source_fields,
            pd_module=pd_module,
            mt5_epoch_to_utc=mt5_epoch_to_utc,
            fmt_time=fmt_time,
        )
        comment_series = _pick_trade_series(df, pd_module, "comment")
        out_df = build_output(
            df=df,
            gateway=gateway,
            request=request,
            time_txt=time_txt,
            pd_module=pd_module,
            fmt_time=fmt_time,
            mt5_epoch_to_utc=mt5_epoch_to_utc,
            timezone_label=timezone_label,
        )
        out_df = _filter_trade_query_side_and_type(out_df, request)
        if out_df.empty:
            return _priority_changed_error() if continuing_priority else [{"message": _trade_query_empty_filter_message(request)}]
        if priority:
            ordered = _sort_close_positions(list(out_df.itertuples()), priority, gateway)
            out_df = out_df.loc[[row.Index for row in ordered]]
        detail = str(getattr(request, "detail", "compact") or "compact").strip().lower()
        if detail == "full":
            _append_trade_comment_metadata(
                out_df,
                comment_series=comment_series,
                comment_row_metadata=comment_row_metadata,
            )
        total_count = len(out_df)
        limit_value = normalize_limit(request.limit)
        if limit_value is not None:
            limit_value = min(int(limit_value), _TRADE_QUERY_MAX_LIMIT)
        if cursor_state is not None or (limit_value and total_count > limit_value):
            if error := _trade_page_identity_error(out_df, operation="trade_query"):
                return error
        preserve_order = bool(priority)
        ranked = out_df
        if cursor_state is not None:
            out_df = _trade_query_tail(out_df, time_utc, cursor_state, preserve_order=preserve_order)
            if out_df is None:
                return _priority_changed_error()
        remaining_count = len(out_df)
        out_df = _apply_trade_query_limit(
            out_df,
            time_utc=time_utc,
            limit=limit_value,
            normalize_limit=normalize_limit,
            preserve_order=preserve_order,
        )
        records = out_df.to_dict(orient="records")
        has_more = bool(limit_value and remaining_count > len(records))
        if (
            cursor_state is not None
            or (limit_value and total_count > len(records))
            or has_more
        ):
            pagination: Dict[str, Any] = {
                "items": records,
                "total_count": int(total_count),
                "offset": int(total_count - remaining_count),
                "limit": int(limit_value) if limit_value else None,
                "has_more": has_more,
            }
            if has_more and records:
                pagination["truncated"] = True
                pagination["more_available"] = int(remaining_count - len(records))
                boundary = records[-1] if preserve_order else records[0]
                issued_at = (
                    int(cursor_state["issued_at"])
                    if cursor_state is not None
                    else int(time.time())
                )
                boundary_time = time_utc.at[out_df.index[-1 if preserve_order else 0]]
                last_ms, last_ticket = _trade_query_row_key(
                    boundary_time,
                    boundary.get("ticket"),
                )
                pagination["next_cursor"] = _encode_trade_query_cursor(
                    request,
                    snapshot=snapshot,
                    last_milliseconds=last_ms,
                    last_ticket=last_ticket,
                    issued_at=issued_at,
                    priority_prefix=(
                        _priority_prefix(ranked, total_count - remaining_count + len(records))
                        if preserve_order else None
                    ),
                )
                pagination["cursor_expires_at"] = _format_datetime_second_explicit(
                    datetime.fromtimestamp(
                        issued_at + _TRADE_QUERY_CURSOR_MAX_AGE_SECONDS,
                        tz=timezone.utc,
                    )
                )
            return pagination
        return records
    except Exception as exc:
        return [
            build_error_payload(
                str(exc),
                code="trade_query_error",
                operation="trade_query",
            )
        ]


def _run_trade_get_open_impl(
    *,
    request: TradeGetOpenRequest,
    gateway: Any,
    use_client_tz: Any,
    format_time_minimal: Any,
    format_time_minimal_local: Any,
    mt5_epoch_to_utc: Any,
    normalize_limit: Any,
    comment_row_metadata: Any,
    pd_module: Any,
) -> Any:
    return _run_trade_query_impl(
        request=request,
        gateway=gateway,
        use_client_tz=use_client_tz,
        format_time_minimal=format_time_minimal,
        format_time_minimal_local=format_time_minimal_local,
        mt5_epoch_to_utc=mt5_epoch_to_utc,
        normalize_limit=normalize_limit,
        comment_row_metadata=comment_row_metadata,
        pd_module=pd_module,
        snapshot="positions",
        fetch_rows=gateway.positions_get,
        no_ticket_message=lambda ticket: f"No position found with ID {ticket}",
        no_symbol_message=lambda symbol: f"No open positions for {symbol}",
        no_rows_message="No open positions",
        time_source_fields=("time_update", "time"),
        build_output=_build_trade_get_open_output,
    )


def _run_trade_get_pending_impl(
    *,
    request: TradeGetPendingRequest,
    gateway: Any,
    use_client_tz: Any,
    format_time_minimal: Any,
    format_time_minimal_local: Any,
    mt5_epoch_to_utc: Any,
    normalize_limit: Any,
    comment_row_metadata: Any,
    pd_module: Any,
) -> Any:
    return _run_trade_query_impl(
        request=request,
        gateway=gateway,
        use_client_tz=use_client_tz,
        format_time_minimal=format_time_minimal,
        format_time_minimal_local=format_time_minimal_local,
        mt5_epoch_to_utc=mt5_epoch_to_utc,
        normalize_limit=normalize_limit,
        comment_row_metadata=comment_row_metadata,
        pd_module=pd_module,
        snapshot="orders",
        fetch_rows=gateway.orders_get,
        no_ticket_message=lambda ticket: f"No pending order found with ID {ticket}",
        no_symbol_message=lambda symbol: f"No pending orders for {symbol}",
        no_rows_message="No pending orders",
        time_source_fields=("time_setup", "time"),
        build_output=_build_trade_get_pending_output,
    )
