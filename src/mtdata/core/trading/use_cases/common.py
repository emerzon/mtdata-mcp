"""Shared trade-use-case helpers for correlation, idempotency, and payloads."""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, Iterable, List, Optional

from mtdata.bootstrap.settings import trade_guardrails_config
from mtdata.core.trading import validation
from mtdata.shared.error_envelope import build_error_payload, normalize_error_payload
from mtdata.utils.coercion import exact_integer, round_finite
from mtdata.utils.journal_costs import normalize_deal_money
from mtdata.utils.mt5 import ORDER_NOT_SENT

logger = logging.getLogger("mtdata.core.trading.use_cases")


def _invalid_pending_expiration_payload(
    exc: Exception,
    *,
    dry_run: bool,
) -> Dict[str, Any]:
    error_code = str(
        getattr(exc, "error_code", "invalid_pending_expiration")
    )
    payload: Dict[str, Any] = {
        "success": False,
        "error": str(exc),
        "error_code": error_code,
    }
    context = getattr(exc, "context", None)
    if isinstance(context, dict):
        payload["expiration_context"] = dict(context)
    if dry_run:
        payload.update(
            {
                "dry_run": True,
                "no_action": True,
                "would_send_order": False,
                "preview_ok": False,
                "validation_passed": False,
                "blockers": [error_code],
                "validation": {
                    "local_requirements_passed": False,
                    "live_submission_eligible": False,
                    "blockers": [error_code],
                    "broker_validation_performed": False,
                },
            }
        )
    return payload


def _linearized_account_currency_notional(
    *,
    volume: float,
    price: float,
    symbol_info: Any,
) -> Optional[float]:
    """Approximate account-currency exposure from broker tick economics."""
    tick_size = validation._safe_float_attr(symbol_info, "trade_tick_size", 0.0)
    tick_values = [
        validation._safe_float_attr(symbol_info, "trade_tick_value", 0.0),
        validation._safe_float_attr(symbol_info, "trade_tick_value_profit", 0.0),
        validation._safe_float_attr(symbol_info, "trade_tick_value_loss", 0.0),
    ]
    tick_value = next(
        (value for value in tick_values if math.isfinite(value) and value > 0.0),
        0.0,
    )
    if (
        not math.isfinite(volume)
        or not math.isfinite(price)
        or not math.isfinite(tick_size)
        or volume < 0.0
        or price <= 0.0
        or tick_size <= 0.0
        or tick_value <= 0.0
    ):
        return None
    exposure = float(volume) * float(price) * tick_value / tick_size
    return exposure if math.isfinite(exposure) else None


def _sort_close_positions(
    positions: List[Any], priority: Optional[str], mt5: Any = None,
) -> List[Any]:
    """Apply the same stable close priority to broker rows and query pages."""
    if priority in {"loss_first", "profit_first"}:
        def profit_rank(pos: Any) -> float:
            profit = validation._safe_float_attr(pos, "profit", None)
            if profit is None:
                return math.inf
            return profit if priority == "loss_first" else -profit

        return sorted(positions, key=profit_rank)
    if priority != "largest_first":
        return list(positions)

    economics: Dict[str, Any] = {}

    def size_rank(pos: Any) -> tuple[float, float]:
        symbol = str(getattr(pos, "symbol", "") or "").strip()
        if symbol and symbol not in economics and mt5 is not None:
            try:
                economics[symbol] = mt5.symbol_info(symbol)
            except Exception:
                economics[symbol] = None
        volume = validation._safe_float_attr(pos, "volume")
        notional = _linearized_account_currency_notional(
            volume=volume,
            price=validation._safe_float_attr(pos, "price_current"),
            symbol_info=economics.get(symbol),
        )
        return notional or 0., max(0., volume)

    return sorted(positions, key=size_rank, reverse=True)


def _human_join(items: List[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def _round_optional_number(value: Any, digits: int) -> Optional[float]:
    return round_finite(value, digits, on_invalid="none")


def _add_warning(result: Dict[str, Any], code: str, message: str) -> None:
    """Add a warning to which a program has to react, unless the result has one with this code."""
    warnings = result.get("warnings") or []
    warnings = [warnings] if isinstance(warnings, str) else list(warnings)
    if not any(isinstance(item, dict) and item.get("code") == code for item in warnings):
        warnings.append({"code": code, "message": message})
    result["warnings"] = warnings


def _trade_row_to_dict(row: Any) -> Dict[str, Any]:
    if isinstance(row, dict):
        return dict(row)
    if hasattr(row, "_asdict"):
        return dict(row._asdict())
    try:
        return dict(vars(row))
    except TypeError as exc:
        raise TypeError(f"Unsupported trade row type: {type(row).__name__}") from exc


def _text_column(values: Iterable[Optional[str]], index: Any, pd_module: Any) -> Any:
    """Keep None in a column of texts. By itself, pandas 3 turns it into NaN, which is not None and counts as true."""
    return pd_module.Series(list(values), index=index, dtype=object)


def _trade_rows_to_dataframe(rows: Any, *, pd_module: Any, deals: bool = False) -> Any:
    row_dicts = [_trade_row_to_dict(row) for row in list(rows)]
    if not row_dicts:
        return pd_module.DataFrame()
    if deals:
        for row in row_dicts:
            normalize_deal_money(row)
    frame = pd_module.DataFrame.from_records(row_dicts)
    # A missing identifier makes pandas infer float64, merging distinct uint64
    # tickets above 2**53. Build identifier columns directly from broker values.
    # Keep absent order validity distinct from an explicitly invalid mode.
    # Texts keep their None as well.
    exact = {"ticket", "identifier", "position_id", "position_by_id", "order", "magic", "type_time"}
    for key, dtype in frame.dtypes.items():
        if key in exact or isinstance(dtype, pd_module.StringDtype):
            frame[key] = pd_module.Series([row.get(key) for row in row_dicts], dtype=object)
    return frame


def _has_submission_evidence(result: Any) -> bool:
    """Look through bulk close legs even when no child reported completion."""
    if not isinstance(result, dict) or result.get("dry_run") or result.get("no_action"):
        return False
    if (
        result.get("order_sent") is True
        or result.get("ambiguous") is True
        or result.get("error_code") == "order_send_ambiguous"
        or result.get("execution_status") in ("queued", "partial", "complete")
        or result.get("retcode") not in (None, ORDER_NOT_SENT)
    ):
        return True
    rows = result.get("results")
    if isinstance(rows, list) and any(_has_submission_evidence(row) for row in rows):
        return True
    return any(
        _has_submission_evidence(result.get(key))
        for key in ("closed_positions", "cancelled_pending_orders")
    )


def _attach_trade_attempt_markers(
    result: Dict[str, Any],
    *,
    dry_run: bool,
) -> Dict[str, Any]:
    if not isinstance(result, dict):
        return result
    out = dict(result)
    out["dry_run"] = bool(dry_run)
    if dry_run:
        out.setdefault("would_send_order", False)
        out.setdefault("order_sent", False)
        if out.get("success") is False or out.get("error"):
            out.setdefault("preview_ok", False)
        return out
    if out.get("order_sent") is None:
        if _has_submission_evidence(out):
            sent = True
        elif out.get("no_action") is True or out.get("success") is False or out.get("error"):
            sent = False
        else:
            sent = out.get("success") is True or any(
                out.get(key) is not None
                for key in ("deal", "order", "position_ticket")
            )
        out["order_sent"] = bool(sent)
    out.setdefault("would_send_order", bool(out.get("order_sent")))
    ticket = out.get("position_ticket") or out.get("pending_order_ticket")
    if ticket is None and out.get("order_status") == "working":
        ticket = out.get("order")
    if ticket and out.get("ticket") is None:
        # The name under which trade_modify and trade_close take it, and trade_get_open shows it.
        first = {key: out[key] for key in ("success", "error", "error_code") if key in out}
        out = {**first, "ticket": ticket, **out}
    return out


def _standardize_trade_operation_payload(
    result: Dict[str, Any],
    *,
    operation: str,
    default_error_code: str,
    request_id: Optional[str] = None,
    dry_run: Optional[bool] = None,
) -> Dict[str, Any]:
    if not isinstance(result, dict):
        return result
    if str(result.get("error") or "").strip():
        out = normalize_error_payload(
            result,
            default_code=default_error_code,
            request_id=request_id,
            operation=operation,
        )
        if dry_run is not None:
            return _attach_trade_attempt_markers(out, dry_run=dry_run)
        return out
    out = dict(result)
    out.setdefault("success", True)
    if dry_run is not None:
        return _attach_trade_attempt_markers(out, dry_run=dry_run)
    return out


def _attach_live_guardrail_status(
    result: Dict[str, Any],
    *,
    dry_run: bool,
) -> Dict[str, Any]:
    """Make the configured safety state explicit on submitted trade outcomes."""
    if dry_run or not isinstance(result, dict) or result.get("order_accepted") is False:
        return result
    if not (
        result.get("order_sent") is True
        or result.get("ambiguous") is True
        or result.get("error_code") == "order_send_ambiguous"
    ):
        return result
    out = dict(result)
    enabled = bool(trade_guardrails_config.is_enabled())
    out["guardrails_enabled"] = enabled
    if enabled:
        return out
    _add_warning(
        out,
        "guardrails_not_configured",
        "Live trade submitted without configured trade guardrails. Set "
        "MTDATA_TRADE_GUARDRAILS_ENABLED=1 and configure symbol, volume, or "
        "risk limits to enable pre-trade protection.",
    )
    return out


def _attach_trade_correlation(
    result: Dict[str, Any],
    *,
    correlation_id: Optional[str],
) -> Dict[str, Any]:
    """Attach the invocation ID and link an idempotent replay to its source."""
    correlation_value = str(correlation_id or "").strip()
    if not correlation_value or not isinstance(result, dict):
        return result
    out = dict(result)
    broker_request_id = out.get("mt5_request_id")
    legacy_request_id = out.get("request_id")
    if (
        broker_request_id is None
        and isinstance(legacy_request_id, int)
        and not isinstance(legacy_request_id, bool)
    ):
        out["mt5_request_id"] = legacy_request_id
    out["request_id"] = correlation_value
    out["correlation_id"] = correlation_value
    original_outcome = out.get("original_outcome")
    if isinstance(original_outcome, dict):
        original_correlation_id = str(
            original_outcome.get("correlation_id") or ""
        ).strip()
        if original_correlation_id:
            out["original_correlation_id"] = original_correlation_id
    return out


def _log_trade_correlation(
    *,
    operation: str,
    result: Dict[str, Any],
) -> None:
    """Log bounded identifiers that join an invocation to its MT5 result."""
    correlation_id = str(result.get("correlation_id") or "").strip()
    if not correlation_id:
        return
    fields = [f"correlation_id={correlation_id}"]
    original_correlation_id = str(
        result.get("original_correlation_id") or ""
    ).strip()
    if original_correlation_id:
        fields.append(f"original_correlation_id={original_correlation_id}")

    original_outcome = result.get("original_outcome")
    identifier_source = (
        original_outcome if isinstance(original_outcome, dict) else result
    )
    mt5_request_id = identifier_source.get("mt5_request_id")
    if isinstance(mt5_request_id, int) and not isinstance(mt5_request_id, bool):
        fields.append(f"mt5_request_id={mt5_request_id}")
    for key in ("order", "deal", "position_ticket", "ticket"):
        value = identifier_source.get(key)
        if value not in (None, "", 0, "0"):
            fields.append(f"{key}={value}")
    idempotency_key = result.get("idempotency_key")
    if idempotency_key not in (None, ""):
        fields.append(f"idempotency_key={idempotency_key}")
    if result.get("duplicate") is True:
        fields.append("duplicate=True")
    logger.info("event=trade_result operation=%s %s", operation, " ".join(fields))


def _compact_close_preview_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Remove nested quote diagnostics from compact close previews."""
    out = dict(payload)
    rows = out.get("matched_positions")
    if isinstance(rows, list):
        compact_rows: List[Any] = []
        allowed = {
            "ticket",
            "symbol",
            "side",
            "volume",
            "profit",
            "price_open",
            "price_current",
            "sl",
            "tp",
            "magic",
        }
        for row in rows:
            if not isinstance(row, dict):
                compact_rows.append(row)
                continue
            compact = {key: row[key] for key in allowed if key in row}
            context = row.get("quote_context")
            if isinstance(context, dict):
                compact["quote_usable"] = (
                    context.get("usable_for_live_trading") is True
                )
                if context.get("usable_for_live_trading") is not True:
                    compact["quote_readiness_reason"] = (
                        "quote_source_conflict"
                        if isinstance(context.get("quote_source_conflict"), dict)
                        else context.get("freshness_reason")
                        or context.get("spread_quality")
                        or "quote_not_live_ready"
                    )
            compact_rows.append(compact)
        out["matched_positions"] = compact_rows
    closed_positions = out.get("closed_positions")
    if isinstance(closed_positions, dict):
        out["closed_positions"] = _compact_close_preview_payload(closed_positions)
    return out


def _trade_page_identity_error(frame: Any, *, operation: str) -> Optional[Dict[str, Any]]:
    """A keyset page must have one exact, distinct broker ticket per row."""
    tickets = {validation._safe_int_ticket(value) for value in frame.get("ticket", ())}
    if None not in tickets and len(tickets) == len(frame):
        return None
    return build_error_payload(
        "The broker returned missing, invalid or duplicate tickets; pagination is ambiguous.",
        code="trade_pagination_ambiguous_tickets", operation=operation,
        remediation="Refresh the broker snapshot or narrow the filters before paging again.",
    )


def _trade_cursor_key(issued: Any, milliseconds: Any, ticket: Any) -> tuple[int, float, int]:
    """Validate the shared trade key, including the undated-row sentinels."""
    issued_at = exact_integer(issued)
    last_ticket = validation._safe_int_ticket(ticket)
    if last_ticket is None or isinstance(milliseconds, bool) or not 0 < issued_at < 253402300800:
        raise ValueError("Invalid trade cursor key")
    last_ms = float(milliseconds)
    if last_ms != -1.0 and not 0 < last_ms <= 253402300800000:
        raise ValueError("Invalid trade cursor time")
    return issued_at, last_ms, last_ticket


def _trade_event_seconds(df: Any, *fields: str, pd_module: Any) -> Any:
    """Prefer each event's millisecond clock, falling back separately for each row."""
    resolved = pd_module.Series(float("nan"), index=df.index)
    for field in fields:
        for column, scale in ((f"{field}_msc", 1000.0), (field, 1.0)):
            if column in df.columns:
                seconds = pd_module.to_numeric(df[column], errors="coerce") / scale
                # UTC epoch seconds must fit in a Python datetime.
                resolved = resolved.fillna(seconds.where((seconds > 0) & (seconds < 253402300800)))
    return resolved


def _epoch_series_to_utc_and_text(
    raw_series: Any,
    *,
    pd_module: Any,
    mt5_epoch_to_utc: Any,
    fmt_time: Any,
    require_positive: bool = False,
) -> tuple[Any, Any]:
    numeric = pd_module.to_numeric(raw_series, errors="coerce")
    utc_values: List[float] = []
    text_values: List[Optional[str]] = []
    for raw_value in numeric.tolist():
        if pd_module.isna(raw_value) or not math.isfinite(raw_value):
            utc_values.append(float("nan"))
            text_values.append(None)
            continue
        epoch_value = float(raw_value)
        if require_positive and epoch_value <= 0.0:
            utc_values.append(float("nan"))
            text_values.append(None)
            continue
        utc_value = float(mt5_epoch_to_utc(epoch_value))
        utc_values.append(utc_value)
        text_values.append(fmt_time(utc_value))
    return (
        pd_module.Series(utc_values, index=numeric.index),
        _text_column(text_values, numeric.index, pd_module),
    )
