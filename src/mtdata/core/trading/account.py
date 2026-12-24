"""Trading account and history views."""

from __future__ import annotations

import logging
import math
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from mtdata.shared.error_envelope import build_error_payload
from mtdata.shared.execution_logging import run_logged_operation
from mtdata.shared.output_contract import (
    ensure_common_meta,
    normalize_output_verbosity_detail,
    resolve_output_contract,
)
from mtdata.shared.runtime_metadata import attach_mt5_source, run_mt5_logged_operation

from ...bootstrap.settings import mt5_config, trade_guardrails_config
from ...shared.schema import DetailLiteral
from ...utils.coercion import coerce_finite_float, coerce_optional_bool, round_finite
from ...utils.freshness import forex_closure_window
from ...utils.journal_costs import EntryCostPool
from ...utils.mt5 import (
    MT5ConnectionError,
    account_currency_from_gateway,
    describe_mt5_time_normalization,
    ensure_mt5_connection_or_raise,
    mt5_adapter,
)
from ...utils.mt5_enums import deal_entry_action, decode_mt5_enum_label
from ...utils.quote import positive_quote_value, tick_epoch
from ...utils.time import (
    _format_time_minimal,
    _format_time_minimal_local,
    _use_client_tz,
    format_observation_utc,
)
from ...utils.utils import (
    _normalize_limit,
    _parse_end_datetime,
    _parse_start_datetime,
)
from .._mcp_instance import mcp
from . import comments, safety, validation
from .common import account_context_id
from .gateway import create_trading_gateway
from .positions import _trade_history_deal_net_pnl, normalize_trade_history_output
from .requests import (
    TRADE_HISTORY_PAGE_LIMIT,
    TradeHistoryRequest,
    TradeJournalAnalyzeRequest,
)
from .use_cases import run_trade_history
from .use_cases.history import _DEFAULT_TRADE_HISTORY_LOOKBACK_DAYS

logger = logging.getLogger(__name__)

_TRADE_ACCOUNT_COMPACT_KEYS = (
    "success",
    "source",
    "retrieved_at",
    "timezone",
    "broker_server_tz",
    "server_time",
    "server_time_source",
    "clock_skew_seconds",
    "account_context_id",
    "server",
    "company",
    "account_type",
    "is_demo",
    "is_live",
    "trade_mode",
    "balance",
    "equity",
    "profit",
    "margin",
    "margin_free",
    "margin_level",
    "margin_level_note",
    "units",
    "currency",
    "leverage",
    "trade_allowed",
    "trade_allowed_basis",
    "broker_trade_allowed",
    "readiness_scope",
    "session_note",
    "new_exposure_allowed",
    "execution_ready",
    "execution_ready_scope",
    "symbol_sessions_evaluated",
    "now_tradable",
    "now_tradable_means",
    "execution_hard_blockers",
    "account_risk_status",
    "account_risk_reasons",
    "trade_expert",
)
_TRADE_JOURNAL_UNITS: Dict[str, str] = {
    "win_rate": "fraction",
    "win_rate_pct": "percent",
    "net_pnl": "account_currency",
    "gross_profit": "account_currency",
    "gross_loss": "account_currency",
    "expectancy": "account_currency_per_closed_deal",
    "avg_win": "account_currency_per_winning_deal",
    "avg_loss": "account_currency_per_losing_deal",
    "best_trade": "account_currency",
    "worst_trade": "account_currency",
    "exit_net_pnl": "account_currency",
    "entry_commission": "account_currency",
    "entry_fee": "account_currency",
    "entry_costs": "account_currency",
    "profit": "account_currency",
    "commission": "account_currency",
    "swap": "account_currency",
    "fee": "account_currency",
    "volume": "broker_lot",
}


def _run_trade_history_request(request: TradeHistoryRequest) -> Any:
    gateway = create_trading_gateway(
        adapter=mt5_adapter,
        ensure_connection_impl=ensure_mt5_connection_or_raise,
    )
    result = run_trade_history(
        request,
        gateway=gateway,
        use_client_tz=_use_client_tz,
        format_time_minimal=_format_time_minimal,
        format_time_minimal_local=_format_time_minimal_local,
        # The adapter normalizes both native and broker-clock history rows to UTC.
        mt5_epoch_to_utc=float,
        parse_end_datetime=_parse_end_datetime,
        parse_start_datetime=_parse_start_datetime,
        normalize_limit=_normalize_limit,
        comment_row_metadata=comments._comment_row_metadata,
        normalize_ticket_filter=validation._normalize_ticket_filter,
        normalize_minutes_back=validation._normalize_minutes_back,
        decode_mt5_enum_label=decode_mt5_enum_label,
        mt5_config=mt5_config,
    )
    out = normalize_trade_history_output(
        result,
        request=request,
        account_currency=account_currency_from_gateway(gateway),
    )
    if isinstance(out, dict) and out.get("success") is True:
        time_metadata = describe_mt5_time_normalization()
        for key in (
            "raw_time_basis",
            "time_basis",
            "time_normalization",
            "broker_server_tz",
            "broker_utc_offset_seconds",
        ):
            value = time_metadata.get(key)
            if value not in (None, "", [], {}):
                out[key] = value
        out["raw_timestamp_mode"] = time_metadata.get("timestamp_mode")
    if (
        isinstance(out, dict)
        and out.get("success") is not False
        and request.start is None
        and request.end is None
        and request.minutes_back is None
    ):
        cutoff = datetime.now(timezone.utc).timestamp() - (
            _DEFAULT_TRADE_HISTORY_LOOKBACK_DAYS * 86400
        )
        try:
            position_rows = (
                gateway.positions_get(symbol=request.symbol)
                if request.symbol
                else gateway.positions_get()
            )
            open_positions = list(position_rows or [])
        except Exception:
            open_positions = []
        older: List[Dict[str, Any]] = []
        for position in open_positions:
            opened_epoch = coerce_finite_float(getattr(position, "time", None))
            if opened_epoch is None or opened_epoch <= 0 or opened_epoch >= cutoff:
                continue
            if (
                request.position_ticket is not None
                and str(getattr(position, "ticket", ""))
                != str(request.position_ticket)
            ):
                continue
            if request.magic is not None and validation._safe_int_attr(
                position, "magic", -1
            ) != int(request.magic):
                continue
            older.append(
                {
                    "ticket": getattr(position, "ticket", None),
                    "symbol": getattr(position, "symbol", None),
                    "opened_at": _format_time_minimal(opened_epoch),
                }
            )
        if older:
            out["history_incomplete_for_open_positions"] = True
            out["open_positions_outside_history_window_count"] = len(older)
            out["open_positions_outside_history_window"] = older[:20]
            warnings_out = list(out.get("warnings") or [])
            warnings_out.append(
                f"The default {_DEFAULT_TRADE_HISTORY_LOOKBACK_DAYS}-day history window "
                "does not include the opening event for one or more current positions."
            )
            out["warnings"] = warnings_out
    return out


def _round_trade_journal_value(value: Any, *, digits: int) -> Optional[float]:
    return round_finite(value, digits, on_invalid="none")


def _is_exit_deal_row(row: Dict[str, Any]) -> bool:
    deal_effect = str(row.get("deal_effect") or "").strip().lower()
    if deal_effect in {"close", "close_by", "reverse"}:
        return True
    position_action = str(row.get("position_action") or "").strip().lower()
    if position_action.startswith(("close_", "close_by_", "reverse_")):
        return True
    entry = row.get("entry_label") if row.get("entry_label") is not None else row.get("entry")
    if entry is not None:
        return deal_entry_action(entry) in {"close", "close_by", "reverse"}
    return bool(str(row.get("exit_trigger") or "").strip())


def _trade_journal_net_pnl(row: Dict[str, Any]) -> Optional[float]:
    if row.get("profit") is None:
        return None
    # History nets the original broker amounts before rounding each field for display.
    if row.get("profit_basis") == "broker_profit_excluding_cost_components" and "net_pnl" in row:
        return coerce_finite_float(row["net_pnl"])
    return _trade_history_deal_net_pnl(row)


def _trade_journal_is_reversal(row: Dict[str, Any]) -> bool:
    deal_effect = str(row.get("deal_effect") or "").strip().lower()
    if deal_effect == "reverse":
        return True
    position_action = str(row.get("position_action") or "").strip().lower()
    if position_action.startswith("reverse_"):
        return True
    return validation._trade_history_action(row, history_kind="deals") == "reverse"


def _trade_journal_realized_side(row: Dict[str, Any]) -> str:
    position_side = str(row.get("position_side") or "").strip()
    if not _trade_journal_is_reversal(row):
        return position_side or str(row.get("type") or "").strip() or "Unknown"

    normalized_side = position_side.lower()
    if normalized_side == "long":
        return "short"
    if normalized_side == "short":
        return "long"

    fill_side = str(
        row.get("fill_side") or row.get("type") or ""
    ).strip().lower()
    if fill_side.startswith("buy"):
        return "short"
    if fill_side.startswith("sell"):
        return "long"
    return position_side or "Unknown"


def _trade_journal_position_key(row: Dict[str, Any]) -> Optional[str]:
    position = row.get("position_ticket")
    if position is None:
        position = row.get("position_id")
    ticket = validation._safe_int_ticket(position)
    return str(ticket) if ticket is not None else None


def _is_entry_deal_row(row: Dict[str, Any]) -> bool:
    deal_effect = str(row.get("deal_effect") or "").strip().lower()
    if deal_effect == "open":
        return True
    position_action = str(row.get("position_action") or "").strip().lower()
    if position_action.startswith("open_"):
        return True
    return validation._trade_history_action(row, history_kind="deals") == "open"


def _allocate_trade_journal_entry_costs(
    history_rows: List[Dict[str, Any]],
    *,
    newest_first: bool,
) -> Dict[int, tuple[float, float]]:
    """Consume every exit before applying the journal's side or ticket filter."""
    pools: Dict[str, EntryCostPool] = {}
    allocations: Dict[int, tuple[float, float]] = {}
    indexes = range(len(history_rows))
    for index in reversed(indexes) if newest_first else indexes:
        row = history_rows[index]
        if row.get("timestamp_anomaly") is True:
            continue
        position_key = _trade_journal_position_key(row)
        if position_key is None:
            continue
        pool = pools.setdefault(position_key, EntryCostPool())
        if _is_entry_deal_row(row):
            if {"commission", "fee"}.intersection(row.get("invalid_money_fields") or ()):
                pool.complete = False
                continue
            pool.add(row.get("volume"), row.get("commission"), row.get("fee"))
        elif _is_exit_deal_row(row):
            size = coerce_finite_float(row.get("volume"))
            if (_trade_journal_is_reversal(row) and pool.complete and size is not None
                    and 0 < float(pool.volume) < size and not row.get("invalid_money_fields")):
                # Charge only the closing fraction to this exit. Carry the
                # remaining costs forward to the new opposite position.
                closed = float(pool.volume)
                costs = pool.take(closed)
                pool.add(size, row.get("commission"), row.get("fee"))
                exit_costs = pool.take(closed)
                if exit_costs is not None:
                    adjusted = dict(row, volume=closed, commission=exit_costs[0], fee=exit_costs[1])
                    adjusted["net_pnl"] = _trade_history_deal_net_pnl(adjusted)
                    history_rows[index] = adjusted
            else:
                costs = pool.take(row.get("volume"))
            if costs is not None:
                allocations[index] = costs
    return allocations


def _trade_journal_cost_coverage(exit_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    covered = 0
    entry_commission_included = 0.0
    entry_fee_included = 0.0
    for row in exit_rows:
        exit_net_pnl = coerce_finite_float(row.get("net_pnl"))
        row["exit_net_pnl"] = _round_trade_journal_value(exit_net_pnl, digits=2)
        row["entry_commission"] = None
        row["entry_fee"] = None
        row["entry_costs"] = None
        row["pnl_cost_basis"] = "exit_deal_only_entry_cost_unavailable"

        costs = row.pop("_entry_costs", None)
        if costs is None or exit_net_pnl is None:
            continue
        entry_commission, entry_fee = costs
        entry_costs = entry_commission + entry_fee
        row["entry_commission"] = _round_trade_journal_value(
            entry_commission,
            digits=2,
        )
        row["entry_fee"] = _round_trade_journal_value(entry_fee, digits=2)
        row["entry_costs"] = _round_trade_journal_value(entry_costs, digits=2)
        row["net_pnl"] = _round_trade_journal_value(
            exit_net_pnl + entry_costs,
            digits=2,
        )
        row["pnl_cost_basis"] = "round_trip_allocated"
        covered += 1
        entry_commission_included += entry_commission
        entry_fee_included += entry_fee

    exit_count = len(exit_rows)
    missing = max(0, exit_count - covered)
    status = (
        "complete"
        if exit_count and not missing
        else "partial"
        if covered
        else "unavailable"
    )
    return {
        "status": status,
        "method": "position_ticket_volume_pro_rata",
        "exit_deals": int(exit_count),
        "exit_deals_with_entry_cost_coverage": int(covered),
        "exit_deals_without_entry_cost_coverage": int(missing),
        "entry_commission_included": _round_trade_journal_value(
            entry_commission_included,
            digits=2,
        ),
        "entry_fees_included": _round_trade_journal_value(
            entry_fee_included,
            digits=2,
        ),
        "entry_costs_included": _round_trade_journal_value(
            entry_commission_included + entry_fee_included,
            digits=2,
        ),
    }


def _trade_journal_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    pnls = [
        float(row["net_pnl"])
        for row in rows
        if coerce_finite_float(row.get("net_pnl")) is not None
    ]
    count = int(len(pnls))
    wins = int(sum(1 for pnl in pnls if pnl > 0.0))
    losses = int(sum(1 for pnl in pnls if pnl < 0.0))
    flats = int(sum(1 for pnl in pnls if pnl == 0.0))
    gross_profit = float(sum(pnl for pnl in pnls if pnl > 0.0))
    gross_loss = float(abs(sum(pnl for pnl in pnls if pnl < 0.0)))
    net_pnl = float(sum(pnls))
    avg_pnl = float(net_pnl / count) if count else None
    avg_win = float(gross_profit / wins) if wins else None
    avg_loss = float(gross_loss / losses) if losses else None
    profit_factor_note = None
    if losses == 0 and wins > 0:
        profit_factor = None
        profit_factor_note = "Undefined because there were no losing trades."
    else:
        profit_factor = float(gross_profit / gross_loss) if gross_loss > 0.0 else None
    win_rate = float(wins / count) if count else None
    win_rate_pct = float(win_rate * 100.0) if win_rate is not None else None
    metrics = {
        "closed_deals": count,
        "wins": wins,
        "losses": losses,
        "flats": flats,
        "win_rate": _round_trade_journal_value(win_rate, digits=4),
        "win_rate_pct": _round_trade_journal_value(win_rate_pct, digits=2),
        "net_pnl": _round_trade_journal_value(net_pnl, digits=2),
        "gross_profit": _round_trade_journal_value(gross_profit, digits=2),
        "gross_loss": _round_trade_journal_value(gross_loss, digits=2),
        "profit_factor": _round_trade_journal_value(profit_factor, digits=4),
        "expectancy": _round_trade_journal_value(avg_pnl, digits=4),
        "avg_win": _round_trade_journal_value(avg_win, digits=2),
        "avg_loss": _round_trade_journal_value(avg_loss, digits=2),
        "best_trade": _round_trade_journal_value(max(pnls), digits=2) if pnls else None,
        "worst_trade": _round_trade_journal_value(min(pnls), digits=2) if pnls else None,
    }
    if profit_factor_note:
        metrics["profit_factor_note"] = profit_factor_note
    if 0 < count < 30:
        metrics["sample_notice"] = {
            "code": "low_sample_unreliable_metrics",
            "message": (
                f"Only {count} closed deals; win rate, profit factor and expectancy "
                "are statistically unreliable below ~30 trades."
            ),
        }
    return metrics


def _attach_trade_journal_units(
    payload: Dict[str, Any],
    *,
    currency: Optional[str] = None,
) -> Dict[str, Any]:
    if currency:
        payload["currency"] = currency
    payload["units"] = dict(_TRADE_JOURNAL_UNITS)
    return payload


def _build_trade_journal_breakdown(
    rows: List[Dict[str, Any]],
    *,
    key_name: str,
    label_name: str,
    limit: int,
) -> List[Dict[str, Any]]:
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        label = str(row.get(key_name) or "").strip() or "Unspecified"
        groups.setdefault(label, []).append(row)

    output: List[Dict[str, Any]] = []
    for label, items in groups.items():
        metrics = _trade_journal_metrics(items)
        metrics[label_name] = label
        output.append(metrics)

    output.sort(
        key=lambda item: (
            -abs(float(item.get("net_pnl") or 0.0)),
            -int(item.get("closed_deals") or 0),
            str(item.get(label_name) or ""),
        )
    )
    return output[: max(1, int(limit))]


def _compact_trade_journal_breakdown(
    items: List[Dict[str, Any]],
    *,
    label_name: str,
) -> List[Dict[str, Any]]:
    compact_keys = ("closed_deals", "win_rate", "win_rate_pct", "net_pnl", "expectancy")
    output: List[Dict[str, Any]] = []
    for item in items:
        compact_item = {label_name: item.get(label_name)}
        compact_item.update({key: item.get(key) for key in compact_keys})
        output.append(compact_item)
    return output


def _trade_journal_breakdowns(
    rows: List[Dict[str, Any]],
    *,
    limit: int,
    detail: str,
) -> Dict[str, List[Dict[str, Any]]]:
    if detail == "compact":
        return {}

    by_symbol = _build_trade_journal_breakdown(
        rows,
        key_name="symbol",
        label_name="symbol",
        limit=limit,
    )
    if detail in {"standard", "summary"}:
        breakdowns = {
            "by_symbol": _compact_trade_journal_breakdown(
                by_symbol,
                label_name="symbol",
            )
        }
        if detail == "summary":
            by_side = _build_trade_journal_breakdown(
                rows,
                key_name="side",
                label_name="side",
                limit=limit,
            )
            breakdowns["by_side"] = _compact_trade_journal_breakdown(
                by_side,
                label_name="side",
            )
        return breakdowns

    return {
        "by_symbol": by_symbol,
        "by_side": _build_trade_journal_breakdown(
            rows,
            key_name="side",
            label_name="side",
            limit=limit,
        ),
        "by_exit_trigger": _build_trade_journal_breakdown(
            rows,
            key_name="exit_trigger",
            label_name="exit_trigger",
            limit=limit,
        ),
    }


def _trade_journal_trade_snapshot(row: Dict[str, Any]) -> Dict[str, Any]:
    snapshot = {
        "deal_ticket": row.get("deal_ticket", row.get("ticket")),
        "order_ticket": row.get("order_ticket"),
        "position_ticket": row.get("position_ticket"),
        "symbol": row.get("symbol"),
        "fill_time": row.get("fill_time", row.get("time")),
        "side": row.get("side"),
        "exit_trigger": row.get("exit_trigger"),
        "net_pnl": row.get("net_pnl"),
        "exit_net_pnl": row.get("exit_net_pnl"),
        "entry_commission": row.get("entry_commission"),
        "entry_fee": row.get("entry_fee"),
        "entry_costs": row.get("entry_costs"),
        "pnl_cost_basis": row.get("pnl_cost_basis"),
        "profit": row.get("profit"),
        "commission": row.get("commission"),
        "swap": row.get("swap"),
        "fee": row.get("fee"),
        "volume": row.get("volume"),
    }
    if any(
        row.get(key) is not None
        for key in ("magic", "deal_magic", "attributed_magic")
    ):
        snapshot["deal_magic"] = row.get("deal_magic", row.get("magic"))
        snapshot["attributed_magic"] = row.get(
            "attributed_magic",
            row.get("magic"),
        )
        snapshot["attribution_method"] = row.get("attribution_method")
    return snapshot


def _trade_journal_period_context(
    request: TradeJournalAnalyzeRequest,
) -> Dict[str, Any]:
    from .common import resolve_trade_period_context

    return resolve_trade_period_context(
        start=request.start,
        end=request.end,
        minutes_back=request.minutes_back,
        default_lookback_days=_DEFAULT_TRADE_HISTORY_LOOKBACK_DAYS,
        include_timezone_alias=True,
        default_lookback_style="note",
    )


def _run_trade_journal_request(  # noqa: C901
    request: TradeJournalAnalyzeRequest,
) -> Dict[str, Any]:
    period_context = _trade_journal_period_context(request)
    if period_context.get("error"):
        if period_context.get("error_code"):
            return period_context
        return {
            "success": False,
            "error": period_context["error"],
        }
    detail_mode = str(request.detail or "compact").strip().lower()
    minimum_sample = int(max(1, int(request.min_sample)))
    side_filter = validation._trade_side_filter_metadata(
        request.side,
        history_kind="deals",
    )
    if side_filter is not None:
        period_context["side_filter"] = side_filter
    if request.magic is not None:
        period_context["magic"] = int(request.magic)
    requested_item_limit = int(request.limit)
    page_limit = min(TRADE_HISTORY_PAGE_LIMIT, max(100, requested_item_limit * 2))
    raw_rows: List[Dict[str, Any]] = []
    currency: Optional[str] = None
    message: Any = None
    history_has_more = False
    history_total_count: Optional[int] = None
    page_cursor: Optional[str] = None
    seen_cursors: set[str] = set()

    def _matches_requested_side(row: Dict[str, Any]) -> bool:
        if side_filter is None:
            return True
        dimension = side_filter["dimension"]
        value = side_filter["value"]
        if dimension == "position_side":
            actual = _trade_journal_realized_side(row).lower()
            return actual == value
        actual = str(
            row.get("fill_side") or row.get("type") or ""
        ).strip().lower()
        return actual == value or actual.startswith(f"{value} ") or actual.startswith(
            f"{value}_"
        )

    def _matches_requested_deal(row: Dict[str, Any]) -> bool:
        if request.deal_ticket in (None, ""):
            return True
        requested = str(request.deal_ticket).strip()
        actual = row.get("deal_ticket", row.get("ticket"))
        return actual not in (None, "") and str(actual).strip() == requested

    while True:
        history_result = _run_trade_history_request(
            TradeHistoryRequest(
                history_kind="deals",
                start=period_context.get("period_start"),
                end=period_context.get("period_end"),
                symbol=request.symbol,
                magic=request.magic,
                side=None,
                position_ticket=request.position_ticket,
                deal_ticket=None,
                limit=page_limit,
                cursor=page_cursor,
            )
        )
        if not isinstance(history_result, dict):
            return {"error": "Unexpected trade_history response shape."}
        if history_result.get("error"):
            return history_result
        if currency is None:
            currency = str(history_result.get("currency") or "").strip() or None
        if message is None:
            message = history_result.get("message")
        page_rows = history_result.get("items")
        if not isinstance(page_rows, list):
            return {"error": "Unexpected trade_history response shape."}
        raw_rows.extend(row for row in page_rows if isinstance(row, dict))

        pagination = history_result.get("pagination")
        if isinstance(pagination, dict):
            history_has_more = bool(pagination.get("has_more"))
            try:
                history_total_count = int(pagination.get("total"))
            except (TypeError, ValueError):
                history_total_count = None
            next_cursor = pagination.get("next_cursor")
        else:
            history_has_more = False
            next_cursor = None
        if not history_has_more:
            break
        if not isinstance(next_cursor, str) or not next_cursor.strip():
            return build_error_payload(
                "trade_history reported more rows without a continuation cursor",
                code="trade_history_pagination_incomplete", operation="trade_journal_analyze",
            )
        if next_cursor in seen_cursors or not page_rows:
            return build_error_payload(
                "trade_history continuation cursor did not advance",
                code="trade_history_pagination_stalled", operation="trade_journal_analyze",
            )
        seen_cursors.add(next_cursor)
        page_cursor = next_cursor

    def _sample_provenance(
        exit_deals: int,
        *,
        items_returned: Optional[int] = None,
        ranked_trade_rows: int = 0,
        unique_trade_rows: Optional[int] = None,
        serialized_trade_rows: Optional[int] = None,
    ) -> Dict[str, Any]:
        default_items = (
            min(int(exit_deals), requested_item_limit)
            if detail_mode == "full" and not request.check_only
            else 0
        )
        if items_returned is None:
            items_returned = default_items
        if unique_trade_rows is None:
            unique_trade_rows = items_returned
        if serialized_trade_rows is None:
            serialized_trade_rows = items_returned
        out = {
            "output_item_limit": requested_item_limit,
            "history_rows_scanned": len(raw_rows),
            "period_exit_deals_analyzed": int(exit_deals),
            "analysis_complete": not history_has_more,
            "items_returned": int(items_returned),
            "ranked_trade_rows": int(ranked_trade_rows),
            "unique_trade_rows": int(unique_trade_rows),
            "serialized_trade_rows": int(serialized_trade_rows),
            "items_truncated": bool(
                detail_mode == "full"
                and not request.check_only
                and int(exit_deals) > requested_item_limit
            ),
            "history_has_more": history_has_more,
        }
        if history_total_count is not None:
            out["history_rows_available"] = history_total_count
        return out

    if isinstance(message, str) and message.strip() and not raw_rows:
        breakdown_limit = int(max(1, int(request.breakdown_limit)))
        sample_quality = _trade_journal_sample_quality(0, minimum=minimum_sample)
        if request.check_only:
            return {
                "success": True,
                **period_context,
                "check_only": True,
                "check_result": sample_quality,
                "sample_size": 0,
                "sample_quality": sample_quality,
                "sample_provenance": _sample_provenance(0),
                "message": message,
                "meta": {
                    "history_rows": 0,
                    "exit_deals": 0,
                    "min_sample": minimum_sample,
                },
            }
        sample_warning = _trade_journal_sample_warning(0, minimum=minimum_sample)
        breakdowns = _trade_journal_breakdowns(
            [],
            limit=breakdown_limit,
            detail=detail_mode,
        )
        payload = {
            "success": True,
            **period_context,
            "summary": _trade_journal_metrics([]),
            "sample_size": 0,
            "sample_quality": sample_quality,
            "sample_provenance": _sample_provenance(0),
            "message": message,
            "meta": {
                "history_rows": 0,
                "exit_deals": 0,
                "breakdown_limit": breakdown_limit,
                "min_sample": minimum_sample,
            },
            "sample_warning": sample_warning,
        }
        if breakdowns:
            payload["breakdowns"] = breakdowns
        return _attach_trade_journal_units(payload, currency=currency)

    rows = [row for row in raw_rows if isinstance(row, dict)]
    if request.magic is not None:
        magic_value = int(request.magic)

        def _matches_magic(row: Dict[str, Any]) -> bool:
            try:
                return int(row.get("attributed_magic", row.get("magic"))) == magic_value
            except (TypeError, ValueError):
                return False

        rows = [row for row in rows if _matches_magic(row)]
    anomalous_rows = sum(1 for row in rows if row.get("timestamp_anomaly") is True)
    allocations = _allocate_trade_journal_entry_costs(
        rows, newest_first=history_result.get("order") == "desc",
    )
    analyzed_rows: List[Dict[str, Any]] = []
    incomplete_exits = 0
    for index, row in enumerate(rows):
        if row.get("timestamp_anomaly") is True:
            continue
        if not _matches_requested_side(row):
            continue
        if not _matches_requested_deal(row):
            continue
        symbol = str(row.get("symbol") or "").strip()
        if not symbol or not _is_exit_deal_row(row):
            continue
        net_pnl = _trade_journal_net_pnl(row)
        if net_pnl is None:
            incomplete_exits += 1
            continue
        enriched = dict(row)
        enriched["symbol"] = symbol
        enriched["side"] = _trade_journal_realized_side(row)
        enriched["exit_trigger"] = (
            str(row.get("exit_trigger") or "").strip() or "Unspecified"
        )
        for money_key in ("profit", "commission", "swap", "fee"):
            if money_key in enriched:
                rounded_value = _round_trade_journal_value(
                    enriched.get(money_key),
                    digits=2,
                )
                if rounded_value is not None:
                    enriched[money_key] = rounded_value
        enriched["net_pnl"] = net_pnl
        enriched["_entry_costs"] = allocations.get(index)
        analyzed_rows.append(enriched)

    entry_cost_coverage = _trade_journal_cost_coverage(analyzed_rows)
    if incomplete_exits:
        period_context["excluded_exits_missing_pnl"] = incomplete_exits
        period_context["warnings"] = [
            f"Excluded {incomplete_exits} exit deal(s) with missing profit or invalid monetary fields."
        ]

    breakdown_limit = int(max(1, int(request.breakdown_limit)))
    if not analyzed_rows:
        sample_quality = _trade_journal_sample_quality(0, minimum=minimum_sample)
        empty_message = (
            "No realized exit deals had usable profit and cost observations."
            if incomplete_exits
            else "No realized exit deals found in the requested trade history."
        )
        if request.check_only:
            return {
                "success": True,
                **period_context,
                "check_only": True,
                "check_result": sample_quality,
                "sample_size": 0,
                "sample_quality": sample_quality,
                "sample_provenance": _sample_provenance(0),
                "message": empty_message,
                "meta": {
                    "history_rows": int(len(rows)),
                    "exit_deals": 0,
                    "min_sample": minimum_sample,
                },
            }
        sample_warning = _trade_journal_sample_warning(0, minimum=minimum_sample)
        breakdowns = _trade_journal_breakdowns(
            [],
            limit=breakdown_limit,
            detail=detail_mode,
        )
        payload = {
            "success": True,
            **period_context,
            "summary": _trade_journal_metrics([]),
            "sample_size": 0,
            "sample_quality": sample_quality,
            "sample_provenance": _sample_provenance(0),
            "message": empty_message,
            "meta": {
                "history_rows": int(len(rows)),
                "exit_deals": 0,
                "breakdown_limit": breakdown_limit,
                "min_sample": minimum_sample,
            },
            **({"sample_warning": sample_warning} if sample_warning else {}),
        }
        if incomplete_exits:
            payload["summary"]["net_pnl"] = None
        if breakdowns:
            payload["breakdowns"] = breakdowns
        return _attach_trade_journal_units(payload, currency=currency)

    sample_quality = _trade_journal_sample_quality(len(analyzed_rows), minimum=minimum_sample)
    if request.check_only:
        return {
            "success": True,
            **period_context,
            "check_only": True,
            "check_result": sample_quality,
            "sample_size": int(len(analyzed_rows)),
            "sample_quality": sample_quality,
            "sample_provenance": _sample_provenance(len(analyzed_rows)),
            "meta": {
                "history_rows": int(len(rows)),
                "exit_deals": int(len(analyzed_rows)),
                "min_sample": minimum_sample,
            },
        }

    # Filter trades by P&L sign: wins have positive P&L, losses have negative P&L
    wins = [row for row in analyzed_rows if float(row.get("net_pnl") or 0.0) > 0.0]
    losses = [row for row in analyzed_rows if float(row.get("net_pnl") or 0.0) < 0.0]
    
    # Sort wins descending (best wins first), losses ascending (worst losses first)
    ranked_best = sorted(
        wins,
        key=lambda row: float(row.get("net_pnl") or 0.0),
        reverse=True,
    )
    ranked_worst = sorted(
        losses,
        key=lambda row: float(row.get("net_pnl") or 0.0),
    )
    breakdowns = _trade_journal_breakdowns(
        analyzed_rows,
        limit=breakdown_limit,
        detail=detail_mode,
    )
    payload = {
        "success": True,
        **period_context,
        "summary": _trade_journal_metrics(analyzed_rows),
        "sample_size": int(len(analyzed_rows)),
        "sample_quality": sample_quality,
        "sample_provenance": _sample_provenance(len(analyzed_rows)),
        "pnl_basis": (
            "round_trip_allocated_entry_and_exit_costs"
            if entry_cost_coverage["status"] == "complete"
            else "mixed_round_trip_and_exit_only_costs"
            if entry_cost_coverage["status"] == "partial"
            else "exit_deal_only_costs"
        ),
        "entry_cost_coverage": entry_cost_coverage,
        "meta": {
            "history_rows": int(len(rows)),
            "exit_deals": int(len(analyzed_rows)),
            "breakdown_limit": breakdown_limit,
            "min_sample": minimum_sample,
        },
    }
    if breakdowns:
        payload["breakdowns"] = breakdowns
    elif detail_mode == "compact":
        payload["breakdowns_available"] = [
            "by_symbol",
            "by_side",
            "by_exit_trigger",
        ]
        payload["breakdowns_hint"] = "Use --detail standard for performance breakdowns."
    sample_warning = _trade_journal_sample_warning(len(analyzed_rows), minimum=minimum_sample)
    if sample_warning:
        payload["sample_warning"] = sample_warning
    warnings_out: List[str] = list(period_context.get("warnings") or [])
    if anomalous_rows:
        warnings_out.append(
            f"Excluded {anomalous_rows} future-dated broker deal(s) from journal statistics."
        )
    if entry_cost_coverage["status"] != "complete":
        missing_entry_costs = int(
            entry_cost_coverage["exit_deals_without_entry_cost_coverage"]
        )
        warnings_out.append(
            f"Entry commission/fee coverage is {entry_cost_coverage['status']}: "
            f"{missing_entry_costs} realized exit deal(s) could not be matched to "
            "entry costs by position ticket within the requested history window. "
            "Their net_pnl includes exit-deal costs only; expand the history window "
            "when possible."
        )
    if warnings_out:
        payload["warnings"] = warnings_out
    if detail_mode == "full":
        item_rows = analyzed_rows[:requested_item_limit]
        payload["items"] = [
            _trade_journal_trade_snapshot(row) for row in item_rows
        ]
        payload["item_schema"] = "trade_journal_analyzed_exit.v3"
        ranked_cap = min(5, requested_item_limit)

        def _ranked_trade_rows(source: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            return [
                {
                    "deal_ticket": row.get("deal_ticket", row.get("ticket")),
                    "rank_reference": True,
                    "net_pnl": row.get("net_pnl"),
                    "profit": row.get("profit"),
                    "symbol": row.get("symbol"),
                }
                for row in source[:ranked_cap]
            ]

        payload["best_trades"] = _ranked_trade_rows(ranked_best)
        payload["worst_trades"] = _ranked_trade_rows(ranked_worst)
        serialized_rows = (
            list(payload["items"])
            + list(payload["best_trades"])
            + list(payload["worst_trades"])
        )
        unique_tickets = {
            row.get("deal_ticket")
            for row in payload["items"]
            if row.get("deal_ticket") not in (None, "")
        }
        payload["sample_provenance"] = _sample_provenance(
            len(analyzed_rows),
            items_returned=len(payload["items"]),
            ranked_trade_rows=len(payload["best_trades"]) + len(payload["worst_trades"]),
            unique_trade_rows=len(unique_tickets),
            serialized_trade_rows=len(serialized_rows),
        )
    return _attach_trade_journal_units(payload, currency=currency)


def _trade_journal_sample_quality(exit_deals: int, *, minimum: int = 30) -> Dict[str, Any]:
    count = int(max(0, int(exit_deals)))
    recommended = int(max(1, int(minimum)))
    if count <= 0:
        status = "empty"
        confidence = "none"
    elif count < recommended:
        status = "insufficient"
        confidence = "low"
    elif count < 100:
        status = "usable"
        confidence = "basic"
    else:
        status = "robust"
        confidence = "higher"
    quality: Dict[str, Any] = {
        "status": status,
        "sample_size": count,
        "minimum_recommended": recommended,
        "robust_sample": 100,
        "confidence": confidence,
    }
    if count < recommended:
        quality["suggestions"] = [
            "Increase minutes_back or provide a wider start/end range.",
            "Remove symbol or side filters if you want account-level statistics.",
        ]
    return quality


def _trade_journal_sample_warning(exit_deals: int, *, minimum: int = 30) -> Optional[str]:
    recommended = int(max(1, int(minimum)))
    if int(exit_deals) >= recommended:
        return None
    return (
        f"Only {int(exit_deals)} realized exit deal(s) were analyzed; "
        f"{recommended}+ is recommended for basic journal statistics. Increase "
        "minutes_back or provide a wider start/end range."
    )


def lookup_trade_ticket_history(ticket: Any) -> Optional[Dict[str, Any]]:
    ticket_text = str(ticket).strip()
    if not ticket_text:
        return None

    lookback_minutes = 60 * 24 * 7

    def _latest_row(result: Any) -> Optional[Dict[str, Any]]:
        if not isinstance(result, dict):
            return None
        items = result.get("items")
        if not isinstance(items, list) or not items:
            return None
        rows = [row for row in items if isinstance(row, dict)]
        if not rows:
            return None
        return rows[-1] if result.get("order") == "asc" else rows[0]

    def _time_label(row: Dict[str, Any], *keys: str) -> Optional[str]:
        for key in keys:
            value = row.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return None

    deals = _run_trade_history_request(
        TradeHistoryRequest(
            history_kind="deals",
            position_ticket=ticket,
            minutes_back=lookback_minutes,
            limit=20,
        )
    )
    deal_row = _latest_row(deals)
    if deal_row is not None:
        symbol = str(deal_row.get("symbol") or "").strip()
        type_label = str(deal_row.get("position_side") or deal_row.get("type") or "").strip()
        time_label = _time_label(deal_row, "fill_time", "time", "time_done", "time_setup")
        reason_label = str(deal_row.get("reason") or "").strip()
        if _is_exit_deal_row(deal_row) and not _trade_journal_is_reversal(deal_row):
            label = f"{type_label} position" if type_label else "position"
            message = f"Ticket {ticket_text} was a {label} that has already been closed"
        else:
            message = f"Ticket {ticket_text} was not found among open positions. Latest recorded deal"
        if symbol:
            message += f" on {symbol}"
        if time_label:
            message += f" at {time_label}"
        if reason_label:
            message += f" ({reason_label})"
        message += ". No action taken."
        return {
            "success": True,
            "message": message,
            "no_action": True,
            "checked_scopes": ["positions", "pending_orders", "history_deals"],
        }

    orders = _run_trade_history_request(
        TradeHistoryRequest(
            history_kind="orders",
            order_ticket=ticket,
            minutes_back=lookback_minutes,
            limit=20,
        )
    )
    order_row = _latest_row(orders)
    if order_row is not None:
        symbol = str(order_row.get("symbol") or "").strip()
        type_label = str(order_row.get("order_type") or order_row.get("type") or "").strip()
        state_label = str(order_row.get("state") or "completed").strip()
        time_label = _time_label(order_row, "done_time", "time_done", "placed_time", "time_setup", "time")
        label = f"{type_label} order" if type_label else "order"
        message = f"Ticket {ticket_text}: {label} was {state_label}"
        if symbol:
            message += f" on {symbol}"
        if time_label:
            message += f" at {time_label}"
        message += ". No action taken."
        return {
            "success": True,
            "message": message,
            "no_action": True,
            "checked_scopes": ["positions", "pending_orders", "history_orders"],
        }

    return None


def _trade_account_payload_for_mode(payload: Dict[str, Any], *, mode: str) -> Dict[str, Any]:
    if mode == "compact":
        keys = _TRADE_ACCOUNT_COMPACT_KEYS
    else:
        out = dict(payload)
        out["additional_fields"] = [
            key for key in payload if key not in _TRADE_ACCOUNT_COMPACT_KEYS
        ]
        return out
    return {key: payload.get(key) for key in keys if key in payload}


def _trade_account_clock_fields(
    terminal_info: Any,
    *,
    retrieved_at_epoch: float,
) -> Dict[str, Any]:
    fields: Dict[str, Any] = {}
    broker_tz = str(getattr(mt5_config, "server_tz_name", "") or "").strip()
    if broker_tz:
        fields["broker_server_tz"] = broker_tz

    for attr in ("server_time_msc", "time_msc", "server_time", "time"):
        raw_value = positive_quote_value(getattr(terminal_info, attr, None))
        if raw_value is None:
            continue
        # Some adapters also supply milliseconds in the unsuffixed fields.
        milliseconds = attr.endswith("_msc") or raw_value > 10_000_000_000
        epoch = tick_epoch({"time_msc" if milliseconds else "time": raw_value})
        if epoch is None:
            continue
        server_time = format_observation_utc(epoch)
        if not server_time:
            continue
        fields["server_time"] = server_time
        fields["server_time_source"] = f"mt5_terminal_info.{attr}"
        fields["clock_skew_seconds"] = round(abs(retrieved_at_epoch - epoch), 3)
        break
    return fields


def _trade_account_equity_balance_delta(info: Any) -> Optional[float]:
    balance = safety.account_number(info, "balance")
    equity = safety.account_number(info, "equity")
    if balance is None or equity is None or not math.isfinite(equity - balance):
        return None
    return round(equity - balance, 2)


@mcp.tool()
def trade_account_info(
    detail: DetailLiteral = "compact",
) -> dict:
    """Get account information using the canonical output detail levels.

    Compact, standard, and summary return routine balance and margin fields
    plus `account_context_id` (a non-secret hash of login and server). Full
    adds the raw login and execution diagnostics.
    """

    def _run() -> dict:
        try:
            contract = resolve_output_contract(detail=detail, default_detail="compact")
        except ValueError:
            return {
                "error": (
                    "Invalid detail level. Use 'compact', 'standard', 'full', "
                    "or 'summary'."
                )
            }
        requested_mode = normalize_output_verbosity_detail(contract.detail)

        mt5 = create_trading_gateway(
            adapter=mt5_adapter,
            ensure_connection_impl=ensure_mt5_connection_or_raise,
        )

        try:
            mt5.ensure_connection()
        except MT5ConnectionError as exc:
            return {"error": str(exc)}

        info = mt5.account_info()
        if info is None:
            return {"error": "Failed to get account info"}
        try:
            terminal_info = mt5.terminal_info()
        except Exception:
            terminal_info = None
        retrieved_dt = datetime.now(timezone.utc)
        retrieved_at_epoch = retrieved_dt.timestamp()
        preflight = mt5.build_trade_preflight(
            account_info=info,
            terminal_info=terminal_info,
        )
        margin_stress = safety.assess_margin_stress(info)
        broker_trade_allowed = coerce_optional_bool(
            getattr(info, "trade_allowed", None)
        )
        (
            actionable_trade_allowed,
            trade_allowed_basis,
            strict_execution_ready,
        ) = safety.assess_new_exposure_allowed(
            broker_trade_allowed=broker_trade_allowed,
            margin_status=margin_stress.get("status"),
            execution_ready_strict=preflight.get("execution_ready_strict"),
            execution_ready_fallback=preflight.get("execution_ready"),
        )
        login = preflight.get("login")
        if login is None:
            login = getattr(info, "login", None)
        margin = safety.account_number(info, "margin")
        profit = safety.account_number(info, "profit")

        payload = {
            "success": True,
            "source": "mt5_account_snapshot",
            "retrieved_at": format_observation_utc(retrieved_at_epoch),
            "timezone": "UTC",
            **_trade_account_clock_fields(
                terminal_info,
                retrieved_at_epoch=retrieved_at_epoch,
            ),
            "login": login,
            "account_context_id": account_context_id(login, preflight.get("server")),
            "balance": safety.account_number(info, "balance"),
            "equity": safety.account_number(info, "equity"),
            "profit": profit,
            "floating_pnl": profit,
            "pnl_basis": "floating_open_positions",
            "equity_balance_delta": _trade_account_equity_balance_delta(info),
            "margin": margin if margin is not None and margin >= 0 else None,
            "margin_free": safety.account_number(info, "margin_free"),
            "margin_level": margin_stress["margin_level_pct"],
            "units": {"margin_level": "percent (100 = 100%)"},
            "currency": getattr(info, "currency", None),
            "leverage": safety.account_number(info, "leverage"),
            "trade_allowed": actionable_trade_allowed,
            "trade_allowed_basis": trade_allowed_basis,
            "broker_trade_allowed": broker_trade_allowed,
            "readiness_scope": "account_and_terminal_not_symbol_session",
            "new_exposure_allowed": actionable_trade_allowed,
            "account_risk_status": margin_stress.get("status"),
            "account_risk_reasons": margin_stress.get("reasons"),
            "trade_expert": coerce_optional_bool(getattr(info, "trade_expert", None)),
            "server": preflight.get("server"),
            "company": preflight.get("company"),
            "account_type": preflight.get("account_type"),
            "is_demo": preflight.get("is_demo"),
            "is_live": preflight.get("is_live"),
            "trade_mode": preflight.get("trade_mode"),
            "terminal_trade_allowed": preflight.get("terminal_trade_allowed"),
            "terminal_tradeapi_disabled": preflight.get("terminal_tradeapi_disabled"),
            "terminal_connected": preflight.get("terminal_connected"),
            "auto_trading_enabled": preflight.get("auto_trading_enabled"),
            "execution_ready": strict_execution_ready,
            "execution_ready_scope": "account_and_terminal_enablement",
            "symbol_sessions_evaluated": False,
            "now_tradable": False,
            "now_tradable_means": "requires_symbol_session",
            "execution_ready_relaxed": preflight.get("execution_ready"),
            "execution_ready_strict": preflight.get("execution_ready_strict"),
            "execution_hard_blockers": preflight.get("execution_hard_blockers"),
            "execution_soft_blockers": preflight.get("execution_soft_blockers"),
            "execution_blockers": preflight.get("execution_blockers"),
        }
        if login is None:
            payload.pop("login", None)
        if payload.get("account_context_id") is None:
            payload.pop("account_context_id", None)
        if margin == 0:
            payload["margin_level_note"] = "N/A (no open margin/positions)"
        if forex_closure_window(retrieved_dt) is not None:
            payload["session_note"] = (
                "FX/metals/equities are typically closed; "
                "trade_allowed is account-level. Use trade_session_context "
                "<symbol> before sending an order."
            )
        payload = _trade_account_payload_for_mode(payload, mode=requested_mode)
        if trade_guardrails_config.problem:
            payload["warnings"] = [{
                "code": "orders_blocked_by_setting",
                "message": safety.trading_disabled_reason(trade_guardrails_config),
            }]
        return attach_mt5_source(
            ensure_common_meta(
                payload,
                tool_name="trade_account_info",
                mt5_config=mt5_config,
            ),
            gateway=mt5,
        )

    return run_logged_operation(
        logger,
        operation="trade_account_info",
        detail=detail,
        func=_run,
    )


@mcp.tool()
def trade_history(request: TradeHistoryRequest) -> Dict[str, Any]:
    """Get deal or order history as tabular data.

    `history_kind="deals"` returns executed fills with P&L and is the default
    for performance analysis. `history_kind="orders"` returns order lifecycle
    events for audit and reconciliation.
    Rows expose three distinct identifiers: `deal_ticket` (the unique executed
    fill), `order_ticket` (the order that produced the fill), and
    `position_ticket` (the lifecycle ID; matches `trade_get_open.position_identifier`).
    A close-by row may also identify the opposing leg as `counter_position_ticket`.
    Deals use `fill_time` and `fill_side`; orders use `placed_time` and
    `done_time` at every detail level. Full rows add native MT5 attributes
    under `raw` without renaming canonical fields. Every response includes the
    effective period context. For deals, `side=buy|sell` filters `fill_side`
    while `side=long|short` filters the derived `position_side`; `side_filter`
    identifies the selected dimension. Use `detail="full"` for request echo fields.
    """
    return run_mt5_logged_operation(
        logger,
        operation="trade_history",
        history_kind=request.history_kind,
        detail=request.detail,
        symbol=request.symbol,
        limit=request.limit,
        func=lambda: _run_trade_history_request(request),
    )


@mcp.tool()
def trade_journal_analyze(request: TradeJournalAnalyzeRequest) -> Dict[str, Any]:
    """Analyze realized exits with matched entry costs allocated by closed volume.

    `long`/`short` selects position side and `buy`/`sell` selects exit-fill side.
    `entry_cost_coverage` reports whether entry commissions and fees were available
    by position ticket inside the requested history window.
    """
    return run_mt5_logged_operation(
        logger,
        operation="trade_journal_analyze",
        symbol=request.symbol,
        limit=request.limit,
        func=lambda: _run_trade_journal_request(request),
    )
