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
from ...utils.coercion import coerce_finite_float, coerce_optional_bool
from ...utils.freshness import forex_closure_window
from ...utils.journal_costs import brought
from ...utils.mt5 import (
    _symbol_suggestion_suffix,
    accept_account,
    account_change,
    account_currency_from_gateway,
    account_money_digits,
    broker_now,
    describe_mt5_time_normalization,
    ensure_mt5_connection_or_raise,
    known_account,
    money_digits,
    mt5_adapter,
)
from ...utils.time import _format_time_minimal, format_observation_utc
from .._mcp_instance import mcp
from ..mt5_gateway import mt5_connection_error
from . import safety, validation
from .book import BookUnavailable, PastTicket
from .common import account_context_id
from .gateway import create_trading_gateway
from .journal import analyze_journal
from .positions import normalize_trade_history_output
from .requests import TradeHistoryRequest, TradeJournalAnalyzeRequest
from .use_cases import run_trade_history
from .use_cases.history import _DEFAULT_TRADE_HISTORY_LOOKBACK_DAYS

logger = logging.getLogger(__name__)

_STOP_OUT_FIELDS = (
    "margin_call_level_pct", "stop_out_level_pct", "loss_to_stop_out", "loss_to_stop_out_pct_of_equity",
)
_TRADE_ACCOUNT_COMPACT_KEYS = (
    "success",
    "source",
    "retrieved_at",
    "timezone",
    "broker_server_tz",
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
    *_STOP_OUT_FIELDS,
    "margin_mode",
    "units",
    "currency",
    "leverage",
    "trade_allowed",
    "trade_allowed_basis",
    "broker_trade_allowed",
    "readiness_scope",
    "session_note",
    "new_exposure_allowed",
    "guardrail_rules",
    "execution_ready",
    "execution_ready_scope",
    "execution_hard_blockers",
    "account_risk_status",
    "account_risk_reasons",
    "trade_expert",
)


def _history_gateway() -> Any:
    return create_trading_gateway(adapter=mt5_adapter, ensure_connection_impl=ensure_mt5_connection_or_raise)


def _run_trade_history_request(request: TradeHistoryRequest) -> Any:
    gateway = _history_gateway()
    result = run_trade_history(request, gateway=gateway)
    symbol_input, symbol = request.symbol, result.get("symbol")
    if symbol:
        request = request.model_copy(update={"symbol": symbol})
    out = normalize_trade_history_output(
        result,
        request=request,
        account_currency=account_currency_from_gateway(gateway),
        money_digits=account_money_digits(gateway),
    )
    if isinstance(out, dict) and out.get("success") is True:
        time_metadata = describe_mt5_time_normalization()
        for key in (
            "raw_time_basis",
            "time_basis",
            "time_normalization",
            "broker_server_tz",
            "broker_utc_offset_seconds",
            *(["clock_basis"] if request.detail == "full" else ()),
        ):
            value = time_metadata.get(key)
            if value not in (None, "", [], {}):
                out[key] = value
        out["raw_timestamp_mode"] = time_metadata.get("timestamp_mode")
        if symbol and symbol.casefold() != symbol_input.casefold():
            out.update(symbol=symbol, symbol_input=symbol_input)
    if (
        isinstance(out, dict)
        and out.get("success") is not False
        and out.get("period_source") == "default_lookback"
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


# What closed a position, by the exit_trigger of trade_history: closed_by, and how it reads after "by". These are the words
# of wait_event, apart from manual: it can tell client, mobile and web apart, which the history does not.
_CLOSED_BY = {
    "SL": ("stop_loss", "its stop loss"), "TP": ("take_profit", "its target"),
    "SO": ("stop_out", "a stop-out of the account"), "manual": ("manual", "hand"), "expert": ("expert", "a program"),
}


def lookup_trade_ticket_history(ticket: int, kind: str = "positions") -> Optional[PastTicket]:
    """What the history says about the ticket of a position, or of a pending order ("orders"), however old it is.

    The state is closed for a position whose newest deal has closed it, filled or gone for an order, and seen for anything
    else. None if there is nothing. Raises BookUnavailable if the history cannot be read.
    """
    def newest(history_kind: str, **filters: Any) -> List[Dict[str, Any]]:
        """The newest order, or its deals. The broker can fill one order in several deals."""
        answer = _run_trade_history_request(TradeHistoryRequest(history_kind=history_kind, limit=500, **filters))
        if answer.get("error"):
            raise BookUnavailable(answer)
        rows = answer.get("items") or []
        return [row for row in rows if row.get("order_ticket") == rows[0].get("order_ticket")]

    deals = newest("deals", position_ticket=ticket) if kind == "positions" else []
    if deals:
        last, end = deals[0], brought(deals)
        name = f"Position {ticket} ({' '.join(str(last[key]) for key in ('position_side', 'symbol') if last.get(key))})"
        if last.get("deal_effect") not in ("close", "close_by"):
            text = f"The newest deal of {name[0].lower()}{name[1:]} is from {last.get('fill_time')} and has not closed it."
            return PastTicket("seen", text)
        by, words = _CLOSED_BY.get(last.get("exit_trigger"), (last.get("exit_trigger"), None))
        text = f"{name} was closed at {last.get('fill_time')}{f' by {words}' if words else ''}"
        if end["price"] is not None and end["net_pnl"] is not None:
            text += f" at {end['price']}. That brought {end['net_pnl']:.2f}"  # Parts of it may have gone before.
        return PastTicket("closed", f"{text}.", {
            "closed_by": by, "price": end["price"], "net_pnl": end["net_pnl"], "closed_at": last.get("fill_time"),
        })
    for order in newest("orders", order_ticket=ticket):
        state = str(order.get("state") or "done").lower()
        name = " ".join(str(order[key]) for key in ("order_type", "symbol") if order.get(key))
        return PastTicket("filled" if state == "filled" else "gone", (
            f"Order {ticket} ({name}) was {state} at {order.get('done_time') or order.get('placed_time')}."
        ))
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


def _trade_account_equity_balance_delta(info: Any) -> Optional[float]:
    balance = safety.account_number(info, "balance")
    equity = safety.account_number(info, "equity")
    if balance is None or equity is None or not math.isfinite(equity - balance):
        return None
    return round(equity - balance, money_digits(info))


@mcp.tool()
def trade_account_info(
    detail: DetailLiteral = "compact",
) -> dict:
    """Get account information using the canonical output detail levels.

    Compact, standard, and summary return routine balance and margin fields
    plus `account_context_id` (a non-secret hash of login and server). Full
    adds the raw login and execution diagnostics.
    """
    return read_account(detail, shown_to_client=True)


def read_account(detail: DetailLiteral = "compact", *, shown_to_client: bool = False) -> dict:
    """What trade_account_info shows, for other tools as well.

    If somebody has logged in to another account, live requests go on only after a client has seen that. A tool that
    shows only a part of this answer must not count for it.
    """

    def _run() -> dict:
        try:
            contract = resolve_output_contract(detail=detail, default_detail="compact")
        except ValueError:
            return build_error_payload(
                "Invalid detail level. Use 'compact', 'standard', 'full', or 'summary'.",
                code="invalid_input", operation="trade_account_info",
            )
        requested_mode = normalize_output_verbosity_detail(contract.detail)

        mt5 = create_trading_gateway(
            adapter=mt5_adapter,
            ensure_connection_impl=ensure_mt5_connection_or_raise,
        )

        trade_guardrails_config.renew()
        connection_error = mt5_connection_error(mt5, operation="trade_account_info", needs_account=True)
        if connection_error is not None:
            return connection_error

        info = mt5.account_info()
        if info is None:
            return validation.snapshot_unavailable_error(mt5, snapshot="account", context="show it")
        try:
            terminal_info = mt5.terminal_info()
        except Exception:
            terminal_info = None
        retrieved_dt = broker_now()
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
            trading_enabled=trade_guardrails_config.trading_enabled,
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
            **({"broker_server_tz": mt5_config.server_tz_name} if mt5_config.server_tz_name else {}),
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
            "guardrail_rules": safety.active_rules(trade_guardrails_config, account_info=info),
            "margin_mode": safety.margin_mode_name(info),
            **{key: margin_stress.get(key) for key in _STOP_OUT_FIELDS},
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
        payload["warnings"] = [] if trade_guardrails_config.trading_enabled else [{
            "code": "orders_blocked_by_setting", "message": safety.trading_disabled_reason(trade_guardrails_config),
        }]
        if trade_guardrails_config.wrong_names:
            payload["warnings"].append({
                "code": "wrong_setting_name", "message": " ".join(trade_guardrails_config.wrong_names),
            })
        for name in safety.unlisted_blocked_symbols(trade_guardrails_config, mt5):
            payload["warnings"].append({"code": "blocked_symbol_not_listed", "message": (
                f"MTDATA_TRADE_BLOCKED_SYMBOLS has {name}, but the broker lists no symbol of this name, so it blocks nothing."
                + _symbol_suggestion_suffix(name, gateway=mt5)
            )})
        if change := account_change():
            payload["warnings"].append({"code": "account_changed", "message": str(change)})
        if shown_to_client:
            accept_account(known_account(info))
        if not payload["warnings"]:
            del payload["warnings"]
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
    `position_ticket` (the lifecycle ID; the `ticket` in trade_get_open, or its
    `position_identifier` if a row has one).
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
    """Show what closed positions brought, and whether luck alone explains the result.

    Without a period, the last 30 days count. Win rate, averages and `expectancy` count positions
    from opening to closing, sums the closing deals of the period. `assessment` says in one
    sentence whether the result differs from luck.

    - `win_rate_pct_range` and `expectancy_range` hold the true value in 95 of 100 cases.
    - Costs of opening count with the part that is closed, also if the position was opened
      before the period. `entry_cost_coverage` says if some are not known.
    - A position of which only a part is closed is in the sums, but not in the averages.
    - `side=long|short` selects by position, `buy|sell` by closing deal.
    """
    return run_mt5_logged_operation(
        logger,
        operation="trade_journal_analyze",
        symbol=request.symbol,
        limit=request.limit,
        func=lambda: analyze_journal(request, gateway=_history_gateway()),
    )
