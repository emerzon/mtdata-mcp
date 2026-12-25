"""Trading functions for MetaTrader integration."""

import logging

from mtdata.shared.error_envelope import new_request_id
from mtdata.shared.runtime_metadata import run_mt5_logged_operation

from .._mcp_instance import mcp
from . import time
from .account import (
    lookup_trade_ticket_history,
    trade_account_info,
    trade_history,
    trade_journal_analyze,
)
from .book import explain_missing
from .context import trade_session_context
from .execution import _modify_pending_order, _modify_position
from .gateway import create_trading_gateway, resolve_trading_symbol_request
from .ideas import trade_idea_compose
from .orders import (
    _place_market_order,
    _place_pending_order,
    find_order,
    plan_order,
)
from .positions import trade_get_open, trade_get_pending
from .requests import TradeCloseRequest, TradeModifyRequest, TradePlaceRequest
from .risk import trade_risk_analyze, trade_stress_test, trade_var_cvar_calculate
from .use_cases import run_trade_close, run_trade_modify, run_trade_place
from .use_cases.close import close_fill

logger = logging.getLogger(__name__)


@mcp.tool()
def trade_place(request: TradePlaceRequest) -> dict:
    """Place a market or pending order, or preview it, which is the default.

    A preview checks levels, margin, risk and account limits, and `preview_ok` says whether the
    order could go out. `dry_run=false` sends it, and the answer says whether it was filled and
    is protected. If a live call ends without an answer, look at trade_get_open and
    trade_get_pending, or repeat it with the same idempotency_key.

    - BUY/SELL: market orders; omit `price`.
    - BUY_LIMIT/BUY_STOP/SELL_LIMIT/SELL_STOP: pending (requires `price`).
    - BUY_STOP_LIMIT/SELL_STOP_LIMIT: pending; `price` is the trigger and
      `stop_limit_price` is the limit order price activated by that trigger.
    - The preview takes the same steps as the live order. It lists everything
      that speaks against the order in `blockers`.
    - Every order needs a stop_loss, unless you set require_stop_loss=false.
      A take_profit is optional. Both are sent with the order.
    - If a filled market order is reported without the requested TP/SL
      protection, the tool always attempts to close it defensively.
    - On netting accounts an order that adds to a position takes over its stop
      and target. Leave stop_loss and take_profit out then.
    - Environment guardrails can block orders before MT5 submission based on
      configured symbol policies, volume caps, or wallet/account risk limits.
    - idempotency_key: any text that you use for this order only. If the answer
      gets lost, repeat the request with the same key: it does not trade twice.
    - Responses include a correlation_id shared with execution logs.
    """
    correlation_id = new_request_id()

    def _run() -> dict:
        gateway = create_trading_gateway()
        resolved_request, symbol_input = resolve_trading_symbol_request(
            request,
            gateway,
        )
        result = run_trade_place(
            resolved_request,
            plan_order=plan_order,
            place_market_order=_place_market_order,
            place_pending_order=_place_pending_order,
            find_order=find_order,
            close_positions=close_fill,
            gateway=gateway,
            correlation_id=correlation_id,
        )
        if isinstance(result, dict):
            result = dict(result)
            result["symbol"] = resolved_request.symbol
            if symbol_input is not None:
                result["symbol_input"] = symbol_input
        return result

    return run_mt5_logged_operation(
        logger,
        operation="trade_place",
        correlation_id=correlation_id,
        symbol=request.symbol,
        order_type=request.order_type,
        volume=request.volume,
        func=_run,
    )


@mcp.tool()
def trade_modify(request: TradeModifyRequest) -> dict:
    """Change the levels, price or expiration of a position or pending order, or preview that, which is the default.

    What you leave out stays; clear_stop_loss and clear_take_profit remove a level.
    `dry_run=false` sends the change, and the answer shows the levels before and after. If a
    live call ends without an answer, look at trade_get_open, or repeat it with the same
    idempotency_key.

    - `stop_change` says whether the stop is tightened or widened, `risk_to_stop` what can be
      lost up to it, from the present price or from the entry of a pending order, and
      `result_at_stop` what a position brings there, from the price at which it was opened.
    - `verification_status` is verified once the terminal shows the new values.
    - The comment of a ticket cannot be changed here. trade_close with `volume` and `comment` gives the
      rest of a position a new one.
    - Configured trade guardrails can block changes that raise the risk, or that give a pending order
      another price or end.
    - With an idempotency_key, a repeated request does not act twice.
    - Responses include a correlation_id shared with execution logs.
    """
    correlation_id = new_request_id()

    def _run() -> dict:
        gateway = create_trading_gateway()
        return run_trade_modify(
            request,
            normalize_pending_expiration=time._normalize_pending_expiration,
            modify_pending_order=_modify_pending_order,
            modify_position=_modify_position,
            explain_missing=lambda kind: explain_missing(
                gateway, kind, request.ticket, purpose=f"change {request.ticket}", history=lookup_trade_ticket_history,
            ),
            gateway=gateway,
            correlation_id=correlation_id,
        )

    return run_mt5_logged_operation(
        logger,
        operation="trade_modify",
        correlation_id=correlation_id,
        ticket=request.ticket,
        dry_run=request.dry_run,
        func=_run,
    )


@mcp.tool()
def trade_close(request: TradeCloseRequest) -> dict:
    """Close positions or cancel pending orders, or preview that, which is the default.

    `dry_run=false` sends the requests. If a live call ends without an answer, look at
    trade_get_open, or repeat it with the same idempotency_key. Select by `ticket`, `symbol`,
    `side` or `magic`, or everything with `close_all=true`. `target=positions` (default) never
    cancels pending orders, and `target=pending` only cancels those.

    - `result` says what became of each ticket: `closed` leaves nothing of it open, `reduced` the rest
      of a position of which you closed a part.
    - `target=all_exposure` cancels the orders first, then closes the positions, and succeeds only
      if nothing in the scope is left. It takes no ticket.
    - A live call without a ticket needs `confirm_close_all=true`.
    - Without `magic`, trades of other programs in the scope are closed, too. `by_magic` lists them.
    - `volume` closes a part of one position, given by its ticket. The rest keeps its comment, or gets
      `comment` if you give one.
    - The age of the quote does not stop a close. A preview is blocked while the market is closed.
    - With an `idempotency_key`, a repeated request does not act twice.
    - Responses include a correlation_id shared with execution logs.
    """
    correlation_id = new_request_id()

    def _run() -> dict:
        gateway = create_trading_gateway()
        resolved_request, symbol_input = resolve_trading_symbol_request(request, gateway)
        result = run_trade_close(
            resolved_request, lookup_ticket_history=lookup_trade_ticket_history, gateway=gateway,
            correlation_id=correlation_id,
        )
        return result if symbol_input is None else {**result, "symbol_input": symbol_input}

    return run_mt5_logged_operation(
        logger,
        operation="trade_close",
        correlation_id=correlation_id,
        ticket=request.ticket,
        symbol=request.symbol,
        target=request.target,
        dry_run=request.dry_run,
        func=_run,
    )
