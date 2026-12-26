"""Sending the orders of trade_place, and what became of them."""

from __future__ import annotations

import logging
import math
import threading
import time as _stdlib_time
from contextlib import suppress
from typing import Any, Callable, Dict, List, NamedTuple, Optional

from ...shared.request_context import cancelled_after_first_order
from ...utils.mt5 import ORDER_NOT_SENT, broker_now_epoch
from ...utils.mt5_enums import deal_entry_action
from ...utils.time import format_epoch_utc
from . import comments, validation
from .gateway import (
    MT5TradingGateway,
    account_changed_error,
    count_as_carried_out,
    create_trading_gateway,
    send_order_once,
    trading_connection_error,
)
from .outcome import (
    deal_of_fill,
    deals_of,
    look_up_order,
    order_numbers,
    recent_deals,
)
from .prepare import _OPPOSITE, OrderPlan, name_the_quote, prepare_order, refusal
from .protection import protect_fill
from .refusals import explain_refusal
from .safety import _estimate_order_risk_currency, _resolve_existing_symbol_net

logger = logging.getLogger(__name__)
_TRADE_DECISION_LOCK = threading.RLock()
_LOOK_FIRST = "Look at trade_get_open, trade_get_pending and trade_history before you send it again."
_LEVELS = {"sl": "stop_loss", "tp": "take_profit"}
# The time of an order comes from the broker's clock, that of an earlier call from the PC clock. The quotes correct it.
_CLOCK_ERROR_SECONDS = 1.0
# MetaTrader's code for "Request locked for processing". For a close it can mean that an earlier request was carried out.
_LOCKED, _LOCKED_SECONDS = 10028, 1.0


class _Sent(NamedTuple):
    reply: Any  # of the broker, or made from what mtdata has found in its lists
    request: Dict[str, Any]
    attempts: List[Dict[str, Any]]
    sent_at: float
    found_by: Optional[str]  # how the order was identified if there was no clear reply


def plan_order(*, gateway: Optional[MT5TradingGateway] = None, **wanted: Any) -> OrderPlan:
    """Check an order for the preview of trade_place, by the same steps as a live one."""
    mt5, connection_error = _prepare_order_gateway(gateway)
    if connection_error is not None:
        return OrderPlan(wanted["symbol"], wanted["order_type"], wanted["volume"], problems=[connection_error])
    return prepare_order(mt5, **wanted, dry_run=True)


def find_order(
    *, mark: Optional[str], since: float, once: bool = False, gateway: Optional[MT5TradingGateway] = None, **wanted: Any,
) -> Dict[str, Any]:
    """Look for the order of an earlier call that got no clear answer. Nothing is sent.

    Return its comment and magic number, and as ``outcome`` what became of it if it is found. Empty if the terminal cannot
    be asked. ``since`` is the broker's time of that call.
    """
    mt5, connection_error = _prepare_order_gateway(gateway)
    if connection_error is not None:
        return {}
    plan = prepare_order(mt5, **wanted, tag=mark, dry_run=True)
    if "action" not in plan.request:
        return {}
    known = {name: plan.request[name] for name in ("comment", "magic")}
    found, _how = look_up_order(
        mt5, plan.request, sent_at=since, netting=plan.netting, known=None if plan.tagged else (),
        not_before=since - _CLOCK_ERROR_SECONDS, seconds=0.0 if once else math.inf, own_levels=plan.levels,
    )
    if found is None:
        return known
    outcome = {
        "success": True, "ticket": found.position or found.order, "order_type": plan.order_type, "symbol": plan.symbol,
        "volume": found.volume, "price": found.price or plan.request["price"], "order": found.order, **known,
    }
    if found.filled:
        outcome.update(filled_volume=found.volume, price=found.price or None, deal=found.deal or None)
    if found.volume < plan.volume - 1e-9:
        outcome.update(success=False, error_code="partially_filled", error=(
            f"Only {found.volume:g} of {plan.volume:g} lots were filled."
        ))
    return {**known, "outcome": outcome}


def _place_market_order(
    symbol: str, volume: float, order_type: str, *, gateway: Optional[MT5TradingGateway] = None, **more: Any,
) -> Dict[str, Any]:
    return _place(_send_market_order, gateway, symbol=symbol, volume=volume, order_type=order_type, **more)


def _place_pending_order(
    symbol: str, volume: float, order_type: str, *, gateway: Optional[MT5TradingGateway] = None, **more: Any,
) -> Dict[str, Any]:
    return _place(_send_pending_order, gateway, symbol=symbol, volume=volume, order_type=order_type, **more)


def _place(send: Callable[..., Dict[str, Any]], gateway: Optional[MT5TradingGateway], **wanted: Any) -> Dict[str, Any]:
    mt5, connection_error = _prepare_order_gateway(gateway)
    if problem := connection_error or account_changed_error():
        return problem
    # Keep the portfolio snapshot, guardrail decision, and broker submission in
    # one process-wide critical section so concurrent tool calls cannot spend
    # the same exposure or wallet-risk headroom.
    with _TRADE_DECISION_LOCK:
        plan = _prepare(mt5, wanted)
        answer = refusal(plan.problems) if plan.problems else send(mt5, plan, wanted)
    refused = plan.problems or answer.get("order_accepted") is False or answer.get("order_sent") is False
    if plan.switched_on and refused:  # Nobody needs its quotes then.
        with suppress(Exception):
            mt5.symbol_select(plan.symbol, False)
    return answer


def _prepare(mt5: Any, wanted: Dict[str, Any]) -> OrderPlan:
    """Check the order. One that adds to a netting position sends the levels of that along, so nobody may move them now."""
    for _attempt in range(3):
        plan = prepare_order(mt5, **wanted)
        if plan.problems or plan.effect != "increases" or _is_as_planned(mt5, plan):
            return plan
    plan.refuse(
        "position_changed", f"Another program keeps changing the {plan.symbol} position, so nothing was sent.",
        "Try again in a moment.", retryable=True,
    )
    return plan


def _is_as_planned(mt5: Any, plan: OrderPlan) -> bool:
    """Look again right before the send whether the position still has the volume and the levels that the order was made for."""
    rows = mt5.positions_get(symbol=plan.symbol) or ()
    side, volume = _resolve_existing_symbol_net(symbol=plan.symbol, existing_positions=rows)
    if side != plan.side or not math.isclose(volume, plan.held_volume, abs_tol=1e-9):
        return False
    levels = dict(zip(("sl", "tp"), validation._position_protection_levels(rows[0])))
    return {name: level for name, level in levels.items() if level is not None} == plan.kept_levels


def _prepare_order_gateway(
    gateway: Optional[MT5TradingGateway] = None,
) -> tuple[Optional[MT5TradingGateway], Optional[Dict[str, Any]]]:
    mt5 = create_trading_gateway(gateway=gateway)
    connection_error = trading_connection_error(mt5)
    return (None, connection_error) if connection_error is not None else (mt5, None)


# --- market orders


def _send_market_order(mt5: Any, plan: OrderPlan, wanted: Dict[str, Any]) -> Dict[str, Any]:
    quoted, allowed = plan.request["price"], plan.request["deviation"]
    stopped: Dict[str, Any] = {}

    def refresh_price(request: Dict[str, Any], _refusal: Any) -> bool:
        """After a requote, check the order again. The allowed slippage counts from the first quote."""
        nonlocal plan
        if cancelled_after_first_order():  # Nothing is open yet, so nobody needs another try.
            stopped.update(
                success=False, error="The client cancelled the call before the broker took the order. Nothing was bought or sold.",
                error_code="cancelled_by_client", remediation="Send the order again if you still want it.",
            )
            return False
        again = _prepare(mt5, wanted)
        if not again.problems and again.effect != plan.effect:
            again.refuse(
                "position_changed", f"The {plan.symbol} position has changed in the meantime, so the order would do something else.",
                "Look at trade_get_open, and send the order again if you still want it.",
            )
        if again.problems:
            stopped.update(refusal(again.problems))
            return False
        price = again.request["price"]
        worse = _slippage(plan, quoted, price) or 0.0
        if worse > allowed + 1e-6:
            stopped.update(
                success=False,
                error=f"The price moved from {quoted} to {price} before the broker filled the order. That is more than "
                f"the {allowed} points that deviation allows.",
                error_code="price_moved_beyond_deviation", quoted_price=quoted, price_now=price, retryable=True,
                remediation="Look whether the trade still makes sense at the new price, and send it again or allow more.",
            )
            return False
        plan = again
        for name in ("sl", "tp"):  # Others may have moved the levels of a netting position.
            request.pop(name, None)
        request.update(again.sent_levels, price=price, deviation=int(allowed - max(0.0, worse)))
        return True

    sent, failed = _submit(mt5, plan, refresh_price)
    if failed is not None:
        if stopped:
            stopped.update(order_sent=True, order_accepted=False, fill_mode_attempts=failed["fill_mode_attempts"])
            return stopped
        return failed
    reply = sent.reply
    retcode = _value(reply, "retcode")
    fill = validation._market_fill_observation(mt5, reply, plan.volume)
    status, filled = fill["execution_status"], fill["filled_volume"]
    order, deal = (validation._safe_int_ticket(_value(reply, name)) for name in ("order", "deal"))
    out: Dict[str, Any] = {
        **fill, "symbol": plan.symbol, "order_type": plan.order_type, "magic": plan.request["magic"], "retcode": retcode,
        "retcode_name": mt5.retcode_name(retcode), "deal": deal, "order": order, "fill_mode_attempts": sent.attempts,
    }
    if status == "unverified":
        return {
            **out, "protection_status": "protection_unverified" if plan.levels else "not_requested",
            **_how_to_find(sent.request),
        }
    others_first = plan.netting and status != "queued" and _others_came_first(
        mt5, plan, order=order, deal=deal, since=sent.sent_at,
    )
    volume = plan.volume_after(filled) if plan.netting else filled  # that the position should have now
    if status == "queued":
        found: Dict[str, Any] = {"sl_tp_result": {"status": "pending_fill" if plan.levels else "not_requested"}}
        if plan.levels:
            found["protection_status"] = "pending_fill"
    else:
        levels = {} if plan.reduces else plan.levels or plan.kept_levels
        found = protect_fill(
            mt5, side=_OPPOSITE[plan.side] if plan.reduces else plan.side, stop_loss=levels.get("sl"),
            take_profit=levels.get("tp"), symbol_info=plan.info, order=order, deal=deal, symbol=plan.symbol,
            magic=validation._safe_int_magic(plan.request.get("magic")), since=sent.sent_at,
            volume=None if others_first in ("close", "reverse") else volume, netting=plan.netting,
        )
        if levels and plan.kept_levels:  # They belong to the whole position, so it is not closed if they are lost.
            found["sl_tp_result"]["kept_from_position"] = True
    if filled and not out["price"]:
        out.update(_price_from_lists(
            mt5, plan, order=order, deal=deal, since=sent.sent_at, ticket=found.get("position_ticket"),
        ))
    if filled:
        out.update(quoted_price=quoted, slippage_points=_slippage(plan, quoted, out["price"]))
        if plan.shown.get("deviation_enforced") is not False:
            out["deviation"] = allowed
    out.update(
        bid=_value(reply, "bid") or None, ask=_value(reply, "ask") or None, comment=_value(reply, "comment"),
        mt5_request_id=_value(reply, "request_id"), type_filling_used=sent.request.get("type_filling"), **found,
    )
    _compare_volume(out, plan, volume, others_first)
    _show_levels(mt5, out, plan)
    if status == "partial":
        ticket = f" (ticket {out['position_ticket']})" if out.get("position_ticket") else ""
        stays = sent.request["type_filling"] == validation._safe_int_attr(mt5, "ORDER_FILLING_RETURN", 2)
        out.update(error_code="partially_filled", error=(
            f"Only {filled:g} of {plan.volume:g} lots were filled, and the rest {'is still waiting' if stays else 'was cancelled'}. "
            f"{'The position now has' if plan.netting else 'A position is open with'} {out.get('position_volume', filled):g} lots"
            f"{ticket}. Do not send the full volume again."
        ))
    elif status == "queued":
        out.update(error_code="order_queued", error=(
            f"The broker has taken the order{f' as number {order}' if order else ''}, but not filled it yet. {_LOOK_FIRST}"
        ))
    if others_first and not plan.reduces:
        ticket = out.get("position_ticket")
        out.update(success=False, error_code="opened_instead_of_reduced", error=(
            f"The {plan.symbol} position was smaller or gone when the order arrived. So the order has opened a new one, {plan.side} "
            f"{out['position_volume']:g} lots{f' (ticket {ticket})' if ticket else ''}, without a stop loss."
        ), remediation=(
            f"Close it with trade_close --ticket {ticket or 'TICKET'} --dry-run false, or give it a stop loss with trade_modify."
        ))
    return _with_comment_and_warnings(out, plan, sent, wanted)


def _others_came_first(
    mt5: Any, plan: OrderPlan, *, order: Optional[int], deal: Optional[int], since: float,
) -> Optional[str]:
    """What the order did to a netting position that others have opened or closed while it was on its way.

    Its deal tells that: open, close or reverse. ``plan.effect`` changes from opening to reducing then, or the other way
    round. None if the order did what was planned.
    """
    entry = deal_entry_action(getattr(deal_of_fill(mt5, order=order, deal=deal, since=since), "entry", None))
    if entry is None or (entry == "close") == plan.reduces:
        return None
    if plan.reduces:
        plan.effect, plan.held_volume = "opens", 0.0
    else:
        plan.effect = "reduces"
    return entry


def _compare_volume(out: Dict[str, Any], plan: OrderPlan, expected: float, others_first: Optional[str]) -> None:
    """Say how large the position is if other orders have changed it, too. On a netting account always."""
    how = out.get("position_ticket_resolution", {})
    held = how.get("position_volume")
    if not plan.netting:
        if held is not None and abs(held - expected) > 1e-9:
            out["position_volume"] = held
        if held is not None and held < expected - 1e-9:
            plan.warn("position_reduced", (
                f"Another request has closed a part of the position already: {held:g} of {expected:g} lots are open."
            ))
        return
    if held is None:
        held = 0.0 if others_first == "close" or out["sl_tp_result"]["status"] == "closed" else expected
    elif not how["matched"]:
        plan.warn("position_volume_differs", (
            f"The position has {held:g} lots instead of {expected:g}. Probably somebody else has traded {plan.symbol} on this "
            "account at the same time."
        ))
    out.update(position_effect=plan.effect, position_volume=held)
    if others_first and plan.reduces:
        plan.warn("reduced_instead_of_opened", (
            f"Another order had opened a {_OPPOSITE[plan.side]} position of {plan.symbol}, or made it larger, while this one was "
            f"on its way. So this one took {out['filled_volume']:g} lots from it and opened none of its own. "
            + (f"{held:g} lots are left of it." if held else "Nothing is open now.")
        ))


def _show_levels(mt5: Any, out: Dict[str, Any], plan: OrderPlan) -> None:
    """Add stop and target as the terminal shows them, and what can be lost up to the stop.

    An order that is not filled yet shows those that were sent. If the position was not found, or is closed, there are none.
    """
    result = out["sl_tp_result"]
    if not out.get("position_ticket") and out["execution_status"] != "queued":
        return
    levels = result.get("applied", {}) if out.get("position_ticket") else plan.sent_levels
    out.update(stop_loss=levels.get("sl"), take_profit=levels.get("tp"))
    if adjusted := result.get("adjustment"):
        plan.warn("broker_adjusted", "The broker has set " + " and ".join(
            f"{_LEVELS[name]} {level['applied']} instead of {level['requested']}" for name, level in adjusted.items()
        ) + ".")
    if out["filled_volume"] and out["price"] and levels.get("sl") and not plan.reduces:
        risk, _error = _estimate_order_risk_currency(
            symbol_info=plan.info, volume=min(out["filled_volume"], out.get("position_volume", plan.volume)),
            entry_price=out["price"], stop_loss=levels["sl"], side=plan.side, wrong_side_policy="secured", gateway=mt5,
        )
        out["risk_currency"] = None if risk is None else round(risk, 2)


def _slippage(plan: OrderPlan, quoted: float, price: Optional[float]) -> Optional[float]:
    """How many points a price is worse than the quoted one. Below zero it is better."""
    point = validation._safe_float_attr(plan.info, "point") or 0.0
    if not price or point <= 0:
        return None
    return round((price - quoted) / point * (1 if plan.side == "BUY" else -1), 1) + 0.0  # never -0.0


def _price_from_lists(
    mt5: Any, plan: OrderPlan, *, order: Optional[int], deal: Optional[int], since: float, ticket: Optional[int],
) -> Dict[str, Any]:
    """Some live accounts answer with a price of zero. The deal has it, and so has a position with a single deal."""
    for row in deals_of(recent_deals(mt5, since), order=order, deal=deal):
        return {"price": row.price, "price_source": "deal"}
    if ticket is not None and (not plan.netting or plan.effect == "opens"):
        position = validation._exact_ticket_row(mt5.positions_get(ticket=ticket), ticket)
        if position is not None:
            return {"price": position.price_open, "price_source": "position"}
    return {}


# --- pending orders


def _send_pending_order(mt5: Any, plan: OrderPlan, wanted: Dict[str, Any]) -> Dict[str, Any]:
    sent, failed = _submit(mt5, plan)
    if failed is not None:
        return failed
    reply = sent.reply
    retcode = _value(reply, "retcode")
    status = validation._trade_execution_status(mt5, retcode)
    filled = getattr(reply, "filled", None) is True  # It was looked up, and does not wait any more.
    out: Dict[str, Any] = {
        "success": True,
        "ticket": getattr(reply, "position", None) or _value(reply, "order"),
        "symbol": plan.symbol,
        "order_type": plan.order_type,
        "stop_limit_price": plan.request.get("stoplimit"),
        "stop_loss": plan.levels.get("sl"),
        "take_profit": plan.levels.get("tp"),
        "magic": plan.request["magic"],
        "execution_status": "accepted",
        "submission_status": status,
        "fill_status": "filled" if filled else "not_filled",
        "order_status": "filled" if filled else "working",
        "retcode": retcode,
        "retcode_name": mt5.retcode_name(retcode),
        "deal": _value(reply, "deal") or None,
        "order": _value(reply, "order"),
        "volume": _value(reply, "volume"),
        "price": _value(reply, "price") or plan.request["price"],
        "bid": _value(reply, "bid") or None,
        "ask": _value(reply, "ask") or None,
        "comment": _value(reply, "comment"),
        "mt5_request_id": _value(reply, "request_id"),
        "type_filling_used": sent.request.get("type_filling"),
        "fill_mode_attempts": sent.attempts,
        **plan.expiration_shown,
    }
    return _with_comment_and_warnings(out, plan, sent, wanted)


# --- sending


def _submit(
    mt5: Any, plan: OrderPlan, refresh_price: Optional[Callable[[Dict[str, Any]], bool]] = None,
) -> tuple[Optional[_Sent], Optional[Dict[str, Any]]]:
    """Send the order, and find out what became of it if the reply does not say so."""
    known = None if plan.tagged else order_numbers(mt5, plan.symbol)
    sent_at = broker_now_epoch()
    reply, last_error, attempts, request = _send_order_with_fill_mode_retry(
        mt5, plan.request, symbol_info=plan.info, price_refresh=refresh_price,
    )
    retcode, broker_text = _value(reply, "retcode"), _value(reply, "comment")
    said = {
        "retcode": retcode, "retcode_name": mt5.retcode_name(retcode) if retcode is not None else None,
        "broker_message": broker_text, "mt5_request_id": _value(reply, "request_id"), "fill_mode_attempts": attempts,
    }
    if retcode == ORDER_NOT_SENT and reply is not None:
        return None, {
            "success": False,
            "error": f"The order did not leave this computer. MetaTrader says: {broker_text}.",
            "error_code": "order_not_sent",
            "order_sent": False,
            "remediation": "Correct what MetaTrader names, or check that the terminal is running, and send the order again.",
            "fill_mode_attempts": attempts,
        }
    number, accepted = validation._safe_int_ticket(_value(reply, "order")), validation._retcode_is_accepted(mt5, retcode)
    # Without its number, nobody can find a waiting order again.
    unclear = reply is None or validation._ambiguous_trade_retcode(mt5, retcode) or accepted and plan.pending and not number
    # A market order that waits, or of which the broker does not say how much it has filled
    unfinished = accepted and not plan.pending and (
        validation._market_fill_observation(mt5, reply, plan.volume)["execution_status"] in ("queued", "unverified")
    )
    locked = retcode == _LOCKED  # That is most likely a refusal, but the request may have been carried out before.
    if unclear or unfinished or locked:
        found, found_by = look_up_order(
            mt5, request, sent_at=sent_at, netting=plan.netting, order=number, known=known,
            seconds=_LOCKED_SECONDS if locked else math.inf,
        )
        if found is not None:
            count_as_carried_out()
            return _Sent(found, request, attempts, sent_at, found_by), None
    if unclear:
        return None, {
            "success": False,
            "error": (
                "The outcome of the order is unknown: MetaTrader gave no clear answer. mtdata looked for the order in "
                "deals, positions and pending orders for about 4 seconds and did not find it, but it may still be carried out."
            ),
            "error_code": "order_send_ambiguous",
            "ambiguous": True,
            **_how_to_find(request),
            "last_error": _meaningful_last_error(last_error),
            "comment": request["comment"], "magic": request["magic"], "sent_at": format_epoch_utc(sent_at),
            **said,
        }
    if not accepted:
        return None, name_the_quote(mt5, plan, {**explain_refusal(retcode, broker_text), **said})
    return _Sent(reply, request, attempts, sent_at, None), None


def _how_to_find(request: Dict[str, Any]) -> Dict[str, Any]:
    """What to do if nobody knows what became of an order."""
    return {
        "remediation": (
            f"Look for an order with the comment '{request['comment']}' and the magic number {request['magic']} in "
            "trade_get_open, trade_get_pending and trade_history before you send it again."
        ),
        "related_tools": ["trade_get_open", "trade_get_pending", "trade_history"],
    }


def _send_order_with_fill_mode_retry(
    mt5: Any,
    request: Dict[str, Any],
    *,
    symbol_info: Any = None,
    price_refresh: Optional[Callable[[Dict[str, Any], Any], bool]] = None,
    max_price_retries: int = 3,
) -> tuple[Any, Any, List[Dict[str, Any]], Dict[str, Any]]:
    """Send a market order. ``price_refresh`` gets the request and the refusal, and says whether another try is fine."""
    attempts: List[Dict[str, Any]] = []
    price_changed = {
        validation._safe_int_attr(mt5, "TRADE_RETCODE_PRICE_CHANGED", 10020),
        validation._safe_int_attr(mt5, "TRADE_RETCODE_REQUOTE", 10004),
    }
    invalid_fill = validation._safe_int_attr(mt5, "TRADE_RETCODE_INVALID_FILL", 10030)
    waiting = list(dict.fromkeys([int(request["type_filling"]), *validation._candidate_fill_modes(mt5, symbol_info)]))
    request, retries = {**request, "type_filling": waiting.pop(0)}, 0
    while True:
        result, last_error = send_order_once(mt5, dict(request))
        retcode = getattr(result, "retcode", None)
        attempt: Dict[str, Any] = {"type_filling": request["type_filling"], "price_retry": retries or None}
        if result is None:
            attempt.update(error="No order_send response", last_error=last_error)
        else:
            attempt.update(
                retcode=retcode, retcode_name=mt5.retcode_name(retcode), comment=getattr(result, "comment", None),
            )
        attempts.append({name: value for name, value in attempt.items() if value is not None})
        # Only a clear refusal of the price or of the fill mode is worth another try. After anything else, a missing
        # reply above all, the broker may have the order already.
        if result is not None and retcode in price_changed and retries < max_price_retries and price_refresh is not None:
            retries += 1
            _stdlib_time.sleep(0.15)
        elif result is not None and retcode == invalid_fill and waiting:
            request["type_filling"] = waiting.pop(0)
        else:
            return result, last_error, attempts, request
        try:
            may_go_on = price_refresh is None or price_refresh(request, result) is True
        except Exception:
            logger.exception("event=order_recheck_failed symbol=%s", request.get("symbol"))
            may_go_on = False
        if not may_go_on:
            return result, last_error, attempts, request


def _value(result: Any, field: str) -> Any:
    try:
        return getattr(result, field)
    except Exception:
        return None


def _meaningful_last_error(value: Any) -> Any:
    """Drop MT5's success sentinel when an order result itself is a failure."""
    return None if validation._is_success_last_error(value) else value


def _with_comment_and_warnings(
    out: Dict[str, Any], plan: OrderPlan, sent: _Sent, wanted: Dict[str, Any],
) -> Dict[str, Any]:
    comment, applied = wanted.get("comment"), plan.request["comment"]
    out.update(broker_message=out.get("comment"), comment=applied, applied_comment=applied)
    warnings: List[Any] = list(plan.warnings)
    if comment is not None:
        out["requested_comment"] = comment
        if change := comments.comment_change(comment, applied):
            warnings.append({"code": "comment_changed", "message": change})
    if sent.found_by:
        warnings.append({"code": "reply_missing", "message": (
            f"MetaTrader gave no final answer to the order. mtdata found it by {sent.found_by}."
        )})
    if warnings:
        out["warnings"] = warnings
    return out
