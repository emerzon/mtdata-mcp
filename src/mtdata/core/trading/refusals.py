"""What MetaTrader's return codes for refused requests mean, and what to do about them."""

from __future__ import annotations

from typing import Any, Dict, NamedTuple, Optional

from ...utils.coercion import exact_integer


class Refusal(NamedTuple):
    error_code: str
    reason: str  # Follows "The broker refused the order: ".
    remedy: str
    retryable: bool = False  # The same request can succeed a moment later.


_ASK_BROKER = "Ask the broker, or use another symbol or account."
_OTHER_VOLUME = "Use a smaller volume, or close positions and cancel orders first."
# By the numbers of MetaTrader: TRADE_RETCODE_REQUOTE is 10004, and so on.
_REFUSALS = {
    10004: Refusal("requote", "the price had moved", "Try again, or allow more with --deviation.", True),
    10006: Refusal("request_rejected", "it gave no reason", "Look at the journal of the MetaTrader terminal."),
    10007: Refusal("request_cancelled", "the request was cancelled", "Look at the journal of the MetaTrader terminal."),
    10013: Refusal("invalid_request", "the request is not valid", "Look at symbols_describe for the rules of this symbol."),
    10014: Refusal("invalid_volume", "the volume is not allowed", "symbols_describe shows smallest volume and step."),
    10015: Refusal("invalid_price", "the price is not allowed", "Check the price against the current quote."),
    10016: Refusal(
        "invalid_stops", "stop loss or target are not allowed",
        "They may be on the wrong side of the price or too close to it. Look at the preview with new levels.",
    ),
    10017: Refusal("symbol_trading_disabled", "trading is switched off", _ASK_BROKER),
    10018: Refusal("market_closed", "the market is closed", "trade_session_context says when it opens."),
    10019: Refusal("not_enough_money", "there is not enough free margin", _OTHER_VOLUME),
    10020: Refusal("requote", "the price had moved", "Try again, or allow more with --deviation.", True),
    10021: Refusal("quote_unavailable", "it has no quotes at the moment", "Try again when the symbol is quoted.", True),
    10022: Refusal(
        "expiration_not_allowed", "it does not take this expiration",
        "Brokers end orders at full minutes, at least one minute ahead. Give a later time, or GTC.",
    ),
    10023: Refusal("order_changed", "the order has changed in the meantime", "Look at trade_get_pending first.", True),
    10024: Refusal("too_many_requests", "it got too many requests", "Wait a few seconds and try again.", True),
    10026: Refusal("autotrading_disabled_by_broker", "it does not allow automatic trading", _ASK_BROKER),
    10027: Refusal(
        "autotrading_disabled", "automatic trading is switched off in the terminal", 'Press "Algo Trading" in MetaTrader.',
    ),
    10028: Refusal(
        "request_locked", "the request is still being processed", "Look at trade_get_open and trade_get_pending.", True,
    ),
    10029: Refusal(
        "order_frozen", "the order or position is too close to the price to be changed", "Wait until the price has moved.", True,
    ),
    10030: Refusal("fill_mode_not_supported", "it takes none of the ways to fill an order that mtdata knows", _ASK_BROKER),
    10032: Refusal("real_account_only", "it allows this only on real accounts", _ASK_BROKER),
    10033: Refusal("too_many_pending_orders", "too many pending orders are waiting", "Cancel some of them first."),
    10034: Refusal("volume_limit_exceeded", "positions and orders would exceed its limit for this symbol", _OTHER_VOLUME),
    10035: Refusal("order_type_not_allowed", "it does not take this type of order", "Use another order type."),
    10036: Refusal("position_closed", "the position is closed already", "Look at trade_get_open."),
    10038: Refusal("invalid_volume", "the volume is larger than what is still open", "Look at trade_get_open."),
    10039: Refusal(
        "request_locked", "another order closes this position already", "Look at trade_get_open in a moment.", True,
    ),
    10040: Refusal("too_many_positions", "too many positions are open", "Close some of them first."),
    10042: Refusal("symbol_long_only", "it allows only BUY orders for this symbol", _ASK_BROKER),
    10043: Refusal("symbol_short_only", "it allows only SELL orders for this symbol", _ASK_BROKER),
    10044: Refusal("symbol_close_only", "positions in this symbol can only be closed", _ASK_BROKER),
    10045: Refusal("oldest_position_first", "the oldest position has to be closed first", "Close that one first."),
    10046: Refusal(
        "hedging_not_allowed", "it does not allow opposite positions in a symbol", "Close the other position first.",
    ),
}


def _lookup(retcode: Any) -> Optional[Refusal]:
    try:
        return _REFUSALS.get(exact_integer(retcode))
    except ValueError:
        return None


def refusal_reason(retcode: Any, comment: Any = None) -> str:
    refusal = _lookup(retcode)
    return refusal.reason if refusal else str(comment or "").strip() or f"return code {retcode}"


def explain_refusal(retcode: Any, comment: Any = None, purpose: str = "") -> Dict[str, Any]:
    """The answer for a request that the broker has clearly refused: an order, or for example to "close position 5"."""
    refusal = _lookup(retcode)
    return {
        "success": False,
        "error": f"The broker refused {f'to {purpose}' if purpose else 'the order'}: {refusal_reason(retcode, comment)}.",
        "error_code": refusal.error_code if refusal else "request_rejected",
        "remediation": refusal.remedy if refusal else "Look at the journal of the MetaTrader terminal.",
        "retryable": bool(refusal and refusal.retryable),
        "order_sent": True,
        "order_accepted": False,
    }
