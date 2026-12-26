"""What trade_place checks before an order goes out. Its preview and the live order take the same steps."""

from __future__ import annotations

import math
from contextlib import suppress
from dataclasses import dataclass, field
from statistics import median
from typing import Any, Collection, Dict, List, Optional

from ...bootstrap.settings import trade_guardrails_config
from ...shared.market_units import forex_points_per_pip
from ...utils.coercion import coerce_optional_bool, exact_integer, round_finite
from ...utils.freshness import (
    QUOTE_ORDER_MAX_AGE_SECONDS,
    format_age_seconds,
    has_known_hours,
)
from ...utils.mt5 import (
    _ensure_symbol_ready,
    _symbol_ready_guard,
    _symbol_suggestion_suffix,
    broker_now_epoch,
    describe_mt5_time_normalization,
)
from ...utils.mt5_enums import symbol_filling_modes
from ...utils.quote import (
    compute_spread_metrics,
    positive_quote_value,
    resolve_quote_tick,
    tick_value,
)
from ...utils.time import format_epoch_utc
from . import comments, common, time, validation
from .refusals import ASK_BROKER
from .safety import (
    _account_uses_hedging,
    _account_uses_netting,
    _estimate_order_risk_currency,
    _guardrail_snapshot,
    _resolve_existing_symbol_net,
    account_number,
    assess_margin_stress,
    assess_new_exposure_allowed,
    load_guardrail_book_snapshots,
    preview_trade_guardrails,
    waiting_volume,
)
from .sizing import DEFAULT_KELLY_MAX_RISK_PCT, affordable_volume

_OPPOSITE = {"BUY": "SELL", "SELL": "BUY"}
_ORDER_TYPE_CODES = {name: code for code, name in enumerate(validation._ORDER_TYPE_NAMES)}
# The ways in which a pending order can end: the constant for the request, and the flag in expiration_mode.
_EXPIRATIONS = {
    "gtc": ("ORDER_TIME_GTC", 0), "day": ("ORDER_TIME_DAY", 1), "time": ("ORDER_TIME_SPECIFIED", 2),
    "date": ("ORDER_TIME_SPECIFIED_DAY", 3),
}
# Slippage that an order allows if nobody says otherwise, in points. Where brokers enforce it, 20 points are half a
# percent for LTCUSD, but only a 25th of the usual spread of BTCUSD. With twice the spread, the price moves away by more
# between two ticks in at most 1.1% of the cases for each of 15 symbols (31% for BTCUSD with 20 points), measured on
# the later half of 99,000 M1 bars each.
_LEAST_DEVIATION = 20
# A stop below the fifth part of the price, or above five times of it, is most likely a distance that was typed instead of
# a price. In the daily bars of 14 symbols, a wide stop (three daily ranges) is less than a fifth of the price on 92% of the
# days. The price fell below a fifth within 30 days on 10 of 53,559 days, all because of stock splits.
_FAR = 5


@dataclass
class OrderPlan:
    """An order as it would be sent, and everything that speaks against it."""

    symbol: str
    order_type: str
    volume: float
    info: Any = None  # what the broker says about the symbol
    switched_on: bool = False  # The symbol was not in Market Watch before this order.
    netting: bool = False
    effect: str = "opens"  # what the order does to a netting position: opens, increases, reduces or reverses
    held_volume: float = 0.0  # of the netting position before the order
    levels: Dict[str, float] = field(default_factory=dict)  # stop and target that the order asks for
    kept_levels: Dict[str, float] = field(default_factory=dict)  # those that it takes over from the netting position
    changes: Optional[Collection[str]] = None  # The names of the new values, if this is the change of a ticket.
    request: Dict[str, Any] = field(default_factory=dict)
    tagged: bool = False  # the comment is mtdata's own, with a mark that identifies the order
    expiration_shown: Dict[str, str] = field(default_factory=dict)
    problems: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[Dict[str, str]] = field(default_factory=list)
    margin_level_after: Optional[float] = None  # in percent, once the order is filled; None if that is not known
    shown: Dict[str, Any] = field(default_factory=dict)  # what the preview says about the order

    @property
    def pending(self) -> bool:
        return self.order_type in validation._PENDING_ORDER_TYPES

    @property
    def side(self) -> str:
        return self.order_type.partition("_")[0]

    @property
    def quote_side(self) -> str:
        """The side of the quote that fills a pending order, or that would close the position."""
        return "ask" if self.pending == (self.side == "BUY") else "bid"

    @property
    def reduces(self) -> bool:
        return self.effect == "reduces"

    @property
    def sent_levels(self) -> Dict[str, float]:
        """Stop and target of the request."""
        return {**self.kept_levels, **self.levels}

    def volume_after(self, filled: Optional[float] = None) -> float:
        """Volume of the netting position after a fill, of the whole order if nothing else is given."""
        filled = self.volume if filled is None else filled
        return round(abs(self.held_volume + (filled if self.effect in ("opens", "increases") else -filled)), 8)

    def refuse(self, code: str, text: str, remedy: Optional[str] = None, **details: Any) -> None:
        self.problems.append({"error_code": code, "error": text, "remediation": remedy, **details})

    def refused(self, *codes: str) -> bool:
        return any(problem["error_code"] in codes for problem in self.problems)

    def is_new(self, name: str) -> bool:
        """Whether this request sets ``stop_loss`` or ``take_profit``, and does not only leave it as it is."""
        level = {"stop_loss": "sl", "take_profit": "tp"}[name]
        return level in self.levels and (self.changes is None or name in self.changes)

    def warn(self, code: str, text: str) -> None:
        self.warnings.append({"code": code, "message": text})


def refusal(problems: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The answer for an order that is not sent. It names all reasons at once."""
    answer: Dict[str, Any] = {"success": False}
    for problem in reversed(problems):  # Of two details with the same name, that of the first problem counts.
        answer.update({key: value for key, value in problem.items() if value is not None})
    answer["error"] = " ".join(problem["error"] for problem in problems)
    answer["blockers"] = [code for problem in problems for code in problem.get("blockers") or [problem["error_code"]]]
    remedies = dict.fromkeys(problem["remediation"] for problem in problems if problem.get("remediation"))
    if remedies:
        answer["remediation"] = " ".join(remedies)
    return answer


def prepare_order(
    mt5: Any,
    *,
    symbol: str,
    volume: float,
    order_type: str,
    price: Optional[float] = None,
    stop_limit_price: Optional[float] = None,
    stop_loss: Optional[float] = None,
    take_profit: Optional[float] = None,
    expiration: Any = None,
    comment: Optional[str] = None,
    magic: Optional[int] = None,
    deviation: Optional[int] = None,
    require_stop_loss: bool = False,
    tag: Optional[str] = None,
    dry_run: bool = False,
) -> OrderPlan:
    """Check an order and build the request for it. Nothing is sent.

    All problems are collected, not only the first one. A preview hides the symbol again if it was not in Market Watch.
    """
    trade_guardrails_config.renew()
    plan = OrderPlan(symbol, order_type, volume)
    wanted = {
        "price": price, "stop_limit_price": stop_limit_price, "stop_loss": stop_loss, "take_profit": take_profit,
        "expiration": expiration, "comment": comment, "magic": magic, "deviation": deviation,
        "require_stop_loss": require_stop_loss, "tag": tag, "dry_run": dry_run,
    }
    plan.info = mt5.symbol_info(symbol)
    if plan.info is None:
        plan.refuse(
            "symbol_not_found",
            f"The broker does not know the symbol {symbol}.{_symbol_suggestion_suffix(symbol, gateway=mt5)}",
            "Use symbols_list to find the broker's exact name of the symbol.", related_tools=["symbols_list"],
        )
    elif getattr(plan.info, "visible", True):
        _check(mt5, plan, **wanted)
    elif dry_run:
        with _symbol_ready_guard(symbol, plan.info, gateway=mt5) as (not_ready, _info):
            _check_new_symbol(mt5, plan, not_ready, wanted)
    else:
        plan.switched_on = True
        _check_new_symbol(mt5, plan, _ensure_symbol_ready(symbol, gateway=mt5), wanted)
    return plan


def _check_new_symbol(mt5: Any, plan: OrderPlan, not_ready: Optional[str], wanted: Dict[str, Any]) -> None:
    """A symbol that has just been switched on knows its prices only now."""
    if not_ready:
        plan.refuse("symbol_unavailable", not_ready)
        return
    plan.info = mt5.symbol_info(plan.symbol) or plan.info
    _check(mt5, plan, **wanted)


def _check(
    mt5: Any, plan: OrderPlan, *, price: Any, stop_limit_price: Any, stop_loss: Any, take_profit: Any, expiration: Any,
    comment: Optional[str], magic: Optional[int], deviation: Optional[int], require_stop_loss: bool, tag: Optional[str],
    dry_run: bool,
) -> None:
    account, account_state, account_block = _assess_order_account_state(mt5)
    plan.netting = _account_uses_netting(account)
    lots, problem = validation._validate_volume(plan.volume, plan.info)
    if problem:
        plan.refuse("invalid_volume", f"{problem[0].upper()}{problem[1:]}.")
    plan.volume = lots or plan.volume
    positions = mt5.positions_get(symbol=plan.symbol)
    if positions is None and plan.netting:
        problem = validation.snapshot_unavailable_error(
            mt5, snapshot="positions", context="tell what this order does to the position",
        )
        plan.refuse(problem.pop("error_code"), problem.pop("error"), **problem)
    held_side, held_volume = _resolve_existing_symbol_net(symbol=plan.symbol, existing_positions=positions)
    opposite = held_volume if held_side == _OPPOSITE[plan.side] else 0.0
    if plan.netting and held_side and not plan.pending:
        plan.held_volume = held_volume
        plan.effect = (
            "increases" if held_side == plan.side else "reduces" if plan.volume <= held_volume + 1e-9 else "reverses"
        )
    if account_block is not None:
        _refuse_for_account(plan, account_block)
    _check_permissions(mt5, plan, account, positions, opposite)
    if _account_uses_hedging(account):
        _name_opposite_positions(plan, positions)

    entry = _check_prices(plan, price, stop_limit_price, stop_loss, take_profit)
    _check_protection(plan, positions, require_stop_loss)
    quote = _check_quote(mt5, plan)
    if not plan.pending:
        entry = quote.get("ask" if plan.side == "BUY" else "bid")
    if quote:
        _check_levels(plan, entry, quote)
    if entry:
        _check_money(mt5, plan, account, entry, opposite, dry_run=dry_run)
    if dry_run and quote and not plan.pending:
        _compare_spread(mt5, plan, quote)
    deviation = _allowed_slippage(plan, deviation, quote)
    _check_guardrails(mt5, plan, account, entry, deviation)
    _build_request(mt5, plan, entry, comment, magic, deviation, expiration, tag)
    plan.shown["account_state"] = account_state


# --- the account


def _assess_order_account_state(
    mt5: Any, *, preflight: Optional[Dict[str, Any]] = None,
) -> tuple[Any, Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Return the account, what its state means for new orders, and the refusal if it does not allow them."""
    try:
        account = mt5.account_info()
    except Exception:
        account = None
    if account is None:
        block = validation.snapshot_unavailable_error(
            mt5, snapshot="account", context="tell whether the account can take a new order",
        )
        return None, {"blockers": ["account_snapshot_unavailable"]}, block

    margin_stress = assess_margin_stress(account)
    margin_free = account_number(account, "margin_free")
    trade_allowed = coerce_optional_bool(getattr(account, "trade_allowed", None))
    if preflight is None:
        try:
            preflight = mt5.build_trade_preflight(account_info=account)
        except Exception:
            preflight = None
    preflight = preflight if isinstance(preflight, dict) else {}
    # A legacy gateway may supply only execution_ready. An explicitly unknown
    # strict flag cannot be overridden by the less restrictive flag.
    ready = preflight.get("execution_ready_strict", preflight.get("execution_ready"))
    if preflight.get("execution_blockers") or preflight.get("execution_ready") is False:
        ready = False
    allowed, basis, _ = assess_new_exposure_allowed(
        broker_trade_allowed=trade_allowed, margin_status=margin_stress.get("status"), execution_ready_strict=ready,
        trading_enabled=trade_guardrails_config.trading_enabled,
    )
    reasons: Dict[str, str] = {}
    if trade_allowed is False:
        reasons["account_trading_disabled"] = "The broker has disabled trading for this account."
    elif trade_allowed is None:
        reasons["account_trading_unverified"] = "The terminal does not say whether this account may trade."
    elif ready is not True:
        reasons["execution_not_ready"] = " ".join(
            preflight.get("execution_blockers") or ["The terminal is not ready to trade."]
        )
    if margin_free is not None and margin_free <= 0:
        reasons["no_free_margin"] = "The account has no free margin."
    if margin_stress.get("status") == "critical":
        level, free_is_short = margin_stress.get("margin_level_pct"), margin_stress["reasons"][0].startswith("free_margin")
        reasons["critical_margin_stress"] = (
            f"The margin level is {level:g}%, so mtdata opens nothing more." if level and not free_is_short
            else "The margin of the account is used up."
        )
    elif margin_stress.get("status") == "unknown":
        reasons["margin_state_unverified"] = "The terminal does not report the margin of the account."
    state = {
        "margin_free": margin_free, "margin_stress": margin_stress, "blockers": list(reasons),
        "new_exposure_allowed": allowed, "trade_allowed_basis": basis, "broker_trade_allowed": trade_allowed,
    }
    state = {key: value for key, value in state.items() if value is not None}
    if not reasons:
        return account, state, None
    guidance = common._build_trade_preflight_guidance(preflight) if "execution_not_ready" in reasons else []
    return account, state, {
        "error": " ".join(reasons.values()),
        "error_code": "trade_blocked_account_state",
        "blockers": list(reasons),
        "margin_free": margin_free,
        "margin_stress": margin_stress,
        "remediation": " ".join(guidance) or "Close or reduce positions, or add funds, and look at trade_account_info.",
    }


def _refuse_for_account(plan: OrderPlan, block: Dict[str, Any]) -> None:
    """A full margin must not keep anybody from reducing a netting position."""
    margin_only = {"no_free_margin", "critical_margin_stress"}
    if plan.reduces and set(block.get("blockers") or [block["error_code"]]) <= margin_only:
        return
    details = {key: value for key, value in block.items() if key not in ("error", "error_code", "success")}
    plan.refuse(block["error_code"], block["error"], **details)


def _check_permissions(mt5: Any, plan: OrderPlan, account: Any, positions: Any, opposite: float) -> None:
    """Refuse what the settings of the symbol forbid. A broker that leaves a setting out may allow everything."""
    forbidden = validation.direction_problem(mt5, plan.info, plan.side)
    if forbidden and (not plan.reduces or forbidden[0] == "symbol_trading_disabled"):
        plan.refuse(*forbidden, ASK_BROKER)
    if not validation.allows_order_type(plan.info, plan.order_type):
        plan.refuse(
            "order_type_not_allowed", f"The broker does not take {plan.order_type} orders for {plan.symbol}.",
            "Use another order type, symbol or account.",
        )
    orders = mt5.orders_get() if plan.pending or validation.volume_limit(plan.info) else ()
    room = validation.volume_room(mt5, plan.info, plan.side, positions, orders)
    closes = opposite if plan.netting and not plan.pending else 0.0
    if room is not None and max(0.0, plan.volume - closes) > room + 1e-9:
        plan.refuse("volume_limit_exceeded", validation.describe_volume_room(plan.info, room))
    most = validation._safe_int_attr(account, "limit_orders", 0)
    if plan.pending and 0 < most <= len(orders or ()):
        plan.refuse(
            "too_many_pending_orders", f"The broker allows {most} pending orders at a time, and that many are waiting.",
        )


def _name_opposite_positions(plan: OrderPlan, positions: Any) -> None:
    """On a hedging account, an order closes nothing. Whoever expects that pays for a second position."""
    held = [row for row in positions or () if validation._resolve_position_side(row) == _OPPOSITE[plan.side]]
    if not held:
        return
    named = ", ".join(f"{_OPPOSITE[plan.side]} {row.volume:g} {plan.symbol} (ticket {row.ticket})" for row in held[:3])
    more = f" and {len(held) - 3} more" if len(held) > 3 else ""
    plan.warn("opposite_position", (
        f"You have {named}{more}. This order opens another position, and does not close {'them' if len(held) > 1 else 'it'}. "
        "Use trade_close for that."
    ))


# --- prices and levels


def _check_prices(plan: OrderPlan, price: Any, stop_limit_price: Any, stop_loss: Any, take_profit: Any) -> Optional[float]:
    """Round the prices as the broker wants them. Return the entry price of a pending order."""
    context = validation._symbol_price_context(plan.info)

    def rounded(name: str, value: Any, code: str) -> Optional[float]:
        if value is None:
            return None
        result = validation._normalize_price_for_symbol(value, point=context["price_increment"], digits=context["digits"])
        if result is None:
            plan.refuse(code, f"{name} must be a price above zero, not {value}.")
        elif abs(result - float(value)) > context["price_increment"] * 0.1:
            plan.warn("price_rounded", (
                f"{name} {value} is sent as {result}, because the price moves in steps of {context['price_increment']:g}."
            ))
        return result

    levels = {
        "sl": rounded("stop_loss", stop_loss or None, "invalid_stop_loss"),
        "tp": rounded("take_profit", take_profit or None, "invalid_take_profit"),
    }
    plan.levels = {name: level for name, level in levels.items() if level is not None}
    if not plan.pending:
        return None
    trigger = rounded("price", price, "invalid_pending_price")
    limit = rounded("stop_limit_price", stop_limit_price, "invalid_stop_limit_price")
    plan.shown["stop_limit_price"] = limit
    plan.request.update({"price": trigger, "stoplimit": limit})
    return limit or trigger


def _check_protection(plan: OrderPlan, positions: Any, require_stop_loss: bool) -> None:
    """Demand a stop, and mind that a netting position has one stop and one target for everything.

    MetaTrader gives such a position the levels of the latest order, and none if the order has none.
    """
    held = next(iter(positions or ()), None) if plan.netting else None
    sl, tp = validation._position_protection_levels(held) if held is not None else (None, None)
    ticket = validation._safe_int_ticket(getattr(held, "ticket", None))
    if plan.effect in ("increases", "reduces"):
        if plan.levels:
            plan.refuse(
                "netting_position_protection_conflict",
                f"{plan.symbol} already has a position, and on this account its stop and target count for all of it.",
                "Leave stop_loss and take_profit out: the position keeps its own. "
                f"To move them, use trade_modify --ticket {ticket}.",
            )
        elif plan.effect == "increases":
            plan.kept_levels = {name: level for name, level in (("sl", sl), ("tp", tp)) if level is not None}
            if sl is None and require_stop_loss:
                plan.refuse(
                    "position_without_stop_loss",
                    f"The {plan.symbol} position has no stop loss, and this order would make it larger.",
                    f"Set one first with trade_modify --ticket {ticket} --stop-loss PRICE, or set require_stop_loss=false.",
                )
                return
            if sl is None:
                plan.warn("no_stop_loss", "The position has no stop loss, so nothing limits its loss.")
            if plan.kept_levels:
                plan.warn("position_levels_kept", (
                    f"The order adds to the {plan.symbol} position. Its {_in_words(sl, tp)} then "
                    f"{'counts' if len(plan.kept_levels) == 1 else 'count'} for all {plan.volume_after():g} lots."
                ))
        return
    if plan.refused("invalid_stop_loss"):  # It has one, but that is no price.
        return
    if "sl" not in plan.levels:
        if require_stop_loss:
            plan.refuse(
                "missing_stop_loss", "The order has no stop_loss.",
                "Give a stop_loss price, or set require_stop_loss=false if you really want none. "
                "trade_risk_analyze finds a volume that fits the distance of the stop.",
                related_tools=["trade_risk_analyze", "forecast_barrier_optimize"],
            )
        else:
            plan.warn("no_stop_loss", "The order has no stop loss, so nothing limits the loss.")
    elif "tp" not in plan.levels:
        plan.warn("no_take_profit", "The order has no take_profit. The position ends at its stop, or when you close it.")
    side = validation._resolve_position_side(held) if held is not None and plan.pending else None
    reduces = side == _OPPOSITE[plan.side] and plan.volume <= validation._safe_float_attr(held, "volume") + 1e-9
    if side and not reduces and (sl or tp or plan.levels):
        then = (
            f"the whole position gets the {_in_words(plan.levels.get('sl'), plan.levels.get('tp'))} of this order"
            if plan.levels else "the position loses them, because this order has none"
        )
        plan.warn("position_levels_replaced", (
            f"{plan.symbol} already has a position with {_in_words(sl, tp) or 'neither stop nor target'}. "
            f"When this order is filled, {then}."
        ))


def _in_words(sl: Optional[float], tp: Optional[float]) -> str:
    return " and ".join(f"{name} {level}" for name, level in (("stop loss", sl), ("target", tp)) if level)


def _check_quote(mt5: Any, plan: OrderPlan) -> Dict[str, float]:
    """Return bid and ask if they are good enough to judge the order by.

    If the broker does not take the order at any time, it does not help to wait for the market to open.
    """
    for_good = plan.refused("order_type_not_allowed", *validation.DIRECTION_CODES.values())
    now = broker_now_epoch()
    tick, source = resolve_quote_tick(mt5, plan.symbol, mt5.symbol_info_tick(plan.symbol), now_epoch=now)
    context = common.build_trade_quote_context(plan.symbol, tick, now_epoch=now, source_metadata=source)
    bid, ask = (validation.coerce_finite_float(tick_value(tick, name)) for name in ("bid", "ask"))
    pip = _points_per_pip(plan)
    spread = compute_spread_metrics(bid, ask, point=getattr(plan.info, "point", None), points_per_pip=pip)
    width = "spread_pips" if pip else "spread_points"
    plan.shown.update({
        "bid": bid or None, "ask": ask or None, "quote_context": context,
        width: round(spread[width], 1) if spread[width] is not None else None,
    })
    if not bid or not ask:
        if not for_good:
            plan.refuse(
                "quote_unavailable", f"There is no complete quote of {plan.symbol} at the moment.",
                "Try again when the symbol is quoted. trade_session_context says when its market opens.",
            )
        return {}
    if not spread["spread_valid"]:
        plan.refuse(
            "invalid_market_quote", f"The quote of {plan.symbol} is crossed: the ask {ask} lies below the bid {bid}.",
            "Try again in a moment.",
        )
        return {}
    if context.get("usable_for_live_trading") is not True and not for_good:
        code, text, remedy = _why_quote_is_unusable(plan.symbol, context)
        if plan.pending:
            # The broker compares the price with its own quote, and some take pending orders while the market is closed.
            plan.warn(code, f"{text} The broker may refuse the order until new quotes arrive.")
        else:
            plan.refuse(
                code, text, remedy, market_status=context.get("market_status"),
                next_market_open=context.get("assumed_closure_end") if has_known_hours(plan.symbol, plan.info) else None,
            )
    return {"bid": bid, "ask": ask}


def _compare_spread(mt5: Any, plan: OrderPlan, quote: Dict[str, float]) -> None:
    """Warn if the spread is far above the usual one of the last day.

    In the stored bars of the major currency pairs that is so in 4% of all minutes, nearly all of them in the hour after
    the daily break. An order then costs 3 to 12 basis points instead of 0.1. For crypto, US500 and TSLA it hardly occurs.
    """
    point = validation._safe_float_attr(plan.info, "point") or 0.0
    try:
        # Bars hold the lowest spread of their minute, which can be 0 on accounts with raw spreads.
        # Not with the loader of candles, which brings the libraries for analysis along. A preview would wait for them.
        usual = float(median(mt5.copy_rates_from_pos(plan.symbol, mt5.TIMEFRAME_M1, 0, 1440)["spread"]))
    except Exception:
        return
    now = round((quote["ask"] - quote["bid"]) / point, 1) if point > 0 else 0.0
    if not math.isfinite(usual) or now < 10 or now <= 5 * usual:
        return
    entry = quote["ask"] if plan.side == "BUY" else quote["bid"]
    extra = _estimate_order_risk_currency(
        symbol_info=plan.info, volume=plan.volume, entry_price=entry, side="BUY", gateway=mt5,
        stop_loss=entry - (now - usual) * point,
    )[0]
    plan.warn("wide_spread", (
        f"The spread is {now:.0f} points. In most minutes of the last day it came down to {usual:.0f}{' or less' if usual > 0 else ''}."
        + (f" This order costs about {extra:,.2f} more than at such a moment." if extra else "")
        + " Consider waiting, or a limit order."
    ))


def _allowed_slippage(plan: OrderPlan, deviation: Optional[int], quote: Dict[str, float]) -> int:
    """Points that the price may be worse than the quote. Only brokers with instant or request execution mind it."""
    enforced = {0: True, 1: True, 2: False, 3: False}.get(validation._safe_int_attr(plan.info, "trade_exemode", -1))
    plan.shown["deviation_enforced"] = enforced
    if deviation is not None:
        if enforced is False and not plan.pending:
            plan.warn("deviation_has_no_effect", (
                f"The broker fills orders for {plan.symbol} at its own price, so deviation does not limit the slippage."
            ))
        return deviation
    point = validation._safe_float_attr(plan.info, "point") or 0.0
    spread = (quote["ask"] - quote["bid"]) / point if quote and point > 0 else 0.0
    allowed = max(_LEAST_DEVIATION, math.ceil(2 * spread - 1e-6))
    config = _guardrail_snapshot(trade_guardrails_config)
    most = config.safety_max_deviation
    return allowed if most is None else min(allowed, int(most))


def _why_quote_is_unusable(symbol: str, context: Dict[str, Any]) -> tuple[str, str, str]:
    age = context.get("data_age_seconds")
    old = f"The last quote of {symbol} {f'is {format_age_seconds(math.ceil(age))} old' if age is not None else 'has no time'}."
    reason = str(context.get("market_status_reason") or "")
    if context.get("timestamp_in_future"):
        text = str(context.get("timestamp_warning") or old)
        return "quote_timestamp_in_future", text, "Correct the clock of this computer."
    if context.get("assumed_closure_end"):
        why = {"weekend": " for the weekend", "holiday": " for a holiday"}.get(reason, "")
        code = f"market_closed_{reason}" if why else "market_closed"
        opens = context["assumed_closure_end"]
        if has_known_hours(symbol):
            return code, f"The market of {symbol} is closed{why} until {opens}.", f"Try again after {opens}."
        return code, f"The market of {symbol} is closed{why} and does not open before {opens}.", (
            "Try again when it is open. market_status shows in next_open when that usually is."
        )
    if isinstance(context.get("quote_source_conflict"), dict):
        text = f"The terminal shows two different quotes of {symbol} for the same moment."
        return "quote_source_conflict", text, "Try again in a moment."
    if context.get("send_path_tick_fresh") is False and age is not None and age <= QUOTE_ORDER_MAX_AGE_SECONDS:
        text = f"The terminal still shows an old price of {symbol}, although newer quotes have arrived."
        return "quote_stale", text, "Try again in a moment."
    return "quote_stale", f"{old} Orders need one of the last {QUOTE_ORDER_MAX_AGE_SECONDS} s.", (
        "Try again when the next quote arrives. trade_session_context says whether the market is open."
    )


def _check_levels(plan: OrderPlan, entry: Optional[float], quote: Dict[str, float]) -> None:
    """Compare entry, stop and target with the market, by the rules that a broker applies to new prices.

    The broker's minimum distance is trade_stops_level. The freeze level only concerns the prices that an order or
    position has already, see ``check_change``.
    """
    name = plan.quote_side
    spread = quote["ask"] - quote["bid"] if quote.get("ask") and quote.get("bid") else None
    if not plan.pending:
        check_stop_and_target(plan, quote[name], name, entry, spread)
        return
    sign = 1 if plan.side == "BUY" else -1
    trigger, limit = plan.request["price"], plan.request["stoplimit"]
    if not entry or not trigger:
        return
    better = plan.order_type in ("BUY_LIMIT", "SELL_LIMIT")  # A limit waits for a better price, a stop for a worse one.
    direction = -sign if better else sign
    _check_distance(plan, "invalid_pending_price", "price", trigger, quote[name], name, direction, may_touch=True)
    if limit and sign * (trigger - limit) < -_tolerance(plan):
        plan.refuse("invalid_stop_limit_price", (
            f"stop_limit_price {limit} must not be {'above' if sign > 0 else 'below'} price {trigger} for {plan.order_type}."
        ))
    check_stop_and_target(plan, entry, "entry price", entry, spread)


def check_stop_and_target(
    plan: OrderPlan, closes_at: float, name: str, entry: Optional[float] = None, spread: Optional[float] = None,
) -> None:
    """Measure stop and target from the price that would close the position now, or from the entry of a pending order.

    A target of a new order also has to lie beyond ``entry``, not just within the spread.
    """
    sign = 1 if plan.side == "BUY" else -1
    sl, tp = plan.sent_levels.get("sl"), plan.sent_levels.get("tp")
    far_stop, far_target = (
        _far_from(level, closes_at) if level is not None and plan.is_new(what) else None
        for what, level in (("stop_loss", sl), ("take_profit", tp))
    )
    if far_stop:
        none = "set require_stop_loss=false" if plan.changes is None else "pass clear_stop_loss=true"
        plan.refuse(
            "stop_loss_too_far", f"stop_loss {sl} is {far_stop} the {name} {closes_at}, so it would protect nothing.",
            f"Give the price of the stop, not its distance. If you want no stop, {none}.",
        )
    elif sl is not None:
        _check_distance(plan, "invalid_stop_loss", "stop_loss", sl, closes_at, name, -sign)
        distance = sign * (closes_at - sl)
        # The entry of a waiting order can come close to a stop that stays, too.
        if spread is not None and (plan.pending or plan.is_new("stop_loss")) and 0 < distance <= spread + _tolerance(plan):
            digits = validation._safe_int_attr(plan.info, "digits", 5)
            plan.warn("stop_within_spread", (
                f"The stop lies {distance:.{digits}f} from the {name}, and the spread is {spread:.{digits}f}, so "
                + ("it can be hit as soon as the order is filled, for more than the risk that is shown."
                   if plan.pending else "the next quotes can hit it.")
            ))
    advice = "Give the price of the target, not its distance." if far_target else None
    if tp is not None and entry is not None and sign * (tp - entry) <= _tolerance(plan):
        plan.refuse("invalid_take_profit", (
            f"take_profit {tp} must be {'above' if sign > 0 else 'below'} the entry price {entry} for {plan.order_type}, "
            "or it closes the trade with a loss."
        ), advice or _move_first(plan))
    elif tp is not None:
        _check_distance(plan, "invalid_take_profit", "take_profit", tp, closes_at, name, sign)
        if far_target:
            plan.warn("take_profit_too_far", (
                f"take_profit {tp} is {far_target} the {name} {closes_at}, so it will hardly ever be reached. {advice}"
            ))


def _far_from(level: float, price: float) -> Optional[str]:
    """How far a level lies from the price if that is too far to be meant, in words such as '98% below'."""
    if price <= 0 or price / _FAR <= level <= price * _FAR:
        return None
    return f"{min(99, round(100 - level / price * 100))}% below" if level < price else f"{level / price:,.0f} times"


def name_the_quote(
    mt5: Any, plan: OrderPlan, refused: Dict[str, Any], names: Collection[str] = ("price", "stop_loss", "take_profit"),
) -> Dict[str, Any]:
    """Say which of the prices in ``names`` the market has reached, if the broker has refused them although they were right."""
    sign, quote, levels = 1 if plan.side == "BUY" else -1, None, plan.sent_levels
    if refused["error_code"] == ("invalid_price" if plan.pending else "invalid_stops"):
        with suppress(Exception):  # The request is out. Nothing may keep its answer from the user now.
            quote = positive_quote_value(tick_value(mt5.symbol_info_tick(plan.symbol), plan.quote_side))
    prices = [("stop_loss", levels.get("sl"), sign), ("take_profit", levels.get("tp"), -sign)]
    if plan.pending:  # The market comes to a limit from the better side, and to a stop from the worse one.
        prices = [("price", plan.request.get("price"), sign if plan.order_type in ("BUY_LIMIT", "SELL_LIMIT") else -sign)]
    for name, price, towards in prices:
        if quote and price is not None and name in names and towards * (quote - price) <= _tolerance(plan):
            return {
                **refused, "error": f"{refused['error']} The {plan.quote_side} is {quote} now and has reached {name} {price}.",
                "remediation": "Look whether the trade still makes sense now, and choose new prices.",
            }
    return refused


def check_change(plan: OrderPlan, current: Dict[str, Any], tick: Any) -> None:
    """Check the new prices of a position or a waiting order. ``current`` are the prices that it has now.

    As long as the market is within the freeze level of one of those, the broker allows no change.
    """
    quote, name = dict(zip(("bid", "ask"), validation._tick_bid_ask(tick))), plan.quote_side
    if (quote[name] or 0.0) <= 0:
        plan.refuse(
            "quote_unavailable", f"There is no {name} for {plan.symbol} at present, so the new prices cannot be checked.",
        )
        return
    points = max(0, validation._safe_int_attr(plan.info, "trade_freeze_level", 0))
    distance = points * validation._safe_float_attr(plan.info, "point")
    for what, price in current.items():
        if price and abs(quote[name] - price) < distance - _tolerance(plan):
            plan.refuse("order_frozen", (
                f"The {name} {quote[name]} is within {points} points of the current {what} {price}. "
                "The broker allows no change until the price has moved away."
            ))
    _check_levels(plan, plan.request.get("stoplimit") or plan.request.get("price"), quote)


def _move_first(plan: OrderPlan) -> Optional[str]:
    return "This level belongs to the position. Move it first with trade_modify." if plan.kept_levels else None


def _tolerance(plan: OrderPlan) -> float:
    point = validation._safe_float_attr(plan.info, "point")
    return point * 0.1 if point > 0 else 1e-9


def _check_distance(
    plan: OrderPlan, code: str, what: str, value: float, reference: float, name: str, direction: int, *,
    may_touch: bool = False,
) -> None:
    """Refuse a price on the wrong side of another one, or closer to it than the broker allows.

    An entry price ``may_touch`` the market if no distance is asked for: the order then waits for the next quote. That caps
    the price, which market orders cannot do at brokers with market execution.
    """
    points = max(0, validation._safe_int_attr(plan.info, "trade_stops_level", 0))
    distance = points * validation._safe_float_attr(plan.info, "point")
    plan.shown["min_distance_points"] = points or None
    gap, may_touch = direction * (value - reference), may_touch and not points
    if gap < -_tolerance(plan) if may_touch else gap <= _tolerance(plan):
        side = "above" if (direction > 0) != may_touch else "below"
        plan.refuse(code, (
            f"{what} {value} must {'not ' if may_touch else ''}be {side} the {name} {reference} for {plan.order_type}."
        ), _move_first(plan))
    elif gap < distance - _tolerance(plan):
        nearest = round(reference + direction * distance, 10)
        plan.refuse(code, (
            f"{what} {value} is too close to the {name} {reference}: the broker wants at least {points} points. "
            f"The nearest price is {nearest}."
        ), _move_first(plan))


# --- money


def _check_money(
    mt5: Any, plan: OrderPlan, account: Any, entry: float, opposite: float, *, dry_run: bool = False,
) -> None:
    """Risk at the stop, gain at the target, and margin, in the currency of the account."""
    protection = plan.sent_levels
    lots = plan.volume_after() if plan.effect == "reverses" else plan.volume
    equity = account_number(account, "equity")
    risk, reward = (
        _estimate_order_risk_currency(
            symbol_info=plan.info, volume=lots, entry_price=entry, stop_loss=level, side=side,
            tick_value_role=role, gateway=mt5,
        )[0] if level is not None else None
        for level, side, role in (
            (protection.get("sl"), plan.side, "risk"), (protection.get("tp"), _OPPOSITE[plan.side], "reward"),
        )
    )
    share = judge_loss(plan, risk, equity)
    plan.shown["candidate_risk"] = {name: value for name, value in {
        "risk_currency": round_finite(risk, 2) if risk is not None else None,
        "risk_pct_of_equity": round_finite(share, 2) if share is not None else None,
        "reward_currency": round_finite(reward, 2) if reward is not None else None,
        "reward_risk_ratio": round(reward / risk, 2) if risk and reward else None,
        **(_usual_commission(mt5, plan, account, entry, lots, risk, reward) if dry_run and not plan.reduces else {}),
    }.items() if value is not None} or None
    if plan.reduces:
        return
    free, check = account_number(account, "margin_free"), None if plan.pending else _terminal_check(mt5, plan, entry)
    if check is not None:
        margin, freed = max(0.0, check.margin - (account_number(account, "margin") or 0.0)), 0.0
    else:
        margin, freed = margin_need(mt5, plan, entry, opposite)
    if margin is None:
        plan.warn("margin_unknown", "MetaTrader does not say how much margin the order needs, so it may be too much.")
        return
    plan.shown.update(margin_required=round(margin, 2), margin_free=round_finite(free, 2) if free is not None else None)
    if check is None and free is not None and margin > free + freed:
        fits = affordable_volume(
            lambda lots: _margin(mt5, plan.side, plan.symbol, lots, entry), max(0.0, plan.volume - opposite),
            free_margin=free + freed,
            step=validation._safe_float_attr(plan.info, "volume_step"), minimum=validation._safe_float_attr(plan.info, "volume_min"),
        )
        then = " once the old position is closed" if freed else ""
        plan.refuse(
            "margin_insufficient", f"The order needs {margin:,.2f} of margin, and only {free + freed:,.2f} is free{then}.",
            f"At most {fits + opposite:g} lots fit the free margin, and then nothing is left for a move against you. "
            "trade_risk_analyze finds a volume that fits your stop." if fits else "Close or reduce positions, or add funds.",
            margin_required=round(margin, 2), margin_free=round(free + freed, 2),
        )
        return
    if check is not None:
        level = check.margin_level or math.inf
    else:
        level = level_after(account, *margin_need(mt5, plan, entry, opposite, worst=True))
    plan.margin_level_after = level
    if level is None or math.isinf(level):
        return
    plan.shown["margin_level_after_pct"] = round(level, 1)
    after = assess_margin_stress(account, margin=equity / level * 100.0)
    if after["status"] in ("critical", "stressed"):
        then = " mtdata opens nothing more then, and the broker may close positions soon."
        plan.warn(f"margin_{after['status']}_after", (
            f"With this order the margin level falls to {level:.0f}%.{then if after['status'] == 'critical' else ''}"
        ))


def _usual_commission(
    mt5: Any, plan: OrderPlan, account: Any, entry: float, lots: float, risk: Optional[float], reward: Optional[float],
) -> Dict[str, Optional[float]]:
    """What the account has paid so far for opening and closing so many lots, and what that leaves of the ratio.

    Live orders do not wait for it, because it means reading the deals of a year. The limits judge the risk without it.
    """
    from ...analytics.trade_costs import round_trip_commission

    paid = lots * (round_trip_commission(account, plan.symbol, plan.info, entry, mt5) or 0.0)
    if not paid:
        return {}
    return {
        "commission_currency": round_finite(paid, 2),
        "reward_risk_after_commission": round((reward - paid) / (risk + paid), 2) if risk and reward else None,
    }


def _terminal_check(mt5: Any, plan: OrderPlan, entry: float) -> Any:
    """What the terminal expects the account to be like after a market order, None if it does not say. Nothing is sent.

    It knows which positions cover each other and need no margin then. Its verdict on the order does not count: it finds
    nothing wrong while the market is closed. Stop and target are left out, because with wrong ones it gives no figures.
    """
    try:
        check = mt5.order_check({
            "action": mt5.TRADE_ACTION_DEAL, "symbol": plan.symbol, "volume": plan.volume, "type": _type_code(mt5, plan),
            "price": entry, "type_time": mt5.ORDER_TIME_GTC, "type_filling": _type_filling(mt5, plan),
        })
    except Exception:
        return None
    known = check is not None and exact_integer(check.retcode) == 0
    return check if known and None not in (account_number(check, "margin"), account_number(check, "margin_level")) else None


def judge_loss(plan: OrderPlan, loss: Optional[float], equity: Optional[float]) -> Optional[float]:
    """Refuse a new stop at which more than the whole account would be lost, and warn if it costs more than usual.

    Return the loss in percent of the equity, None if that is not known.
    """
    if loss is None or not equity or equity <= 0:
        return None
    share, too_far = loss / equity * 100.0, plan.refused("stop_loss_too_far")
    if share > 100.0 and "sl" in plan.levels and not too_far:
        plan.refuse(
            "stop_loss_exceeds_equity",
            f"At stop_loss {plan.levels['sl']}, {loss:,.0f} would be lost, more than the {equity:,.0f} in the account. So the "
            "broker would close the position long before.",
            "Use a closer stop" + (" or a smaller volume." if plan.changes is None else "."),
        )
    elif round(share, 1) > DEFAULT_KELLY_MAX_RISK_PCT and not too_far:
        plan.warn("high_risk", (
            f"The stop would cost {share:.1f}% of the equity. {DEFAULT_KELLY_MAX_RISK_PCT:g}% is a common limit for one trade. "
            "To have such orders refused, set MTDATA_TRADE_MAX_RISK_PCT_OF_EQUITY."
        ))
    return share


def margin_need(
    mt5: Any, plan: OrderPlan, entry: float, opposite: float, *, worst: bool = False,
) -> tuple[Optional[float], float]:
    """The margin that an order needs, None if MetaTrader does not say, and the margin that it frees.

    ``opposite`` is the volume of a position on the other side, which MetaTrader's calculator ignores. What closes it, or
    covers it on a hedging account, usually needs no margin of its own. In the ``worst`` case, which counts for the limit
    of the user, a netting position is gone already when a pending order is filled.
    """
    gone = worst and plan.netting and plan.pending
    extra = plan.volume if gone else max(0.0, plan.volume - opposite)
    margin = _margin(mt5, plan.side, plan.symbol, extra, entry) if extra else 0.0
    if margin is None or not plan.netting or not opposite:
        return margin, 0.0
    # An order that turns a netting position round closes the old one first, which frees its margin.
    freed = _margin(mt5, _OPPOSITE[plan.side], plan.symbol, opposite, entry) or 0.0
    return margin, min(freed, margin) if gone else freed


def level_after(account: Any, margin: Optional[float], freed: float) -> Optional[float]:
    """The margin level in percent once an order is filled, infinite if no margin is in use then."""
    equity, used = account_number(account, "equity"), account_number(account, "margin")
    if margin is None or used is None or not equity:
        return None
    total = max(0.0, used - freed) + margin
    return equity / total * 100.0 if total > 0 else math.inf


def _margin(mt5: Any, side: str, symbol: str, volume: float, price: float) -> Optional[float]:
    action = validation._safe_int_attr(mt5, f"ORDER_TYPE_{side}", 0 if side == "BUY" else 1)
    try:
        return validation.coerce_finite_float(mt5.order_calc_margin(action, symbol, volume, price))
    except Exception:
        return None


# --- guardrails and the request

_NOT_CHECKED = {
    "wallet_risk": "The limits on the risk of the account could not be checked without a price.",
    "margin_level_after": (
        "Only the present margin level was compared with your limit, because the margin of this order is not known."
    ),
}


def _check_guardrails(mt5: Any, plan: OrderPlan, account: Any, entry: Optional[float], deviation: int) -> None:
    config = _guardrail_snapshot(trade_guardrails_config)
    if config.wrong_names:
        plan.warn("wrong_setting_name", " ".join(config.wrong_names))
    if not config.is_enabled():
        plan.shown["guardrails_preview"] = preview_trade_guardrails(config, symbol=plan.symbol, volume=plan.volume)
        return
    positions, orders, unreadable = load_guardrail_book_snapshots(mt5, config, account_info=account)
    if unreadable is not None:
        plan.refuse(unreadable.pop("error_code"), unreadable.pop("error"), **unreadable)
        return
    found = preview_trade_guardrails(
        config, symbol=plan.symbol, volume=plan.volume, stop_loss=plan.sent_levels.get("sl"),
        deviation=deviation, side=plan.side, entry_price=entry, account_info=account, existing_positions=positions,
        existing_pending_orders=orders, symbol_info=plan.info, symbol_info_resolver=mt5.symbol_info,
        pending=plan.pending, margin_level_after=plan.margin_level_after, gateway=mt5,
    )
    waiting = waiting_volume(orders, symbol=plan.symbol, side=plan.side)
    if plan.reduces and config.safety_reduce_only and waiting > plan.volume_after() + 1e-9:
        plan.warn("waiting_orders_exceed_position", (
            f"Orders for {waiting:g} lots still wait to reduce this position, which then has {plan.volume_after():g} lots. "
            "Filled together, they would open a new one. Cancel what is too much with trade_close --target pending."
        ))
    plan.shown["guardrails_preview"] = found
    if found.get("blocked"):
        details = {key: value for key, value in found.items() if key in (
            "allowed_symbols_sample", "allowed_symbols_count", "guardrail_context",
        )}
        plan.refuse(
            found.get("error_code") or "trade_guardrail_blocked",
            f"Trade blocked by guardrails ({found.get('rule')}): {' '.join(found['violations'])}",
            guardrail_blocked=True, guardrail_rule=found.get("rule"), violations=found["violations"], **details,
        )
    elif found.get("would_block_live"):
        warn_of_real_accounts(plan, "order", found["live_projection"]["violations"])
    elif found.get("checks_not_performed"):
        plan.warn("guardrails_incomplete", " ".join(_NOT_CHECKED[name] for name in found["checks_not_performed"]))


def warn_of_real_accounts(plan: OrderPlan, what: str, violations: List[str]) -> None:
    """On an exempt demo account the limits stop nothing, but they would on another one."""
    plan.warn("guardrails_would_block_live", (
        "Your limits do not count on this demo account (MTDATA_TRADE_GUARDRAILS_IGNORE_ON_DEMO). On a real one, they would "
        f"stop this {what}: {' '.join(violations)}"
    ))


def _build_request(
    mt5: Any, plan: OrderPlan, entry: Optional[float], comment: Optional[str], magic: Optional[int], deviation: int,
    expiration: Any, tag: Optional[str],
) -> None:
    levels = plan.sent_levels
    text = "mtdata pending order" if plan.pending else "mtdata order"
    if tag and not comments._sanitize_trade_comment_text(comment):
        # The mark tells the order from all others if the broker's reply gets lost. A comment of the user stays as it
        # is, because programs look up their positions by it.
        text, plan.tagged = f"{text} {tag}", True
    request = {
        "action": mt5.TRADE_ACTION_PENDING if plan.pending else mt5.TRADE_ACTION_DEAL,
        "symbol": plan.symbol,
        "volume": plan.volume,
        "type": _type_code(mt5, plan),
        "price": plan.request.get("price") if plan.pending else entry,
        "deviation": deviation,
        "magic": magic if magic is not None else trade_guardrails_config.order_magic,
        "comment": comments._normalize_trade_comment(comment, default=text),
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": _type_filling(mt5, plan),
    }
    if plan.request.get("stoplimit"):
        request["stoplimit"] = plan.request["stoplimit"]
    if plan.pending:
        request.update(sl=levels.get("sl", 0.0), tp=levels.get("tp", 0.0))
        _set_expiration(mt5, plan, request, expiration)
    else:
        request.update(levels)
    plan.request = request


def _type_code(mt5: Any, plan: OrderPlan) -> int:
    return validation._safe_int_attr(mt5, f"ORDER_TYPE_{plan.order_type}", _ORDER_TYPE_CODES[plan.order_type])


def _type_filling(mt5: Any, plan: OrderPlan) -> int:
    """The way to fill the order that the symbol allows. A pending order can always wait for the rest."""
    allowed = symbol_filling_modes(validation._safe_int_attr(plan.info, "filling_mode", 0))
    name, code = ("RETURN", 2) if plan.pending else ("FOK", 0) if "FOK" in allowed and "IOC" not in allowed else ("IOC", 1)
    return validation._safe_int_attr(mt5, f"ORDER_FILLING_{name}", code)


def _set_expiration(mt5: Any, plan: OrderPlan, request: Dict[str, Any], expiration: Any) -> None:
    flags = validation._safe_int_attr(plan.info, "expiration_mode", 0) or 15
    kinds = [kind for kind, (_name, bit) in _EXPIRATIONS.items() if flags & 1 << bit]
    try:
        wanted = time.read_expiration(expiration, by_date="date" in kinds and "time" not in kinds)
    except time.PendingExpirationValidationError as exc:
        plan.refuse(exc.error_code, str(exc), expiration_context=dict(exc.context))
        return
    kind, ends, zone = wanted or time.PendingExpiration("gtc" if "gtc" in kinds or "day" not in kinds else "day")
    if wanted is None and kind == "day":
        plan.warn("order_ends_today", f"The broker keeps orders for {plan.symbol} only until the end of the trading day.")
    if kind == "date" and "time" in kinds:
        kind = "time"
    elif kind == "date" and "date" in kinds:
        ends = time.end_of_broker_day(ends)
        if ends <= broker_now_epoch():
            plan.refuse("invalid_pending_expiration", "This day has already ended on the clock of the broker.", "Give a later date.")
            return
    if kind not in kinds:
        names = {"gtc": "GTC", "day": "DAY", "time": "a date with a time", "date": "a date"}
        plan.refuse(
            "expiration_not_allowed", f"The broker does not take this expiration for {plan.symbol}.",
            f"It allows {', '.join(names[one] for one in kinds)}.",
        )
        return
    request["type_time"] = validation._safe_int_attr(mt5, *_EXPIRATIONS[kind])
    plan.expiration_shown = {"expiration": "GTC"}
    if kind == "day":
        ends = time.real_end(request["type_time"], 0)
    elif ends is not None:  # Of a date, the broker keeps only the day in which this second lies.
        request["expiration"] = ends - 1 if kind == "date" else ends
    if ends is None:
        return
    plan.expiration_shown = {
        **time.expiration_preview(ends), "expiration_policy": {"time": "ends_at", "date": "ends_with_date"}.get(kind, kind),
    }
    if zone and kind == "time":
        plan.warn("expiration_without_zone", (
            f"The expiration has no time zone, so it counts on the clock of {zone}: the order ends at {format_epoch_utc(ends)}."
        ))
    clock = describe_mt5_time_normalization()
    if clock.get("clock_basis") == "assumed":
        offset = clock.get("broker_utc_offset_seconds")
        other = f"at {format_epoch_utc(ends + offset)} if it keeps UTC" if offset else (
            "2 or 3 hours earlier if it keeps the time of the broker, which is usual"
        )
        plan.warn("expiration_clock_assumed", (
            f"No quote shows at present which clock MetaTrader keeps. The order ends at {format_epoch_utc(ends)} if mtdata "
            f"assumes the right one, and {other}."
        ))


def _points_per_pip(plan: OrderPlan) -> Optional[float]:
    point = validation._safe_float_attr(plan.info, "point") or 0.0
    return forex_points_per_pip(
        plan.symbol, path=str(getattr(plan.info, "path", "") or ""), point=point,
        digits=validation._safe_int_attr(plan.info, "digits", 6),
    )


def level_distances(plan: OrderPlan, entry: Optional[float]) -> Dict[str, float]:
    """How far stop and target lie from the entry price, in pips or, if the symbol has none, in points."""
    point = validation._safe_float_attr(plan.info, "point") or 0.0
    pip = _points_per_pip(plan)
    unit, size = ("pips", point * pip) if pip else ("points", point)
    if not entry or size <= 0 or not math.isfinite(entry):
        return {}
    return {
        f"{name}_distance_{unit}": round(abs(level - entry) / size, 1)
        for name, level in plan.sent_levels.items()
    }
