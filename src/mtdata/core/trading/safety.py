"""Pre-trade guardrails and safety rails."""

from __future__ import annotations

import math
import re
from decimal import Decimal
from numbers import Real
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Literal, Optional

from ...shared.market_units import price_delta_ticks
from ...shared.schema import normalize_optional_symbol
from ...shared.trade_limits import TradeLimits
from ...utils.coercion import coerce_finite_float
from ...utils.mt5 import money_digits
from ...utils.mt5_enums import account_trade_mode_name
from . import validation
from .sizing import (
    _resolve_reward_tick_value,
    _resolve_risk_tick_value,
    move_tick_value,
)


def _safe_float_attr(obj: Any, name: str) -> Optional[float]:
    """Extract a float attribute safely, returning None on failure.

    Thin wrapper over the canonical validation helper that pins the
    missing-value default to ``None`` so guardrail checks can distinguish
    absent fields from genuine zeros.
    """
    return validation._safe_float_attr(obj, name, None)


def _normalize_stop_loss_value(
    value: Optional[float],
    *,
    symbol_info: Any = None,
) -> Optional[float]:
    point = _safe_float_attr(symbol_info, "point") if symbol_info is not None else None
    return validation._normalize_protection_level(
        value,
        tol=validation._protection_level_tolerance(point=float(point or 0.0)),
    )


def _normalize_symbol(value: Any) -> str:
    """For comparing with the lists of the settings. Between themselves, the broker's names differ by case, too."""
    return normalize_optional_symbol(value) or ""


TRADE_ALLOWED_BASIS = (
    "broker_trade_allowed",
    "margin_not_critical",
    "execution_ready_strict",
    "mtdata_trading_enabled",
)


def assess_new_exposure_allowed(
    *,
    broker_trade_allowed: Any,
    margin_status: Any,
    execution_ready_strict: Any,
    execution_ready_fallback: Any = None,
    trading_enabled: bool = True,
) -> tuple[bool, list[str], Any]:
    """Return whether new exposure is allowed, the canonical basis, and resolved readiness.

    ``trading_enabled`` is mtdata's own switch, MTDATA_TRADING_ENABLED.
    """
    resolved_execution_ready = execution_ready_strict
    if resolved_execution_ready is None:
        resolved_execution_ready = execution_ready_fallback
    actionable = bool(
        trading_enabled
        and broker_trade_allowed is True
        and margin_status in ("normal", "stressed")
        and resolved_execution_ready is True
    )
    return actionable, list(TRADE_ALLOWED_BASIS), resolved_execution_ready


def account_number(account: Any, key: str) -> Optional[float]:
    """Read an observed account field, excluding flags and adapter placeholders."""
    value = account.get(key) if isinstance(account, dict) else getattr(account, key, None)
    if isinstance(value, bool) or not isinstance(value, (Real, Decimal, str)):
        return None
    return coerce_finite_float(value)


# How close the margin level may come to the broker's margin call before it counts as critical or stressed. Without a
# higher level of the broker, a call at 100% is assumed, so the bands end at 120% and 150%.
_CRITICAL_BAND, _STRESSED_BAND = 1.2, 1.5


def margin_mode_name(account: Any) -> Optional[str]:
    """netting: one position for each symbol. hedging: any number of them. None if the account does not say."""
    return "hedging" if _account_uses_hedging(account) else "netting" if _account_uses_netting(account) else None


def _broker_margin_levels(account: Any, margin: Optional[float]) -> tuple[Optional[float], Optional[float]]:
    """The margin levels in percent at which the broker calls for more margin, and at which it closes positions."""
    if isinstance(account, dict):  # The answer of trade_account_info.
        return account_number(account, "margin_call_level_pct"), account_number(account, "stop_out_level_pct")
    levels = account_number(account, "margin_so_call"), account_number(account, "margin_so_so")
    if account_number(account, "margin_so_mode") != 1:
        return levels
    # This broker compares the equity with an amount of money.
    return tuple(None if level is None or not margin else level / margin * 100.0 for level in levels)


def assess_margin_stress(account: Any, *, margin: Optional[float] = None) -> Dict[str, Any]:
    """How far the account is from the level at which the broker closes positions. Another ``margin`` can be assumed."""
    equity, free, reported = (account_number(account, name) for name in ("equity", "margin_free", "margin_level"))
    if margin is not None:
        free, reported = None if equity is None else equity - margin, None
    else:
        margin = account_number(account, "margin")
        margin = None if margin is not None and margin < 0 else margin
    level = reported if reported is not None and reported > 0 and margin != 0 else None
    if level is None and margin and equity is not None:
        level = equity / margin * 100.0
    call, stop_out = _broker_margin_levels(account, margin)
    critical, stressed = (band * max(100.0, call or 0.0, stop_out or 0.0) for band in (_CRITICAL_BAND, _STRESSED_BAND))

    reasons: List[str] = []
    if equity is not None and equity <= 0:
        status, reasons = "critical", ["equity_at_or_below_zero"]
    elif free is not None and free <= 0:
        status, reasons = "critical", ["no_free_margin"]
    elif level is not None and level <= critical:
        status, reasons = "critical", [f"margin_level_at_or_below_{critical:g}_pct"]
    # Some brokers leave open profit out of the free margin. Then it can be used up while the level still looks fine.
    elif free is not None and equity is not None and free <= 0.1 * equity:
        status, reasons = "critical", ["free_margin_at_or_below_10_pct_of_equity"]
    elif None in (equity, margin, free):
        status, reasons = "unknown", ["incomplete_margin_data"]
    elif level is not None and level <= stressed:
        status, reasons = "stressed", [f"margin_level_at_or_below_{stressed:g}_pct"]
    elif free <= 0.25 * equity:
        status, reasons = "stressed", ["free_margin_at_or_below_25_pct_of_equity"]
    else:
        status = "normal"
    result: Dict[str, Any] = {
        "status": status, "margin_level_pct": round(level, 2) if level is not None else None, "reasons": reasons,
    }
    if call is not None:
        result["margin_call_level_pct"] = round(call, 2)
    if stop_out is not None:
        result["stop_out_level_pct"] = round(stop_out, 2)
        if margin and equity is not None and equity > 0:
            loss = max(0.0, equity - margin * stop_out / 100.0)
            result.update(
                loss_to_stop_out=round(loss, money_digits(account)),
                loss_to_stop_out_pct_of_equity=round(loss / equity * 100.0, 1),
            )
    return result


def _infer_side_from_order_type(value: Any) -> Optional[str]:
    text = str(value or "").strip().upper()
    if not text:
        return None
    if text.startswith("BUY"):
        return "BUY"
    if text.startswith("SELL"):
        return "SELL"
    return text


def _guardrail_snapshot(config: Optional[Any]) -> Optional[Any]:
    if config is None:
        return None
    # Look up the method on the class so test/integration doubles that expose
    # arbitrary attributes (for example MagicMock) remain valid configs.
    snapshot = getattr(type(config), "snapshot", None)
    return snapshot(config) if callable(snapshot) else config


def active_rules(config: Optional[Any], *, account_info: Any = None) -> List[str]:
    """The limits that count for the account, by the names of their settings without MTDATA_TRADE_."""
    config = _guardrail_snapshot(config)
    if config is None:
        return []
    rules = [] if config.trading_enabled else ["trading_disabled"]
    return rules if _guardrails_ignored_for_demo(config, account_info=account_info) else rules + config.rules


def unlisted_blocked_symbols(config: Any, gateway: Any) -> List[str]:
    """Blocked symbols that the broker does not list. With US500 on the list, an order for its US500.cash passes."""
    blocked = _guardrail_snapshot(config).blocked_symbols
    if all(getattr(gateway.symbol_info(name), "name", None) == name for name in blocked):
        return []
    listed = {_normalize_symbol(info.name) for info in gateway.symbols_get() or ()}
    return [name for name in blocked if name not in listed] if listed else []


def _guardrails_active(config: Optional[Any]) -> bool:
    return bool(active_rules(config))


def trading_disabled_reason(config: Any) -> str:
    """Say why the kill switch is on: because of its setting, or because a limit could not be read."""
    if config.problem:
        return f"Orders are blocked until this setting is corrected: {config.problem}"
    return "Orders are switched off (MTDATA_TRADING_ENABLED=0). You can still close positions and move stops closer."


def guardrails_require_position_snapshot(
    config: Optional[TradeLimits],
    *,
    account_info: Any = None,
    enforce_safety_policy: bool = True,
    enforce_account_risk: bool = True,
    enforce_wallet_risk: bool = True,
    for_live_projection: bool = False,
) -> bool:
    """Return whether enabled guardrails depend on the current position book."""
    config = _guardrail_snapshot(config)
    if not _guardrails_active(config):
        return False
    if (
        not for_live_projection
        and _guardrails_ignored_for_demo(config, account_info=account_info)
    ):
        return False
    return bool(
        enforce_safety_policy and config.safety_reduce_only
        or enforce_account_risk and config.max_total_exposure_lots is not None
        or enforce_wallet_risk and config.risk_caps
    )


def guardrails_require_pending_snapshot(
    config: Optional[TradeLimits],
    *,
    account_info: Any = None,
    enforce_account_risk: bool = True,
    enforce_wallet_risk: bool = True,
    for_live_projection: bool = False,
) -> bool:
    """Return whether enabled portfolio guardrails depend on pending orders."""
    config = _guardrail_snapshot(config)
    if not _guardrails_active(config):
        return False
    if (
        not for_live_projection
        and _guardrails_ignored_for_demo(config, account_info=account_info)
    ):
        return False
    return bool(
        config.safety_reduce_only
        or enforce_account_risk and config.max_total_exposure_lots is not None
        or enforce_wallet_risk and config.risk_caps
    )


def load_guardrail_book_snapshots(
    gateway: Any,
    config: Optional[TradeLimits],
    *,
    account_info: Any = None,
) -> tuple[List[Any], List[Any], Optional[Dict[str, Any]]]:
    """Load every book component required by configured portfolio limits."""
    config = _guardrail_snapshot(config)
    try:
        positions = gateway.positions_get()
    except Exception:
        positions = None
    if positions is None and guardrails_require_position_snapshot(
        config,
        account_info=account_info,
    ):
        return [], [], validation.snapshot_unavailable_error(
            gateway,
            snapshot="positions",
            context="evaluate configured trade guardrails",
            guardrail_blocked=True,
        )

    try:
        pending_orders = gateway.orders_get()
    except Exception:
        pending_orders = None
    if pending_orders is None and guardrails_require_pending_snapshot(
        config,
        account_info=account_info,
    ):
        return [], [], validation.snapshot_unavailable_error(
            gateway,
            snapshot="orders",
            context="evaluate configured trade guardrails",
            guardrail_blocked=True,
        )
    return list(positions or []), list(pending_orders or []), None


def _account_is_demo(account_info: Any) -> bool:
    if account_info is None:
        return False
    if isinstance(account_info, dict):  # The answer of trade_account_info.
        return account_info.get("is_demo") is True

    is_demo = getattr(account_info, "is_demo", None)
    if is_demo is not None:
        return is_demo is True

    account_type = str(getattr(account_info, "account_type", "") or "").strip().lower()
    if account_type == "demo":
        return True
    if account_type:
        return False

    return account_trade_mode_name(getattr(account_info, "trade_mode", None)) == "demo"


def _guardrails_ignored_for_demo(
    config: Optional[TradeLimits],
    *,
    account_info: Any,
) -> bool:
    return config is not None and config.guardrails_ignore_on_demo and _account_is_demo(account_info)


def _build_guardrail_block(
    violations: List[str],
    *,
    rule: str,
    context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "error": "Trade blocked by guardrails.",
        "guardrail_blocked": True,
        "guardrail_rule": rule,
        "violations": violations,
    }
    if context:
        payload["guardrail_context"] = context
    return payload


_REDUCE_ONLY = "MTDATA_TRADE_SAFETY_REDUCE_ONLY is on"


def _lots(volume: float) -> str:
    return f"{volume:g} lot{'' if volume == 1 else 's'}"


def _evaluate_safety_policy(
    limits: TradeLimits,
    *,
    volume: Optional[float] = None,
    stop_loss: Optional[float] = None,
    deviation: Optional[int] = None,
    side: Optional[str] = None,
    existing_side: Optional[str] = None,
    existing_net_volume: Optional[float] = None,
    waiting_volume: float = 0.0,
    reduces: bool = False,
) -> Optional[Dict[str, Any]]:
    """Compare an order with the limits that start with ``safety_``.

    ``waiting_volume`` is what other orders would take off the position already. ``reduces`` is an order that only
    makes a netting position smaller, which cannot have a stop of its own.
    """
    violations: List[str] = []

    if limits.safety_require_stop_loss and not reduces:
        if stop_loss is None or not math.isfinite(stop_loss) or stop_loss <= 0:
            violations.append("MTDATA_TRADE_SAFETY_REQUIRE_STOP_LOSS demands a stop loss for every order and position.")

    if limits.safety_max_deviation is not None and deviation is not None:
        try:
            if int(deviation) > limits.safety_max_deviation:
                violations.append(
                    f"MTDATA_TRADE_SAFETY_MAX_DEVIATION allows {limits.safety_max_deviation} points, the order {deviation}."
                )
        except (TypeError, ValueError):
            pass

    if limits.safety_reduce_only and side is not None:
        opposite = {"BUY": "SELL", "SELL": "BUY"}
        normalized_existing_side = _infer_side_from_order_type(existing_side)
        normalized_side = _infer_side_from_order_type(side)
        if normalized_existing_side is None:
            violations.append(f"{_REDUCE_ONLY}, and there is no position to reduce.")
        elif normalized_side != opposite.get(normalized_existing_side, ""):
            violations.append(f"{_REDUCE_ONLY}, and a {side} order makes the {existing_side} position larger.")
        elif volume is not None:
            try:
                order_volume = float(volume)
                net_volume = (
                    abs(float(existing_net_volume))
                    if existing_net_volume is not None
                    else None
                )
            except (TypeError, ValueError):
                order_volume = None
                net_volume = None
            if (
                order_volume is not None
                and math.isfinite(order_volume)
                and net_volume is not None
                and math.isfinite(net_volume)
                and order_volume > net_volume - waiting_volume + 1e-9
            ):
                violations.append(
                    f"{_REDUCE_ONLY}. The position has {_lots(net_volume)}, the order {order_volume:g}."
                    if order_volume > net_volume + 1e-9 else
                    f"{_REDUCE_ONLY}. The position has {_lots(net_volume)}, and orders for {_lots(waiting_volume)} are waiting "
                    f"to reduce it already. With {order_volume:g} more, they could open a new position."
                )

    if not violations:
        return None

    return {
        "error": "Order blocked by safety policy.",
        "violations": violations,
    }


def _evaluate_account_risk_gate(
    limits: TradeLimits,
    *,
    account_info: Any = None,
    projected_exposure_lots: float = 0.0,
    margin_level_after: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """Evaluate *limits* against current and projected account state.

    Without ``margin_level_after``, in percent, the present margin level counts.
    """
    violations: List[str] = []
    snapshot_error_code: Optional[str] = None

    needs_margin_snapshot = limits.min_margin_level_pct is not None and margin_level_after is None
    needs_profit_snapshot = limits.max_floating_loss is not None
    if account_info is None and (needs_margin_snapshot or needs_profit_snapshot):
        required_checks = []
        if needs_margin_snapshot:
            required_checks.append("margin level")
        if needs_profit_snapshot:
            required_checks.append("open loss")
        violations.append(
            f"MetaTrader does not show the account, so the limits on its {' and '.join(required_checks)} cannot be checked."
        )
        snapshot_error_code = "account_snapshot_unavailable"

    if limits.min_margin_level_pct is not None and margin_level_after is not None:
        if margin_level_after < limits.min_margin_level_pct:
            violations.append(
                f"With this order the margin level is {margin_level_after:.1f}%, and MTDATA_TRADE_MIN_MARGIN_LEVEL_PCT wants "
                f"at least {limits.min_margin_level_pct:g}%."
            )
    elif limits.min_margin_level_pct is not None and account_info is not None:
        margin = _safe_float_attr(account_info, "margin")
        margin_level = _safe_float_attr(account_info, "margin_level")
        # MT5 reports margin_level=0 when used margin is zero (no positions).
        # That is undefined / N/A, not a distressed level — match trade_account_info.
        if margin is not None and margin <= 0:
            margin_level = None
        elif margin_level is None or (
            margin is None and math.isclose(margin_level, 0.0, abs_tol=1e-12)
        ):
            violations.append(
                "MetaTrader does not show the margin level, so MTDATA_TRADE_MIN_MARGIN_LEVEL_PCT cannot be checked."
            )
            snapshot_error_code = "account_snapshot_incomplete"
        if (
            margin_level is not None
            and math.isfinite(margin_level)
            and margin_level < limits.min_margin_level_pct
        ):
            violations.append(
                f"The margin level is {margin_level:.1f}%, and MTDATA_TRADE_MIN_MARGIN_LEVEL_PCT wants at least "
                f"{limits.min_margin_level_pct:g}%."
            )

    if limits.max_floating_loss is not None and account_info is not None:
        profit = _safe_float_attr(account_info, "profit")
        if profit is None:
            violations.append(
                "MetaTrader does not show the open loss, so MTDATA_TRADE_MAX_FLOATING_LOSS cannot be checked."
            )
            snapshot_error_code = "account_snapshot_incomplete"
        elif profit < 0 and abs(profit) > limits.max_floating_loss:
            unit = f" {currency}" if (currency := getattr(account_info, "currency", None)) else ""
            digits = money_digits(account_info)
            violations.append(
                f"The open positions have lost {-profit:,.{digits}f}{unit}, and MTDATA_TRADE_MAX_FLOATING_LOSS allows "
                f"{limits.max_floating_loss:,.{digits}f}."
            )

    if limits.max_total_exposure_lots is not None:
        if projected_exposure_lots > limits.max_total_exposure_lots + 1e-9:  # 0.1 + 0.2 is no more than 0.3.
            violations.append(
                f"All positions and orders would have {_lots(round(projected_exposure_lots, 8))} together, and "
                f"MTDATA_TRADE_MAX_TOTAL_EXPOSURE_LOTS allows {limits.max_total_exposure_lots:g}."
            )

    if not violations:
        return None

    result = {
        "error": "Order blocked by account risk gate.",
        "violations": violations,
    }
    if snapshot_error_code is not None:
        result["error_code"] = snapshot_error_code
    return result


def resolve_volume_guardrail(
    config: Optional[TradeLimits],
    *,
    symbol: str,
    account_info: Any = None,
) -> Dict[str, Any]:
    """Return the effective mtdata volume policy used by trade_place."""
    config = _guardrail_snapshot(config)
    result = {"active": _guardrails_active(config), "blocked": False, "max_volume": None, "binding_rule": None, "reason": None}
    if not result["active"]:
        return result
    # As for an order: the switch for trading counts on every account.
    if not config.trading_enabled:
        return {
            **result, "blocked": True, "max_volume": 0.0, "binding_rule": "trading_disabled",
            "reason": trading_disabled_reason(config),
        }
    if _guardrails_ignored_for_demo(config, account_info=account_info):
        return {**result, "active": False}
    unlisted = _evaluate_symbol_guardrails(config, symbol=symbol, volume=None)
    if unlisted is not None:
        return {
            **result, "blocked": True, "max_volume": 0.0, "binding_rule": "symbol_policy",
            "reason": " ".join(unlisted["violations"]),
        }
    caps = _volume_caps(config, symbol)
    if not caps:
        return result
    cap, setting = min((cap, setting) for setting, cap in caps.items())
    return {  # Zero allows nothing.
        **result, "blocked": not cap, "max_volume": cap, "binding_rule": "symbol_policy",
        "reason": f"{setting} allows {_lots(cap)}.",
    }


def _volume_caps(limits: TradeLimits, symbol: str) -> Dict[str, float]:
    """How many lots an order may have, by the settings that say so."""
    caps = {
        "MTDATA_TRADE_MAX_VOLUME": limits.max_volume,
        "MTDATA_TRADE_MAX_VOLUME_BY_SYMBOL": limits.max_volume_by_symbol.get(_normalize_symbol(symbol)),
    }
    return {setting: cap for setting, cap in caps.items() if cap is not None}


def _evaluate_symbol_guardrails(
    config: TradeLimits,
    *,
    symbol: str,
    volume: Optional[float],
) -> Optional[Dict[str, Any]]:
    """The lists of symbols, and the caps for the volume. Without a volume, only the lists count."""
    name = _normalize_symbol(symbol)
    if name in config.blocked_symbols:
        missing_from: Dict[str, Any] = {}
        violations = [f"MTDATA_TRADE_BLOCKED_SYMBOLS has {symbol}, so mtdata takes no new risk in it."]
    else:
        lists = {
            "MTDATA_TRADE_ALLOWED_SYMBOLS": config.allowed_symbols,
            "MTDATA_TRADE_MAX_VOLUME_BY_SYMBOL": config.max_volume_by_symbol,  # Only symbols with a cap are allowed.
        }
        missing_from = {setting: names for setting, names in lists.items() if names and name not in names}
        violations = [f"{setting} does not have {symbol}, so mtdata takes no new risk in it." for setting in missing_from]
    if volume is not None and math.isfinite(float(volume)):
        violations += [
            f"{setting} allows {_lots(cap)}, the order has {float(volume):g}."
            for setting, cap in _volume_caps(config, symbol).items() if float(volume) > cap
        ]

    if not violations:
        return None
    block = _build_guardrail_block(violations, rule="symbol_policy", context={"symbol": symbol, "volume": volume})
    if missing_from:
        allowed = sorted(next(iter(missing_from.values())))
        block.update(
            error_code="symbol_not_in_allowlist", allowed_symbols_sample=allowed[:5], allowed_symbols_count=len(allowed),
        )
    return block


_RISK_ERRORS = {
    "stop_loss_missing": "there is no stop loss",
    "stop_loss_wrong_side": "the stop loss lies on the wrong side of the price",
    **dict.fromkeys(("tick_size_invalid", "tick_value_invalid"), "MetaTrader does not say what a move of the price is worth"),
    "risk_invalid": "the calculation gives no number",
}


def _estimate_order_risk_currency(
    *,
    symbol_info: Any,
    volume: float,
    entry_price: float,
    stop_loss: Optional[float],
    side: str,
    wrong_side_policy: Literal["reject", "secured", "overrun"] = "reject",
    tick_value_role: Literal["risk", "reward"] = "risk",
    gateway: Any = None,
    opened: Optional[float] = None,
) -> tuple[Optional[float], Optional[str]]:
    """Value the distance from a price to its stop, or to its target for ``reward``.

    With a gateway, MT5 prices the move, as in trade_risk_analyze. Otherwise, or if MT5
    has no answer, the published tick value is used.
    """
    normalized_stop_loss = _normalize_stop_loss_value(
        stop_loss, symbol_info=symbol_info
    )
    if normalized_stop_loss is None:
        return None, "stop_loss_missing"

    tick_size = _safe_float_attr(symbol_info, "trade_tick_size")
    tick_value = _safe_float_attr(symbol_info, "trade_tick_value")
    tick_value_profit = _safe_float_attr(symbol_info, "trade_tick_value_profit")
    tick_value_loss = _safe_float_attr(symbol_info, "trade_tick_value_loss")
    applied_tick_value = (
        _resolve_reward_tick_value(
            tick_value=tick_value,
            tick_value_profit=tick_value_profit,
            tick_value_loss=tick_value_loss,
        )
        if tick_value_role == "reward"
        else _resolve_risk_tick_value(
            tick_value=tick_value,
            tick_value_loss=tick_value_loss,
            tick_value_profit=tick_value_profit,
        )
    )
    if tick_size is None or tick_size <= 0:
        return None, "tick_size_invalid"
    if not math.isfinite(applied_tick_value) or applied_tick_value <= 0:
        return None, "tick_value_invalid"

    normalized_side = _infer_side_from_order_type(side)
    # Callers value a target by passing the opposite side, but the position keeps its own.
    held = {"BUY": "SELL", "SELL": "BUY"}.get(normalized_side) if tick_value_role == "reward" else normalized_side
    applied_tick_value = move_tick_value(
        gateway, getattr(symbol_info, "name", None), symbol_info, side=held or "SELL",
        start=float(entry_price), end=normalized_stop_loss, tick_size=tick_size,
        quoted=applied_tick_value, opened=opened,
    )
    if normalized_side == "BUY":
        risk_ticks = price_delta_ticks(float(entry_price), normalized_stop_loss, tick_size)
    else:
        risk_ticks = price_delta_ticks(normalized_stop_loss, float(entry_price), tick_size)
    if risk_ticks is None:
        return None, "stop_loss_wrong_side"
    if risk_ticks <= 0:
        if wrong_side_policy == "secured":
            risk_ticks = 0.0
        elif wrong_side_policy == "overrun":
            risk_ticks = abs(risk_ticks)
        else:
            return None, "stop_loss_wrong_side"

    risk_currency = abs(float(volume) * risk_ticks * applied_tick_value)
    if not math.isfinite(risk_currency) or risk_currency < 0:
        return None, "risk_invalid"
    return risk_currency, None


def _pending_order_volume(order: Any) -> Optional[float]:
    for field in ("volume_current", "volume_initial", "volume"):
        volume = _safe_float_attr(order, field)
        if volume is not None and math.isfinite(volume) and volume > 0.0:
            return abs(volume)
    return None


def _resolve_pending_order_side(order: Any, mt5: Any = None) -> Optional[str]:
    return validation._pending_order_side(getattr(order, "type", None), mt5)


def _sum_existing_exposure_lots(
    existing_positions: Optional[List[Any]],
    existing_pending_orders: Optional[List[Any]] = None,
) -> float:
    total = 0.0
    for position in list(existing_positions or []):
        volume = _safe_float_attr(position, "volume")
        if volume is not None:
            total += abs(volume)
    for order in list(existing_pending_orders or []):
        volume = _pending_order_volume(order)
        if volume is not None:
            total += volume
    return total


def _resolve_existing_symbol_net(
    *,
    symbol: str,
    existing_positions: Optional[List[Any]],
) -> tuple[Optional[str], float]:
    """Return (net_side, abs_net_volume) for *symbol* across open positions."""
    net_volume = 0.0
    for position in list(existing_positions or []):
        if getattr(position, "symbol", None) != symbol:
            continue
        volume = _safe_float_attr(position, "volume")
        side = validation._resolve_position_side(position)
        if volume is None or side is None:
            continue
        net_volume += float(volume) if side == "BUY" else -float(volume)
    if net_volume > 0:
        return "BUY", abs(net_volume)
    if net_volume < 0:
        return "SELL", abs(net_volume)
    return None, 0.0


def _account_uses_hedging(account_info: Any) -> bool:
    """Return whether MT5 reports retail hedging rather than netting mode."""
    margin_mode = getattr(account_info, "margin_mode", None)
    if "HEDGING" in str(margin_mode or "").upper():
        return True
    try:
        return int(margin_mode) == 2
    except (TypeError, ValueError):
        return False


def _account_uses_netting(account_info: Any) -> bool:
    """Return True only when MT5 explicitly reports a netting account mode."""
    margin_mode = getattr(account_info, "margin_mode", None)
    text = str(margin_mode or "").upper()
    if "NETTING" in text or "EXCHANGE" in text:
        return True
    if isinstance(margin_mode, bool) or not isinstance(margin_mode, (int, float)):
        return False
    try:
        return int(margin_mode) in {0, 1}
    except (TypeError, ValueError):
        return False


def _only_reduces(account_info: Any, *, side: Optional[str], volume: Any, net_side: Optional[str], net_volume: float) -> bool:
    """Whether a market order only makes a netting position smaller."""
    size = coerce_finite_float(volume)
    return bool(
        _account_uses_netting(account_info) and net_side is not None and size is not None
        and side == {"BUY": "SELL", "SELL": "BUY"}[net_side] and size <= net_volume + 1e-9
    )


def waiting_volume(orders: Optional[List[Any]], *, symbol: str, side: Optional[str]) -> float:
    """Lots of the pending orders on one side of a symbol."""
    return round(math.fsum(
        _pending_order_volume(order) or 0.0 for order in orders or ()
        if getattr(order, "symbol", None) == symbol and _resolve_pending_order_side(order) == side
    ), 8)


def _projected_exposure_lots(
    *,
    existing_positions: Optional[List[Any]],
    existing_pending_orders: Optional[List[Any]],
    symbol: str,
    side: Optional[str],
    volume: Optional[float],
    account_info: Any = None,
    pending: bool = False,
) -> float:
    """Lots of all positions and orders together with a new order.

    On a netting account, a market order against a position closes it first. A pending one can also be filled after the
    position is gone, so the larger of the two counts.
    """
    existing = _sum_existing_exposure_lots(existing_positions, existing_pending_orders)
    size = abs(coerce_finite_float(volume) or 0.0)
    net_side, net_volume = _resolve_existing_symbol_net(symbol=symbol, existing_positions=existing_positions)
    if not _account_uses_netting(account_info) or net_side is None or side in (None, net_side):
        return existing + size
    return existing - net_volume + (max(net_volume, size) if pending else abs(net_volume - size))


def _unknown_risk(row: Any, *, pending: bool = False, reason: Optional[str] = None) -> str:
    """Why the wallet limits cannot tell what a position or order can lose. Without a ``reason``, it has no stop."""
    name = f"{'Order' if pending else 'Position'} {getattr(row, 'ticket', '?')} ({getattr(row, 'symbol', None) or 'no symbol'})"
    if reason:
        return f"The risk of {name[0].lower()}{name[1:]} is not known: {reason}."
    return f"{name} has no stop loss, so its risk is not known. Set one with trade_modify{', or cancel it' if pending else ''}."


def _position_risk_currency(
    position: Any, *, symbol_info_resolver: Callable[[str], Any], gateway: Any = None, stop_loss: Optional[float] = None,
) -> tuple[Optional[float], Optional[str]]:
    """What a position can lose from its present price to its stop, or to another ``stop_loss``. Else why that is unknown."""
    symbol = str(getattr(position, "symbol", None) or "")
    side = validation._resolve_position_side(position)
    volume = _safe_float_attr(position, "volume")
    mark_price = _safe_float_attr(position, "price_current")
    own_stop = _safe_float_attr(position, "sl")
    if not symbol or side is None or volume is None or mark_price is None or mark_price <= 0:
        return None, _unknown_risk(position, reason="MetaTrader leaves out its symbol, side, volume or price")
    if stop_loss is None and (own_stop is None or math.isclose(own_stop, 0.0, abs_tol=1e-12)):
        return None, _unknown_risk(position)
    symbol_info = symbol_info_resolver(symbol)
    if symbol_info is None:
        return None, _unknown_risk(position, reason="MetaTrader does not describe the symbol")
    risk_currency, risk_error = _estimate_order_risk_currency(
        symbol_info=symbol_info,
        volume=abs(volume),
        entry_price=mark_price,
        stop_loss=own_stop if stop_loss is None else stop_loss,
        side=side,
        wrong_side_policy="overrun" if stop_loss is None else "secured",
        gateway=gateway,
        opened=_safe_float_attr(position, "price_open"),
    )
    return risk_currency, None if risk_error is None else _unknown_risk(position, reason=_RISK_ERRORS[risk_error])


def _order_risk_currency(
    order: Any, *, symbol_info_resolver: Callable[[str], Any], gateway: Any = None, stop_loss: Optional[float] = None,
) -> tuple[Optional[float], Optional[str]]:
    """What a pending order can lose from its entry to its stop, or to another ``stop_loss``. Else why that is unknown."""
    symbol = str(getattr(order, "symbol", None) or "")
    side = _resolve_pending_order_side(order)
    volume = _pending_order_volume(order)
    # MT5 BUY_STOP_LIMIT and SELL_STOP_LIMIT activate a limit at the trigger.
    price_field = "price_stoplimit" if getattr(order, "type", None) in (6, 7) else "price_open"
    entry_price = _safe_float_attr(order, price_field)
    own_stop = _safe_float_attr(order, "sl")
    if not symbol or side is None or volume is None or entry_price is None or entry_price <= 0:
        return None, _unknown_risk(order, pending=True, reason="MetaTrader leaves out its symbol, type, volume or price")
    if stop_loss is None and (own_stop is None or math.isclose(own_stop, 0.0, abs_tol=1e-12)):
        return None, _unknown_risk(order, pending=True)
    symbol_info = symbol_info_resolver(symbol)
    if symbol_info is None:
        return None, _unknown_risk(order, pending=True, reason="MetaTrader does not describe the symbol")
    risk_currency, risk_error = _estimate_order_risk_currency(
        symbol_info=symbol_info,
        volume=volume,
        entry_price=entry_price,
        stop_loss=own_stop if stop_loss is None else stop_loss,
        side=side,
        wrong_side_policy="reject" if stop_loss is None else "secured",
        gateway=gateway,
    )
    return risk_currency, None if risk_error is None else _unknown_risk(order, pending=True, reason=_RISK_ERRORS[risk_error])


def _total_portfolio_risk_currency(
    *,
    existing_positions: Optional[List[Any]],
    existing_pending_orders: Optional[List[Any]],
    symbol_info_resolver: Optional[Callable[[str], Any]],
    gateway: Any = None,
    netting: bool = False,
) -> tuple[Optional[float], List[str]]:
    """What all positions and pending orders can lose at their stops, and the reasons why that is not known for some.

    On a ``netting`` account, each order that is filled brings its stop for the whole position. So everything on one side of
    a symbol counts at the farthest stop of the orders that wait there, unless its own is farther.
    """
    total = 0.0
    issues: List[str] = []
    positions, orders = list(existing_positions or ()), list(existing_pending_orders or ())
    if not positions and not orders:
        return 0.0, issues
    if symbol_info_resolver is None:
        return None, ["symbol metadata resolver unavailable"]

    rows = [(position, _position_risk_currency, validation._resolve_position_side(position)) for position in positions]
    rows += [(order, _order_risk_currency, _resolve_pending_order_side(order)) for order in orders]
    for row, risk_of, side in rows:
        risk_currency, issue = risk_of(row, symbol_info_resolver=symbol_info_resolver, gateway=gateway)
        if issue:
            issues.append(issue)
            continue
        for order in orders if netting else ():
            stop = _safe_float_attr(order, "sl")
            if order is not row and order.symbol == row.symbol and _resolve_pending_order_side(order) == side and stop:
                there, _issue = risk_of(row, symbol_info_resolver=symbol_info_resolver, gateway=gateway, stop_loss=stop)
                risk_currency = max(risk_currency, there or 0.0)
        total += risk_currency
    return total, issues


def _evaluate_wallet_risk_limits(
    limits: TradeLimits,
    *,
    account_info: Any,
    existing_positions: Optional[List[Any]],
    existing_pending_orders: Optional[List[Any]],
    symbol_info: Any,
    symbol_info_resolver: Optional[Callable[[str], Any]],
    symbol: str,
    volume: Optional[float],
    entry_price: Optional[float],
    stop_loss: Optional[float],
    side: Optional[str],
    pending: bool = False,
    gateway: Any = None,
) -> Optional[Dict[str, Any]]:
    if not limits.risk_caps:
        return None

    violations: List[str] = []
    normalized_side = _infer_side_from_order_type(side)
    settings = {basis: f"MTDATA_TRADE_MAX_RISK_PCT_OF_{basis.upper()}" for basis in limits.risk_caps}
    names = " and ".join(settings.values())
    missing = [what for what, value in (
        ("a stop loss", stop_loss), ("the account", account_info), ("the settings of the symbol", symbol_info),
        ("the volume", volume), ("the price", entry_price), ("the side", normalized_side),
    ) if value is None]
    if missing:
        return _build_guardrail_block(
            [f"{names} cannot be checked without {' and '.join(missing)}."],
            rule="wallet_risk",
            context={"symbol": symbol},
        )

    netting = _account_uses_netting(account_info)
    existing_total_risk, existing_issues = _total_portfolio_risk_currency(
        existing_positions=existing_positions,
        existing_pending_orders=existing_pending_orders,
        symbol_info_resolver=symbol_info_resolver,
        gateway=gateway,
        netting=netting,
    )
    if existing_total_risk is None:
        existing_total_risk = 0.0
    if existing_issues:
        return _build_guardrail_block(
            existing_issues,
            rule="wallet_risk",
            context={"symbol": symbol},
        )

    candidate_risk, candidate_error = _estimate_order_risk_currency(
        symbol_info=symbol_info,
        volume=float(volume),
        entry_price=float(entry_price),
        stop_loss=float(stop_loss),
        side=normalized_side,
        wrong_side_policy="reject",
        gateway=gateway,
    )
    if candidate_risk is None:
        return _build_guardrail_block(
            [f"{names} cannot be checked: {_RISK_ERRORS[candidate_error]}."],
            rule="wallet_risk",
            context={"symbol": symbol},
        )

    total_after = float(existing_total_risk) + float(candidate_risk)
    if netting:
        held = next((row for row in existing_positions or () if getattr(row, "symbol", None) == symbol), None)
        against = held is not None and validation._resolve_position_side(held) != normalized_side
        lots, positions, orders = float(volume), list(existing_positions or ()), list(existing_pending_orders or ())
        if against and not pending:  # A market order that is larger than the position closes it, and opens one with the rest.
            rest = max(0.0, lots - (_safe_float_attr(held, "volume") or 0.0))
            candidate_risk, lots = candidate_risk * rest / lots, rest
            positions.remove(held)
        candidate = SimpleNamespace(
            symbol=symbol, type=("BUY", "SELL").index(normalized_side) + 2 * pending, volume=lots,
            price_open=float(entry_price), price_current=float(entry_price), sl=float(stop_loss),
        )
        (orders if pending else positions).append(candidate)
        total_after = _total_portfolio_risk_currency(
            existing_positions=positions, existing_pending_orders=orders, symbol_info_resolver=symbol_info_resolver,
            gateway=gateway, netting=True,
        )[0]
        if against and pending:
            # Filled now, it would close a part of the position. If that is gone by then, it opens a new one. Both losses
            # can come one after the other, but most orders against a position are its target. So the larger one counts.
            held_risk = _position_risk_currency(held, symbol_info_resolver=symbol_info_resolver, gateway=gateway)[0] or 0.0
            total_after -= min(held_risk, float(candidate_risk))
    for basis, limit_pct in limits.risk_caps.items():
        basis_value = _safe_float_attr(account_info, "margin_free" if basis == "free_margin" else basis)
        named = basis.replace("_", " ")
        if basis_value is None or basis_value <= 0:
            violations.append(f"{settings[basis]} cannot be checked: MetaTrader shows no {named}.")
            continue
        risk_pct = (total_after / basis_value) * 100.0
        if risk_pct > float(limit_pct):
            violations.append(
                f"At their stops, all trades together would lose {risk_pct:.2f}% of the {named}, and {settings[basis]} "
                f"allows {limit_pct:g}%."
            )

    if not violations:
        return None
    return _build_guardrail_block(
        violations,
        rule="wallet_risk",
        context={
            "symbol": symbol,
            "candidate_risk": round(float(candidate_risk), money_digits(account_info)),
            "portfolio_risk_after": round(float(total_after), money_digits(account_info)),
        },
    )


def evaluate_trade_guardrails(
    config: Optional[TradeLimits],
    *,
    symbol: str,
    volume: Optional[float],
    stop_loss: Optional[float] = None,
    deviation: Optional[int] = None,
    side: Optional[str] = None,
    entry_price: Optional[float] = None,
    account_info: Any = None,
    existing_positions: Optional[List[Any]] = None,
    existing_pending_orders: Optional[List[Any]] = None,
    symbol_info: Any = None,
    symbol_info_resolver: Optional[Callable[[str], Any]] = None,
    enforce_safety_policy: bool = True,
    enforce_account_risk: bool = True,
    enforce_wallet_risk: bool = True,
    pending: bool = False,
    change: bool = False,
    margin_level_after: Optional[float] = None,
    gateway: Any = None,
) -> Optional[Dict[str, Any]]:
    """Evaluate configured guardrails against an order request, or a ``change`` that raises the risk of what is there.

    A market order that only reduces a netting position passes all limits on the risk of the account, however far that is
    beyond them. A ``pending`` order never counts as a reduction, because the position can be gone when it is filled.
    A change keeps the volume, so the caps for it do not count, nor reduce-only for the change of a position.
    ``margin_level_after`` is the level with the order; leave it out for a position, whose margin is in use already.
    With a ``gateway``, wallet risk is priced by MT5 instead of by tick values.
    """
    config = _guardrail_snapshot(config)
    if not _guardrails_active(config):
        return None
    if config is not None and not config.trading_enabled:
        return _build_guardrail_block(
            [trading_disabled_reason(config)],
            rule="trading_disabled",
            context={"symbol": symbol},
        )
    if _guardrails_ignored_for_demo(config, account_info=account_info):
        return None

    normalized_side = _infer_side_from_order_type(side)

    symbol_result = _evaluate_symbol_guardrails(config, symbol=symbol, volume=None if change else volume)
    if symbol_result is not None:
        return symbol_result

    existing_side, existing_net_volume = _resolve_existing_symbol_net(
        symbol=symbol,
        existing_positions=existing_positions,
    )
    reduces = not pending and _only_reduces(
        account_info, side=normalized_side, volume=volume, net_side=existing_side, net_volume=existing_net_volume,
    )
    if enforce_safety_policy:
        moves_stop = change and not pending  # Of a position, which gets neither larger nor smaller.
        if config.safety_reduce_only and not moves_stop and not _account_uses_netting(account_info):
            hedging = _account_uses_hedging(account_info)
            block = _build_guardrail_block(
                [
                    f"{_REDUCE_ONLY}, and " + (
                        "on this account every order opens a position of its own"
                        if hedging else "MetaTrader does not say whether an order can reduce a position on this account"
                    ) + ". Close positions with trade_close."
                ],
                rule="safety_policy",
                context={"symbol": symbol, "side": normalized_side},
            )
            if not hedging:
                block["error_code"] = "margin_mode_unknown"
            return block
        safety_result = _evaluate_safety_policy(
            config,
            volume=volume,
            stop_loss=stop_loss,
            deviation=deviation,
            side=None if moves_stop else normalized_side,
            existing_side=existing_side,
            existing_net_volume=existing_net_volume,
            waiting_volume=waiting_volume(
                existing_pending_orders, symbol=symbol, side=normalized_side,
            ) if pending else 0.0,
            reduces=reduces,
        )
        if safety_result is not None:
            return _build_guardrail_block(
                list(safety_result.get("violations") or []),
                rule="safety_policy",
                context={"symbol": symbol, "side": normalized_side},
            )

    if reduces:
        return None

    if enforce_account_risk:
        projected_total = _projected_exposure_lots(
            existing_positions=existing_positions,
            existing_pending_orders=existing_pending_orders,
            symbol=symbol,
            side=normalized_side,
            volume=volume,
            account_info=account_info,
            pending=pending,
        )
        account_result = _evaluate_account_risk_gate(
            config,
            account_info=account_info,
            projected_exposure_lots=projected_total,
            margin_level_after=margin_level_after,
        )
        if account_result is not None:
            block = _build_guardrail_block(
                list(account_result.get("violations") or []),
                rule="account_risk",
                context={
                    "symbol": symbol,
                    "volume": volume,
                    "projected_exposure_lots": round(projected_total, 4),
                },
            )
            error_code = account_result.get("error_code")
            if error_code is not None:
                block["error_code"] = error_code
            return block

    if enforce_wallet_risk:
        wallet_result = _evaluate_wallet_risk_limits(
            config,
            account_info=account_info,
            existing_positions=existing_positions,
            existing_pending_orders=existing_pending_orders,
            symbol_info=symbol_info,
            symbol_info_resolver=symbol_info_resolver,
            symbol=symbol,
            volume=volume,
            entry_price=entry_price,
            stop_loss=stop_loss,
            side=normalized_side,
            pending=pending,
            gateway=gateway,
        )
        if wallet_result is not None:
            return wallet_result

    return None


def limits_against_every_order(
    config: Optional[TradeLimits], gateway: Any, *, symbol: str, direction: Optional[str],
) -> List[str]:
    """The limits that refuse even the smallest order in the ``direction`` that the broker allows, by their names in active_rules.

    A limit on the risk needs a stop, so nobody can tell here.
    """
    config = _guardrail_snapshot(config).model_copy(update={"safety_require_stop_loss": False})
    account = gateway.account_info()
    positions, orders, unreadable = load_guardrail_book_snapshots(gateway, config, account_info=account)
    names: List[str] = []
    for side in () if unreadable else {"long": ("BUY",), "short": ("SELL",)}.get(str(direction), ("BUY", "SELL")):
        block = evaluate_trade_guardrails(
            config, symbol=symbol, volume=_safe_float_attr(gateway.symbol_info(symbol), "volume_min"), side=side,
            account_info=account, existing_positions=positions, existing_pending_orders=orders, enforce_wallet_risk=False,
        )
        if block is None:
            return []
        names += re.findall(r"MTDATA_TRADE_([A-Z_]+)", " ".join(block["violations"]))
    return [name.lower() for name in dict.fromkeys(names)]


def preview_trade_guardrails(
    config: Optional[TradeLimits],
    *,
    symbol: str,
    volume: Optional[float],
    stop_loss: Optional[float] = None,
    deviation: Optional[int] = None,
    side: Optional[str] = None,
    entry_price: Optional[float] = None,
    account_info: Any = None,
    existing_positions: Optional[List[Any]] = None,
    existing_pending_orders: Optional[List[Any]] = None,
    symbol_info: Any = None,
    symbol_info_resolver: Optional[Callable[[str], Any]] = None,
    pending: bool = False,
    margin_level_after: Optional[float] = None,
    gateway: Any = None,
) -> Dict[str, Any]:
    """Produce a dry-run friendly preview of guardrail checks."""
    config = _guardrail_snapshot(config)
    enabled = _guardrails_active(config)
    if not enabled:
        return {
            "enabled": False,
            "blocked": False,
            "checks_not_performed": [],
            "message": "No limits are set.",
        }
    ignored_for_demo = config.trading_enabled and _guardrails_ignored_for_demo(config, account_info=account_info)
    evaluation_config = config.model_copy(update={"guardrails_ignore_on_demo": False}) if ignored_for_demo else config
    wallet_risk_active = bool(config.risk_caps)
    resolved_symbol_info = symbol_info
    if wallet_risk_active and resolved_symbol_info is None and symbol_info_resolver:
        try:
            resolved_symbol_info = symbol_info_resolver(symbol)
        except Exception:
            resolved_symbol_info = None
    wallet_risk_ready = bool(
        wallet_risk_active
        and resolved_symbol_info is not None
        and entry_price is not None
        and math.isfinite(float(entry_price))
    )
    static_result = evaluate_trade_guardrails(
        evaluation_config,
        symbol=symbol,
        volume=volume,
        stop_loss=stop_loss,
        deviation=deviation,
        side=side,
        entry_price=entry_price,
        account_info=account_info,
        existing_positions=existing_positions,
        existing_pending_orders=existing_pending_orders,
        symbol_info=resolved_symbol_info,
        symbol_info_resolver=symbol_info_resolver,
        enforce_account_risk=True,
        enforce_wallet_risk=wallet_risk_ready,
        pending=pending,
        margin_level_after=margin_level_after,
        gateway=gateway,
    )
    checks_not_performed: List[str] = []
    if wallet_risk_active and not wallet_risk_ready:
        checks_not_performed.append("wallet_risk")
    if config.min_margin_level_pct is not None and margin_level_after is None:
        checks_not_performed.append("margin_level_after")
    preview = {
        "enabled": True,
        "rules": active_rules(config),
        "blocked": static_result is not None,
        "violations": list(static_result.get("violations") or [])
        if static_result
        else [],
        "rule": static_result.get("guardrail_rule") if static_result else None,
        "checks_not_performed": checks_not_performed,
    }
    if static_result:
        for key in (
            "error_code",
            "allowed_symbols_sample",
            "allowed_symbols_count",
            "guardrail_context",
        ):
            value = static_result.get(key)
            if value not in (None, "", []):
                preview[key] = value
    if ignored_for_demo:
        projection = dict(preview)
        projection.pop("enabled", None)
        return {
            "enabled": False,
            "blocked": False,
            "ignored_for_demo": True,
            "would_block_live": bool(preview["blocked"]),
            "checks_not_performed": list(preview["checks_not_performed"]),
            "live_projection": projection,
            "message": (
                "Trade guardrails are not enforced on this demo account; "
                "live_projection shows the decision for a live account."
            ),
        }
    return preview


def pending_order_risk_increased(
    *,
    symbol_info: Any,
    side: str,
    volume: float,
    existing_entry_price: Optional[float],
    existing_stop_loss: Optional[float],
    candidate_entry_price: Optional[float],
    candidate_stop_loss: Optional[float],
    gateway: Any = None,
) -> bool:
    """Whether more money can be lost up to the stop after a change of a pending order.

    Without a stop nothing limits the loss, so the first valid one always lowers it.
    """
    current_sl = _normalize_stop_loss_value(existing_stop_loss, symbol_info=symbol_info)
    next_sl = _normalize_stop_loss_value(candidate_stop_loss, symbol_info=symbol_info)
    current_entry = coerce_finite_float(existing_entry_price)
    next_entry = coerce_finite_float(candidate_entry_price)
    if next_sl is None or next_entry is None:
        return next_sl is None and current_sl is not None

    order = {"symbol_info": symbol_info, "volume": volume, "side": side, "gateway": gateway}
    next_risk, next_error = _estimate_order_risk_currency(entry_price=next_entry, stop_loss=next_sl, **order)
    if next_risk is None:
        return next_error in {"stop_loss_wrong_side", "tick_size_invalid", "tick_value_invalid"}
    if current_sl is None:
        return False
    if current_entry is None:
        return True
    current_risk, _error = _estimate_order_risk_currency(
        entry_price=current_entry, stop_loss=current_sl, wrong_side_policy="secured", **order,
    )
    # MetaTrader's calculator rounds.
    return current_risk is None or next_risk > current_risk * (1 + 1e-6) + 1e-9
