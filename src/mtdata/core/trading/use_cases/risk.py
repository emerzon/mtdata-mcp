"""Trade risk analysis, stress test, and VaR/CVaR use cases."""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, Iterable, List, Optional

from mtdata.analytics.trade_costs import round_trip_commission
from mtdata.bootstrap.settings import trade_guardrails_config
from mtdata.core.trading import validation
from mtdata.core.trading.common import account_context_id, build_trade_quote_context
from mtdata.core.trading.prepare import (
    OrderPlan,
    _margin,
    check_stop_and_target,
    level_after,
)
from mtdata.core.trading.requests import (
    KellySizing,
    TradeRiskAnalyzeRequest,
    TradeStressTestRequest,
    TradeVarCvarRequest,
)
from mtdata.core.trading.safety import (
    _estimate_order_risk_currency,
    account_number,
    active_rules,
    assess_margin_stress,
    evaluate_trade_guardrails,
    load_guardrail_book_snapshots,
)
from mtdata.core.trading.sizing import (
    PriceSensitivity,
    _floor_volume_steps,
    _resolve_reward_tick_value,
    _resolve_risk_tick_value,
    broker_move_pnl,
    compute_kelly_sizing_context,
    largest_volume,
    move_tick_value,
    price_sensitivity,
    whole_steps,
)
from mtdata.core.trading.use_cases.common import (
    _add_warning,
    _human_join,
    _round_optional_number,
    logger,
)
from mtdata.shared.constants import BROKER_VOLUME_UNIT, TIMEFRAME_SECONDS
from mtdata.shared.error_envelope import build_error_payload
from mtdata.shared.execution_logging import (
    infer_result_success,
    log_operation_finish,
    log_operation_start,
)
from mtdata.shared.market_units import account_currency_notional, price_delta_ticks
from mtdata.utils.barriers import normalize_trade_direction
from mtdata.utils.coercion import exact_integer, round_significant
from mtdata.utils.mt5 import (
    MT5ConnectionError,
    _symbol_suggestion_suffix,
    money_digits,
    resolve_broker_symbol_name,
)
from mtdata.utils.quote import positive_quote_value, resolve_quote_tick, tick_value
from mtdata.utils.time import bar_close_epoch, format_epoch_utc

from ....utils.mt5 import broker_now_epoch


def _resolve_trade_risk_direction(
    *,
    direction: Any,
    entry: float,
    stop_loss: float,
    take_profit: float | None = None,
) -> tuple[str | None, str | None, str]:
    direction_text = str(direction).strip() if direction is not None else ""
    if direction_text:
        direction_norm, direction_error = normalize_trade_direction(direction_text)
        return direction_norm, direction_error, "explicit"
    if stop_loss < entry:
        return "long", None, "inferred_from_stop_loss"
    if stop_loss > entry:
        return "short", None, "inferred_from_stop_loss"
    if take_profit is not None:
        if take_profit > entry:
            return "long", None, "inferred_from_take_profit"
        if take_profit < entry:
            return "short", None, "inferred_from_take_profit"
    return (
        None,
        "Unable to infer trade direction when stop_loss equals entry "
        "and take_profit is missing or also equals entry. "
        "Provide direction='long' or direction='short'.",
        "unable_to_infer",
    )


def _build_position_sizing_error(
    *,
    code: str,
    reason: str,
    field: Optional[str] = None,
    entry: Optional[float] = None,
    constraint: Optional[str] = None,
    remediation: Optional[str] = None,
    details: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    error: Dict[str, Any] = {
        "code": code,
        "reason": reason,
        "message": reason,
    }
    if field:
        error["field"] = field
    if entry is not None:
        error["entry"] = entry
    if constraint:
        error["constraint"] = constraint
    if remediation:
        error["remediation"] = remediation
    for key, value in (details or {}).items():
        if value is not None:
            error[key] = value
    return error


def _contract_observations(symbol_info: Any, volume: float, price: float) -> Dict[str, Optional[float]]:
    """Contract units are independent of account-currency tick sensitivity."""
    size = positive_quote_value(getattr(symbol_info, "trade_contract_size", None))
    product = volume * size * price if size is not None and price > 0 else None
    return {
        "contract_size": size,
        "contract_price_product": _round_optional_number(product, 2),
    }


def _observed_stop(value: Any) -> Optional[float]:
    """MT5 represents an unset stop by zero, not a malformed or negative price."""
    if value is None or (not isinstance(value, bool) and float(value) == 0.0):
        return None
    price = positive_quote_value(value)
    if price is None:
        raise ValueError("Invalid broker stop-loss price.")
    return price


def _broker_refusal(
    gateway: Any, symbol_info: Any, trade: Dict[str, Any], quote: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """What trade_place would refuse about a trade: a direction that the broker does not allow, or levels too close.

    With ``quote`` the entry is the market price, and the levels count from the price that would close the position.
    """
    side, entry = "BUY" if trade["direction"] == "long" else "SELL", trade["entry"]
    levels = {name: trade[name] for name in ("sl", "tp") if trade[name] is not None}
    plan = OrderPlan(str(trade["symbol"]), side, 0.0, info=symbol_info, levels=levels)
    forbidden = validation.direction_problem(gateway, symbol_info, side)
    if forbidden:
        plan.refuse(*forbidden)
    else:
        closes_at = positive_quote_value((quote or {}).get(plan.quote_side))
        check_stop_and_target(plan, *((closes_at, plan.quote_side) if closes_at else (entry, "entry")), entry)
    if not plan.problems:
        return None
    code = plan.problems[0]["error_code"]
    return _build_position_sizing_error(
        code=code, reason=plan.problems[0]["error"], entry=entry,
        remediation="Give the price of the stop, not its distance." if code == "stop_loss_too_far" else None,
    )


def _resolve_live_trade_risk_entry(
    *,
    gateway: Any,
    symbol: str,
    direction: Any,
    stop_loss: float | None = None,
) -> tuple[float | None, str | None, Dict[str, Any]]:
    try:
        raw_tick = gateway.symbol_info_tick(symbol)
    except Exception:
        return None, None, {}
    if raw_tick is None:
        return None, None, {}
    tick, quote_source = resolve_quote_tick(
        gateway,
        symbol,
        raw_tick,
        now_epoch=broker_now_epoch(),
    )
    if tick is None:
        return None, None, quote_source

    quote_context = build_trade_quote_context(
        symbol,
        tick,
        source_metadata=quote_source,
    )
    live_quote = quote_context.get("usable_for_live_trading") is True
    source_prefix = "live_tick" if live_quote else "last_available_tick"
    if not live_quote:
        quote_context["sizing_reference_only"] = True
        quote_context["sizing_warning"] = (
            "The last available non-live quote is retained as a geometry reference; "
            "refresh the quote before requesting a sizing recommendation."
        )

    bid = positive_quote_value(tick_value(tick, "bid"))
    ask = positive_quote_value(tick_value(tick, "ask"))
    if bid is not None:
        quote_context["bid"] = bid
    if ask is not None:
        quote_context["ask"] = ask
    direction_norm = None
    if direction is not None:
        direction_norm, direction_error = normalize_trade_direction(str(direction))
        if direction_error:
            direction_norm = None
    elif stop_loss is not None and bid is not None and ask is not None and bid <= ask:
        # Infer only outside the spread. Evaluation and sizing must use the
        # executable side of the same quote that established the direction.
        if stop_loss < bid:
            direction_norm = "long"
        elif stop_loss > ask:
            direction_norm = "short"

    if direction_norm == "long":
        if ask is not None:
            return ask, f"{source_prefix}_ask", quote_context
        if live_quote:
            quote_context["required_quote_side"] = "ask"
            quote_context["quote_side_missing"] = True
            return None, None, quote_context
        if bid is not None:
            return bid, f"{source_prefix}_bid_fallback", quote_context
    elif direction_norm == "short":
        if bid is not None:
            return bid, f"{source_prefix}_bid", quote_context
        if live_quote:
            quote_context["required_quote_side"] = "bid"
            quote_context["quote_side_missing"] = True
            return None, None, quote_context
        if ask is not None:
            return ask, f"{source_prefix}_ask_fallback", quote_context

    if bid is not None and ask is not None:
        return (bid + ask) / 2.0, f"{source_prefix}_mid", quote_context
    if bid is not None:
        return bid, f"{source_prefix}_bid_only", quote_context
    if ask is not None:
        return ask, f"{source_prefix}_ask_only", quote_context
    return None, None, quote_context


def _attach_trade_risk_quote_trust(
    result: Dict[str, Any],
    quote_context: Dict[str, Any],
    *,
    analysis_mode: str,
    entry_source: str | None = None,
) -> None:
    context = dict(quote_context)
    if analysis_mode == "research_geometry":
        context.pop("sizing_reference_only", None)
        context.pop("sizing_warning", None)
        if entry_source:
            context["entry_source"] = entry_source
    result["quote_context"] = context
    result["analysis_mode"] = analysis_mode
    for key in ("market_status", "market_status_reason", "data_stale"):
        if context.get(key) is not None:
            result[key] = context[key]
    if (
        analysis_mode == "research_geometry"
        and context.get("usable_for_live_trading") is not True
    ):
        reason = str(
            context.get("market_status_reason")
            or context.get("freshness_reason")
            or "stale_or_closed_session"
        )
        warning = (
            "Caller-supplied entry is research-only geometry; the current quote "
            f"is not live ({reason}). Prices can gap through this entry "
            "and stop, so do not treat the size as a live recommendation."
        )
        warnings = list(result.get("warnings") or [])
        if warning not in warnings:
            warnings.append(warning)
        result["warnings"] = warnings


def _validate_trade_risk_levels(
    *,
    direction: str,
    entry: float,
    stop_loss: float,
    take_profit: float | None,
) -> Dict[str, Any] | None:
    def _error(
        *,
        code: str,
        field: str,
        reason: str,
        constraint: str,
        value: float,
    ) -> Dict[str, Any]:
        return _build_position_sizing_error(
            code=code,
            field=field,
            reason=reason,
            entry=entry,
            constraint=constraint,
            details={field: value},
        )

    if direction == "long":
        if stop_loss >= entry:
            return _error(
                code="invalid_sl_for_direction",
                field="stop_loss",
                reason="For long trades, stop_loss must be below entry.",
                constraint="stop_loss < entry",
                value=stop_loss,
            )
        if take_profit is not None and take_profit <= entry:
            return _error(
                code="invalid_tp_for_direction",
                field="take_profit",
                reason="For long trades, take_profit must be above entry.",
                constraint="take_profit > entry",
                value=take_profit,
            )
        return None
    if stop_loss <= entry:
        return _error(
            code="invalid_sl_for_direction",
            field="stop_loss",
            reason="For short trades, stop_loss must be above entry.",
            constraint="stop_loss > entry",
            value=stop_loss,
        )
    if take_profit is not None and take_profit >= entry:
        return _error(
            code="invalid_tp_for_direction",
            field="take_profit",
            reason="For short trades, take_profit must be below entry.",
            constraint="take_profit < entry",
            value=take_profit,
        )
    return None


def _build_trade_evaluation(
    *,
    symbol: Optional[str],
    direction: Any,
    entry: float,
    stop_loss: float,
    take_profit: Optional[float],
    sym_info: Any = None,
    entry_source: str | None = None,
    gateway: Any = None,
    commission: Optional[float] = None,
    commission_source: str = "account_deals",
) -> Dict[str, Any]:
    """Check the levels of a trade and value one lot of it. ``commission`` is what one lot pays for opening and closing."""
    direction_norm, direction_error, direction_source = _resolve_trade_risk_direction(
        direction=direction,
        entry=float(entry),
        stop_loss=float(stop_loss),
        take_profit=float(take_profit) if take_profit is not None else None,
    )
    out: Dict[str, Any] = {
        "status": "invalid" if direction_error else "valid",
        "symbol": symbol,
        "direction": direction_norm,
        "direction_source": direction_source,
        "entry": float(entry),
        "sl": float(stop_loss),
        "tp": float(take_profit) if take_profit is not None else None,
    }
    if entry_source:
        out["entry_source"] = entry_source
    if direction_error or direction_norm is None:
        out["error"] = _build_position_sizing_error(
            code="direction_unable_to_infer" if direction_source == "unable_to_infer" else "invalid_direction",
            field="direction", reason=direction_error or "Unable to resolve trade direction.", entry=float(entry),
            remediation="Provide direction='long' or direction='short'.", details={"stop_loss": float(stop_loss)},
        )
        return out

    level_error = _validate_trade_risk_levels(
        direction=direction_norm,
        entry=float(entry),
        stop_loss=float(stop_loss),
        take_profit=float(take_profit) if take_profit is not None else None,
    )
    if level_error:
        out["status"] = "invalid"
        out["error"] = level_error
        return out

    sl_distance = abs(float(entry) - float(stop_loss))
    out["sl_distance_price"] = round(sl_distance, 10)
    if entry:
        out["sl_distance_pct"] = round((sl_distance / abs(float(entry))) * 100.0, 4)

    tick_size = validation._safe_float_attr(sym_info, "trade_tick_size")
    tick_value = validation._safe_float_attr(sym_info, "trade_tick_value")
    tick_value_profit = validation._safe_float_attr(
        sym_info, "trade_tick_value_profit"
    )
    tick_value_loss = validation._safe_float_attr(sym_info, "trade_tick_value_loss")
    risk_tick_value = _resolve_risk_tick_value(
        tick_value=tick_value,
        tick_value_loss=tick_value_loss,
        tick_value_profit=tick_value_profit,
    )
    reward_tick_value = _resolve_reward_tick_value(
        tick_value=tick_value,
        tick_value_profit=tick_value_profit,
        tick_value_loss=tick_value_loss,
    )
    risk_per_lot = None
    side = "BUY" if direction_norm == "long" else "SELL"
    if math.isfinite(tick_size) and tick_size > 0:
        risk_tick_value = move_tick_value(
            gateway, symbol, sym_info, side=side, start=float(entry), end=float(stop_loss),
            tick_size=tick_size, quoted=risk_tick_value,
        )
        sl_distance_ticks = abs(
            price_delta_ticks(float(entry), float(stop_loss), tick_size) or 0
        )
        out["tick_size"] = tick_size
        out["sl_distance_ticks"] = round(sl_distance_ticks, 4)
        if math.isfinite(risk_tick_value) and risk_tick_value > 0:
            out["risk_tick_value"] = round(risk_tick_value, 8)
            risk_per_lot = sl_distance_ticks * risk_tick_value + (commission or 0.0)
            out["risk_per_lot"] = round(risk_per_lot, 2)
            out["commission_per_lot"] = None if commission is None else round_significant(commission, 4)
            out["commission_source"] = "none_found" if commission is None else commission_source
    elif sym_info is not None:
        out["tick_metadata_warning"] = "Symbol tick size is unavailable or invalid."

    if take_profit is not None:
        tp_distance = abs(float(take_profit) - float(entry))
        out["tp_distance_price"] = round(tp_distance, 10)
        if entry:
            out["tp_distance_pct"] = round((tp_distance / abs(float(entry))) * 100.0, 4)
        if math.isfinite(tick_size) and tick_size > 0:
            reward_tick_value = move_tick_value(
                gateway, symbol, sym_info, side=side, start=float(entry), end=float(take_profit),
                tick_size=tick_size, quoted=reward_tick_value,
            )
            tp_distance_ticks = tp_distance / tick_size
            out["tp_distance_ticks"] = round(tp_distance_ticks, 4)
            if math.isfinite(reward_tick_value) and reward_tick_value > 0:
                reward_per_lot = tp_distance_ticks * reward_tick_value - (commission or 0.0)
                out["reward_tick_value"] = round(reward_tick_value, 8)
                out["reward_per_lot"] = round(reward_per_lot, 2)
                if risk_per_lot is not None and risk_per_lot > 0.0:
                    out["reward_risk_ratio"] = round(
                        reward_per_lot / risk_per_lot,
                        4,
                    )
        elif sl_distance > 0:
            out["reward_risk_ratio"] = round(tp_distance / sl_distance, 4)
            out["reward_risk_ratio_basis"] = "price_distance_fallback"
    units = {
        key: value
        for key, value in {
            "sl_distance_price": "price",
            "sl_distance_pct": "percent",
            "sl_distance_ticks": "ticks",
            "risk_tick_value": "account_currency_per_tick_per_lot",
            "risk_per_lot": "account_currency_per_lot",
            "commission_per_lot": "account_currency_per_lot_opened_and_closed",
            "tp_distance_price": "price",
            "tp_distance_pct": "percent",
            "tp_distance_ticks": "ticks",
            "reward_tick_value": "account_currency_per_tick_per_lot",
            "reward_per_lot": "account_currency_per_lot",
            "reward_risk_ratio": "scalar",
        }.items()
        if key in out
    }
    if units:
        out["units"] = units
    return out


# What the short answer keeps. The rest are units, repeats and steps of the calculation.
_SHORT_SIZE = (
    "status", "missing", "note", "suggested_volume", "risk_currency", "risk_pct", "requested_risk_pct",
    "unconstrained_volume", "sizing_notes", "margin_required",
)
_SHORT_TRADE = (
    "direction", "entry", "entry_source", "sl", "tp", "sl_distance_pct", "commission_per_lot", "reward_risk_ratio",
)
_SHORT_BOOK = (
    "tickets_without_stop_loss", "tickets_beyond_stop_loss", "positions_count", "pending_orders_count", "notional_to_equity",
)
_SHORT_ROW = (
    "ticket", "symbol", "type", "volume", "entry", "current_mark", "sl", "tp", "risk_currency", "risk_pct", "risk_status",
)


def _pick(values: Dict[str, Any], names: Iterable[str]) -> Dict[str, Any]:
    """These fields, if they say something."""
    return {name: values[name] for name in names if values.get(name) not in (None, [])}


def _short_book(risk: Dict[str, Any]) -> Dict[str, Any]:
    """What is at risk now. If some of it is unknown, how much of it was counted."""
    amounts = ("total_risk_currency", "total_risk_pct") if risk["risk_total_complete"] else (
        "quantified_risk_currency", "quantified_risk_pct", "risk_items_quantified", "risk_items_total",
    )
    status, level, margin = risk["overall_risk_status"], risk["quantified_risk_level"], risk["margin_stress"]
    return {
        "overall_risk_status": status,
        **({} if level == status else {"quantified_risk_level": level}),
        **_pick(risk, (*amounts, *_SHORT_BOOK)),
        **_pick(margin, ("margin_level_pct",)),
        **({} if margin["status"] == "normal" else {"margin_status": margin["status"]}),
    }


def _shape_trade_risk_analyze_payload(result: Dict[str, Any], *, detail: str) -> Dict[str, Any]:
    """For the short answer: first the size of a proposed trade, then what is at risk already, then the rows."""
    if str(detail).strip().lower() != "compact":
        return result
    account = result.get("account") or {}
    if result.get("error"):
        shown = {key: value for key, value in account.items() if key != "login"}
        return {**result, "account": shown} if account else result
    short = _pick(result, ("success", "candidate_valid", "sizing_eligible", "market_status", "market_status_reason"))
    for name, fields in (("position_sizing", _SHORT_SIZE), ("trade_evaluation", _SHORT_TRADE)):
        if name in result:
            short[name] = _pick(result[name], fields)
    book = "scoped_risk" if "scoped_risk" in result else "portfolio_risk"
    if result[book]["risk_items_total"]:
        short[book] = _short_book(result[book])
    else:
        orders = " or pending orders" if result[book]["pending_orders_included"] else ""
        short["message"] = f"No open positions{orders} in the analyzed scope."
    short["account"] = _pick(account, ("equity", "equity_available", "currency", "margin_free"))
    for name in ("positions", "pending_orders"):
        if result.get(name):
            short[name] = [{key: row[key] for key in _SHORT_ROW if key in row} for row in result[name]]
    quote = result.get("quote_context")
    if quote and quote.get("usable_for_live_trading") is not True:
        short["quote_context"] = quote
    return {**short, **_pick(result, ("risk_calculation_failures", "scope_warning", "warnings"))}


def _apply_trade_candidate_outcome(result: Dict[str, Any]) -> Dict[str, Any]:
    """Say at the top whether a proposed trade is valid, and if not, why."""
    trade, problem = result.get("trade_evaluation"), result.get("position_sizing_error")
    if trade is None and problem is None:
        return result
    valid, quote = trade is not None and trade["status"] == "valid", result.get("quote_context") or {}
    if valid:
        if (
            result.get("analysis_mode") != "research_geometry" and quote.get("sizing_reference_only") is True
            and quote.get("usable_for_live_trading") is not True
        ):
            problem = _build_position_sizing_error(
                code="quote_not_live_ready", entry=trade["entry"],
                reason=str(
                    quote.get("warning") or quote.get("sizing_warning")
                    or "The resolved entry quote is not usable for live trading."
                ),
                remediation=(
                    "Refresh the quote and rerun trade_risk_analyze, or provide an explicit entry for research-only geometry."
                ),
            )
            result["position_sizing_error"] = problem
            result.pop("position_sizing", None)
    elif trade is not None:
        problem = trade["error"]
        result.pop("position_sizing", None)
    result.update(geometry_valid=valid, sizing_eligible=(
        problem is None and result.get("position_sizing", {}).get("recommendation_status") == "proposed"
    ))
    if problem is None:
        result.update(candidate_valid=True, candidate_status="valid")
        return result
    result.update({
        "success": False,
        "candidate_valid": False,
        "candidate_status": "invalid" if trade is not None and not valid else "blocked",
        "error_code": problem["code"],
        "error": problem["reason"],
        "portfolio_snapshot_status": "available",
        **_pick(problem, ("missing_fields", "remediation")),
    })
    return result


def _historical_var_cvar_tail(
    pnl_values: Any, confidence: float, weights: Any = None,
) -> tuple[float, float, float]:
    from mtdata.analytics.tail_risk import empirical_loss_tail

    threshold, cvar, _ = empirical_loss_tail(pnl_values, confidence, weights)
    return max(0.0, -threshold), cvar, threshold


def _gaussian_var_cvar_tail(pnl_values: Any, confidence: float) -> tuple[float, float, float]:
    import numpy as np
    from scipy.stats import norm

    mean, spread = float(np.mean(pnl_values)), float(np.std(pnl_values, ddof=1))
    z_score = float(norm.ppf(1.0 - confidence))
    threshold = mean + spread * z_score
    tail_mean = mean - spread * float(norm.pdf(z_score)) / (1.0 - confidence)
    return max(0.0, -threshold), max(0.0, -tail_mean), threshold


def _cornish_fisher_applies(skewness: float, excess_kurtosis: float) -> bool:
    """Whether the expansion is a valid quantile function, one that never decreases, up to 4.5 standard deviations.

    If it is not, the estimated losses are too small. Tails that are a little thinner than normal break the rule only
    farther out, where one return in 150,000 lies.
    """
    import numpy as np

    z = np.linspace(-4.5, 4.5, 91)
    slope = 1 + skewness * z / 3 + excess_kurtosis * (z**2 - 1) / 8 - skewness**2 * (6 * z**2 - 5) / 36
    return bool((slope >= 0).all())


def _cornish_fisher_var_cvar_tail(
    pnl_values: Any, confidence: float, *, warnings_out: Optional[List[str]] = None
) -> tuple[float, float, float]:
    import numpy as np
    from scipy.stats import norm

    ordered = np.asarray(pnl_values, dtype=float)
    mean_pnl = float(np.mean(ordered))
    centered = ordered - mean_pnl
    std_pnl = float(np.std(ordered, ddof=1))
    if std_pnl == 0.0:
        return _gaussian_var_cvar_tail(ordered, confidence)

    alpha = 1.0 - confidence
    z_score = float(norm.ppf(alpha))
    standardized = centered / std_pnl
    skewness = float(np.mean(standardized ** 3))
    excess_kurtosis = float(np.mean(standardized ** 4) - 3.0)
    if not _cornish_fisher_applies(skewness, excess_kurtosis):
        if warnings_out is not None:
            warnings_out.append(
                "The Cornish-Fisher expansion does not fit the skew and tails of these returns. "
                "Using historical VaR and CVaR."
            )
        return _historical_var_cvar_tail(pnl_values, confidence)
    z_cf = (
        z_score
        + ((z_score**2 - 1.0) * skewness / 6.0)
        + ((z_score**3 - (3.0 * z_score)) * excess_kurtosis / 24.0)
        - (((2.0 * (z_score**3)) - (5.0 * z_score)) * (skewness**2) / 36.0)
    )
    threshold = mean_pnl + (std_pnl * z_cf)
    density = float(norm.pdf(z_score))
    standardized_tail_integral = (
        -density
        + (skewness * (-z_score * density) / 6.0)
        + (excess_kurtosis * ((1.0 - z_score**2) * density) / 24.0)
        - (
            (skewness**2)
            * ((1.0 - (2.0 * z_score**2)) * density)
            / 36.0
        )
    )
    tail_mean = mean_pnl + (std_pnl * standardized_tail_integral / alpha)
    var_value = max(0.0, -float(threshold))
    cvar_value = max(0.0, -tail_mean)
    return var_value, cvar_value, float(threshold)


def _calculate_var_cvar_from_pnl(
    pnl_values: Any,
    *,
    confidence: float,
    method: str,
    ewma_decay: float = 0.997,
    warnings_out: Optional[List[str]] = None,
) -> tuple[float, float, float]:
    if method in {"filtered_historical", "historical"}:
        return _historical_var_cvar_tail(pnl_values, confidence)
    if method in {"parametric", "gaussian"}:
        return _gaussian_var_cvar_tail(pnl_values, confidence)
    if method == "cornish_fisher":
        return _cornish_fisher_var_cvar_tail(pnl_values, confidence, warnings_out=warnings_out)
    if method == "ewma":
        import numpy as np

        return _historical_var_cvar_tail(pnl_values, confidence, ewma_decay ** np.arange(len(pnl_values))[::-1])
    raise ValueError(f"Unsupported VaR/CVaR method: {method}")


def _var_sample_quality(
    *,
    method: str,
    confidence: float,
    horizon_bars: int,
    observations: int,
    min_observations: int,
    tail_observations: Optional[int],
    ewma_decay: float,
) -> tuple[Dict[str, Any], Optional[str]]:
    """Judge whether enough independent observations lie in the tail.

    Overlapping holding periods share most of their bars, so 500 windows of 24 bars
    carry only about 21 independent results.
    """
    from mtdata.analytics.return_scenarios import MIN_TAIL_OBSERVATIONS

    tail_probability = 1.0 - confidence
    overlapping = method != "filtered_historical" and horizon_bars > 1
    if method == "ewma":
        # Kish's effective size of exponentially decaying weights.
        growth = (1.0 + ewma_decay) / (1.0 - ewma_decay)
        aged = ewma_decay**observations
        effective = growth * (1.0 - aged) / (1.0 + aged)
    else:
        effective = float(observations)
    if overlapping:
        effective /= horizon_bars
    empirical = method in {"filtered_historical", "historical"}
    needed_in_tail = MIN_TAIL_OBSERVATIONS if empirical else 2.0 if method == "ewma" else 0.0
    required = max(min_observations, 10 if not needed_in_tail else 0, math.ceil(
        round(needed_in_tail / tail_probability, 6),
    ))
    # Half an observation of slack keeps binary rounding from failing exact samples.
    sufficient = effective > required - 0.5
    quality: Dict[str, Any] = {
        "status": "ok" if sufficient else "insufficient",
        "observations": observations,
        "min_observations": min_observations,
        "min_observations_for_confidence": required,
    }
    if tail_observations is not None:
        quality["tail_observations"] = tail_observations
        quality["tail_observations_basis"] = "discrete_values_at_or_below_var_threshold"
    if overlapping or method == "ewma":
        quality["effective_observations"] = round(effective, 4)
    if needed_in_tail:
        quality["effective_tail_observations"] = round(effective * tail_probability, 4)
        quality["min_effective_tail_observations"] = needed_in_tail
        quality["effective_tail_observations_basis"] = (
            "observations_times_one_minus_confidence"
            if "effective_observations" not in quality
            else "effective_observations_times_one_minus_confidence"
        )
    if sufficient:
        return quality, None
    warning = (
        f"Sample is insufficient for a reliable {confidence * 100.0:g}% {method} estimate: "
        f"{effective:.4g} independent observations"
    )
    if needed_in_tail:
        warning += f" leave {effective * tail_probability:.3g} effective tail observations"
    warning += f", but {required} are needed"
    if method == "ewma" and observations / (horizon_bars if overlapping else 1) >= required:
        return quality, f"{warning}. Raise ewma_decay or lower the confidence."
    bars = required * (horizon_bars if overlapping else 1) + horizon_bars
    return quality, f"{warning}. Use a lookback of at least {bars} bars or a lower confidence."


def _format_var_cvar_observation_error(
    *,
    observation_name: str,
    available: int,
    required: int,
    lookback: int,
) -> str:
    message = (
        f"Not enough {observation_name} observations for VaR/CVaR calculation: "
        f"lookback={int(lookback)} yielded {int(available)}, need {int(required)}. "
        "Increase lookback"
    )
    if int(available) >= 2:
        return f"{message} or lower min_observations to <= {int(available)}."
    return f"{message}."


def _margin_status_after(account: Any, margin: Optional[float], loss: float) -> str:
    """The status of the margin with a trade. It is critical, too, if the free margin does not cover the loss at the stop."""
    free, used = account_number(account, "margin_free"), account_number(account, "margin") or 0.0
    if margin is None or free is None:
        return "unknown"
    return "critical" if free - margin < loss else assess_margin_stress(account, margin=used + margin)["status"]


def _size_trade(  # noqa: C901
    request: TradeRiskAnalyzeRequest,
    trade: Dict[str, Any],
    *,
    gateway: Any,
    account: Any,
    info: Any,
    positions: Any,
    commission: Optional[float],
    symbol_info: Callable[[str], Any],
    pending: bool,
) -> Dict[str, Any]:
    """Find the largest volume that loses at most the wanted share of the equity at the stop.

    It is smaller if the broker, the limits of the user or the margin allow less. Returns ``position_sizing``, and
    ``position_sizing_error`` if there is no such volume.
    """
    side, entry, target = "BUY" if trade["direction"] == "long" else "SELL", trade["entry"], trade["tp"]
    equity, digits = account_number(account, "equity"), money_digits(account)

    def value_of_a_lot(level: float, role: str) -> Optional[float]:
        """What the price distance to the stop or the target is worth. As in order previews."""
        return _estimate_order_risk_currency(
            symbol_info=info, volume=1.0, entry_price=entry, stop_loss=level, tick_value_role=role, gateway=gateway,
            side=side if role == "risk" else {"BUY": "SELL", "SELL": "BUY"}[side],
        )[0]

    def failed(code: str, reason: str, remediation: Optional[str] = None, **details: Any) -> Dict[str, Any]:
        return {"position_sizing_error": _build_position_sizing_error(
            code=code, reason=reason, remediation=remediation, details=details,
        )}

    price_loss = value_of_a_lot(trade["sl"], "risk")
    if not price_loss:
        return failed(
            "invalid_tick_configuration", "Symbol tick configuration is invalid for risk sizing", symbol=request.symbol,
        )
    loss = price_loss + (commission or 0.0)
    step, smallest, largest = (positive_quote_value(getattr(info, f"volume_{name}", None)) for name in ("step", "min", "max"))
    if (
        None in (step, smallest, largest) or smallest > largest or not math.isfinite(largest / step)
        or any(validation._validate_volume(volume, info)[1] is not None for volume in (smallest, largest))
    ):
        return failed(
            "invalid_volume_configuration",
            "Sizing requires positive broker volume limits aligned to a valid volume step.", symbol=request.symbol,
        )
    room = validation.volume_room(
        gateway, info, side, positions, gateway.orders_get(symbol=request.symbol),
    ) if validation.volume_limit(info) else None
    most = largest if room is None else min(largest, whole_steps(_floor_volume_steps(room, step), step))
    if most < smallest:
        return failed("volume_limit_exceeded", validation.describe_volume_room(info, room))

    risk_pct, kelly = request.desired_risk_pct, None
    if isinstance(request.sizing, KellySizing):
        risk_pct, kelly = compute_kelly_sizing_context(
            win_rate=request.sizing.win_rate, avg_win=request.sizing.avg_win, avg_loss=request.sizing.avg_loss,
            fraction_multiplier=request.sizing.fraction_multiplier, max_risk_pct=request.sizing.max_risk_pct,
        )
    allowed = equity * risk_pct / 100.0
    notes = {
        "inferred_from_stop_loss": ["Direction was inferred from stop-loss placement."],
        "inferred_from_take_profit": ["Direction was inferred from take-profit placement because stop-loss matched entry."],
    }.get(trade["direction_source"], [])
    sizing: Dict[str, Any] = {
        "recommendation_status": "proposed",
        "suggested_volume": 0.0,
        "risk_currency": 0.0,
        "risk_pct": 0.0,
        "requested_risk_currency": round(allowed, digits),
        "requested_risk_pct": round_significant(risk_pct, 4),
        "sizing_method": request.sizing.method,
        **({"kelly": kelly} if kelly else {}),
        "strict_risk": request.strict_risk,
        "raw_volume": round_significant(allowed / loss, 8),
        "volume_min": smallest,
        "volume_step": step,
        "volume_max": largest,
        "units": {"account_currency": getattr(account, "currency", None), "volume": BROKER_VOLUME_UNIT},
        "sizing_notes": notes,
    }

    def blocked(code: str, reason: str, remediation: Optional[str] = None, **details: Any) -> Dict[str, Any]:
        sizing.update(status=code, recommendation_status="blocked", **details)
        return {"position_sizing": sizing, **failed(code, reason, remediation, **details)}

    if not allowed:
        return blocked("kelly_no_edge", "These results have no edge, so the Kelly formula risks nothing.")

    volume = whole_steps(_floor_volume_steps(allowed / loss, step), step)
    rounding = "rounded_down_to_step"
    if volume < smallest:
        volume, rounding = smallest, "clamped_to_min_volume"
        risked = 100.0 * volume * loss / equity
        if risked > risk_pct * (1.0 + 1e-9):
            text = (
                f"The smallest volume, {smallest:g} lots, risks {round_significant(risked, 2):g}% of the equity, and "
                f"{round_significant(risk_pct, 2):g}% is wanted."
            )
            if request.strict_risk:
                return blocked(
                    "risk_too_small_for_min_lot", text,
                    "Skip the trade. Only if you really want to risk that much, ask for a higher risk, or accept the smallest "
                    "volume with --strict-risk false.",
                    min_viable_volume=smallest, min_viable_risk_currency=round(volume * loss, digits),
                    min_viable_risk_pct=round(risked, 2),
                )
            notes.append(text)
    wanted = volume  # What the risk alone would allow
    if volume > most:
        volume, rounding = most, "clamped_to_max_volume"
        notes.append(
            f"The broker takes at most {largest:g} lots." if most == largest else validation.describe_volume_room(info, room)
        )

    trade_guardrails_config.renew()
    if active_rules(trade_guardrails_config, account_info=account):
        held, waiting, unreadable = load_guardrail_book_snapshots(gateway, trade_guardrails_config, account_info=account)
        if unreadable:
            return blocked(unreadable["error_code"], unreadable["error"], unreadable.get("remediation"))

        def limit_against(lots: float) -> Optional[Dict[str, Any]]:
            return evaluate_trade_guardrails(
                trade_guardrails_config, symbol=request.symbol, volume=lots, stop_loss=trade["sl"], side=side,
                entry_price=entry, account_info=account, existing_positions=held, existing_pending_orders=waiting,
                symbol_info=info, symbol_info_resolver=symbol_info, pending=pending, gateway=gateway,
                margin_level_after=level_after(account, _margin(gateway, side, request.symbol, lots, entry), 0.0),
            )

        limit = limit_against(volume)
        if limit:
            fitting = largest_volume(lambda lots: limit_against(lots) is None, volume, step=step, minimum=smallest)
            if fitting is None:
                limit = limit_against(smallest) or limit
                return blocked(
                    "guardrail_volume_block", " ".join(limit["violations"]),
                    "That is so for the smallest volume already, so it does not help to risk less.",
                    unconstrained_volume=wanted, guardrail_rule=limit["guardrail_rule"],
                )
            sizing["guardrail_rule"] = limit["guardrail_rule"]
            volume, rounding = fitting, "clamped_to_guardrail_max_volume"
            notes.append(" ".join(limit["violations"]))

    def status_with(lots: float) -> str:
        return _margin_status_after(account, _margin(gateway, side, request.symbol, lots, entry), lots * loss)

    margin, free = _margin(gateway, side, request.symbol, volume, entry), account_number(account, "margin_free")
    # An account whose margin is stressed already may stay so, but not become critical.
    good = {"normal", assess_margin_stress(account)["status"]}
    if status_with(volume) not in good | {"unknown"}:
        fitting = largest_volume(lambda lots: status_with(lots) in good, volume, step=step, minimum=smallest)
        if fitting is None or margin > free:
            hint = f" {fitting:g} lots would leave enough free margin." if fitting else ""
            return blocked(
                "insufficient_free_margin",
                "The proposed volume requires more margin than the account has available." if margin > free else
                "Even the smallest volume would bring the account close to a margin call, or leave too little free margin "
                "for the loss at the stop.",
                f"Reduce the requested risk or free account margin, then rerun trade_risk_analyze.{hint}" if margin > free else
                "Close or reduce positions, or add funds.",
                unconstrained_volume=wanted, affordable_volume=fitting, margin_required=round(margin, digits),
                margin_free=round(free, digits),
            )
        volume, rounding = fitting, "clamped_to_free_margin"
        margin = _margin(gateway, side, request.symbol, volume, entry)
        notes.append(
            "More would bring the account close to a margin call, or leave too little free margin for the loss at the stop."
        )

    risked = 100.0 * volume * loss / equity
    price_gain = value_of_a_lot(target, "reward") if target else None
    gain = None if price_gain is None else price_gain - (commission or 0.0)
    sizing.update({
        "suggested_volume": volume,
        **({"unconstrained_volume": wanted} if volume < wanted else {}),
        "risk_currency": round(volume * loss, digits),
        "risk_pct": round(risked, 2),
        "risk_compliance": (
            "exceeds_requested_risk" if risked > risk_pct * (1.0 + 1e-9)
            else "within_requested_risk" if rounding == "rounded_down_to_step" else "capped_below_requested_risk"
        ),
        "volume_rounding": rounding,
        "reward_currency": None if gain is None else round(volume * gain, digits),
        "rr_ratio": None if gain is None else round(gain / loss, 2),
        "notional_value": _round_optional_number(
            account_currency_notional(volume=volume, price=entry, symbol_info=info), digits,
        ),
        "margin_required": None if margin is None else round(margin, digits),
    })
    return {"position_sizing": sizing}


def run_trade_risk_analyze(  # noqa: C901
    request: TradeRiskAnalyzeRequest,
    *,
    gateway: Any,
) -> Dict[str, Any]:
    # Resolving an omitted entry must not turn it into caller-supplied geometry
    # on the next invocation with the same request.
    request = request.model_copy()
    started_at = time.perf_counter()
    log_operation_start(
        logger,
        operation="trade_risk_analyze",
        symbol=request.symbol,
        desired_risk_pct=request.desired_risk_pct,
    )

    def _finish(result: Dict[str, Any]) -> Dict[str, Any]:
        result = _apply_trade_candidate_outcome(result)
        result = _shape_trade_risk_analyze_payload(
            result,
            detail=str(getattr(request, "detail", "compact")),
        )
        if not str(result.get("error") or "").strip():
            result.setdefault("as_of", format_epoch_utc(broker_now_epoch()))
        log_operation_finish(
            logger,
            operation="trade_risk_analyze",
            started_at=started_at,
            success=infer_result_success(result),
            symbol=request.symbol,
            desired_risk_pct=request.desired_risk_pct,
        )
        return result

    try:
        gateway.ensure_connection()
    except MT5ConnectionError as exc:
        return _finish({"error": str(exc)})
    candidate_symbol_info, symbol_error = validation._lookup_trading_symbol(gateway, request.symbol)
    if symbol_error is not None:
        return _finish(symbol_error)

    symbol_info_cache: Dict[str, Any] = {}
    if request.symbol:
        symbol_info_cache[request.symbol] = candidate_symbol_info

    def _symbol_info(symbol: str) -> Any:
        if symbol not in symbol_info_cache:
            try:
                symbol_info_cache[symbol] = gateway.symbol_info(symbol)
            except Exception:
                symbol_info_cache[symbol] = None
        return symbol_info_cache[symbol]

    def _analyze_risk():  # noqa: C901
        try:
            entry_was_omitted = request.entry is None
            account = gateway.account_info()
            if account is None:
                return {"error": "Failed to get account info"}

            equity = validation._safe_float_attr(account, "equity", None)
            equity_available = equity is not None and equity > 0
            margin_stress = assess_margin_stress(account)
            currency = getattr(account, "currency", None)
            try:
                positions = (
                    gateway.positions_get(symbol=request.symbol)
                    if request.symbol
                    else gateway.positions_get()
                )
            except Exception:
                positions = None
            if positions is None:
                return validation.snapshot_unavailable_error(
                    gateway,
                    snapshot="positions",
                    context="analyze open-position risk",
                )
            portfolio_positions_total: Optional[int] = None
            other_positions_without_sl: Optional[int] = None
            portfolio_snapshot_available = True
            if request.symbol:
                try:
                    portfolio_positions = gateway.positions_get()
                except Exception:
                    portfolio_positions = None
                if portfolio_positions is None:
                    portfolio_snapshot_available = False
                else:
                    portfolio_positions_list = list(portfolio_positions)
                    portfolio_positions_total = len(portfolio_positions_list)
                    requested_symbol = str(request.symbol).strip().casefold()
                    other_positions_without_sl = sum(
                        1
                        for position in portfolio_positions_list
                        if str(getattr(position, "symbol", "") or "")
                        .strip()
                        .casefold()
                        != requested_symbol
                        and validation._safe_float_attr(position, "sl", 0.0) <= 0.0
                    )

            position_risks: List[Dict[str, Any]] = []
            pending_order_risks: List[Dict[str, Any]] = []
            risk_calculation_failures: List[Dict[str, Any]] = []
            total_risk_currency = 0.0
            total_pending_risk_currency = 0.0
            open_risk_items_total = 0
            open_risk_items_quantified = 0
            pending_risk_items_total = 0
            pending_risk_items_quantified = 0
            positions_without_sl = 0
            positions_with_breached_stops = 0
            total_stop_overrun_currency = 0.0
            pending_orders_without_sl = 0
            total_notional_exposure = 0.0
            total_pending_notional_exposure = 0.0
            notional_items_included = 0
            for pos in positions:
                open_risk_items_total += 1
                try:
                    symbol_key = str(getattr(pos, "symbol", ""))
                    sym_info = _symbol_info(symbol_key)
                    if sym_info is None:
                        risk_calculation_failures.append(
                            {
                                "ticket": getattr(pos, "ticket", None),
                                "symbol": getattr(pos, "symbol", None),
                                "error": f"Failed to get symbol info for {getattr(pos, 'symbol', None)}",
                                "error_type": "SymbolInfoUnavailable",
                            }
                        )
                        continue

                    entry_price = positive_quote_value(getattr(pos, "price_open", None))
                    mark_price = positive_quote_value(getattr(pos, "price_current", None))
                    if mark_price is None:
                        raise ValueError(
                            "Current mark price is unavailable; remaining stop risk "
                            "cannot be calculated."
                        )
                    sl_price = _observed_stop(getattr(pos, "sl", None))
                    tp_price = positive_quote_value(getattr(pos, "tp", None))
                    volume = positive_quote_value(getattr(pos, "volume", None))
                    if volume is None:
                        raise ValueError("Position volume must be positive and finite.")

                    tick_value = validation._safe_float_attr(
                        sym_info, "trade_tick_value"
                    )
                    tick_value_profit = validation._safe_float_attr(
                        sym_info, "trade_tick_value_profit"
                    )
                    tick_value_loss = validation._safe_float_attr(
                        sym_info, "trade_tick_value_loss"
                    )
                    tick_size = validation._safe_float_attr(sym_info, "trade_tick_size")
                    risk_tick_value = _resolve_risk_tick_value(
                        tick_value=tick_value,
                        tick_value_loss=tick_value_loss,
                        tick_value_profit=tick_value_profit,
                    )
                    reward_tick_value = _resolve_reward_tick_value(
                        tick_value=tick_value,
                        tick_value_profit=tick_value_profit,
                        tick_value_loss=tick_value_loss,
                    )
                    if not math.isfinite(tick_size) or tick_size <= 0:
                        tick_size = 0.0
                    tick_value_valid = (
                        math.isfinite(risk_tick_value) and risk_tick_value > 0
                    )
                    notional_value = account_currency_notional(
                        volume=volume,
                        price=mark_price,
                        symbol_info=sym_info,
                    )
                    if notional_value is not None:
                        total_notional_exposure += notional_value
                        notional_items_included += 1

                    risk_currency = None
                    stop_overrun_currency = None
                    risk_pct = None
                    reward_currency = None
                    rr_ratio = None
                    reward_status = "undefined"
                    risk_status = "undefined"
                    side = validation._resolve_position_side(pos, gateway)
                    is_buy_position = side == "BUY"

                    if side is None:
                        risk_calculation_failures.append(
                            {
                                "ticket": getattr(pos, "ticket", None),
                                "symbol": getattr(pos, "symbol", None),
                                "error": "Unable to determine position side.",
                                "error_type": "UnknownPositionSide",
                            }
                        )
                    elif sl_price and tick_size > 0 and tick_value_valid:
                        risk_tick_value = move_tick_value(
                            gateway, symbol_key, sym_info, side=side, start=mark_price, end=sl_price,
                            tick_size=tick_size, quoted=risk_tick_value, opened=entry_price,
                        )
                        risk_ticks = (
                            price_delta_ticks(mark_price, sl_price, tick_size)
                            if is_buy_position
                            else price_delta_ticks(sl_price, mark_price, tick_size)
                        )
                        if risk_ticks is None or not math.isfinite(risk_ticks * risk_tick_value * volume):
                            raise ValueError("Unable to value the remaining stop distance.")
                        stop_breached = risk_ticks < 0
                        if stop_breached:
                            positions_with_breached_stops += 1
                            stop_overrun_currency = (
                                abs(risk_ticks)
                                * risk_tick_value
                                * abs(volume)
                            )
                            total_stop_overrun_currency += stop_overrun_currency
                            risk_status = "breached"
                        else:
                            risk_currency = risk_ticks * risk_tick_value * volume
                            risk_pct = (
                                (risk_currency / equity) * 100.0
                                if equity_available
                                else None
                            )
                            total_risk_currency += risk_currency
                            risk_status = "defined"

                        if tp_price:
                            reward_tick_value = move_tick_value(
                                gateway, symbol_key, sym_info, side=side, start=mark_price, end=tp_price,
                                tick_size=tick_size, quoted=reward_tick_value, opened=entry_price,
                            )
                            reward_ticks = (
                                price_delta_ticks(tp_price, mark_price, tick_size)
                                if is_buy_position
                                else price_delta_ticks(mark_price, tp_price, tick_size)
                            )
                            if reward_ticks is not None and reward_ticks > 0:
                                if (
                                    math.isfinite(reward_tick_value)
                                    and reward_tick_value > 0.0
                                ):
                                    reward_currency = (
                                        reward_ticks
                                        * reward_tick_value
                                        * abs(volume)
                                    )
                                    reward_status = "defined"
                                    if (
                                        risk_currency is not None
                                        and risk_currency > 0
                                    ):
                                        rr_ratio = reward_currency / risk_currency
                                else:
                                    reward_status = "tick_value_unavailable"
                            else:
                                reward_status = "invalid"
                    elif sl_price:
                        risk_status = "undefined"
                        risk_calculation_failures.append(
                            {
                                "ticket": getattr(pos, "ticket", None),
                                "symbol": getattr(pos, "symbol", None),
                                "error": "Stop-loss is set but symbol tick metadata is invalid.",
                                "error_type": "InvalidTickConfiguration",
                            }
                        )
                    else:
                        positions_without_sl += 1
                        risk_status = "unlimited"

                    if risk_status == "defined":
                        open_risk_items_quantified += 1

                    position_risks.append(
                        {
                            "ticket": pos.ticket,
                            "symbol": pos.symbol,
                            "type": side or "UNKNOWN",
                            "volume": volume,
                            "volume_unit": "broker_lot",
                            **_contract_observations(sym_info, volume, mark_price),
                            "lot_definition": (
                                "1 broker lot equals contract_size contract units."
                            ),
                            "entry": entry_price,
                            "current_mark": mark_price,
                            "risk_reference_price": mark_price,
                            "risk_reference_basis": "current_mark",
                            "sl": sl_price,
                            "tp": tp_price,
                            "risk_currency": _round_optional_number(
                                risk_currency, 2
                            ),
                            "risk_pct": _round_optional_number(risk_pct, 2),
                            "risk_status": risk_status,
                            "stop_overrun_currency": _round_optional_number(
                                stop_overrun_currency, 2
                            ),
                            "notional_value": _round_optional_number(
                                notional_value, 2
                            ),
                            "reward_currency": _round_optional_number(
                                reward_currency, 2
                            ),
                            "risk_tick_value": _round_optional_number(
                                risk_tick_value, 8
                            ),
                            "reward_tick_value": _round_optional_number(
                                reward_tick_value, 8
                            ),
                            "reward_status": reward_status,
                            "rr_ratio": _round_optional_number(rr_ratio, 2),
                        }
                    )
                except Exception as exc:
                    risk_calculation_failures.append(
                        {
                            "ticket": getattr(pos, "ticket", None),
                            "symbol": getattr(pos, "symbol", None),
                            "error": str(exc),
                            "error_type": type(exc).__name__,
                        }
                    )
                    continue

            quantified_open_position_risk_currency = total_risk_currency
            open_position_risk_complete = (
                open_risk_items_quantified == open_risk_items_total
            )
            open_position_risk_currency = (
                quantified_open_position_risk_currency
                if open_position_risk_complete
                else None
            )
            open_position_notional_exposure = total_notional_exposure

            if getattr(request, "include_pending", True):
                pending_orders = (
                    gateway.orders_get(symbol=request.symbol)
                    if request.symbol
                    else gateway.orders_get()
                )
                if pending_orders is None:
                    return validation.snapshot_unavailable_error(
                        gateway,
                        snapshot="orders",
                        context="include pending-order risk",
                    )
                buy_stop_limit_type = validation._safe_int_attr(
                    gateway, "ORDER_TYPE_BUY_STOP_LIMIT", 6
                )
                sell_stop_limit_type = validation._safe_int_attr(
                    gateway, "ORDER_TYPE_SELL_STOP_LIMIT", 7
                )
                pending_buy_types = {
                    validation._safe_int_attr(gateway, "ORDER_TYPE_BUY_LIMIT", 2),
                    validation._safe_int_attr(gateway, "ORDER_TYPE_BUY_STOP", 4),
                    buy_stop_limit_type,
                }
                pending_sell_types = {
                    validation._safe_int_attr(gateway, "ORDER_TYPE_SELL_LIMIT", 3),
                    validation._safe_int_attr(gateway, "ORDER_TYPE_SELL_STOP", 5),
                    sell_stop_limit_type,
                }
                pending_stop_limit_types = {
                    buy_stop_limit_type,
                    sell_stop_limit_type,
                }
                for order in pending_orders:
                    pending_risk_items_total += 1
                    try:
                        symbol_key = str(getattr(order, "symbol", ""))
                        sym_info = _symbol_info(symbol_key)
                        if sym_info is None:
                            risk_calculation_failures.append(
                                {
                                    "scope": "pending_order",
                                    "ticket": getattr(order, "ticket", None),
                                    "symbol": getattr(order, "symbol", None),
                                    "error": f"Failed to get symbol info for {getattr(order, 'symbol', None)}",
                                    "error_type": "SymbolInfoUnavailable",
                                }
                            )
                            continue

                        order_type = exact_integer(getattr(order, "type", None))
                        is_stop_limit = int(order_type) in pending_stop_limit_types
                        trigger_price = validation._safe_float_attr(
                            order, "price_open", 0.0
                        )
                        stop_limit_price = validation._safe_float_attr(
                            order, "price_stoplimit", 0.0
                        )
                        entry_price = (
                            float(stop_limit_price)
                            if is_stop_limit
                            and stop_limit_price is not None
                            and stop_limit_price > 0.0
                            else float(trigger_price or 0.0)
                            if not is_stop_limit
                            else 0.0
                        )
                        entry_price_basis = (
                            "price_stoplimit" if is_stop_limit else "price_open"
                        )
                        sl_price = _observed_stop(getattr(order, "sl", None))
                        tp_price = positive_quote_value(getattr(order, "tp", None))
                        volume = positive_quote_value(
                            getattr(
                                order,
                                "volume_current",
                                getattr(order, "volume_initial", getattr(order, "volume", None)),
                            )
                        )
                        if volume is None:
                            raise ValueError("Pending volume must be positive and finite.")

                        tick_value = validation._safe_float_attr(sym_info, "trade_tick_value")
                        tick_value_profit = validation._safe_float_attr(
                            sym_info, "trade_tick_value_profit"
                        )
                        tick_value_loss = validation._safe_float_attr(sym_info, "trade_tick_value_loss")
                        tick_size = validation._safe_float_attr(sym_info, "trade_tick_size")
                        risk_tick_value = _resolve_risk_tick_value(
                            tick_value=tick_value,
                            tick_value_loss=tick_value_loss,
                            tick_value_profit=tick_value_profit,
                        )
                        reward_tick_value = _resolve_reward_tick_value(
                            tick_value=tick_value,
                            tick_value_profit=tick_value_profit,
                            tick_value_loss=tick_value_loss,
                        )
                        if not math.isfinite(tick_size) or tick_size <= 0:
                            tick_size = 0.0
                        tick_value_valid = math.isfinite(risk_tick_value) and risk_tick_value > 0
                        notional_value = account_currency_notional(
                            volume=volume,
                            price=entry_price,
                            symbol_info=sym_info,
                        )
                        if notional_value is not None:
                            total_pending_notional_exposure += notional_value
                            notional_items_included += 1

                        is_buy_order = int(order_type) in pending_buy_types
                        is_sell_order = int(order_type) in pending_sell_types
                        direction_label = "BUY" if is_buy_order else "SELL" if is_sell_order else "UNKNOWN"

                        risk_currency = None
                        risk_pct = None
                        reward_currency = None
                        rr_ratio = None
                        reward_status = "undefined"
                        risk_status = "undefined"
                        if entry_price > 0 and sl_price and tick_size > 0 and tick_value_valid and direction_label != "UNKNOWN":
                            risk_tick_value = move_tick_value(
                                gateway, symbol_key, sym_info, side=direction_label, start=entry_price,
                                end=sl_price, tick_size=tick_size, quoted=risk_tick_value,
                            )
                            risk_ticks = (
                                price_delta_ticks(entry_price, sl_price, tick_size)
                                if is_buy_order
                                else price_delta_ticks(sl_price, entry_price, tick_size)
                            )
                            if risk_ticks is None or risk_ticks <= 0:
                                raise ValueError("Pending stop must be at least one tick on the loss side of entry.")
                            risk_currency = risk_ticks * risk_tick_value * volume
                            if not math.isfinite(risk_currency):
                                raise ValueError("Unable to value the pending stop distance.")
                            risk_pct = (risk_currency / equity) * 100.0 if equity_available else None
                            total_pending_risk_currency += risk_currency
                            risk_status = "defined"
                            if tp_price:
                                reward_tick_value = move_tick_value(
                                    gateway, symbol_key, sym_info, side=direction_label, start=entry_price,
                                    end=tp_price, tick_size=tick_size, quoted=reward_tick_value,
                                )
                                reward_ticks = (
                                    price_delta_ticks(tp_price, entry_price, tick_size)
                                    if is_buy_order
                                    else price_delta_ticks(entry_price, tp_price, tick_size)
                                )
                                if reward_ticks is not None and reward_ticks > 0:
                                    if (
                                        math.isfinite(reward_tick_value)
                                        and reward_tick_value > 0.0
                                    ):
                                        reward_currency = (
                                            reward_ticks
                                            * reward_tick_value
                                            * abs(volume)
                                        )
                                        reward_status = "defined"
                                        if risk_currency > 0:
                                            rr_ratio = (
                                                reward_currency / risk_currency
                                            )
                                    else:
                                        reward_status = "tick_value_unavailable"
                                else:
                                    reward_status = "invalid"
                        elif sl_price:
                            risk_error = (
                                "Pending stop-limit order has no valid "
                                "price_stoplimit entry price."
                                if is_stop_limit and entry_price <= 0.0
                                else (
                                    "Pending order has stop-loss but entry, direction, "
                                    "or symbol tick metadata is invalid."
                                )
                            )
                            risk_calculation_failures.append(
                                {
                                    "scope": "pending_order",
                                    "ticket": getattr(order, "ticket", None),
                                    "symbol": getattr(order, "symbol", None),
                                    "error": risk_error,
                                    "error_type": "InvalidPendingRiskMetadata",
                                }
                            )
                        else:
                            pending_orders_without_sl += 1
                            risk_status = "unlimited"

                        if risk_status == "defined":
                            pending_risk_items_quantified += 1

                        pending_order_risks.append(
                            {
                                "ticket": getattr(order, "ticket", None),
                                "symbol": getattr(order, "symbol", None),
                                "type": direction_label,
                                "volume": volume,
                                "volume_unit": "broker_lot",
                                **_contract_observations(sym_info, volume, entry_price),
                                "lot_definition": (
                                    "1 broker lot equals contract_size contract units."
                                ),
                                "entry": entry_price,
                                "entry_price_basis": entry_price_basis,
                                **(
                                    {
                                        "trigger_price": trigger_price,
                                        "stop_limit_price": (
                                            stop_limit_price
                                            if stop_limit_price
                                            and stop_limit_price > 0.0
                                            else None
                                        ),
                                    }
                                    if is_stop_limit
                                    else {}
                                ),
                                "sl": sl_price,
                                "tp": tp_price,
                                "risk_currency": _round_optional_number(risk_currency, 2),
                                "risk_pct": _round_optional_number(risk_pct, 2),
                                "risk_status": risk_status,
                                "notional_value": _round_optional_number(
                                    notional_value, 2
                                ),
                                "reward_currency": _round_optional_number(reward_currency, 2),
                                "risk_tick_value": _round_optional_number(
                                    risk_tick_value, 8
                                ),
                                "reward_tick_value": _round_optional_number(
                                    reward_tick_value, 8
                                ),
                                "reward_status": reward_status,
                                "rr_ratio": _round_optional_number(rr_ratio, 2),
                            }
                        )
                    except Exception as exc:
                        risk_calculation_failures.append(
                            {
                                "scope": "pending_order",
                                "ticket": getattr(order, "ticket", None),
                                "symbol": getattr(order, "symbol", None),
                                "error": str(exc),
                                "error_type": type(exc).__name__,
                            }
                        )
                        continue

            quantified_risk_currency = (
                total_risk_currency + total_pending_risk_currency
            )
            risk_items_total = open_risk_items_total + pending_risk_items_total
            risk_items_quantified = (
                open_risk_items_quantified + pending_risk_items_quantified
            )
            risk_total_complete = risk_items_quantified == risk_items_total
            total_risk_currency = (
                quantified_risk_currency if risk_total_complete else None
            )
            pending_risk_complete = (
                pending_risk_items_quantified == pending_risk_items_total
            )
            contingent_pending_risk_currency = (
                total_pending_risk_currency if pending_risk_complete else None
            )
            total_notional_exposure += total_pending_notional_exposure
            quantified_risk_pct = (
                (quantified_risk_currency / equity) * 100.0 if equity_available else None
            )
            total_risk_pct = (
                quantified_risk_pct if risk_total_complete else None
            )
            notional_exposure_pct = (
                (total_notional_exposure / equity) * 100.0 if equity_available else None
            )

            if (
                positions_without_sl > 0
                or pending_orders_without_sl > 0
                or positions_with_breached_stops > 0
            ):
                stop_risk_level = "unlimited"
            elif quantified_risk_pct is None or not risk_total_complete:
                stop_risk_level = "unknown"
            else:
                stop_risk_level = (
                    "high"
                    if quantified_risk_pct > 10
                    else "moderate"
                    if quantified_risk_pct > 5
                    else "low"
                )
            margin_risk_level = (
                "high" if margin_stress["status"] == "critical"
                else "moderate" if margin_stress["status"] == "stressed"
                else "low" if margin_stress["status"] == "normal" else "unknown"
            )
            notional_risk_level = (
                "unknown" if notional_exposure_pct is None or notional_items_included < risk_items_total
                else "high" if notional_exposure_pct >= 400.0
                else "moderate" if notional_exposure_pct >= 200.0 else "low"
            )
            risk_rank = {
                "unknown": -1,
                "low": 0,
                "moderate": 1,
                "high": 2,
                "unlimited": 3,
            }
            quantified_risk_level = max(
                (stop_risk_level, margin_risk_level, notional_risk_level),
                key=lambda value: risk_rank[value],
            )
            if quantified_risk_level == "low" and "unknown" in (stop_risk_level, notional_risk_level):
                quantified_risk_level = "unknown"

            if (
                positions_without_sl > 0
                or pending_orders_without_sl > 0
                or positions_with_breached_stops > 0
            ):
                overall_risk_status = "unlimited"
            elif risk_calculation_failures or not equity_available:
                overall_risk_status = "incomplete"
            else:
                overall_risk_status = "defined"

            account_payload: Dict[str, Any] = {
                "equity": round(equity, 2) if equity is not None else 0.0,
                **({"equity_available": False} if equity is None else {}),
                "currency": currency,
            }
            leverage = validation._safe_float_attr(account, "leverage", 0.0)
            margin_used = validation._safe_float_attr(account, "margin", 0.0)
            margin_free = validation._safe_float_attr(account, "margin_free", 0.0)
            if leverage > 0:
                account_payload["leverage"] = round(leverage, 2)
            account_payload["margin_used"] = round(margin_used, 2)
            account_payload["margin_free"] = round(margin_free, 2)
            account_login = getattr(account, "login", None)
            account_server = getattr(account, "server", None)
            context_id = account_context_id(account_login, account_server)
            if context_id is not None:
                account_payload = {
                    "account_context_id": context_id,
                    **account_payload,
                }
            if account_login is not None:
                account_payload = {"login": account_login, **account_payload}

            result: Dict[str, Any] = {
                "success": True,
                "account": account_payload,
                "portfolio_risk": {
                    "overall_risk_status": overall_risk_status,
                    "quantified_risk_level": quantified_risk_level,
                    "stop_risk_level": stop_risk_level,
                    "margin_risk_level": margin_risk_level,
                    "notional_risk_level": notional_risk_level,
                    "margin_stress": margin_stress,
                    "risk_total_complete": risk_total_complete,
                    "risk_items_quantified": risk_items_quantified,
                    "risk_items_total": risk_items_total,
                    "quantified_risk_currency": round(quantified_risk_currency, 2),
                    "quantified_risk_pct": _round_optional_number(quantified_risk_pct, 2),
                    "total_risk_currency": _round_optional_number(
                        total_risk_currency, 2
                    ),
                    "total_risk_pct": _round_optional_number(total_risk_pct, 2),
                    "open_position_risk_complete": open_position_risk_complete,
                    "quantified_open_position_risk_currency": round(
                        quantified_open_position_risk_currency, 2
                    ),
                    "open_position_risk_currency": _round_optional_number(
                        open_position_risk_currency, 2
                    ),
                    "pending_risk_complete": pending_risk_complete,
                    "quantified_pending_risk_currency": round(
                        total_pending_risk_currency, 2
                    ),
                    "contingent_pending_risk_currency": _round_optional_number(
                        contingent_pending_risk_currency, 2
                    ),
                    "positions_count": open_risk_items_total,
                    "pending_orders_included": bool(getattr(request, "include_pending", True)),
                    "pending_orders_count": pending_risk_items_total,
                    "tickets_without_stop_loss": [
                        row["ticket"] for row in position_risks + pending_order_risks if row["risk_status"] == "unlimited"
                    ],
                    "tickets_beyond_stop_loss": [row["ticket"] for row in position_risks if row["risk_status"] == "breached"],
                    "positions_without_sl": positions_without_sl,
                    "positions_with_breached_stops": positions_with_breached_stops,
                    "stop_overrun_currency": round(total_stop_overrun_currency, 2),
                    "pending_orders_without_sl": pending_orders_without_sl,
                    "positions_with_risk_calculation_failures": len(
                        risk_calculation_failures
                    ),
                    "notional_exposure": round(total_notional_exposure, 2),
                    "notional_exposure_pct": _round_optional_number(notional_exposure_pct, 2),
                    "notional_to_equity": round(
                        total_notional_exposure / equity, 4
                    ) if equity_available else None,
                    "account_leverage": round(leverage, 2) if leverage > 0 else None,
                    "margin_used": round(margin_used, 2),
                    "margin_free": round(margin_free, 2),
                    "open_position_notional_exposure": round(open_position_notional_exposure, 2),
                    "contingent_pending_notional_exposure": round(total_pending_notional_exposure, 2),
                    "notional_exposure_complete": (
                        notional_items_included == risk_items_total
                    ),
                    "notional_positions_included": notional_items_included,
                    "notional_positions_total": risk_items_total,
                    "notional_model": "tick_value_linear_sensitivity",
                },
                "positions": position_risks,
                "units": {
                    "risk_currency": "account_currency",
                    "reward_currency": "account_currency",
                    "risk_pct": "percent_of_equity",
                    "notional_value": "account_currency_linearized",
                    "notional_exposure": "account_currency_linearized",
                    "notional_to_equity": "ratio",
                    "volume": "broker_lot",
                    "contract_size": "contract_units_per_lot",
                    "contract_price_product": "contract_size_times_price",
                    "risk_tick_value": "account_currency_per_tick_per_lot",
                    "reward_tick_value": "account_currency_per_tick_per_lot",
                    "entry": "symbol_price",
                    "trigger_price": "symbol_price",
                    "stop_limit_price": "symbol_price",
                },
            }
            other_positions_count: Optional[int] = None
            if request.symbol:
                if portfolio_positions_total is not None:
                    other_positions_count = max(
                        0,
                        int(portfolio_positions_total) - open_risk_items_total,
                    )
                result["scope"] = {
                    "mode": "symbol",
                    "symbol": str(request.symbol),
                    "matched_positions": open_risk_items_total,
                    **(
                        {"portfolio_positions": int(portfolio_positions_total)}
                        if portfolio_positions_total is not None
                        else {}
                    ),
                    **(
                        {"other_positions": int(other_positions_count)}
                        if other_positions_count is not None
                        else {}
                    ),
                }
                scoped_risk = result.pop("portfolio_risk")
                result["scoped_risk"] = scoped_risk
                result["risk_visibility"] = (
                    "partial"
                    if other_positions_count or not portfolio_snapshot_available
                    else "symbol_scope"
                )
                if other_positions_count or not portfolio_snapshot_available:
                    # What has been found to be bad stays so, whatever the other symbols add.
                    if scoped_risk["overall_risk_status"] == "defined":
                        scoped_risk["overall_risk_status"] = "partial" if portfolio_snapshot_available else "incomplete"
                    if scoped_risk["quantified_risk_level"] == "low":
                        scoped_risk["quantified_risk_level"] = "unknown"
                if not portfolio_snapshot_available:
                    result["scope_warning"] = (
                        "The symbol-scoped analysis succeeded, but the full portfolio "
                        "position snapshot was unavailable. Aggregate portfolio risk "
                        "and other-position counts are unknown."
                    )
                if other_positions_count:
                    unlimited = f", {other_positions_without_sl} of them without a stop loss" if other_positions_without_sl else ""
                    result["scope_warning"] = (
                        f"This analysis is about {request.symbol} alone; {int(other_positions_count)} open position(s) exist on "
                        f"other symbols{unlimited}."
                    )
                result["sizing_risk_policy"] = {
                    "mode": "incremental_candidate_risk",
                    "risk_target_basis": "percent_of_account_equity",
                    "candidate_symbol": str(request.symbol),
                    "account_margin_context_included": True,
                    "existing_portfolio_stop_risk_included": bool(
                        portfolio_snapshot_available and not other_positions_count
                    ),
                    "note": (
                        "Suggested volume limits this candidate trade's stop risk; "
                        "it does not cap aggregate portfolio stop risk."
                    ),
                }
                if portfolio_positions_total is not None:
                    result["sizing_risk_policy"]["portfolio_positions"] = int(
                        portfolio_positions_total
                    )
                if other_positions_count is not None:
                    result["sizing_risk_policy"]["other_positions"] = int(
                        other_positions_count
                    )
                if other_positions_without_sl is not None:
                    result["sizing_risk_policy"]["other_positions_without_sl"] = int(
                        other_positions_without_sl
                    )
                    result["sizing_risk_policy"]["aggregate_portfolio_risk_status"] = (
                        "unlimited" if other_positions_without_sl else "not_evaluated"
                    )
            else:
                result["risk_visibility"] = "portfolio"
                result["scope"] = {
                    "mode": "portfolio",
                    "matched_positions": open_risk_items_total,
                }
            if getattr(request, "include_pending", True):
                result["pending_orders"] = pending_order_risks
            if risk_calculation_failures:
                result["risk_calculation_failures"] = risk_calculation_failures
            entry_source = None
            live_quote_context: Dict[str, Any] = {}
            if request.symbol:
                (
                    live_entry,
                    live_entry_source,
                    live_quote_context,
                ) = _resolve_live_trade_risk_entry(
                    gateway=gateway,
                    symbol=request.symbol,
                    direction=request.direction,
                    stop_loss=request.stop_loss if entry_was_omitted else None,
                )
                if request.entry is None and request.stop_loss is not None:
                    if live_quote_context:
                        _attach_trade_risk_quote_trust(
                            result,
                            live_quote_context,
                            analysis_mode="live_quote_sizing",
                        )
                    if live_quote_context.get("quote_side_missing"):
                        required_side = str(
                            live_quote_context.get("required_quote_side") or "quote"
                        )
                        result["position_sizing_error"] = _build_position_sizing_error(
                            code="required_quote_side_missing",
                            field="entry",
                            reason=(
                                "Live risk sizing needs the "
                                f"{required_side} price; the quote is one-sided."
                            ),
                            remediation=(
                                "Refresh the quote and retry when both bid and ask "
                                "are available."
                            ),
                            details={"required_quote_side": required_side},
                        )
                        return result
                    if live_entry is not None:
                        request.entry = float(live_entry)
                        entry_source = live_entry_source or "live_tick"
                elif request.entry is not None:
                    if live_quote_context:
                        _attach_trade_risk_quote_trust(
                            result,
                            live_quote_context,
                            analysis_mode="research_geometry",
                            entry_source="caller_supplied",
                        )
                    else:
                        result["analysis_mode"] = "research_geometry"

            direction_inference_ambiguous = False
            if (
                entry_was_omitted
                and request.direction is None
                and request.stop_loss is not None
            ):
                quote_bid = positive_quote_value(live_quote_context.get("bid"))
                quote_ask = positive_quote_value(live_quote_context.get("ask"))
                if (
                    quote_bid is not None
                    and quote_ask is not None
                    and min(quote_bid, quote_ask)
                    <= float(request.stop_loss)
                    <= max(quote_bid, quote_ask)
                ):
                    direction_inference_ambiguous = True
                    problem = _build_position_sizing_error(
                        code="direction_inference_ambiguous",
                        field="direction",
                        reason=(
                            "Direction cannot be inferred from a stop_loss inside the live "
                            "bid/ask spread. Provide direction='long' or direction='short'."
                        ),
                        entry=None if request.entry is None else float(request.entry),
                        remediation="Provide direction='long' or direction='short'.",
                        details={
                            "bid": quote_bid, "ask": quote_ask, "stop_loss": float(request.stop_loss), "entry_in_spread": True,
                        },
                    )
                    result["position_sizing_error"] = problem
                    result["trade_evaluation"] = {
                        "status": "invalid", "symbol": request.symbol, "direction": None,
                        "direction_source": "ambiguous_inside_spread", "entry": request.entry,
                        "sl": float(request.stop_loss),
                        "tp": None if request.take_profit is None else float(request.take_profit), "error": problem,
                    }

            if (
                not direction_inference_ambiguous
                and request.entry is not None
                and request.stop_loss is not None
            ):
                commission = candidate_symbol_info and round_trip_commission(
                    account, request.symbol, candidate_symbol_info, float(request.entry), gateway,
                    request.commission_bps_per_side,
                )
                result["trade_evaluation"] = _build_trade_evaluation(
                    gateway=gateway,
                    symbol=request.symbol,
                    direction=request.direction,
                    entry=float(request.entry),
                    stop_loss=float(request.stop_loss),
                    take_profit=float(request.take_profit)
                    if request.take_profit is not None
                    else None,
                    sym_info=candidate_symbol_info,
                    entry_source=entry_source,
                    commission=commission,
                    commission_source="account_deals" if request.commission_bps_per_side is None else "explicit",
                )
                if candidate_symbol_info is not None and result["trade_evaluation"]["status"] == "valid":
                    quote = live_quote_context if str(entry_source or "").startswith("live_tick") else None
                    refused = _broker_refusal(gateway, candidate_symbol_info, result["trade_evaluation"], quote)
                    if refused:
                        result["position_sizing_error"] = refused
                        return result
                    if commission is None:
                        _add_warning(result, "commission_unavailable", (
                            f"No commission is counted, because this account has no past deals in {request.symbol} to learn it "
                            "from. Set commission_bps_per_side if your broker charges one."
                            if request.commission_bps_per_side is None else
                            f"Your commission is not counted, because the broker does not say what a tick of {request.symbol} "
                            "is worth."
                        ))

            trade = result.get("trade_evaluation")
            if request.sizing is None:
                if not entry_was_omitted or (request.direction, request.stop_loss, request.take_profit) != (None, None, None):
                    result["position_sizing"] = {
                        "status": "parameters_missing",
                        "missing": ["sizing.risk_pct", *(["stop_loss"] if request.stop_loss is None else [])],
                        "note": "Add --sizing '{\"method\":\"fixed_fraction\",\"risk_pct\":1}' to risk 1% of the equity.",
                    }
                return result
            missing = [name for name in ("symbol", "stop_loss") if getattr(request, name) is None]
            if missing or trade is None:  # Without an entry, the quote gives one.
                missing = missing or ["entry"]
                wanted = _human_join([f"--{name.replace('_', '-')}" for name in missing])
                result["position_sizing_error"] = _build_position_sizing_error(
                    code="position_sizing_inputs_missing", reason=f"Nobody can tell a volume without {wanted}.",
                    remediation=f"Add {wanted}.", details={"missing_fields": missing},
                )
            elif trade["status"] != "valid":
                result.setdefault("position_sizing_error", trade["error"])
            elif not equity_available:
                result["position_sizing_error"] = _build_position_sizing_error(
                    code="invalid_account_equity", reason="Position sizing requires positive, finite account equity.",
                )
            elif margin_stress["status"] == "critical":
                result["position_sizing_error"] = _build_position_sizing_error(
                    code="portfolio_safety_block", reason="Account margin stress is critical.",
                    remediation="Review the full portfolio and reduce margin pressure before sizing a new trade.",
                    details={"margin_stress": margin_stress},
                )
            else:
                result.update(_size_trade(
                    request, trade, gateway=gateway, account=account, info=candidate_symbol_info, positions=positions,
                    commission=commission, symbol_info=_symbol_info, pending=not entry_was_omitted,
                ))
            return result
        except Exception as exc:
            return {"error": str(exc)}

    return _finish(_analyze_risk())


def _stress_impact_summary(
    rows: List[Dict[str, Any]], *, equity: float, complete: bool,
) -> Dict[str, Any]:
    """Rank and net impacts at full precision before rounding the returned rows."""
    try:
        total_pnl = math.fsum(row["pnl_impact"] for row in rows)
    except OverflowError:
        return build_error_payload(
            "The combined shock impact exceeds the representable valuation range.",
            code="stress_valuation_overflow", operation="trade_stress_test",
        )
    rows.sort(key=lambda row: (row["pnl_impact"], row["symbol"]))
    for row in rows:
        row["pnl_impact"] = round(row["pnl_impact"], 2)
    summary = {"total_pnl_impact": round(total_pnl, 2)}
    if equity > 0.0:
        summary["equity_before"] = round(equity, 2)
        if complete:
            summary["equity_after"] = _round_optional_number(equity + total_pnl, 2)
            summary["equity_impact_pct"] = _round_optional_number(total_pnl / equity * 100.0, 4)
    return summary


def _price_shock_impact(
    gateway: Any,
    symbol: str,
    symbol_info: Any,
    *,
    side: str,
    volume: float,
    ticks_moved: float,
    start: float,
    end: float,
    opened: Optional[float],
) -> tuple[float, float, str]:
    """P&L of a price shock, the average tick value behind it, and that value's role."""
    gain = ticks_moved if side == "BUY" else -ticks_moved
    role = "reward" if gain >= 0.0 else "risk"
    resolve = _resolve_reward_tick_value if role == "reward" else _resolve_risk_tick_value
    applied = resolve(**{
        name: validation._safe_float_attr(symbol_info, f"trade_{name}", 0.0)
        for name in ("tick_value", "tick_value_profit", "tick_value_loss")
    })
    per_lot = broker_move_pnl(
        gateway, symbol, symbol_info, side=side, start=start, end=end, opened=opened,
    )
    if per_lot and ticks_moved:
        applied = abs(per_lot / ticks_moved)
    return gain * applied * volume, applied, role


def _unused_shocks(shocks: Dict[str, float], held: set[str], gateway: Any) -> List[Dict[str, Any]]:
    """Name shocks for symbols without a position. With a typing error, a loss would be missing without a word."""
    warnings = []
    for symbol in sorted(shocks.keys() - held - {"*"}) if held else ():
        try:
            known = gateway.symbol_info(resolve_broker_symbol_name(symbol, gateway=gateway)) is not None
        except Exception:
            known = True
        warnings.append({"code": "shock_without_position", "symbol": symbol, "message": (
            f"There is no open position in {symbol}, so its shock changes nothing." if known else
            f"The broker does not know {symbol}, so its shock changes nothing."
            f"{_symbol_suggestion_suffix(symbol, gateway=gateway)}"
        )})
    return warnings


def run_trade_stress_test(
    request: TradeStressTestRequest,
    *,
    gateway: Any,
) -> Dict[str, Any]:
    """Apply deterministic price shocks to the current open-position snapshot."""
    try:
        gateway.ensure_connection()
    except MT5ConnectionError as exc:
        return {"error": str(exc)}
    try:
        account = gateway.account_info()
        positions = gateway.positions_get()
    except Exception as exc:
        return {"error": str(exc)}
    if positions is None:
        return validation.snapshot_unavailable_error(
            gateway,
            snapshot="positions",
            context="run a portfolio stress test",
        )
    positions = list(positions)
    held = {str(getattr(position, "symbol", "") or "").strip().upper() for position in positions}
    # EUR/USD means EURUSD, as in all other tools.
    shocks = {
        name if name in held | {"*"} else resolve_broker_symbol_name(name, gateway=gateway).upper(): shock
        for name, shock in request.shocks.items()
    }
    equity = validation._safe_float_attr(account, "equity", 0.0) if account is not None else 0.0
    currency = str(getattr(account, "currency", "") or "").strip() if account is not None else ""
    rows: List[Dict[str, Any]] = []
    evaluated_positions: List[Any] = []
    warnings_out: List[Dict[str, Any]] = []
    shocked_positions = 0
    matched_positions = 0
    evaluated_matches = 0
    symbol_info_by_name: Dict[str, Any] = {}
    for position in positions:
        symbol = str(getattr(position, "symbol", "") or "").strip()
        shock = shocks.get(symbol.upper(), shocks.get("*"))
        if shock is None and not request.include_unshocked:
            continue
        if shock is not None:
            matched_positions += 1
        shock_value = float(shock or 0.0)
        if symbol not in symbol_info_by_name:
            try:
                symbol_info_by_name[symbol] = gateway.symbol_info(symbol) if symbol else None
            except Exception:
                symbol_info_by_name[symbol] = None
        symbol_info = symbol_info_by_name[symbol]
        if symbol_info is None:
            warnings_out.append({
                "ticket": getattr(position, "ticket", None),
                "symbol": symbol, "message": "Symbol info unavailable.",
            })
            continue
        current_price = validation._safe_float_attr(position, "price_current", 0.0)
        valuation_basis = "position_current_price"
        if current_price <= 0.0:
            current_price = validation._safe_float_attr(position, "price_open", 0.0)
            valuation_basis = "entry_price_fallback"
        volume = validation._safe_float_attr(position, "volume", 0.0)
        tick_size = validation._safe_float_attr(symbol_info, "trade_tick_size", 0.0)
        if tick_size <= 0.0:
            tick_size = validation._safe_float_attr(symbol_info, "point", 0.0)
        if current_price <= 0.0 or volume <= 0.0 or tick_size <= 0.0:
            warnings_out.append(
                {
                    "ticket": getattr(position, "ticket", None),
                    "symbol": symbol,
                    "message": "Invalid position price, volume, or symbol tick size.",
                }
            )
            continue
        price_change = current_price * (shock_value / 100.0)
        shocked_price = current_price + price_change
        side = validation._resolve_position_side(position, gateway)
        if side is None:
            warnings_out.append(
                {
                    "ticket": getattr(position, "ticket", None),
                    "symbol": symbol,
                    "message": "Unable to determine position side.",
                }
            )
            continue
        ticks_moved = price_change / tick_size
        pnl_impact, applied_tick_value, tick_value_role = _price_shock_impact(
            gateway, symbol, symbol_info, side=side, volume=volume, ticks_moved=ticks_moved,
            start=current_price, end=shocked_price,
            opened=positive_quote_value(getattr(position, "price_open", None)),
        )
        if not math.isfinite(applied_tick_value) or applied_tick_value <= 0.0:
            warnings_out.append(
                {
                    "ticket": getattr(position, "ticket", None),
                    "symbol": symbol,
                    "message": "Symbol tick value is unavailable; stress P&L cannot be calculated.",
                }
            )
            continue
        if not math.isfinite(pnl_impact) or not math.isfinite(shocked_price) or shocked_price <= 0:
            warnings_out.append({
                "ticket": getattr(position, "ticket", None),
                "symbol": symbol,
                "message": "The price shock is outside the representable valuation range.",
            })
            continue
        if shock is not None:
            evaluated_matches += 1
        if abs(shock_value) > 0.0:
            shocked_positions += 1
        row: Dict[str, Any] = {
            "ticket": getattr(position, "ticket", None),
            "symbol": symbol,
            "side": side,
            "volume": round(float(volume), 6),
            "shock_pct": round(shock_value, 6),
            "current_price": round(float(current_price), 8),
            "valuation_basis": valuation_basis,
            "shocked_price": round(float(shocked_price), 8),
            "pnl_impact": pnl_impact,
        }
        if request.detail == "full":
            row.update(
                {
                    "ticks_moved": round(float(ticks_moved), 4),
                    "tick_size": round(float(tick_size), 10),
                    "tick_value_used": round(float(applied_tick_value), 8),
                    "tick_value_role": tick_value_role,
                }
            )
        rows.append(row)
        evaluated_positions.append(position)
    summary = _stress_impact_summary(
        rows, equity=equity, complete=not positions or evaluated_matches == matched_positions > 0,
    )
    if summary.get("error"):
        return summary
    result: Dict[str, Any] = {
        "success": True,
        "scope": "open_positions",
        "shocks": dict(request.shocks),
        "positions_total": len(positions),
        "positions_matched": matched_positions,
        "positions_matched_evaluated": evaluated_matches,
        "positions_evaluated": len(rows),
        "positions_shocked": int(shocked_positions),
        **summary,
        "items": rows,
        "count": len(rows),
    }
    if evaluated_matches < matched_positions:
        result["pnl_impact_scope"] = "evaluated_positions_only"
    if currency:
        result["currency"] = currency
    if not positions:
        result.update(
            {
                "empty": True,
                "status": "no_open_positions",
                "portfolio_status": "no_open_positions",
                "actionability": "informational_no_exposure",
                "message": (
                    "No open positions found; stress metrics reflect zero exposure."
                ),
            }
        )
    elif not evaluated_matches:
        result.update(
            {
                "success": False,
                "error_code": "stress_no_positions_evaluated",
                "error": (
                    "No open positions matched the requested shocks or had usable "
                    "tick metadata."
                ),
            }
        )
    result.update({"partial_failure": True, "completeness": False} if warnings_out else {})
    if warnings_out := warnings_out + _unused_shocks(shocks, held, gateway):
        result["warnings"] = warnings_out
    result.update(
        _position_mark_freshness(
            gateway,
            evaluated_positions,
            include_contexts=request.detail == "full",
        )
    )
    result.setdefault("valuation_time", format_epoch_utc(broker_now_epoch()))
    return result


def _position_mark_freshness(
    gateway: Any,
    positions: List[Any],
    *,
    include_contexts: bool = True,
) -> Dict[str, Any]:
    contexts: List[Dict[str, Any]] = []
    symbol_counts: Dict[str, int] = {}
    fallback_counts: Dict[str, int] = {}
    for position in positions:
        symbol = str(getattr(position, "symbol", "") or "").strip()
        if not symbol:
            continue
        symbol_counts[symbol] = symbol_counts.get(symbol, 0) + 1
        current_price = validation._safe_float_attr(position, "price_current", 0.0)
        open_price = validation._safe_float_attr(position, "price_open", 0.0)
        if current_price <= 0.0 and open_price > 0.0:
            fallback_counts[symbol] = fallback_counts.get(symbol, 0) + 1
    for symbol, position_count in symbol_counts.items():
        try:
            raw_tick = gateway.symbol_info_tick(symbol)
        except Exception:
            raw_tick = None
        query_epoch = broker_now_epoch()
        tick, quote_source = resolve_quote_tick(
            gateway,
            symbol,
            raw_tick,
            now_epoch=query_epoch,
        )
        context = build_trade_quote_context(
            symbol,
            tick,
            now_epoch=broker_now_epoch(),
            source_metadata=quote_source,
        )
        context["symbol"] = symbol
        context["positions"] = int(position_count)
        if fallback_counts.get(symbol):
            context["entry_price_fallback_positions"] = fallback_counts[symbol]
            context["valuation_basis"] = "entry_price_fallback"
        contexts.append(context)
    if not contexts:
        return {
            "mark_freshness_status": "not_applicable",
        }
    def _age(context: Dict[str, Any]) -> float:
        try:
            value = context.get("data_age_seconds")
            return float(value) if value is not None else float("inf")
        except (TypeError, ValueError):
            return float("inf")

    oldest = max(contexts, key=_age)
    fallback_used = bool(fallback_counts)
    live_ready = not fallback_used and all(
        item.get("usable_for_live_trading") is True for item in contexts
    )
    stale_values = [item.get("data_stale") for item in contexts]
    data_stale = (
        True
        if (not live_ready)
        or any(value is True for value in stale_values)
        else False
        if all(value is False for value in stale_values)
        else None
    )
    freshness_live = all(
        str(item.get("freshness_state") or "").strip().lower() == "live"
        for item in contexts
    )

    def _unusable_mark(item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        symbol = str(item.get("symbol") or "")
        if fallback_counts.get(symbol):
            return {"symbol": symbol, "reason": "entry_price_fallback"}
        if item.get("usable_for_live_trading") is True:
            return None
        if isinstance(item.get("quote_source_conflict"), dict):
            return {"symbol": symbol, "reason": "quote_source_conflict"}
        spread_quality = str(item.get("spread_quality") or "").strip().lower()
        if item.get("spread_valid") is False:
            spread_reasons = {
                "one_sided": "one_sided_quote",
                "crossed": "crossed_quote",
            }
            mark = {
                "symbol": symbol,
                "reason": spread_reasons.get(spread_quality, "invalid_spread"),
                "spread_quality": spread_quality or "invalid",
            }
            if spread_quality in {"one_sided", "crossed"}:
                mark["retry_hint"] = "Refresh the quote and retry."
            return mark
        if item.get("data_stale") is True:
            return {
                "symbol": symbol,
                "reason": item.get("freshness_reason") or "quote_too_old",
            }
        market_status = str(item.get("market_status") or "").strip().lower()
        if market_status and market_status not in {"open", "live"}:
            return {"symbol": symbol, "reason": "market_closed"}
        return {
            "symbol": symbol,
            "reason": item.get("freshness_reason") or "not_live_ready",
        }

    unusable_marks = [
        mark
        for item in contexts
        if (mark := _unusable_mark(item)) is not None
    ]
    if live_ready and not include_contexts:
        return {"data_stale": data_stale, "valuation_time": oldest.get("quote_time")}
    out: Dict[str, Any] = {
        "mark_freshness_status": (
            "live"
            if freshness_live and data_stale is False
            else "entry_price_fallback"
            if fallback_used
            else "stale_or_unverified"
        ),
        "mark_usability_status": "usable" if live_ready else "not_live_ready",
        "data_stale": data_stale,
        "valuation_time": oldest.get("quote_time"),
        "valuation_basis": (
            "live_position_marks"
            if live_ready
            else "entry_price_fallback"
            if fallback_used
            else "position_marks_quote_not_live_ready"
            if freshness_live and data_stale is False
            else "stale_or_unverified_position_marks"
        ),
        "marks_evaluated": len(contexts),
        "unusable_marks": unusable_marks,
    }
    if include_contexts:
        out["mark_freshness"] = contexts
    if fallback_used:
        out["valuation_warning"] = (
            "One or more positions were valued from entry price because the current "
            "position mark was unavailable; results are not live-mark ready."
        )
        out["entry_price_fallback_positions"] = sum(fallback_counts.values())
    for key in ("market_status", "market_status_reason"):
        values = [item.get(key) for item in contexts if item.get(key) not in (None, "")]
        if values:
            out[key] = values[0]
    return {
        key: value
        for key, value in out.items()
        if value is not None or key == "data_stale"
    }


def run_trade_var_cvar_calculate(  # noqa: C901
    request: TradeVarCvarRequest,
    *,
    gateway: Any,
) -> Dict[str, Any]:
    import numpy as np

    from mtdata.analytics.return_scenarios import (
        DEFAULT_SIMULATIONS,
        DEFAULT_VOLATILITY_HALF_LIFE,
        asked_at,
        cover_same_period,
        default_lookback,
        filter_history,
        history_warnings,
        holding_period,
        shared_returns,
        stopped_trading,
        too_few_shared_bars,
        value_changes,
        window_returns,
    )

    started_at = time.perf_counter()
    log_operation_start(
        logger,
        operation="trade_var_cvar_calculate",
        symbol=request.symbol,
        timeframe=request.timeframe,
        method=request.method,
        confidence=request.confidence,
    )

    def _finish(result: Dict[str, Any]) -> Dict[str, Any]:
        if not str(result.get("error") or "").strip():
            result.setdefault("valuation_time", format_epoch_utc(broker_now_epoch()))
        log_operation_finish(
            logger,
            operation="trade_var_cvar_calculate",
            started_at=started_at,
            success=infer_result_success(result),
            symbol=request.symbol,
            timeframe=request.timeframe,
            method=request.method,
            confidence=request.confidence,
        )
        return result

    try:
        gateway.ensure_connection()
    except MT5ConnectionError as exc:
        return _finish({"error": str(exc)})

    symbol_error = validation._validate_trading_symbol(gateway, request.symbol)
    if symbol_error is not None:
        return _finish(symbol_error)

    timeframe_value = str(request.timeframe)
    method_value = str(request.method)
    confidence_value = float(request.confidence)
    bar_seconds = TIMEFRAME_SECONDS[timeframe_value]
    lookback = request.lookback or default_lookback(bar_seconds)
    horizon_bars = int(request.horizon_bars)
    min_observations = int(request.min_observations)
    ewma_decay = float(request.ewma_decay)
    history_policy = (
        "includes_current_forming_bar"
        if request.include_incomplete
        else "completed_bars_only"
    )
    filtered = method_value == "filtered_historical"

    try:
        account = gateway.account_info()
    except Exception as exc:
        return _finish(
            {
                "error": (
                    "Failed to get account info for VaR/CVaR calculation: "
                    f"{str(exc)}"
                )
            }
        )
    equity = validation._safe_float_attr(account, "equity", 0.0)
    currency = str(getattr(account, "currency", "") or "").strip()
    digits = money_digits(account)
    scope = {"scope": "symbol", "symbol": request.symbol} if request.symbol else {"scope": "portfolio"}

    def _money(value: Optional[float]) -> Optional[float]:
        return None if value is None else round(float(value), digits)

    def _figures(var: Optional[float], cvar: Optional[float]) -> Dict[str, Any]:
        """What the reader asked for, which comes first."""
        figures = {"var": _money(var), "cvar": _money(cvar)}
        if currency:
            figures["currency"] = currency
        if equity > 0.0:
            for name, value in (("var", var), ("cvar", cvar)):
                figures[f"{name}_pct_of_equity"] = None if value is None else round(value / equity * 100.0, 4)
            figures["equity"] = _money(equity)
        return {**figures, "confidence": confidence_value}

    try:
        positions = (
            gateway.positions_get(symbol=request.symbol)
            if request.symbol
            else gateway.positions_get()
        )
    except Exception as exc:
        result = validation.snapshot_unavailable_error(
            gateway,
            snapshot="positions",
            context="calculate portfolio VaR/CVaR",
        )
        result["cause"] = str(exc)
        return _finish(result)
    if positions is None:
        return _finish(
            validation.snapshot_unavailable_error(
                gateway,
                snapshot="positions",
                context="calculate portfolio VaR/CVaR",
            )
        )
    if not positions:
        message = (
            f"No open positions found for symbol {request.symbol}"
            if request.symbol
            else "No open positions found for VaR/CVaR calculation."
        )
        result: Dict[str, Any] = {
            "success": True,
            "empty": True,
            "status": "no_open_positions",
            "message": message,
            "summary": {
                **_figures(None, None),
                "holding_period": f"{horizon_bars} {timeframe_value} bar{'s' if horizon_bars > 1 else ''}",
                "method": method_value,
                "positions": 0,
            },
            **scope,
        }
        if request.symbol:
            result["portfolio_hint"] = "Omit symbol to calculate VaR/CVaR for all open positions."
        if request.detail != "compact":
            result.update(symbol_exposures=[], positions=[], worst_observations=[])
        return _finish(result)

    symbol_info_cache: Dict[str, Any] = {}
    history_failures: List[Dict[str, Any]] = []
    valuation_failures: List[Dict[str, Any]] = []
    position_exposures: List[Dict[str, Any]] = []
    symbol_exposures: Dict[str, Dict[str, Any]] = {}
    tick_value_symbols: set[str] = set()
    inverse_symbols: set[str] = set()

    def _record_valuation_failure(
        position: Any,
        *,
        symbol: Optional[str],
        error: str,
    ) -> None:
        failure: Dict[str, Any] = {
            "ticket": getattr(position, "ticket", None),
            "error": error,
        }
        if symbol:
            failure["symbol"] = symbol
        valuation_failures.append(failure)

    for position in positions:
        symbol = str(getattr(position, "symbol", "") or "").strip()
        if not symbol:
            _record_valuation_failure(
                position,
                symbol=None,
                error="Position has no symbol.",
            )
            continue
        if symbol not in symbol_info_cache:
            symbol_info_cache[symbol] = gateway.symbol_info(symbol)
        symbol_info = symbol_info_cache[symbol]
        if symbol_info is None:
            _record_valuation_failure(
                position,
                symbol=symbol,
                error="Symbol info is unavailable.",
            )
            continue

        volume = validation._safe_float_attr(position, "volume", 0.0)
        if not math.isfinite(volume) or volume <= 0.0:
            _record_valuation_failure(
                position,
                symbol=symbol,
                error="Position volume is invalid.",
            )
            continue

        mark_price = validation._safe_float_attr(position, "price_current", 0.0)
        valuation_basis = "position_current_price"
        if mark_price <= 0.0:
            mark_price = validation._safe_float_attr(position, "price_open", 0.0)
            valuation_basis = "entry_price_fallback"
        if not math.isfinite(mark_price) or mark_price <= 0.0:
            _record_valuation_failure(
                position,
                symbol=symbol,
                error="Position mark price is invalid.",
            )
            continue

        side = validation._resolve_position_side(position, gateway)
        if side is None:
            _record_valuation_failure(
                position,
                symbol=symbol,
                error="Unable to determine position side.",
            )
            continue
        try:
            sensitivity = price_sensitivity(
                gateway, symbol, symbol_info, side=side, volume=volume, price=mark_price,
                opened=positive_quote_value(getattr(position, "price_open", None)),
            )
        except Exception:
            tick_value_symbols.add(symbol)
            account_notional = account_currency_notional(
                volume=volume,
                price=mark_price,
                symbol_info=symbol_info,
            )
            linear = None if account_notional is None else account_notional * (1.0 if side == "BUY" else -1.0)
            sensitivity = None if linear is None else PriceSensitivity(linear, linear, False)
        if sensitivity is None:
            _record_valuation_failure(
                position,
                symbol=symbol,
                error=(
                    "Symbol tick value/tick size is unavailable for "
                    "account-currency VaR/CVaR."
                ),
            )
            continue
        signed_notional = sensitivity.notional
        if sensitivity.inverse:
            inverse_symbols.add(symbol)

        position_exposures.append(
            {
                "ticket": getattr(position, "ticket", None),
                "symbol": symbol,
                "side": side,
                "volume": float(volume),
                "mark_price": round(float(mark_price), 6),
                "valuation_basis": valuation_basis,
                **_contract_observations(symbol_info, volume, mark_price),
                "signed_notional": _money(signed_notional),
                "notional_model": (
                    "tick_value_linear_sensitivity"
                    if symbol in tick_value_symbols else "broker_profit_calculator"
                ),
                "unrealized_profit": _money(validation._safe_float_attr(position, "profit", 0.0)),
            }
        )

        exposure = symbol_exposures.setdefault(
            symbol,
            {
                "symbol": symbol,
                "signed_notional": 0.0,
                "gross_notional": 0.0,
                "pnl_exposure": 0.0,
                "positions": 0,
            },
        )
        exposure["signed_notional"] += float(signed_notional)
        exposure["gross_notional"] += abs(float(signed_notional))
        exposure["pnl_exposure"] += sensitivity.exposure
        exposure["positions"] += 1

    if valuation_failures:
        return _finish(
            {
                "success": False,
                "error": (
                    "Portfolio VaR/CVaR requires account-currency valuation for "
                    "every open position; refusing a partial calculation."
                ),
                "error_code": "portfolio_var_incomplete",
                "scope": "symbol" if request.symbol else "portfolio",
                "valuation_failures": valuation_failures,
                "omitted_symbols": sorted(
                    {
                        str(item.get("symbol"))
                        for item in valuation_failures
                        if item.get("symbol")
                    }
                ),
                "remediation": (
                    "Restore valid symbol metadata, position volume and mark prices, "
                    "and positive tick-size/tick-value economics for every position."
                ),
            }
        )

    if not position_exposures:
        return _finish(
            {"error": "No usable open positions available for VaR/CVaR calculation."}
        )

    histories: Dict[str, Any] = {}
    forming_candle_statuses: Dict[str, str] = {}

    def load_history(symbol: str, count: int) -> Any:
        # This loads the libraries for indicators, which no order needs. trade_close must work without them.
        from mtdata.services.data_service.candles import (
            _is_last_bar_forming,
            fetch_history_frame,
        )

        # The extra bar makes up for a forming bar that is dropped.
        bars = fetch_history_frame(
            symbol, timeframe_value, count + 1, include_incomplete=True, gateway=gateway,
        )
        forming = _is_last_bar_forming(bars, timeframe_value)
        forming_candle_statuses[symbol] = (
            "none_detected" if not forming else "included" if request.include_incomplete else "excluded"
        )
        return (bars.iloc[:-1] if forming and not request.include_incomplete else bars).tail(count)

    for symbol in symbol_exposures:
        try:
            bars = load_history(symbol, lookback)
            if shared_returns({symbol: bars}).empty:
                raise ValueError(f"Not enough candle history for {symbol}")
        except Exception as exc:
            history_failures.append({"symbol": symbol, "error": str(exc)})
        else:
            histories[symbol] = bars

    if history_failures:
        return _finish(
            {
                "success": False,
                "error": (
                    "Portfolio VaR/CVaR requires return history for every included "
                    "open-position symbol; refusing a partial calculation."
                ),
                "error_code": "portfolio_var_incomplete",
                "scope": "symbol" if request.symbol else "portfolio",
                "history_failures": history_failures,
                "omitted_symbols": sorted(
                    {
                        str(item.get("symbol"))
                        for item in history_failures
                        if item.get("symbol")
                    }
                ),
                "remediation": (
                    "Restore price history for every omitted symbol or narrow the "
                    "request to a symbol with sufficient history."
                ),
            }
        )

    var_warnings: List[str] = []
    stopped = stopped_trading(histories)
    for symbol, opened in stopped.items():
        del histories[symbol]
        worth = symbol_exposures.pop(symbol)["gross_notional"]
        since = format_epoch_utc(bar_close_epoch(opened, timeframe_value))
        var_warnings.append(
            f"{symbol} has had no {timeframe_value} bar since {str(since)[:10]} and is left out. What its position worth "
            f"{worth:,.0f} {currency or ''} can lose is not in these figures.".replace("  ", " ")
        )
    position_exposures = [row for row in position_exposures if row["symbol"] not in stopped]
    positions = [position for position in positions if position.symbol not in stopped]

    histories = cover_same_period(histories, lookback, bar_seconds, load_history)
    aligned_returns = shared_returns(histories).tail(lookback - 1)
    if len(aligned_returns) < min_observations:
        return _finish(
            {
                "error": too_few_shared_bars(
                    histories, len(aligned_returns), min_observations, timeframe_value,
                ) or _format_var_cvar_observation_error(
                    observation_name="aligned return",
                    available=len(aligned_returns),
                    required=min_observations,
                    lookback=lookback,
                ),
                "available_observations": int(len(aligned_returns)),
                "min_observations": int(min_observations),
                "lookback": int(lookback),
            }
        )

    exposures = np.array([symbol_exposures[symbol]["pnl_exposure"] for symbol in aligned_returns.columns])
    if filtered:
        history = filter_history(
            aligned_returns, seconds=bar_seconds, half_life=DEFAULT_VOLATILITY_HALF_LIFE, horizon=horizon_bars,
            now=asked_at(histories),
        )
        observation_times = history.times
        scenarios = (
            history.scenarios(horizon_bars, simulations=DEFAULT_SIMULATIONS, seed=42)
            if len(observation_times) else history.shocks
        )
    else:
        windows = window_returns(aligned_returns, horizon_bars)
        observation_times, scenarios = windows.index.to_numpy(), windows.to_numpy()
    simulated = filtered and horizon_bars > 1
    inverse = [symbol in inverse_symbols for symbol in aligned_returns.columns]
    with np.errstate(over="ignore", invalid="ignore"):
        pnl_values = value_changes(scenarios, inverse) @ exposures
    observations = len(observation_times)
    if observations < min_observations or not np.isfinite(pnl_values).all():
        available = min(observations, int(np.isfinite(pnl_values).sum()))
        return _finish(
            {
                "error": _format_var_cvar_observation_error(
                    observation_name="finite portfolio PnL",
                    available=available,
                    required=min_observations,
                    lookback=lookback,
                ),
                "available_observations": available,
                "min_observations": int(min_observations),
                "lookback": int(lookback),
            }
        )

    try:
        var_value, cvar_value, threshold = _calculate_var_cvar_from_pnl(
            pnl_values, warnings_out=var_warnings,
            confidence=confidence_value,
            method=method_value,
            ewma_decay=ewma_decay,
        )
    except Exception as exc:
        return _finish({"error": str(exc)})

    total_abs_notional = float(
        sum(abs(float(item["signed_notional"])) for item in position_exposures)
    )
    net_exposure = float(
        sum(float(item["signed_notional"]) for item in position_exposures)
    )

    symbol_rows: List[Dict[str, Any]] = []
    for symbol, data in symbol_exposures.items():
        gross_notional = float(data["gross_notional"])
        symbol_rows.append(
            {
                "symbol": symbol,
                "positions": int(data["positions"]),
                "signed_notional": _money(data["signed_notional"]),
                "gross_notional": _money(gross_notional),
                "gross_weight": round((gross_notional / total_abs_notional), 6)
                if total_abs_notional > 0.0
                else 0.0,
            }
        )
    symbol_rows.sort(
        key=lambda item: (-abs(float(item["signed_notional"])), item["symbol"])
    )

    def _closed(opened: float) -> Optional[str]:
        return format_epoch_utc(bar_close_epoch(opened, timeframe_value))

    # Simulated paths mix shocks from many bars, so only single bars and windows have a time.
    worst_observations = [
        {
            **({} if simulated else {"time": _closed(observation_times[index])}),
            "simulated_pnl": _money(pnl_values[index]),
        }
        for index in np.argsort(pnl_values, kind="stable")[:5]
    ]
    data_start, data_end = _closed(observation_times[0]), _closed(observation_times[-1])
    period, period_notes = holding_period(histories, aligned_returns, horizon_bars, timeframe_value)
    tail_observations = None if simulated else int((pnl_values <= threshold).sum())
    scenario_generation = {
        "filtered_historical": "filtered_historical_simulation",
        "historical": "empirical_observed_pnl",
        "ewma": "ewma_weighted_empirical",
        "parametric": "gaussian_parametric",
        "cornish_fisher": "cornish_fisher_quantile_expansion",
    }[method_value]
    sample_quality, sample_warning = _var_sample_quality(
        method=method_value,
        confidence=confidence_value,
        horizon_bars=horizon_bars,
        observations=observations,
        min_observations=min_observations,
        tail_observations=tail_observations,
        ewma_decay=ewma_decay,
    )
    if sample_warning:
        var_warnings.append(sample_warning)
    var_warnings += [*period_notes, *history_warnings(histories, lookback, timeframe_value)]

    kind = "simulated" if filtered else "observed"
    summary: Dict[str, Any] = {
        **_figures(var_value, cvar_value),
        "holding_period": period,
        "method": method_value,
        f"worst_{kind}_pnl": _money(pnl_values.min()),
        "positions": len(position_exposures),
        "symbols": len(symbol_rows),
        "gross_notional": _money(total_abs_notional),
        "net_exposure": _money(net_exposure),
        "observations": observations,
        "data_start": data_start,
        "data_end": data_end,
    }
    if sample_quality["status"] != "ok" or request.detail != "compact":
        summary["sample_quality"] = sample_quality
    result = {
        "success": True,
        "summary": summary,
        **scope,
        **({"omitted_symbols": sorted(stopped)} if stopped else {}),
        **({"warnings": var_warnings} if var_warnings else {}),
    }
    if request.detail != "compact":
        summary.update(
            {
                f"best_{kind}_pnl": _money(pnl_values.max()),
                "mean_pnl": _money(pnl_values.mean()),
                "volatility_pnl": _money(pnl_values.std(ddof=1)),
                "tail_threshold": _money(threshold),
                "timeframe": timeframe_value,
                "horizon_bars": horizon_bars,
                "lookback": lookback,
                "min_observations": min_observations,
                **({"simulations": len(pnl_values)} if simulated else {}),
                "scenario_generation": scenario_generation,
                "pnl_model": "tick_value_linear_sensitivity" if tick_value_symbols else "broker_profit_calculator",
            }
        )
        if filtered:
            summary["volatility_half_life_bars"] = DEFAULT_VOLATILITY_HALF_LIFE
        elif method_value == "ewma":
            summary["ewma_decay"] = ewma_decay
            summary["ewma_half_life_bars"] = round(math.log(0.5) / math.log(ewma_decay), 4)
        statuses = set(forming_candle_statuses.values())
        result.update(
            history_policy=history_policy,
            forming_candle_status=next(
                (status for status in ("included", "excluded") if status in statuses), "none_detected",
            ),
            forming_candle_status_by_symbol=forming_candle_statuses,
            window={
                "aligned_returns": len(aligned_returns),
                "aligned_return_start": _closed(aligned_returns.index[0][0]),
                "aligned_return_end": _closed(aligned_returns.index[-1][1]),
            },
            symbol_exposures=symbol_rows,
            positions=position_exposures,
            worst_observations=worst_observations,
        )
    result.update(
        _position_mark_freshness(
            gateway,
            positions,
            include_contexts=request.detail == "full",
        )
    )
    return _finish(result)
