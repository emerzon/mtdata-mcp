"""trade_idea_compose: plans a trade at the current quote, and names what speaks against the order.

The last complete bars tell how far away stop and target belong, trade_risk_analyze finds the volume, and the preview of
trade_place checks the order. Nothing here sends one.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional

from mtdata.shared.error_envelope import build_error_payload
from mtdata.shared.execution_logging import run_logged_operation
from mtdata.shared.output_contract import attach_success_guidance
from mtdata.shared.runtime_metadata import attach_mt5_source

from ...forecast.barrier_costs import quoted_costs
from ...utils.barriers import get_tick_size, resolve_barrier_prices
from ...utils.coercion import round_significant
from ...utils.freshness import completed_bar_freshness_fields, format_age_seconds
from ...utils.mt5 import (
    MT5ConnectionError,
    MT5TimestampConfigurationError,
    _symbol_ready_guard,
    broker_now_epoch,
)
from ...utils.time import bar_close_epoch, format_epoch_utc
from .._mcp_instance import mcp
from ..mt5_gateway import mt5_connection_error
from ..tool_calling import call_tool_sync_structured
from . import validation
from .gateway import create_trading_gateway, resolve_trading_symbol_request
from .ideas_requests import TradeIdeaComposeRequest
from .prepare import OrderPlan, _check_quote, refusal

if TYPE_CHECKING:
    from ...analytics.trade_plan import Outlook, SidePlan

logger = logging.getLogger(__name__)

_ORDER_TYPES = {"long": "BUY", "short": "SELL"}
# Share of the amount at risk that costs may take: a warning from the first one, no order above the second one. With
# exits one typical move away, 12 bars and 0.3 basis points of commission, costs took more than a third at 45% of
# random moments of the major currency pairs on M1, at 4% on M5 and 0.4% on H1, but at 94% for LTCUSD on H1.
_HIGH_COSTS, _TOO_HIGH_COSTS = 0.1, 1 / 3


@dataclass
class _Idea:
    """A request, and what has been found out for it so far."""

    request: TradeIdeaComposeRequest
    mt5: Any
    info: Any  # what the broker says about the symbol
    outlook: Optional["Outlook"] = None  # what the last complete bars say
    blockers: List[str] = field(default_factory=list)  # Codes of what speaks against an order, ...
    reasons: List[str] = field(default_factory=list)  # ... and the same in sentences.
    warnings: List[Any] = field(default_factory=list)
    risk_left: float = 0.0  # Percent of the equity that a new trade may risk. Without any, there is no volume.
    shown: Dict[str, Any] = field(default_factory=dict)
    details: Dict[str, Any] = field(default_factory=dict)  # Only detail=full shows them.

    @property
    def sides(self) -> tuple[str, ...]:
        return ("long", "short") if self.request.direction == "auto" else (self.request.direction,)

    def refuse(self, code: str, reason: str) -> None:
        if code not in self.blockers:
            self.blockers.append(code)
            self.reasons.append(reason)

    def refuse_order(self, answer: Dict[str, Any]) -> None:
        """Pass on why trade_place would not take the order."""
        self.blockers += answer.get("blockers") or [answer.get("error_code")]
        self.reasons.append(" ".join(filter(None, (answer.get("error"), answer.get("remediation")))))

    def warn(self, code: str, text: str) -> None:
        warning = {"code": code, "message": text}
        if warning not in self.warnings:  # The same can be true for both sides.
            self.warnings.append(warning)

    def answer(self) -> Dict[str, Any]:
        """The decision first, then the plan."""
        request = self.request
        ready = "order" in self.shown
        if self.reasons:
            decision = f"Stand down: {' '.join(self.reasons)}"
        elif ready:
            decision = (
                f"The order passes every check, and its costs take {self.shown['cost_pct_of_risk']:g}% of the amount at risk. "
                f"Nothing here speaks for going {request.direction}, because forecasts do not tell the direction reliably."
            )
            self.shown["note"] = (
                f"The odds count the next {request.horizon} bars, but the order has no time limit. If the price reaches "
                "neither level by then, closing the position is up to you."
            )
        elif request.as_of:
            decision = (
                "This is a look back, so nothing is sized or checked as an order. The real costs were at least as high, "
                "because bars only keep their lowest spread."
            )
        else:
            decision = (
                "No side is chosen, because forecasts do not tell the direction reliably. Ask again for long or short, and "
                "the order is checked as well."
            )
        return {
            "success": True,
            "symbol": request.symbol,
            "timeframe": request.timeframe,
            "horizon": request.horizon,
            "direction": request.direction,
            "decision": decision,
            "order_ready": ready,
            **({"blockers": self.blockers} if self.blockers else {}),
            **self.shown,
            **(self.details if request.detail == "full" else {}),
            **({"warnings": self.warnings} if self.warnings else {}),
        }


def run_trade_idea_compose(request: TradeIdeaComposeRequest) -> Dict[str, Any]:
    """Plan a trade. Only reads, and never sends an order."""
    from ...forecast.common import future_as_of_error

    if error := future_as_of_error(request.as_of):
        return build_error_payload(
            error, code="trade_idea_as_of_in_future" if "future" in error else "trade_idea_invalid_as_of",
            operation="trade_idea_compose", details={"as_of": request.as_of},
            remediation="Give a time in the past, such as 2026-08-12T14:30:00Z.",
        )
    mt5 = create_trading_gateway()
    if failed := mt5_connection_error(mt5, operation="trade_idea_compose", needs_broker=not request.as_of, needs_account=True):
        return failed
    try:
        request, written = resolve_trading_symbol_request(request, mt5)
        info, unknown = validation._lookup_trading_symbol(mt5, request.symbol)
        if unknown:
            return unknown
        idea = _Idea(request, mt5, info)
        if written:
            idea.shown["symbol_input"] = written
        if request.as_of:
            _plan_back_then(idea)
        else:
            with _symbol_ready_guard(request.symbol, info, gateway=mt5) as (not_ready, _info):
                if not_ready:
                    idea.refuse("symbol_unavailable", not_ready)
                else:
                    idea.info = mt5.symbol_info(request.symbol) or info  # A hidden symbol knows its prices only now.
                    _plan_now(idea)
        if "typical_move_pct" in idea.shown:
            _add_forecast(idea)  # Only now, because others cannot read as long as a hidden symbol is switched on.
    except MT5ConnectionError as exc:
        return build_error_payload(str(exc), code="mt5_connection_error", operation="trade_idea_compose")
    except MT5TimestampConfigurationError as exc:
        return build_error_payload(str(exc), code="mt5_clock_error", operation="trade_idea_compose")
    return attach_success_guidance(attach_mt5_source(idea.answer(), gateway=mt5), tool_name="trade_idea_compose")


def _ask(tool: Any, request: Any) -> Dict[str, Any]:
    """The answer of a tool. Without a connection, nothing else would work either."""
    answer = call_tool_sync_structured(tool, request=request)
    if answer.get("error_code") == "mt5_connection_error":
        raise MT5ConnectionError(answer["error"])
    return answer


def _short(value: float) -> str:
    return f"{round_significant(value, 2):g}"


# --- quote and bars


def _plan_now(idea: _Idea) -> None:
    request = idea.request
    look = OrderPlan(request.symbol, "BUY", 0.0, info=idea.info)
    quote = _check_quote(idea.mt5, look)
    idea.shown["as_of"] = format_epoch_utc(broker_now_epoch())
    if look.problems:
        idea.refuse_order(refusal(look.problems))
        return
    idea.details["quote"] = {**quote, "data_age_seconds": look.shown["quote_context"].get("data_age_seconds")}
    bars = _read_bars(idea)
    if bars is None:
        return
    age = completed_bar_freshness_fields(request.symbol, request.timeframe, float(bars["time"].iloc[-1]))
    if not age.get("history_policy_ok"):
        idea.refuse("bars_out_of_date", (
            f"The last complete {request.timeframe} bar ended {format_age_seconds(age.get('data_age_seconds'))} ago. Wait for "
            "the next one, because the distances of stop and target depend on it."
        ))
        return
    outlook = idea.outlook
    moved = math.log(quote["bid"] / outlook.close)
    if abs(moved) > outlook.usual_range:
        idea.refuse("price_moved_too_far", (
            f"The price has {'risen' if moved > 0 else 'fallen'} {_short(100 * abs(moved))}% since the last complete bar "
            f"closed at {outlook.close:.10g}. Up to {_short(100 * outlook.usual_range)}% is usual for the whole horizon, so the "
            "distances learned from past bars are out of date. Wait until the bar closes."
        ))
        return
    forbidden = {side: validation.direction_problem(idea.mt5, idea.info, _ORDER_TYPES[side]) for side in idea.sides}
    allowed = [side for side in idea.sides if not forbidden[side]]
    for problem in filter(None, forbidden.values()):
        (idea.warn if allowed else idea.refuse)(*problem)
    _show(idea, _plan_sides(idea, allowed, quote, "live_quote"))


def _plan_back_then(idea: _Idea) -> None:
    bars = _read_bars(idea)
    if bars is None:
        return
    idea.shown["as_of"] = idea.details["data_as_of"]
    spread = float(bars["spread"].iloc[-1]) * validation._safe_float_attr(idea.info, "point")
    close, digits = idea.outlook.close, validation._safe_int_attr(idea.info, "digits", 5)
    quote = {"bid": close, "ask": round(close + spread, digits)}
    _show(idea, _plan_sides(idea, idea.sides, quote, "lowest_of_the_bar"))


def _read_bars(idea: _Idea) -> Any:
    """Learn from the last complete bars what is usual for the horizon. Returns them, or None if that does not work."""
    from ...analytics.trade_plan import Outlook
    from ...forecast.barrier_calibration import bars_to_load
    from ...services.data_service import fetch_history_frame

    request = idea.request
    try:
        bars = fetch_history_frame(
            request.symbol, request.timeframe, bars_to_load(request.timeframe), as_of=request.as_of, gateway=idea.mt5,
        )
        for text in bars.attrs["warnings"]:
            idea.warn("history_quality", text)
        idea.outlook = Outlook.from_bars(bars, request.symbol, request.timeframe, request.horizon)
    except (MT5ConnectionError, MT5TimestampConfigurationError):
        raise
    except (RuntimeError, ValueError) as exc:
        idea.refuse("volatility_unavailable", (
            f"Nobody knows how far the price usually moves, and so where stop and target belong. {exc}"
        ))
        return None
    if idea.outlook.warning:
        idea.warn("extreme_past_move", idea.outlook.warning)
    closed = bar_close_epoch(float(bars["time"].iloc[-1]), request.timeframe)
    idea.details.update(data_as_of=format_epoch_utc(closed), bars_used=len(bars))
    return bars


# --- exits, costs and size


def _plan_sides(
    idea: _Idea, sides: Iterable[str], quote: Dict[str, float], spread_source: str,
) -> Dict[str, "SidePlan"]:
    """Stop, target and costs of each side. Costs that hardly any trade can pay speak against an order."""
    from ...analytics.trade_costs import commission_unknown, learned_commission_bps
    from ...analytics.trade_plan import SidePlan

    request = idea.request
    commission, source = request.commission_bps_per_side, "explicit"
    if commission is None:
        commission = learned_commission_bps(idea.mt5.account_info(), request.symbol, idea.info, idea.mt5)
        source = "account_deals"
    if commission is None:
        commission, source = 0.0, "none_found"
        idea.warn("commission_unavailable", commission_unknown(request.symbol))
    typical = 100.0 * idea.outlook.typical_move
    target_pct, stop_pct = request.take_profit_pct or typical, request.stop_loss_pct or typical
    plans = {}
    for side in sides:
        entry, closing = (quote["ask"], quote["bid"]) if side == "long" else (quote["bid"], quote["ask"])
        target, stop = resolve_barrier_prices(
            price=entry, direction=side, tp_pct=target_pct, sl_pct=stop_pct,
            tick_size=get_tick_size(request.symbol, idea.info),
        )
        if target is None or stop is None:
            idea.refuse("exits_unusable", (
                f"A target {_short(target_pct)}% and a stop {_short(stop_pct)}% away from {entry:.10g} are no usable prices. "
                "Set other distances with take_profit_pct and stop_loss_pct."
            ))
            return {}
        costs = quoted_costs(entry, closing, spread_source)
        costs = replace(costs, commission=2 * commission / 100, slippage=2 * request.slippage_bps / 100)
        plans[side] = SidePlan(costs, stop, target, idea.outlook)
    if plans:
        dearest = max(plans.values(), key=lambda plan: plan.cost_share)
        _judge_costs(idea, dearest)
        idea.details["execution_costs"] = {
            "spread_bps": round_significant(100 * dearest.costs.spread, 3), "spread_source": spread_source,
            "commission_bps_per_side": round_significant(commission, 3), "commission_source": source,
            "slippage_bps_per_side": request.slippage_bps, "round_trip_bps": round_significant(100 * dearest.costs.total, 3),
        }
    return plans


def _judge_costs(idea: _Idea, plan: "SidePlan") -> None:
    if plan.cost_share <= _HIGH_COSTS:
        return
    parts = {name: 100 * getattr(plan.costs, name) for name in ("spread", "commission", "slippage")}
    largest = max(parts, key=parts.__getitem__)
    text = (
        f"Costs take {100 * plan.cost_share:.0f}% of the amount at risk. The largest part is the {largest}, with "
        f"{_short(parts[largest])} of {_short(100 * plan.costs.total)} basis points."
    )
    if plan.cost_share > _TOO_HIGH_COSTS:
        way_out = "wider stop" if idea.request.stop_loss_pct else "longer horizon or timeframe"
        idea.refuse(
            "costs_too_high", f"{text} Above a third, hardly any trade can pay them. A {way_out} makes them matter less.",
        )
    else:
        idea.warn("high_costs", text)


def _size(idea: _Idea, side: str, plan: "SidePlan") -> Dict[str, Any]:
    """The volume that loses at most what is left of risk_pct at the stop."""
    from .requests import FixedFractionSizing

    answer = _analyze_risk(
        idea, direction=side, entry=plan.costs.entry_price, stop_loss=plan.stop_loss, take_profit=plan.take_profit,
        sizing=FixedFractionSizing(risk_pct=idea.risk_left), commission_bps_per_side=idea.request.commission_bps_per_side,
    )
    sizing = answer.get("position_sizing") or {}
    if answer.get("sizing_eligible") and sizing.get("suggested_volume"):
        idea.details.setdefault("sizing", {})[side] = sizing
        volume = sizing["suggested_volume"]
        if more := sizing.get("unconstrained_volume"):
            idea.warn("volume_limited", (
                f"The volume is {volume:g} lots, although the risk would allow {more:g}. {' '.join(sizing['sizing_notes'])}"
            ))
        return {"volume": volume, "risk_currency": sizing["risk_currency"], "risk_pct": sizing["risk_pct"]}
    if sizing.get("status") == "risk_too_small_for_min_lot":
        idea.refuse(sizing["status"], (
            f"The smallest lot risks {sizing['min_viable_risk_pct']:g}% of the equity "
            f"({_money(sizing['min_viable_risk_currency'], answer)}), and {_short(idea.risk_left)}% is allowed."
        ))
    else:
        reason = answer.get("error") or " ".join(sizing.get("sizing_notes") or ["trade_risk_analyze proposes no volume."])
        idea.refuse(answer.get("error_code") or "no_volume", reason)
    return {}


def _analyze_risk(idea: _Idea, **trade: Any) -> Dict[str, Any]:
    from .requests import TradeRiskAnalyzeRequest
    from .risk import trade_risk_analyze

    return _ask(trade_risk_analyze, TradeRiskAnalyzeRequest(symbol=idea.request.symbol, detail="full", **trade))


def _money(amount: float, answer: Dict[str, Any]) -> str:
    return f"{amount:,.2f} {answer['account'].get('currency') or ''}".rstrip()


def _count_open_risk(idea: _Idea) -> None:
    """Take what the positions and orders of the symbol can lose at their stops off what the user allows."""
    symbol, allowed = idea.request.symbol, idea.request.risk_pct
    answer = _analyze_risk(idea)
    if answer.get("error"):
        idea.refuse(answer.get("error_code") or "open_risk_unclear", answer["error"])
        return
    held, equity = answer["scoped_risk"], answer["account"]["equity"]
    if not held["risk_items_total"] or equity <= 0:  # Without equity, trade_risk_analyze proposes no volume anyway.
        idea.risk_left = allowed
        return
    has = f"{symbol} already has " + " and ".join(
        f"{round(sum(row['volume'] for row in rows), 8):g} lots {state}"
        for rows, state in ((answer.get("positions"), "open"), (answer.get("pending_orders"), "waiting")) if rows
    )
    if held["positions_without_sl"] or held["pending_orders_without_sl"]:
        idea.refuse("open_risk_unlimited", (
            f"{has}, and not all of these trades have a stop loss. So nothing limits what they can lose. Set one with "
            "trade_modify first."
        ))
        return
    if not held["risk_total_complete"]:
        idea.refuse("open_risk_unclear", (
            f"It is unclear how much the trades that {symbol} already has can lose, for example because the price has passed "
            "the stop loss of one. trade_risk_analyze shows them."
        ))
        return
    risked = 100.0 * held["total_risk_currency"] / equity
    text = f"{has}, which can lose {_money(held['total_risk_currency'], answer)} at their stops, {_short(risked)}% of the equity."
    idea.risk_left = allowed - risked
    if idea.risk_left > 0:
        idea.warn("open_risk_counted", f"{text} The plan uses the rest of the {allowed:g}% that you allow.")
    else:
        idea.refuse("risk_used_up", f"{text} You allow {allowed:g}% for the symbol.")


# --- the order, and the answer


def _show(idea: _Idea, plans: Dict[str, "SidePlan"]) -> None:
    """One row per side: exits, volume, costs and odds."""
    request = idea.request
    if not request.as_of and not idea.blockers:
        _count_open_risk(idea)
    rows = {}
    for side, plan in plans.items():
        rows[side] = {
            "entry": plan.costs.entry_price, "stop_loss": plan.stop_loss, "take_profit": plan.take_profit,
            **(_size(idea, side, plan) if idea.risk_left > 0 else {}),
            "cost_pct_of_risk": round_significant(100 * plan.cost_share, 2), **plan.odds(),
        }
    if any("volume" in row for row in rows.values()):
        # What speaks against the other side alone is no reason to stand down.
        for problem in zip(idea.blockers, idea.reasons, strict=True):
            idea.warn(*problem)
        idea.blockers, idea.reasons = [], []
    if request.direction == "auto":
        if rows:
            idea.shown["plans"] = [{"direction": side, **row} for side, row in rows.items()]
    else:
        for row in rows.values():
            if "volume" in row:
                _check_order(idea, row)
            idea.shown.update(row)
    idea.shown["typical_move_pct"] = round_significant(100 * idea.outlook.typical_move, 3)


def _check_order(idea: _Idea, row: Dict[str, Any]) -> None:
    """Have the order checked by the preview of trade_place. If nothing speaks against it, show it as its arguments."""
    from . import trade_place
    from .requests import TradePlaceRequest

    levels = ("volume", "stop_loss", "take_profit")
    order = {
        "symbol": idea.request.symbol, "order_type": _ORDER_TYPES[idea.request.direction],
        **{name: row[name] for name in levels},
    }
    detail = "full" if idea.request.detail == "full" else "compact"
    preview = _ask(trade_place, TradePlaceRequest(**order, dry_run=True, detail=detail))
    idea.warnings += preview.get("warnings") or []
    if preview.get("preview_ok") is True:
        idea.shown["order"] = order
        for name in levels:
            del row[name]
    else:
        idea.shown["preview"] = {"preview_ok": False}
        idea.refuse_order(preview)
    # Its message says how to send the order by the same call. This tool never sends one, and `order` has the arguments.
    idea.details["preview"] = {name: value for name, value in preview.items() if name != "message"}


def _add_forecast(idea: _Idea) -> None:
    """Add the forecast of the default method. It is information, and the plan does not depend on it.

    Its first bar is the rest of the running one. The range is therefore that of the plan, which counts whole bars from now
    on: late in a day, the other one would reach less than half as far as the stop whose odds stand next to it.
    """
    from ...forecast.requests import ForecastGenerateRequest
    from ..forecast import forecast_generate

    request = idea.request
    try:
        answer = _ask(forecast_generate, ForecastGenerateRequest(
            symbol=request.symbol, timeframe=request.timeframe, horizon=request.horizon, as_of=request.as_of,
        ))
        if answer.get("error"):
            raise ValueError(answer["error"])
        price, digits = answer["forecast"][-1]["value"], validation._safe_int_attr(idea.info, "digits", 5)
        idea.shown["forecast"] = {"method": answer["method"], "price": price, **{
            name: round(price * math.exp(sign * idea.outlook.usual_range), digits)
            for name, sign in (("lower_price", -1), ("upper_price", 1))
        }}
        idea.details["forecast_points"] = [
            {name: value for name, value in row.items() if name not in ("lower_price", "upper_price")}
            for row in answer["forecast"]
        ]
    except MT5ConnectionError:
        raise
    except Exception as exc:
        logger.warning("event=idea_forecast_failed symbol=%s error=%s", request.symbol, exc)
        idea.warn("no_forecast", f"The forecast failed, and the plan does without it. {exc}")


@mcp.tool()
def trade_idea_compose(request: TradeIdeaComposeRequest) -> Dict[str, Any]:
    """Plan a trade at the current quote: stop, target, volume, costs and odds. It never sends an order.

    Stop and target are one typical move of the horizon away, unless you give their distance. For long or short, `order`
    holds the arguments for trade_place once `order_ready` is true. That means that the order is valid and its costs are
    bearable, not that the trade is a good one.

    - direction=auto plans both sides in `plans`, and chooses none.
    - `decision` says in words what speaks against the order, and `blockers` in codes.
    - The volume counts what open positions and waiting orders of the symbol risk already. If a limit makes it smaller, a
      warning says which one.
    - `cost_pct_of_risk` is what spread, commission and slippage take of the loss at the stop.
    - `breakeven_win_rate` is how often the target has to come first, among the trades that reach an exit.
    - `forecast` is information. The plan does not depend on it.
    """
    return run_logged_operation(
        logger,
        operation="trade_idea_compose",
        symbol=request.symbol,
        timeframe=request.timeframe,
        horizon=request.horizon,
        func=lambda: run_trade_idea_compose(request),
    )
