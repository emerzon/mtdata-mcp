"""Shared pricing of price moves and position-sizing calculations."""

from __future__ import annotations

import math
from bisect import bisect_left
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple

from ...shared.market_units import price_delta_ticks
from ...utils.coercion import coerce_finite_float as _finite_float
from ...utils.coercion import finite_real

DEFAULT_KELLY_FRACTION_MULTIPLIER = 0.5
DEFAULT_KELLY_MAX_RISK_PCT = 2.0
MAX_KELLY_R_MULTIPLE = 10.0
# Worth, in the profit currency, and most lots of the position that is priced in place of a
# smaller one. MT5 rounds profit to cents, which distorts small positions. It answers zero for
# positions worth about 1e13, and from 2^64 / 1e8 = 1.8e11 lots on, which coins of a few cents
# would need, it starts to count from zero again.
_PRICING_NOTIONAL = 1e9
_PRICING_LOTS = 9e10
_SENSITIVITY_SHOCK = 0.0001


def _floor_volume_steps(raw: float, step: float) -> int:
    """Floor to nearest volume step count."""
    if step <= 0 or not math.isfinite(raw):
        return 0
    step_ratio = raw / step
    step_count = math.floor(step_ratio)
    if step_count < 0:
        return 0

    next_step_count = step_count + 1
    next_volume = float(next_step_count) * float(step)
    if next_volume >= raw:
        snap_tolerance = max(
            math.ulp(float(raw)) * 256.0,
            math.ulp(next_volume) * 256.0,
        )
        if next_volume - float(raw) <= snap_tolerance:
            step_count = next_step_count

    return int(step_count)


def affordable_volume(
    margin_for: Callable[[float], Any], volume: float, *, free_margin: float, step: float, minimum: float,
) -> Optional[float]:
    """Return a volume whose margin fits, scaled down from one that is too large.

    Margin is usually proportional to volume. The scaled volume is checked with the
    broker's calculator because some brokers charge more per lot for large positions.
    """
    try:
        scaled = volume * free_margin / float(margin_for(volume))
        candidate = float(f"{_floor_volume_steps(scaled, step) * step:.10g}")
        margin = finite_real(margin_for(candidate)) if candidate >= minimum else None
    except (ArithmeticError, TypeError, ValueError):
        return None
    return candidate if margin is not None and margin <= free_margin else None


def largest_volume(
    fits: Callable[[float], bool], volume: float, *, step: float, minimum: float,
) -> Optional[float]:
    """Return the largest volume up to ``volume`` that fits, or None if the smallest one does not."""
    counts = range(max(1, _floor_volume_steps(minimum, step)), _floor_volume_steps(volume, step) + 1)
    fitting = bisect_left(counts, True, key=lambda count: not fits(whole_steps(count, step)))
    return whole_steps(counts[fitting - 1], step) if fitting else None


def whole_steps(count: int, step: float) -> float:
    """So many steps of volume, without the tiny errors of binary fractions."""
    return float(f"{count * step:.10g}")


def _resolve_positive_tick_value(*values: Any) -> float:
    """Return the first positive finite broker tick value."""
    for value in values:
        try:
            candidate = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(candidate) and candidate > 0.0:
            return candidate
    return float("nan")


def _resolve_risk_tick_value(
    *,
    tick_value: Any,
    tick_value_loss: Any = None,
    tick_value_profit: Any = None,
) -> float:
    """Prefer loss-side tick economics, then valid generic/profit fallbacks."""
    return _resolve_positive_tick_value(
        tick_value_loss,
        tick_value,
        tick_value_profit,
    )


def _resolve_reward_tick_value(
    *,
    tick_value: Any,
    tick_value_profit: Any = None,
    tick_value_loss: Any = None,
) -> float:
    """Prefer profit-side tick economics, then valid generic/loss fallbacks."""
    return _resolve_positive_tick_value(
        tick_value_profit,
        tick_value,
        tick_value_loss,
    )


def broker_pnl(
    gateway: Any, symbol: Any, symbol_info: Any, *, side: str, volume: float, opened: float, closed: float,
) -> Optional[float]:
    """Account-currency profit from MT5's own calculator, or None without a usable answer.

    MT5 converts profit at the closing price. That matters when the account currency is
    the base of the pair: a long USDJPY position loses 5.3% of its value, not 5%, when the
    price falls 5%. Tick values describe only a small move at the current price.
    """
    calculate = getattr(gateway, "order_calc_profit", None)
    if not symbol or not callable(calculate) or not all(0 < price < math.inf for price in (opened, closed)):
        return None
    if opened == closed:
        return 0.0
    priced = held = float(volume)
    contract_size = finite_real(getattr(symbol_info, "trade_contract_size", None))
    if contract_size is not None and contract_size > 0:
        priced = max(held, min(_PRICING_LOTS, float(round(_PRICING_NOTIONAL / (contract_size * max(opened, closed))))))
    action = getattr(gateway, f"ORDER_TYPE_{side}", 0 if side == "BUY" else 1)
    expected_sign = (1 if closed > opened else -1) * (1 if side == "BUY" else -1)
    # The volume held is the fallback for a terminal that refuses the large one.
    for lots in dict.fromkeys((priced, held)):
        profit = finite_real(calculate(action, symbol, lots, opened, closed))
        if profit is not None and profit * expected_sign > 0:
            return profit * (held / lots)
    return None


def broker_move_pnl(
    gateway: Any,
    symbol: Any,
    symbol_info: Any,
    *,
    side: str,
    start: float,
    end: float,
    opened: Optional[float] = None,
) -> Optional[float]:
    """Account-currency change in the value of one lot as the price goes from start to end.

    ``opened`` is where an existing position was opened. Its profit so far is converted at
    the new price too.
    """
    origin = opened or start
    try:
        before, after = (
            broker_pnl(gateway, symbol, symbol_info, side=side, volume=1.0, opened=origin, closed=price)
            for price in (start, end)
        )
    except Exception:
        return None
    return None if before is None or after is None else after - before


def move_tick_value(
    gateway: Any,
    symbol: Any,
    symbol_info: Any,
    *,
    side: str,
    start: float,
    end: float,
    tick_size: float,
    quoted: float,
    opened: Optional[float] = None,
) -> float:
    """Account currency per tick and lot, averaged over the move from start to end.

    Falls back to ``quoted``, the tick value that the broker publishes.
    """
    ticks = price_delta_ticks(end, start, tick_size)
    if not ticks:
        return quoted
    pnl = broker_move_pnl(gateway, symbol, symbol_info, side=side, start=start, end=end, opened=opened)
    return abs(pnl / ticks) if pnl else quoted


class PriceSensitivity(NamedTuple):
    """How the account-currency value of a position follows its price; negative when short.

    After a price change of ``r``, the position gains ``exposure * r``. For an ``inverse``
    symbol, whose base is the account currency, it gains ``exposure * r / (1 + r)``.
    """

    notional: float
    exposure: float
    inverse: bool


def price_sensitivity(
    gateway: Any,
    symbol: Any,
    symbol_info: Any,
    *,
    side: str,
    volume: float,
    price: float,
    opened: Optional[float] = None,
) -> PriceSensitivity:
    """Measure a position's sensitivity from MT5's profit for a small rise and fall."""
    upper, lower = price * (1 + _SENSITIVITY_SHOCK), price * (1 - _SENSITIVITY_SHOCK)
    if not math.isfinite(upper) or not 0 < lower < price < upper:
        raise ValueError("mark cannot support a two-sided price shock")
    up, down = (
        broker_pnl(gateway, symbol, symbol_info, side=side, volume=volume, opened=price, closed=target)
        for target in (upper, lower)
    )
    if up is None or down is None:
        raise ValueError("order_calc_profit gave no usable P&L for the position's direction")
    if abs(up + down) > 0.05 * max(abs(up), abs(down)):
        raise ValueError("nonlinear or asymmetric P&L response")
    # Solves up = N*s / (1 + k*s) and down = -N*s / (1 - k*s) for the notional N and k,
    # which is 1 for an inverse symbol and 0 for any other.
    notional = 2.0 / (_SENSITIVITY_SHOCK * (1.0 / up - 1.0 / down))
    if not 0 < abs(notional) < math.inf:
        raise ValueError("non-finite P&L response")
    inverse = 0.5 < notional * (1.0 / up + 1.0 / down) / 2.0 < 1.5
    # The profit so far of an inverse position is converted at the new price as well.
    exposure = notional * opened / price if inverse and opened else notional
    return PriceSensitivity(notional, exposure, inverse)


def compute_kelly_sizing_context(
    *,
    win_rate: Any,
    avg_win: Any,
    avg_loss: Any,
    fraction_multiplier: Any = DEFAULT_KELLY_FRACTION_MULTIPLIER,
    max_risk_pct: Any = DEFAULT_KELLY_MAX_RISK_PCT,
) -> Tuple[Optional[float], Dict[str, Any]]:
    """Compute the effective risk percent implied by Kelly inputs.

    ``avg_win`` and ``avg_loss`` must use the same stake-normalized return
    basis (for example, R-multiples), not raw account-currency PnL. Returns
    ``(effective_risk_pct, metadata)``. Non-positive Kelly edge is a valid
    outcome and returns ``0.0`` with ``status="kelly_no_edge"``.
    """
    errors: List[str] = []
    win_rate_f = _finite_float(win_rate)
    avg_win_f = _finite_float(avg_win)
    avg_loss_f = _finite_float(avg_loss)
    multiplier_f = _finite_float(fraction_multiplier)
    max_risk_pct_f = _finite_float(max_risk_pct)

    if win_rate_f is None or not 0.0 <= win_rate_f <= 1.0:
        errors.append("kelly_win_rate must be finite and between 0 and 1.")
    if avg_win_f is None or avg_win_f <= 0:
        errors.append("kelly_avg_win must be positive and finite.")
    elif avg_win_f > MAX_KELLY_R_MULTIPLE:
        errors.append(
            "kelly_avg_win must be a stake-normalized R-multiple "
            f"(<= {MAX_KELLY_R_MULTIPLE:g}), not account-currency PnL."
        )
    if avg_loss_f is None or avg_loss_f == 0:
        errors.append("kelly_avg_loss must be non-zero and finite.")
    elif abs(avg_loss_f) > MAX_KELLY_R_MULTIPLE:
        errors.append(
            "kelly_avg_loss must be a stake-normalized R-multiple "
            f"(<= {MAX_KELLY_R_MULTIPLE:g}), not account-currency PnL."
        )
    if multiplier_f is None or multiplier_f < 0:
        errors.append("kelly_fraction_multiplier must be non-negative and finite.")
    if max_risk_pct_f is None or max_risk_pct_f <= 0:
        errors.append("kelly_max_risk_pct must be positive and finite.")
    if errors:
        return None, {"error": "; ".join(errors)}

    loss_magnitude = abs(float(avg_loss_f))
    if loss_magnitude <= 0:
        return None, {"error": "kelly_avg_loss must be non-zero and finite."}

    odds = float(avg_win_f) / loss_magnitude
    if not math.isfinite(odds) or odds <= 0:
        return None, {"error": "Kelly odds must be positive and finite."}

    probability = float(win_rate_f)
    loss_probability = 1.0 - probability
    kelly_fraction = probability - (loss_probability / odds)
    half_kelly_fraction = kelly_fraction * 0.5
    # The Kelly fraction is the share of equity that an average loss costs, while volume is
    # sized from the loss at the stop (1R). Losses averaging 1.5R need two thirds of the size.
    applied_fraction = kelly_fraction * float(multiplier_f) / max(1.0, loss_magnitude)
    uncapped_risk_pct = max(0.0, applied_fraction * 100.0)
    cap_risk_pct = float(max_risk_pct_f)
    effective_risk_pct = min(uncapped_risk_pct, cap_risk_pct)

    context: Dict[str, Any] = {
        "win_rate": probability,
        "avg_win_return": float(avg_win_f),
        "avg_loss_return": loss_magnitude,
        "avg_win_loss_ratio": odds,
        "kelly_fraction": kelly_fraction,
        "half_kelly_fraction": half_kelly_fraction,
        "kelly_fraction_multiplier": float(multiplier_f),
        "applied_kelly_fraction": applied_fraction,
        "uncapped_risk_pct": uncapped_risk_pct,
        "cap_risk_pct": cap_risk_pct,
        "effective_risk_pct": effective_risk_pct,
    }
    if kelly_fraction <= 0.0 or effective_risk_pct <= 0.0:
        context["status"] = "kelly_no_edge"
        context["effective_risk_pct"] = 0.0
        return 0.0, context
    return effective_risk_pct, context
