"""Whether a TP/SL pair deserves a closer look, and why, in one sentence."""

from collections.abc import Sequence
from typing import Any, NamedTuple

from ..utils.coercion import round_significant
from .barrier_costs import are_assumed
from .barrier_model import BarrierModel

# Chance alone gives a trend a t-value beyond 2 in one of twenty histories. Even then it says
# little: on past prices of 13 symbols, the next 12 bars moved by -0.08 (H4) to +0.11 (D1) usual
# moves in its direction, which chance explains as well (t at most 1.6). So it leads to a review at most.
_CLEAR_TREND = 2.0
_RARE_TARGET = 0.05
_MOSTLY_OPEN = 0.5


class Verdict(NamedTuple):
    viable: bool
    recommendation: str  # trade, review or avoid
    reason: str


def _number(value: float, unit: str) -> str:
    text = f"{round_significant(abs(value), 2):.10f}".rstrip("0").rstrip(".")
    return f"{text}%" if unit == "pct" else f"{text} {unit}"


def judge(
    *, ev: float, ev_error: float, cost: float, prob_tp: float, prob_open: float, trend_basis: str,
    t_value: float, unit: str = "pct", missing_costs: Sequence[str] = (), assumed_costs: Sequence[str] = (),
) -> Verdict:
    """Judge the average result ``ev``, which already contains the round-trip ``cost``."""
    from_trend = ev + cost
    costs = f"its costs of {_number(cost, unit)}" if cost else "nothing, but earns nothing either"

    def avoid(reason: str) -> Verdict:
        return Verdict(False, "avoid", reason)

    if trend_basis == "none":
        return avoid(f"Without a trend, a trade loses {costs}.")
    if ev <= 0:
        moved, paid = _number(from_trend, unit), _number(cost, unit)
        why = (
            f"the trend brings {moved}, but costs take {paid}" if from_trend > 0
            else f"{moved} because the trend runs against it" + (f" and {paid} for costs" if cost else "")
        )
        return avoid(f"Loses {_number(ev, unit)} per trade on average: {why}.")
    if trend_basis == "past" and abs(t_value) < _CLEAR_TREND:
        return avoid(
            f"Gains {_number(ev, unit)} per trade only if the past trend goes on, and chance explains that trend "
            f"(t = {t_value:.1f}). Without it, a trade loses {costs}."
        )
    if ev <= 2 * ev_error:
        return avoid(
            f"The gain of {_number(ev, unit)} per trade is within the error of the simulation. "
            "Use more paths (n_sims) or mc_gbm_bb, which is exact."
        )
    if prob_tp < _RARE_TARGET:
        return avoid(f"Reaches its target in only {100 * prob_tp:.2g}% of all cases.")
    if trend_basis == "past":
        return Verdict(True, "review", (
            f"Gains {_number(ev, unit)} per trade if the past trend goes on (t = {t_value:.1f}). Clear trends did not "
            "go on reliably in the past, so look for reasons of your own."
        ))
    gain = f"Gains {_number(ev, unit)} per trade on average if your trend is right"
    if missing_costs:
        verb = "is" if len(missing_costs) == 1 else "are"
        return Verdict(True, "review", f"{gain}, but {' and '.join(missing_costs)} {verb} not included.")
    if assumed_costs:
        return Verdict(True, "review", f"{gain}, but {are_assumed(assumed_costs)}. Set what you really pay.")
    if prob_open > _MOSTLY_OPEN:
        return Verdict(True, "review", f"{gain}, but {100 * prob_open:.0f}% of the trades reach neither level in time.")
    return Verdict(True, "trade", f"{gain}.")


def trend_answer(model: BarrierModel, *, exposure: float, cost_pct: float, long: bool) -> dict[str, Any]:
    """The trend behind an average result, next to the one that would just pay the costs.

    ``exposure`` is the average time in trade. All trends are changes of the price in percent per bar.
    """
    past = model.past_trend
    return {
        "used_pct_per_bar": 100 * model.price_drift,
        "needed_pct_per_bar": (cost_pct if long else -cost_pct) / exposure,
        "past_pct_per_bar": 100 * past.per_bar,
        "past_t_value": past.t_value,
        "past_bars": past.bars,
    }
