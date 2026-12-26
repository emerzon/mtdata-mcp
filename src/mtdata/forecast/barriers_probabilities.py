"""Odds and average result of one TP/SL pair, and the odds of reaching one price level."""

from typing import Any, Dict, List, Literal, Optional

import numpy as np

from ..shared.constants import TIMEFRAME_SECONDS
from ..shared.schema import TimeframeLiteral
from ..shared.validators import unknown_mapping_keys_error
from ..utils.barriers import (
    normalize_same_bar_policy,
    normalize_trade_direction,
    resolve_barrier_prices,
    unresolved_barrier_price_error,
    validate_barrier_unit_family_exclusivity,
)
from ..utils.utils import parse_kv_or_json as _parse_kv_or_json
from .barrier_calibration import bars_to_load, path_inputs
from .barrier_constants import EXACT_METHOD, barrier_simulation_param_keys
from .barrier_entries import BarrierEntry, entry_report
from .barrier_model import learn
from .barrier_outcomes import mean_bar
from .barrier_selection import bars_to_compare, fallback_warning, select_auto
from .barrier_stability import calibration_windows, window_stability
from .barrier_verdict import judge, trend_answer
from .barriers_shared import (
    SAME_BAR_NOTE,
    barrier_anchor_breach_error,
    barrier_anchor_is_unbreached,
    barrier_method_error,
    calculation_answer,
    load_market,
    normalize_barrier_method,
    refusal,
    request_seed,
    requested_paths,
)
from .common import annualization_context as _annualization_context
from .monte_carlo import gbm_single_barrier_upcross_prob as _gbm_upcross_prob


def _wrong_side_error(price: float, direction: str, tp_abs: Optional[float], sl_abs: Optional[float]) -> Optional[str]:
    """Explain absolute levels on the wrong side of the price, which are mostly distances by mistake."""
    long = direction == "long"
    problems = [
        f"{name} ({level:g}) must be {'above' if above else 'below'} the reference price ({price:g})"
        for name, level, above in (("tp_abs", tp_abs, long), ("sl_abs", sl_abs, not long))
        if level is not None and np.isfinite(level) and (level <= price if above else level >= price)
    ]
    if not problems:
        return None
    return (
        f"For a {direction} position, {' and '.join(problems)}. tp_abs/sl_abs are absolute price levels, not "
        "offsets; use tp_pct/sl_pct, tp_ticks/sl_ticks, or tp_pips/sl_pips for distances from the reference price."
    )


def forecast_barrier_hit_probabilities(  # noqa: C901
    symbol: str,
    timeframe: TimeframeLiteral = "H1",
    horizon: int = 12,
    method: str = "mc_gbm_bb",
    direction: Literal["long", "short"] = "long",
    same_bar_policy: Literal["sl_first", "tp_first", "neutral"] = "sl_first",
    tp_abs: Optional[float] = None,
    sl_abs: Optional[float] = None,
    tp_pct: Optional[float] = None,
    sl_pct: Optional[float] = None,
    tp_ticks: Optional[float] = None,
    sl_ticks: Optional[float] = None,
    tp_pips: Optional[float] = None,
    sl_pips: Optional[float] = None,
    params: Optional[Dict[str, Any]] = None,
    as_of: Optional[str] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
    entry: Optional[dict[str, Any]] = None,
    commission_bps: Optional[float] = None,
    slippage_bps: Optional[float] = None,
) -> Dict[str, Any]:
    """Odds of reaching TP or SL first within ``horizon`` bars, and what the trade earns on average.

    Levels are absolute prices (tp_abs/sl_abs), percentages, ticks (the broker's trade
    tick, not a pip) or pips. Both use the same unit. mc_gbm_bb is calculated exactly,
    the other methods are simulated. Costs count for the round trip.
    """
    try:
        if timeframe not in TIMEFRAME_SECONDS:
            return {"error": f"Invalid timeframe: {timeframe}"}
        if int(horizon) < 1:
            return {"error": f"Invalid horizon: {horizon}. Must be >= 1."}
        horizon = int(horizon)
        direction, direction_error = normalize_trade_direction(direction)
        if direction_error:
            return {"error": direction_error}
        long = direction == "long"
        policy = normalize_same_bar_policy(same_bar_policy)
        params = _parse_kv_or_json(params)
        method_requested = normalize_barrier_method(method)
        if method_requested is None:
            return {"error": barrier_method_error(method)}
        parameter_error = unknown_mapping_keys_error(
            params, barrier_simulation_param_keys(method_requested),
            subject=f"barrier params for method '{method_requested}'"
            + (" (volatility settings require mc_gbm or mc_gbm_bb)" if method_requested == "auto" else ""),
        )
        if parameter_error is not None:
            return parameter_error
        levels = validate_barrier_unit_family_exclusivity({
            "tp_abs": tp_abs, "sl_abs": sl_abs, "tp_pct": tp_pct, "sl_pct": sl_pct,
            "tp_ticks": tp_ticks, "sl_ticks": sl_ticks, "tp_pips": tp_pips, "sl_pips": sl_pips,
        })
        n_sims = requested_paths(params)
        windows = calibration_windows(params)
        order = BarrierEntry.model_validate(entry) if entry and entry.get("expiry_bars") else None
        compare = params.get("selection_mode") == "walk_forward"
        if order and (windows or compare):
            return {"error": "Window analysis and walk-forward selection need an entry that is already filled."}

        market = load_market(
            symbol, timeframe, direction, as_of=as_of, start=start, end=end, entry=entry,
            bars=max(bars_to_load(timeframe), *windows, bars_to_compare(timeframe, horizon) if compare else 0),
        )
        warnings: List[str] = market.warnings
        order = order and BarrierEntry.model_validate(market.entry)
        entry_price, closing_price = market.costs.entry_price, market.costs.closing_price
        side_error = _wrong_side_error(entry_price, direction, tp_abs, sl_abs)
        if side_error:
            return {"error": side_error}
        sizes = {"tick_size": market.tick_size, "pip_size": market.pip_size}
        tp_price, sl_price = resolve_barrier_prices(price=entry_price, direction=direction, **levels, **sizes)
        if tp_price is None or sl_price is None:
            return {"error": unresolved_barrier_price_error(**levels, **sizes)}
        geometry = {"anchor_price": closing_price, "dir_long": long, "tp_price": tp_price, "sl_price": sl_price}
        if not barrier_anchor_is_unbreached(**geometry):
            return barrier_anchor_breach_error(**geometry)

        method, chosen = method_requested, {}
        if method_requested == "auto":
            method, reason, evidence = select_auto(
                market.frame, params=params, symbol=market.symbol, timeframe=timeframe, direction=direction,
                horizon=horizon, same_bar_policy=policy, barrier={
                    "unit": "pct", "take_profit": 100 * abs(tp_price / closing_price - 1),
                    "stop_loss": 100 * abs(sl_price / closing_price - 1),
                },
            )
            chosen = {"method_requested": "auto", "auto_reason": reason, "model_selection": evidence}
            warnings += fallback_warning(evidence, method)
        if policy != "sl_first" and not compare:
            warnings.append(SAME_BAR_NOTE)

        # Extra bars for a comparison of models must not change the answer itself.
        market = market.last(max(bars_to_load(timeframe), *windows, 0))
        history = market.history
        seed = request_seed(
            params, market.symbol, timeframe, horizon, method, direction, len(history.closes), history.closes[-1],
        )

        def model_of(part: Any) -> Any:
            return learn(method, params, part, horizon, n_sims=n_sims, seed=seed, order=order)

        try:
            model = model_of(history)
        except (ValueError, RuntimeError, ImportError) as exc:
            return {"error": f"{method} failed: {exc}", "error_type": "simulation_failure"}
        prices = {
            "tp_price": tp_price, "sl_price": sl_price, "reference_price": entry_price,
            "reference_price_source": market.source, "simulation_reference_price": closing_price,
        }
        heading = market.heading(horizon, direction)
        if model.fills and not model.fills["paths_filled"]:
            return market.finish({
                **heading, "status": "no_fills",
                "verdict": "The order was not filled on any simulated path.", **prices, "entry": market.entry,
                "method": method, **entry_report(model.fills, None), "warnings": warnings,
            })
        costs, notes = market.charged({"commission_bps": commission_bps, "slippage_bps": slippage_bps}, long=long)
        warnings += notes
        outcome = model.score(tp_price, sl_price, **costs.trade)
        level = model.with_trend(0.0).score(tp_price, sl_price, **costs.trade)
        ev, ev_error = 100 * float(outcome.ev[0]), 100 * float(outcome.ev_error[0])
        odds, level_odds = (
            {
                "prob_tp_first": float(result.prob_tp[0]), "prob_sl_first": float(result.prob_sl[0]),
                "prob_no_hit": float(result.prob_open[0]),
            }
            for result in (outcome, level)
        )
        verdict = judge(
            ev=ev, ev_error=ev_error, cost=costs.total, prob_tp=odds["prob_tp_first"], prob_open=odds["prob_no_hit"],
            trend_basis=model.inputs.trend_basis, t_value=model.past_trend.t_value, missing_costs=costs.missing,
            assumed_costs=costs.assumed,
        )
        metrics = outcome.metrics()
        calculation = calculation_answer(model, params, n_sims=n_sims, seed=seed)
        warnings += calculation.pop("warnings", [])
        return market.finish({
            **heading, "recommendation": verdict.recommendation, "verdict": verdict.reason,
            "ev_pct": ev, "ev_without_trend_pct": -costs.total, "ev_basis": costs.basis,
            **({"ev_pct_se": ev_error, "prob_se": float(outcome.prob_error[0])} if ev_error else {}),
            **odds, **prices,
            "trend": trend_answer(model, exposure=float(outcome.exposure[0]), cost_pct=costs.total, long=long),
            "odds_without_trend": level_odds,
            "trading_costs": {
                f"{name}_pct" if isinstance(value, float) else name: value for name, value in costs.answer(1.0).items()
            },
            "volatility_pct_per_bar": 100 * (model.inputs.sigma or history.volatility(horizon)),
            "method": method, **chosen, **calculation,
            "mean_bars_in_trade": float(metrics["mean_bars_in_trade"][0]),
            "time_to_tp_bars": {"mean": float(mean_bar(outcome.tp_by_bar)[0]), "median": float(metrics["t_hit_tp_median"][0])},
            "time_to_sl_bars": {"mean": float(mean_bar(outcome.sl_by_bar)[0]), "median": float(metrics["t_hit_sl_median"][0])},
            "tp_hit_prob_by_t": outcome.tp_by_bar[0].tolist(), "sl_hit_prob_by_t": outcome.sl_by_bar[0].tolist(),
            **({"entry": market.entry, "spread_source": costs.spread_source} if entry else {}),
            **(entry_report(model.fills, odds) if order else {}),
            "stability": window_stability(
                history, params, lambda part: model_of(part).score(tp_price, sl_price, **costs.trade),
            ) if windows else None,
            "warnings": warnings,
        })
    except ValueError as exc:
        return refusal(exc)
    except (KeyError, AttributeError, IndexError):
        raise
    except Exception as exc:
        return {"error": f"Error computing barrier probabilities: {exc}"}


def forecast_barrier_closed_form(
    symbol: str,
    timeframe: TimeframeLiteral = "H1",
    horizon: int = 12,
    direction: Literal["long", "short"] = "long",
    barrier: float = 0.0,
    params: Optional[Dict[str, Any]] = None,
    as_of: Optional[str] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> Dict[str, Any]:
    """Odds of reaching one price level within ``horizon`` bars, with the model of mc_gbm_bb.

    ``direction`` is that of the trade which the level belongs to. It decides which side
    of the quote has to get there: the bid for a long trade, the ask for a short one.
    """
    try:
        if timeframe not in TIMEFRAME_SECONDS:
            return {"error": f"Invalid timeframe: {timeframe}"}
        direction, direction_error = normalize_trade_direction(direction)
        if direction_error:
            return {"error": direction_error}
        if not barrier > 0:
            return {"error": "Provide a positive barrier price"}
        params = _parse_kv_or_json(params)
        parameter_error = unknown_mapping_keys_error(
            params, barrier_simulation_param_keys("closed_form"), subject="barrier params for method 'closed_form'",
        )
        if parameter_error is not None:
            return parameter_error
        horizon = int(horizon)
        market = load_market(
            symbol, timeframe, direction, bars=bars_to_load(timeframe), as_of=as_of, start=start, end=end,
        )
        closing, history = market.costs.closing_price, market.history
        inputs = path_inputs(EXACT_METHOD, params, history, horizon=horizon)
        above = barrier > closing
        # The chance to fall to a level is that of 1/price to rise to its inverse.
        start_price, level, trend = (
            (closing, barrier, inputs.price_drift) if above
            else (1 / closing, 1 / barrier, inputs.sigma**2 - inputs.price_drift)
        )
        bars_per_year, annualization_basis = _annualization_context(
            timeframe, market.symbol, observed_times=history.times, observed_timeframe=timeframe,
        )
        return market.finish({
            **market.heading(horizon, direction), "method": "closed_form", "barrier": float(barrier),
            "barrier_side": "at_spot" if barrier == closing else "upper" if above else "lower",
            "prob_hit": float(_gbm_upcross_prob(start_price, level, trend, inputs.sigma, float(horizon))),
            **({"already_hit": True} if barrier == closing else {}),
            "reference_price": market.costs.entry_price, "reference_price_source": market.source,
            "simulation_reference_price": closing,
            "trend_pct_per_bar": 100 * inputs.price_drift, "volatility_pct_per_bar": 100 * inputs.sigma,
            "mu_annual": inputs.mu * bars_per_year,
            # That of an average bar, like the sigma of a request. So passing both on gives the same odds.
            "sigma_annual": inputs.sigma / history.liveliness(horizon) * bars_per_year**0.5,
            "bars_per_year": float(bars_per_year), "annualization_basis": annualization_basis,
            "warnings": market.warnings,
        })
    except ValueError as exc:
        return refusal(exc)
    except (KeyError, AttributeError, IndexError):
        raise
    except Exception as exc:
        return {"error": f"Error computing closed-form barrier probability: {exc}"}
