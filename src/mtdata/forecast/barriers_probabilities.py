from typing import Any, Dict, List, Literal, Optional

import numpy as np

from ..shared.constants import TIMEFRAME_SECONDS
from ..shared.schema import DenoiseSpec, TimeframeLiteral
from ..shared.validators import (
    unknown_mapping_keys_error,
    unsupported_timeframe_seconds_error,
)
from ..utils import denoise as _denoise_api
from ..utils.barriers import (
    barrier_prices_are_valid as _barrier_prices_are_valid,
)
from ..utils.barriers import get_pip_size as _get_pip_size
from ..utils.barriers import get_tick_size as _get_tick_size
from ..utils.barriers import (
    normalize_same_bar_policy,
    normalize_trade_direction,
    resolve_same_bar_probabilities,
    unresolved_barrier_price_error,
    validate_barrier_unit_family_exclusivity,
)
from ..utils.barriers import (
    resolve_barrier_prices as _resolve_barrier_prices,
)
from ..utils.utils import parse_kv_or_json as _parse_kv_or_json
from .barrier_analytic import reference_check
from .barrier_bridge import bridge_mode, joint_hits, uses_joint
from .barrier_calibration import path_inputs
from .barrier_constants import barrier_simulation_param_keys
from .barrier_entries import BarrierEntry, assumed_quotes, entry_report, pending_paths
from .barrier_outcomes import classify_hit_masks, evaluate_barrier_path_outcomes
from .barrier_quality import with_quality
from .barrier_selection import select_auto
from .barrier_stability import calibration_windows, window_stability
from .barrier_stats import effective_sample_size as _effective_sample_size
from .barriers_shared import (
    BROWNIAN_BRIDGE_DUAL_BARRIER_MODEL,
    BROWNIAN_BRIDGE_DUAL_BARRIER_WARNING,
    _apply_barrier_freshness_contract,
    _barrier_exit_quote_reference,
    _binomial_se,
    _binomial_wilson_95,
    _brownian_bridge_hits,
    _get_live_reference_price,
    _history_freshness_context,
    _live_reference_time_context,
    _prepare_brownian_bridge_draws,
    _resolve_reference_prices,
    _stable_barrier_seed,
    _symbol_price_precision,
    barrier_anchor_breach_error,
    barrier_anchor_is_unbreached,
    barrier_method_error,
    normalize_barrier_method,
    normalize_barrier_seed,
    run_barrier_method_simulations,
)
from .common import annualization_context as _annualization_context
from .common import fetch_history as _fetch_history
from .common import resolve_forecast_symbol
from .monte_carlo import gbm_single_barrier_upcross_prob as _gbm_upcross_prob
from .monte_carlo import simulate_bootstrap_mc as _simulate_bootstrap_mc
from .monte_carlo import simulate_garch_mc as _simulate_garch_mc
from .monte_carlo import simulate_gbm_mc as _simulate_gbm_mc
from .monte_carlo import simulate_heston_mc as _simulate_heston_mc
from .monte_carlo import simulate_hmm_mc as _simulate_hmm_mc
from .monte_carlo import simulate_jump_diffusion_mc as _simulate_jump_diffusion_mc


def _abs_barrier_side_error(
    *,
    price: float,
    direction: str,
    tp_abs: Optional[float],
    sl_abs: Optional[float],
) -> Optional[str]:
    """Reject user-supplied absolute TP/SL levels on the wrong side of price.

    ``tp_abs``/``sl_abs`` are absolute price levels (not offsets). A mis-sided
    level is almost always a unit mistake (e.g. passing an intended offset like
    ``sl_abs=500``), which the silent inversion nudge would otherwise mask with
    meaningless probabilities. Return an actionable error instead.
    """
    try:
        ref = float(price)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(ref):
        return None
    is_long = direction == "long"
    problems: List[str] = []
    for name, value, must_be_above in (
        ("tp_abs", tp_abs, is_long),
        ("sl_abs", sl_abs, not is_long),
    ):
        if value is None:
            continue
        try:
            level = float(value)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(level):
            continue
        if must_be_above and level <= ref:
            problems.append(f"{name} ({level:g}) must be above the reference price ({ref:g})")
        elif not must_be_above and level >= ref:
            problems.append(f"{name} ({level:g}) must be below the reference price ({ref:g})")
    if not problems:
        return None
    side = "long" if is_long else "short"
    return (
        f"For a {side} position, " + " and ".join(problems)
        + ". tp_abs/sl_abs are absolute price levels, not offsets; use tp_pct/sl_pct, "
        "tp_ticks/sl_ticks, or tp_pips/sl_pips to specify distances from the reference price."
    )


def forecast_barrier_hit_probabilities(  # noqa: C901
    symbol: str,
    timeframe: TimeframeLiteral = "H1",
    horizon: int = 12,
    method: Literal['mc_gbm','mc_gbm_bb','hmm_mc','garch','bootstrap','heston','jump_diffusion','auto'] = 'mc_gbm_bb',
    direction: Literal['long','short'] = 'long',
    same_bar_policy: Literal['sl_first','tp_first','neutral'] = 'sl_first',
    tp_abs: Optional[float] = None,
    sl_abs: Optional[float] = None,
    tp_pct: Optional[float] = None,
    sl_pct: Optional[float] = None,
    tp_ticks: Optional[float] = None,
    sl_ticks: Optional[float] = None,
    tp_pips: Optional[float] = None,
    sl_pips: Optional[float] = None,
    params: Optional[Dict[str, Any]] = None,
    denoise: Optional[DenoiseSpec] = None,
    as_of: Optional[str] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
    entry: Optional[dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Monte Carlo barrier analysis: TP/SL hit probabilities within `horizon` bars.

    Notes:
    - Barriers are provided via absolute prices (tp_abs/sl_abs), percentages
      (tp_pct/sl_pct), ticks (tp_ticks/sl_ticks; broker trade tick/point), or
      pips (tp_pips/sl_pips; conventional FX pip size). ticks is not FX pips.
      Use exactly one unit family per request; mixed units are rejected.
    - In discrete time, TP and SL can be hit in the same bar. Resolution is
      controlled explicitly by `same_bar_policy`.
    - The default GBM Brownian-bridge method accounts for barrier touches
      between simulated bar closes. Other path methods disclose close-only
      hit detection in their output.
    """
    try:
        symbol, symbol_requested = resolve_forecast_symbol(symbol)
        if timeframe not in TIMEFRAME_SECONDS:
            return {"error": f"Invalid timeframe: {timeframe}"}
        try:
            horizon_val = int(horizon)
        except Exception:
            return {"error": f"Invalid horizon: {horizon}. Must be a positive integer."}
        if horizon_val <= 0:
            return {"error": f"Invalid horizon: {horizon_val}. Must be >= 1."}
        direction_norm, direction_error = normalize_trade_direction(direction)
        if direction_error:
            return {"error": direction_error}
        try:
            same_bar_policy_value = normalize_same_bar_policy(same_bar_policy)
        except ValueError as exc:
            return {"error": str(exc)}
        p = _parse_kv_or_json(params)
        bridge = bridge_mode(p)
        method_key = normalize_barrier_method(method)
        if method_key is None:
            return {"error": barrier_method_error(method)}
        parameter_error = unknown_mapping_keys_error(
            p,
            barrier_simulation_param_keys(method_key),
            subject=f"barrier params for method '{method_key}'"
            + (" (volatility settings require mc_gbm or mc_gbm_bb)" if method_key == "auto" else ""),
        )
        if parameter_error is not None:
            return parameter_error
        warnings_out: List[str] = []
        try:
            barrier_values = validate_barrier_unit_family_exclusivity(
                {
                    "tp_abs": tp_abs,
                    "sl_abs": sl_abs,
                    "tp_pct": tp_pct,
                    "sl_pct": sl_pct,
                    "tp_ticks": tp_ticks,
                    "sl_ticks": sl_ticks,
                    "tp_pips": tp_pips,
                    "sl_pips": sl_pips,
                }
            )
        except ValueError as exc:
            return {"error": str(exc)}
        # Fetch enough history for calibration
        windows = calibration_windows(p)
        order = BarrierEntry.model_validate(entry) if entry else None
        expiry = order.expiry_bars if order else 0
        if expiry and windows:
            return {"error": "Window analysis requires an assumed fill; pending paths have different fill samples."}
        need = int(max(2000, horizon_val + 100, *windows))
        history_kwargs: Dict[str, Any] = {"as_of": as_of}
        if not as_of and (start or end):
            history_kwargs.update({"start": start, "end": end})
        df = _fetch_history(symbol, timeframe, need, **history_kwargs)
        if len(df) < 10:
            return {"error": "Insufficient history for simulation"}
        warnings_out.extend(df.attrs.get("warnings") or [])
        freshness_context = _history_freshness_context(
            df,
            timeframe,
            symbol=symbol,
        )
        # Current price baseline
        last_price_close, last_price, last_price_source, price_warning, price_error = _resolve_reference_prices(
            df['close'].astype(float).to_numpy(),
            symbol=symbol,
            direction=direction_norm,
            use_live_price=not bool(as_of or start or end or entry),
            live_price_getter=_get_live_reference_price,
        )
        if as_of or start or end:
            last_price_source = "candle_close"
        if price_error:
            return {"error": price_error}
        if price_warning:
            warnings_out.append(price_warning)
        reference_context: Dict[str, Any] = {}
        if str(last_price_source or "").startswith("live_tick"):
            reference_context = _live_reference_time_context(symbol, timeframe)
        simulation_reference_price = _barrier_exit_quote_reference(
            last_price,
            direction=direction_norm,
            reference_context=reference_context,
        )
        if entry is not None:
            last_price, simulation_reference_price = assumed_quotes(entry, direction_norm)
            last_price_source = "pending_entry" if expiry else "hypothetical_entry"
        tick_size = _get_tick_size(symbol)
        pip_size = (
            _get_pip_size(symbol)
            if barrier_values.get("tp_pips") is not None
            or barrier_values.get("sl_pips") is not None
            else None
        )

        abs_side_error = _abs_barrier_side_error(
            price=last_price, direction=direction_norm, tp_abs=tp_abs, sl_abs=sl_abs
        )
        if abs_side_error:
            return {"error": abs_side_error}

        # Compute absolute TP/SL prices with explicit trade direction
        dir_long = direction_norm == 'long'
        tp_price, sl_price = _resolve_barrier_prices(
            price=last_price,
            direction=direction_norm,
            tp_abs=tp_abs,
            sl_abs=sl_abs,
            tp_pct=barrier_values.get("tp_pct"),
            sl_pct=barrier_values.get("sl_pct"),
            tp_ticks=barrier_values.get("tp_ticks"),
            sl_ticks=barrier_values.get("sl_ticks"),
            tick_size=tick_size,
            tp_pips=barrier_values.get("tp_pips"),
            sl_pips=barrier_values.get("sl_pips"),
            pip_size=pip_size,
        )

        if tp_price is None or sl_price is None:
            return {
                "error": unresolved_barrier_price_error(
                    tp_abs=tp_abs,
                    sl_abs=sl_abs,
                    tp_pct=barrier_values.get("tp_pct"),
                    sl_pct=barrier_values.get("sl_pct"),
                    tp_ticks=barrier_values.get("tp_ticks"),
                    sl_ticks=barrier_values.get("sl_ticks"),
                    tick_size=tick_size,
                    tp_pips=barrier_values.get("tp_pips"),
                    sl_pips=barrier_values.get("sl_pips"),
                    pip_size=pip_size,
                )
            }
        if not _barrier_prices_are_valid(
            price=last_price,
            direction=direction_norm,
            tp_price=tp_price,
            sl_price=sl_price,
        ):
            return {"error": "Resolved TP/SL barriers are invalid for the current price."}
        if not barrier_anchor_is_unbreached(
            anchor_price=simulation_reference_price,
            dir_long=direction_norm == "long",
            tp_price=tp_price,
            sl_price=sl_price,
        ):
            return barrier_anchor_breach_error(
                anchor_price=simulation_reference_price,
                dir_long=direction_norm == "long",
                tp_price=tp_price,
                sl_price=sl_price,
                quote_side="bid" if direction_norm == "long" else "ask",
            )

        # Build input series (denoise optional)
        base_col = 'close'
        if denoise:
            try:
                normalized = _denoise_api.normalize_denoise_spec(denoise, default_when='pre_ti') or denoise
                added = _denoise_api.apply_denoise(df, normalized)
                base_col = _denoise_api.effective_denoise_base_col(
                    df,
                    normalized if isinstance(normalized, dict) else denoise,
                    base_col='close',
                    added_columns=added,
                )
            except Exception as ex:
                warnings_out.append(f"Denoise request failed; using raw close prices instead: {ex}")
        prices = df[base_col].astype(float).to_numpy()

        # Simulate paths
        raw_sims = p.get('n_sims', p.get('sims', None))
        if raw_sims is None:
            sims = 10_000
        else:
            try:
                sims = int(raw_sims)
            except Exception:
                return {"error": f"Invalid n_sims: {raw_sims}. Must be >= 1."}
        if sims <= 0:
            return {"error": f"Invalid n_sims: {sims}. Must be >= 1."}
        method_requested = method_key
        auto_reason = None
        selection = None
        if method_key == 'auto':
            if p.get("selection_mode") == "walk_forward" and (expiry or denoise):
                return {"error": "Walk-forward selection requires unfiltered history and immediate entry."}
            method_key, auto_reason, selection = select_auto(
                df, params=p, symbol=symbol, timeframe=timeframe, direction=direction_norm, horizon=horizon_val,
                same_bar_policy=same_bar_policy_value, barrier={
                    "unit": "pct", "take_profit": 100 * abs(tp_price / simulation_reference_price - 1),
                    "stop_loss": 100 * abs(sl_price / simulation_reference_price - 1),
                },
            )
        calibration_frame = df
        stability_prices = prices
        if selection and selection.get("selected"):
            prices = prices[-selection["lookback"]:]
            calibration_frame = df.iloc[-len(prices):]
            freshness_context["history_bars_used"] = len(prices)
        bb_enabled = method_key == 'mc_gbm_bb'
        if not bb_enabled and same_bar_policy_value != "sl_first":
            return {
                "success": False,
                "error": (
                    f"same_bar_policy={same_bar_policy_value} has no effect for "
                    f"close-only method '{method_key}'. Use method=mc_gbm_bb for "
                    "intra-bar dual-barrier resolution, or omit same_bar_policy."
                ),
                "error_code": "same_bar_policy_not_applicable",
                "method": method_key,
                "same_bar_policy": same_bar_policy_value,
                "same_bar_policy_applied": False,
                "same_bar_policy_reason": "close_only_path",
                "remediation": (
                    "Retry with --method mc_gbm_bb, or omit --same-bar-policy."
                ),
            }
        seed_raw = p.get('seed')
        seed_provided = seed_raw is not None
        # Live reference prices change the barrier geometry, not the stochastic
        # path generator. Keep common random draws across tick-only changes so
        # nearby barrier results are directly comparable.
        request_seed_base = (
            normalize_barrier_seed(seed_raw)
            if seed_provided
            else _stable_barrier_seed(
                "forecast_barrier_prob",
                symbol,
                timeframe,
                horizon_val,
                method_key,
                direction_norm,
                int(sims),
                int(len(prices)),
                float(prices[-1]),
                {k: v for k, v in p.items() if k != "seed"},
            )
        )
        
        try:
            heston_bars_per_year = None
            if method_key == "heston":
                heston_bars_per_year, _ = _annualization_context(
                    timeframe,
                    symbol,
                    observed_times=df.get("time"),
                    observed_timeframe=timeframe,
                )
            calibration = path_inputs(
                method_key, p, prices, symbol, timeframe, calibration_frame.get("time"),
                horizon=horizon_val + expiry,
            )
            simulations = run_barrier_method_simulations(
                method_key,
                prices,
                path_inputs=calibration,
                horizon=horizon_val + expiry,
                antithetic=False if expiry else None,
                n_sims=int(sims),
                seed=normalize_barrier_seed(request_seed_base),
                params=p,
                heston_bars_per_year=heston_bars_per_year,
                simulate_gbm=_simulate_gbm_mc,
                simulate_hmm=_simulate_hmm_mc,
                simulate_garch=_simulate_garch_mc,
                simulate_bootstrap=_simulate_bootstrap_mc,
                simulate_heston=_simulate_heston_mc,
                simulate_jump_diffusion=_simulate_jump_diffusion_mc,
            )
            if not simulations:
                return {"error": f"Unsupported method: {method}. Use 'mc_gbm', 'mc_gbm_bb', 'hmm_mc', 'garch', 'bootstrap', 'heston', 'jump_diffusion', or 'auto'"}
            sim = simulations[0]
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as e:
            return {
                "error": f"Simulation failed ({method_key}): {e}",
                "error_type": "simulation_failure",
            }

        price_paths = np.asarray(sim['price_paths'], dtype=float)
        if expiry:
            price_paths, pending = pending_paths(
                price_paths, order, bid=last_price_close, calibration_anchor=prices[-1], horizon=horizon_val,
            )
            if not len(price_paths):
                return with_quality({
                    "success": True, "status": "no_fills", "entry": entry, "n_sims": 0,
                    "symbol": symbol, "timeframe": timeframe, "horizon": horizon_val, "method": method_key,
                    "history_bars_used": len(prices), "direction": direction_norm,
                    "last_price": last_price, "last_price_source": last_price_source,
                    "tp_price": tp_price, "sl_price": sl_price, **entry_report(pending, None),
                })
        (
            price_paths,
            bb_enabled,
            bb_sigma,
            bb_log_paths,
            bb_uniform_tp,
            bb_uniform_sl,
        ) = _prepare_brownian_bridge_draws(
            price_paths,
            calibration_prices=prices,
            last_price_close=last_price_close,
            reference_price=simulation_reference_price,
            bb_enabled=bb_enabled,
            seed_base=request_seed_base,
            simulation_sigma=calibration.get("sigma"),
        )
        S, H = price_paths.shape
        
        tp_bridge = None
        sl_bridge = None
        joint = bb_enabled and uses_joint(bridge, tp_price, sl_price, bb_sigma)
        if bb_enabled and not joint and bb_log_paths is not None and bb_uniform_tp is not None and bb_uniform_sl is not None:
            tp_dir = "up" if dir_long else "down"
            sl_dir = "down" if dir_long else "up"
            tp_bridge = _brownian_bridge_hits(bb_log_paths, float(np.log(tp_price)), bb_sigma, direction=tp_dir, uniform=bb_uniform_tp)
            sl_bridge = _brownian_bridge_hits(bb_log_paths, float(np.log(sl_price)), bb_sigma, direction=sl_dir, uniform=bb_uniform_sl)

        if joint:
            outcomes = classify_hit_masks(*joint_hits(bb_log_paths, tp_price, sl_price, bb_sigma, bb_uniform_tp))
        else:
            outcomes = evaluate_barrier_path_outcomes(
                price_paths,
                tp_trigger=tp_price,
                sl_trigger=sl_price,
                direction="long" if dir_long else "short",
                extra_tp_hits=tp_bridge,
                extra_sl_hits=sl_bridge,
            )
        idx_tp_val = outcomes.first_tp
        idx_sl_val = outcomes.first_sl
        any_tp = outcomes.wins if joint else idx_tp_val < outcomes.horizon
        any_sl = outcomes.losses if joint else idx_sl_val < outcomes.horizon

        tp_first = np.sum(outcomes.wins)
        sl_first = np.sum(outcomes.losses)
        both_tie = np.sum(outcomes.ties)
        no_hit = np.sum(outcomes.unresolved)

        # Collect hit times (1-based) for stats
        # TP stats include strict wins and ties
        t_hit_tp = (idx_tp_val[outcomes.wins | outcomes.ties] + 1).tolist()
        t_hit_sl = (idx_sl_val[outcomes.losses | outcomes.ties] + 1).tolist()

        # Cumulative hit curves (hit at or before t)
        def _compute_cum_curve(indices, valid_mask, length):
            valid_indices = indices[valid_mask]
            if valid_indices.size == 0:
                return np.zeros(length, dtype=float)
            # bincount counts occurrences of each index
            counts = np.bincount(valid_indices, minlength=length)
            if counts.size > length:
                counts = counts[:length]
            return np.cumsum(counts).astype(float)

        tp_any_by_t = _compute_cum_curve(idx_tp_val, any_tp, H)
        sl_any_by_t = _compute_cum_curve(idx_sl_val, any_sl, H)

        S_f = float(S)
        resolved_probabilities = resolve_same_bar_probabilities(
            tp_strict=tp_first / S_f,
            sl_strict=sl_first / S_f,
            same_bar=both_tie / S_f,
            no_hit=no_hit / S_f,
            policy=same_bar_policy_value,
        )
        prob_tp_first = resolved_probabilities["prob_tp_first"]
        prob_sl_first = resolved_probabilities["prob_sl_first"]
        prob_same_bar = resolved_probabilities["prob_same_bar"]
        prob_no_hit = resolved_probabilities["prob_no_hit"]
        tp_any_curve = (tp_any_by_t / S_f).tolist()
        sl_any_curve = (sl_any_by_t / S_f).tolist()
        # Antithetic paths are pairwise dependent, so p*(1-p)/n misstates the
        # sampling error: too narrow for prob_no_hit, too wide for the monotone
        # first-hit probabilities. Size each interval by its own design effect.
        antithetic_group = sim.get("antithetic_group") if isinstance(sim, dict) else None
        tp_indicator = np.zeros(S, dtype=float)
        tp_indicator[outcomes.wins] = 1.0
        sl_indicator = np.zeros(S, dtype=float)
        sl_indicator[outcomes.losses] = 1.0
        if same_bar_policy_value == "tp_first":
            tp_indicator[outcomes.ties] = 1.0
        elif same_bar_policy_value == "sl_first":
            sl_indicator[outcomes.ties] = 1.0
        n_eff_tp = _effective_sample_size(tp_indicator, antithetic_group)
        n_eff_sl = _effective_sample_size(sl_indicator, antithetic_group)
        n_eff_tie = _effective_sample_size(
            outcomes.ties.astype(float), antithetic_group
        )
        n_eff_no_hit = _effective_sample_size(
            outcomes.unresolved.astype(float), antithetic_group
        )
        tp_lo, tp_hi = _binomial_wilson_95(prob_tp_first, n_eff_tp)
        sl_lo, sl_hi = _binomial_wilson_95(prob_sl_first, n_eff_sl)
        tie_lo, tie_hi = _binomial_wilson_95(prob_same_bar, n_eff_tie)
        no_hit_lo, no_hit_hi = _binomial_wilson_95(prob_no_hit, n_eff_no_hit)

        def _stats(arr: list[int]) -> Dict[str, float]:
            if not arr:
                return {"mean": float('nan'), "median": float('nan')}
            a = np.asarray(arr, dtype=float)
            return {"mean": float(a.mean()), "median": float(np.median(a))}

        tp_stats = _stats(t_hit_tp)
        sl_stats = _stats(t_hit_sl)
        # Directional interpretation:
        # - For long: TP is above last_price, SL is below; prob_tp_first is long win probability.
        # - For short: TP is below last_price, SL is above; prob_tp_first is short win probability.
        probability_edge = float(prob_tp_first - prob_sl_first)
        price_precision = _symbol_price_precision(symbol)
        out = {
            "success": True,
            "symbol": symbol,
            **({"symbol_requested": symbol_requested} if symbol_requested else {}),
            "timeframe": timeframe,
            "method": method_key,
            "intra_bar_hit_detection": (
                "brownian_bridge" if bb_enabled else "simulated_bar_close"
            ),
            "horizon": horizon_val,
            "direction": direction_norm,
            "same_bar_policy": same_bar_policy_value,
            "same_bar_policy_applied": bool(bb_enabled and not joint),
            "last_price": last_price,
            "last_price_close": float(last_price_close),
            "last_price_source": last_price_source,
            "simulation_reference_price": simulation_reference_price,
            "simulation_quote_side": "bid" if dir_long else "ask",
            "tp_price": float(tp_price),
            "sl_price": float(sl_price),
            "n_sims": int(S),
            "seed": int(request_seed_base),
            "seed_source": "params" if seed_provided else "derived_from_request",
            **resolved_probabilities,
            "prob_tp_first_se": _binomial_se(prob_tp_first, n_eff_tp),
            "prob_sl_first_se": _binomial_se(prob_sl_first, n_eff_sl),
            "prob_same_bar_se": _binomial_se(prob_same_bar, n_eff_tie),
            "prob_no_hit_se": _binomial_se(prob_no_hit, n_eff_no_hit),
            "prob_tp_first_ci95": {"low": float(tp_lo), "high": float(tp_hi)},
            "prob_sl_first_ci95": {"low": float(sl_lo), "high": float(sl_hi)},
            "prob_same_bar_ci95": {"low": float(tie_lo), "high": float(tie_hi)},
            "prob_no_hit_ci95": {"low": float(no_hit_lo), "high": float(no_hit_hi)},
            "probability_ci_basis": (
                "wilson_design_effect_adjusted"
                if antithetic_group is not None
                else "wilson_independent_paths"
            ),
            "probability_effective_sample_size": {
                "prob_tp_first": float(n_eff_tp),
                "prob_sl_first": float(n_eff_sl),
                "prob_same_bar": float(n_eff_tie),
                "prob_no_hit": float(n_eff_no_hit),
            },
            "probability_edge": probability_edge,
            "tp_hit_prob_by_t": [float(v) for v in tp_any_curve],
            "sl_hit_prob_by_t": [float(v) for v in sl_any_curve],
            "time_to_tp_bars": tp_stats,
            "time_to_sl_bars": sl_stats,
        }
        _apply_barrier_freshness_contract(
            out,
            history_context=freshness_context,
            reference_context=reference_context,
            last_price_source=last_price_source,
        )
        out["conditioning_note"] = (
            "Probabilities use closed bars through "
            f"{out.get('data_as_of')}; barriers are measured from "
            f"{out.get('last_price_source')}."
        )
        for warning_text in out.get("warnings") or []:
            if warning_text not in warnings_out:
                warnings_out.append(str(warning_text))
        if price_precision is not None:
            out["price_precision"] = int(price_precision)
        if selection:
            out["model_selection"] = selection
        if method_requested != method_key:
            out["method_requested"] = method_requested
            out["method_used"] = method_key
            if auto_reason:
                out["auto_reason"] = auto_reason
        if bb_enabled:
            out["bridge_correction"] = True
            out["bridge_mode"] = bridge
            out["bridge_dual_barrier_model"] = "joint_first_exit" if joint else BROWNIAN_BRIDGE_DUAL_BARRIER_MODEL
            out["bridge_joint_first_passage"] = joint
            if joint:
                out["same_bar_policy_reason"] = "continuous_first_exit"
                out["hit_curve_basis"] = "first_exit"
            else:
                warnings_out.append(BROWNIAN_BRIDGE_DUAL_BARRIER_WARNING)
        else:
            out["same_bar_policy_reason"] = "close_only_path"
            warnings_out.append(
                "Barrier hits are evaluated at simulated bar closes; transient "
                "intra-bar touches may be undercounted."
            )
            if method_key in {"jump_diffusion", "bootstrap"}:
                warnings_out.append(
                    "Close-only jump or bootstrap paths can gap through the nearer "
                    "barrier and score the far barrier as first; treat first-hit "
                    "order as discrete-close, not continuous first-passage."
                )
        if 'model_summary' in sim:
            out['model_summary'] = str(sim['model_summary'])
        if calibration:
            out["calibration"] = {"per_bar": calibration, "returns": len(prices) - 1}
        if method_key in {"mc_gbm", "mc_gbm_bb"} and "mu" in sim and "sigma" in sim:
            out["analytic_reference"] = reference_check(
                out, simulation_reference_price, float(sim["mu"]), float(sim["sigma"]), horizon_val,
            )
        if entry is not None:
            out["entry"] = entry
            out["analysis_mode"] = "conditional_on_assumed_fill"
            if expiry:
                out.update(entry_report(pending, out))
                out["conditioning_note"] = "Exit odds use filled paths only. Entry is checked at bar closes; holding starts next bar."
        if windows:
            out["stability"] = window_stability(
                stability_prices, times=df.get("time"), params=p, method=method_key, symbol=symbol,
                timeframe=timeframe, anchor=simulation_reference_price, tp=tp_price, sl=sl_price,
                horizon=horizon_val, seed=request_seed_base, n_sims=sims, same_bar_policy=same_bar_policy_value,
            )
        # Expose simulation model metadata (e.g. HMM fitted vs requested states)
        _meta_keys = ('fitted_n_states', 'requested_n_states', 'model_type')
        sim_meta = {k: sim[k] for k in _meta_keys if k in sim}
        if 'mu' in sim:
            import numpy as _np
            sim_meta['mu'] = [float(v) for v in _np.asarray(sim['mu']).ravel()]
        if 'sigma' in sim:
            import numpy as _np
            sim_meta['sigma'] = [float(v) for v in _np.asarray(sim['sigma']).ravel()]
        sim_params = sim.get("params") if isinstance(sim, dict) else None
        if isinstance(sim_params, dict):
            for key in ("param_time_unit", "bars_per_year", "sigma_total", "diffusion_sigma"):
                if key in sim_params:
                    sim_meta[key] = sim_params[key]
        if sim_meta:
            out['sim_meta'] = sim_meta
            requested_states = sim_meta.get("requested_n_states")
            fitted_states = sim_meta.get("fitted_n_states")
            if (
                isinstance(requested_states, (int, float))
                and isinstance(fitted_states, (int, float))
                and int(fitted_states) < int(requested_states)
            ):
                warnings_out.append(
                    "HMM state collapse: requested "
                    f"{int(requested_states)} states but fitted {int(fitted_states)}; "
                    "probabilities use the reduced-state model."
                )
        if warnings_out:
            out["warnings"] = warnings_out
             
        return with_quality(out)
    except (KeyError, AttributeError, IndexError):
        raise
    except Exception as e:
        return {
            "error": f"Error computing barrier probabilities: {str(e)}",
        }

def forecast_barrier_closed_form(  # noqa: C901
    symbol: str,
    timeframe: TimeframeLiteral = "H1",
    horizon: int = 12,
    direction: Literal['long','short'] = 'long',
    barrier: float = 0.0,
    mu: Optional[float] = None,
    sigma: Optional[float] = None,
    denoise: Optional[DenoiseSpec] = None,
    as_of: Optional[str] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> Dict[str, Any]:
    """Closed-form single-barrier hit probability for GBM within horizon.

    ``direction`` is the trade direction (long/short). Barrier side is inferred
    from ``barrier`` versus the reference price: above the spot is an upper
    barrier, below the spot is a lower barrier.
    """
    try:
        symbol, symbol_requested = resolve_forecast_symbol(symbol)
        direction_norm, direction_error = normalize_trade_direction(direction)
        if direction_error:
            return {"error": direction_error}
        need = int(max(2000, horizon + 100))
        history_kwargs: Dict[str, Any] = {"as_of": as_of}
        if not as_of and (start or end):
            history_kwargs.update({"start": start, "end": end})
        df = _fetch_history(symbol, timeframe, need, **history_kwargs)
        if len(df) < 10:
            return {"error": "Insufficient history"}
        freshness_context = _history_freshness_context(
            df,
            timeframe,
            symbol=symbol,
        )
        raw_closes = df['close'].astype(float).to_numpy(copy=True)
        base_col = 'close'
        denoise_applied = False
        denoise_error: Optional[str] = None
        if denoise:
            try:
                normalized = _denoise_api.normalize_denoise_spec(denoise, default_when='pre_ti') or denoise
                added = _denoise_api.apply_denoise(df, normalized)
                base_col = _denoise_api.effective_denoise_base_col(
                    df,
                    normalized if isinstance(normalized, dict) else denoise,
                    base_col='close',
                    added_columns=added,
                )
                last_application = df.attrs.get("denoise_last_application")
                overwritten = (
                    list(last_application.get("overwrote_columns") or [])
                    if isinstance(last_application, dict)
                    else []
                )
                denoise_applied = bool(added or overwritten)
            except Exception as exc:
                denoise_error = str(exc)
        prices = np.asarray(df[base_col].astype(float).to_numpy(), dtype=float)
        usable = np.isfinite(prices)
        prices = prices[usable]
        if prices.size < 5:
            return {"error": "Insufficient prices"}
        (
            last_price_close,
            s0,
            last_price_source,
            price_warning,
            price_error,
        ) = _resolve_reference_prices(
            raw_closes,  # filters inform the estimates, not where price is now
            symbol=symbol,
            direction=direction_norm,
            use_live_price=not bool(as_of or start or end),
            live_price_getter=_get_live_reference_price,
        )
        if price_error:
            return {"error": price_error}
        if as_of or start or end:
            last_price_source = "candle_close"
        if barrier <= 0:
            return {"error": "Provide a positive barrier price"}
        tf_secs = TIMEFRAME_SECONDS.get(timeframe, 0)
        if not tf_secs:
            return {"error": unsupported_timeframe_seconds_error(timeframe)}
        bars_per_year_value, annualization_basis = _annualization_context(
            timeframe,
            symbol,
            observed_times=df.get("time"),
            observed_timeframe=timeframe,
        )
        if not np.isfinite(bars_per_year_value) or bars_per_year_value <= 0:
            return {"error": unsupported_timeframe_seconds_error(timeframe)}
        T = float(int(horizon)) / float(bars_per_year_value)
        if mu is None or sigma is None:
            if prices.size < 6:
                return {"error": "Insufficient returns for calibration"}
            estimated = path_inputs(
                "mc_gbm", {}, prices, symbol, timeframe,
                df["time"].to_numpy()[usable] if "time" in df else None, horizon=int(horizon),
            )
            if sigma is None:
                sigma = estimated["sigma"] * float(bars_per_year_value) ** 0.5
            if mu is None:
                mu = estimated["price_drift"] * float(bars_per_year_value) - 0.5 * float(sigma) ** 2
        log_drift = float(mu)
        sigma_val = float(sigma)
        if sigma_val <= 0:
            return {"error": "Sigma must be positive"}
        sigma_sq = sigma_val * sigma_val
        gbm_drift = log_drift + 0.5 * sigma_sq
        barrier_level = float(barrier)
        if barrier_level > s0:
            barrier_side = "upper"
        elif barrier_level < s0:
            barrier_side = "lower"
        else:
            barrier_side = "at_spot"
        if barrier_side == "lower":
            s0_inv = 1.0 / s0
            b_inv = 1.0 / barrier_level
            inv_drift = sigma_sq - gbm_drift
            prob = _gbm_upcross_prob(s0_inv, b_inv, float(inv_drift), sigma_val, float(T))
        elif barrier_side == "upper":
            prob = _gbm_upcross_prob(s0, barrier_level, float(gbm_drift), sigma_val, float(T))
        else:
            prob = 1.0
        already_hit = barrier_side == "at_spot"
        price_precision = _symbol_price_precision(symbol)
        result = {
            "success": True,
            "symbol": symbol,
            **({"symbol_requested": symbol_requested} if symbol_requested else {}),
            "timeframe": timeframe,
            "horizon": int(horizon),
            "method": "closed_form",
            "direction": direction_norm,
            "barrier_side": barrier_side,
            "last_price": s0,
            "last_price_close": float(last_price_close),
            "last_price_source": last_price_source,
            "barrier": float(barrier),
            "mu_annual": float(gbm_drift),
            "log_drift_annual": float(log_drift),
            "sigma_annual": sigma_val,
            "bars_per_year": float(bars_per_year_value),
            "annualization_basis": annualization_basis,
            "override_units": "annual_decimal_return_fraction",
            "prob_hit": float(prob),
            "analysis_mode": (
                "historical_research"
                if as_of or start or end
                else "live_reference"
                if str(last_price_source or "").startswith("live_tick")
                else "research_close_fallback"
            ),
        }
        result.update(freshness_context)
        history_warnings = [*(df.attrs.get("warnings") or []), *([price_warning] if price_warning else [])]
        if history_warnings:
            result["warnings"] = history_warnings
        reference_context: Dict[str, Any] = {}
        if str(last_price_source or "").startswith("live_tick"):
            reference_context = _live_reference_time_context(symbol, timeframe)
        _apply_barrier_freshness_contract(
            result,
            history_context=freshness_context,
            reference_context=reference_context,
            last_price_source=last_price_source,
        )
        result["conditioning_note"] = (
            "Drift and volatility use closed bars through "
            f"{result.get('data_as_of')}; barrier distance starts from "
            f"{result.get('last_price_source')}."
        )
        if denoise:
            result["denoise_applied"] = denoise_applied
            result["denoise_status"] = (
                "applied"
                if denoise_applied
                else "failed"
                if denoise_error is not None
                else "skipped"
            )
            if denoise_error is not None:
                result["denoise_error"] = denoise_error
                denoise_warning = (
                    "Denoise request failed; using raw close prices instead: "
                    f"{denoise_error}"
                )
                existing_warnings = list(result.get("warnings") or [])
                if denoise_warning not in existing_warnings:
                    existing_warnings.append(denoise_warning)
                result["warnings"] = existing_warnings
        if (
            not str(last_price_source or "").startswith("live_tick")
            and freshness_context.get("last_observation_close_time")
        ):
            result["reference_price_time"] = freshness_context.get(
                "last_observation_close_time"
            )
            result["reference_price_time_epoch"] = freshness_context.get(
                "last_observation_close_epoch"
            )
        if price_precision is not None:
            result["price_precision"] = int(price_precision)
        if already_hit:
            result["already_hit"] = True
        return with_quality(result)
    except (KeyError, AttributeError, IndexError):
        raise
    except Exception as e:
        return {
            "error": f"Error computing closed-form barrier probability: {str(e)}",
        }

