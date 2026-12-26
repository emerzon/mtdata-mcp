"""Search for TP/SL distances: score many pairs with one model, rank them and judge the best."""

import math
import warnings as python_warnings
from dataclasses import dataclass
from importlib.util import find_spec
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..shared.constants import TIMEFRAME_SECONDS
from ..shared.schema import TimeframeLiteral
from ..shared.validators import unknown_mapping_keys_error
from ..utils.barriers import normalize_trade_direction, observed_exit
from ..utils.utils import parse_kv_or_json as _parse_kv_or_json
from .barrier_calibration import BarHistory, bars_to_load
from .barrier_constants import (
    AUTO_BARRIER_CANDIDATES,
    BARRIER_METHOD_SIM_PARAM_KEYS,
    DEFAULT_ENSEMBLE_METHODS,
    barrier_simulation_param_keys,
)
from .barrier_entries import BarrierEntry, entry_report
from .barrier_grid import Geometry, candidate_pairs
from .barrier_model import BarrierModel, learn
from .barrier_outcomes import combine_outcomes
from .barrier_robustness import (
    add_neighborhood_score,
    add_scenario_scores,
    boundary_check,
)
from .barrier_selection import (
    bars_to_compare,
    compare_models,
    fallback_warning,
    performance_weights,
    select_auto,
)
from .barrier_settings import (
    ENSEMBLE_SETTINGS,
    OBJECTIVES,
    RESOLVED_OBJECTIVES,
    ROBUST_OBJECTIVES,
    SETTING_NAMES,
    SearchSettings,
    search_settings,
)
from .barrier_stability import calibration_windows, window_stability
from .barrier_verdict import Verdict, judge, trend_answer
from .barriers_shared import (
    SAME_BAR_NOTE,
    Market,
    barrier_method_error,
    calculation_answer,
    load_market,
    normalize_barrier_method,
    refusal,
    request_seed,
)

# Ranks an undefined metric last. Optuna needs finite scores.
_WORST = 1e18
_LEVELS = ["tp", "sl", "rr", "tp_price", "sl_price"]
# Columns in the unit of the distances instead of fractions of the price.
_IN_UNITS = ["ev", "ev_from_timeouts", "ev_per_bar", "ev_cond", "ev_se"]
_SHOWN = ["ev", "prob_tp_first", "prob_sl_first", "prob_no_hit"]


def _only(row: pd.Series) -> pd.DataFrame:
    """A table with this pair alone, ready to be scored again."""
    return pd.DataFrame([row[_LEVELS]]).astype(float)


@dataclass(frozen=True)
class _Search:
    """What stays the same while pairs are scored."""

    geometry: Geometry
    settings: SearchSettings
    method_params: Dict[str, Any]
    objective: str
    horizon: int
    seed: int
    order: Optional[BarrierEntry]

    @property
    def cost(self) -> float:
        """All costs of a round trip in the unit of the distances."""
        return self.geometry.costs.total * self.geometry.units_per_pct

    def learn(
        self, method: str, history: BarHistory, *, n_sims: Optional[int] = None, seed_offset: int = 0, n_seeds: int = 1,
    ) -> BarrierModel:
        accepted = BARRIER_METHOD_SIM_PARAM_KEYS[method]
        return learn(
            method, {name: value for name, value in self.method_params.items() if name in accepted},
            history, self.horizon, n_sims=n_sims or self.settings.n_sims, seed=self.seed + seed_offset,
            n_seeds=n_seeds, order=self.order, gap_aware_stops=self.settings.gap_aware_stops,
        )

    def score(
        self, models: Sequence[BarrierModel], table: pd.DataFrame, weights: Optional[Sequence[float]] = None,
    ) -> pd.DataFrame:
        """Add the results of every pair, combined over the members of an ensemble."""
        trade = self.geometry.costs.trade
        outcomes = [model.score(table["tp_price"], table["sl_price"], **trade) for model in models]
        outcome = outcomes[0] if len(outcomes) == 1 else combine_outcomes(outcomes, weights)
        scored = table.reset_index(drop=True).assign(
            **outcome.metrics(), ev_se=outcome.ev_error, prob_se=outcome.prob_error, exposure=outcome.exposure,
        )
        scored[_IN_UNITS] *= 100 * self.geometry.units_per_pct
        return scored

    def with_scenarios(self, scored: pd.DataFrame, model: BarrierModel, history: BarHistory) -> pd.DataFrame:
        """Scores of the robust objectives: the same pairs under other assumptions."""
        windows = calibration_windows(self.method_params) or [max(10, len(history.model_closes) // 2)]
        if max(windows) > len(history.closes):
            raise ValueError(f"Robust scoring needs {max(windows)} calibration bars.")
        changed = {"zero_drift": model.with_trend(0.0), "high_volatility": model.with_volatility(1.25)}
        for i, bars in enumerate(windows):
            changed[f"window_{bars}"] = self.learn(model.method, history.last(bars), seed_offset=31 + i)
        scenarios = {"base": scored["ev"], "double_cost": scored["ev"] - self.cost}
        scenarios |= {name: self.score([other], scored[_LEVELS])["ev"] for name, other in changed.items()}
        return add_scenario_scores(scored, pd.DataFrame(scenarios), penalty=self.settings.robust_penalty)

    def limits(self) -> Dict[str, Tuple[str, bool, float]]:
        """Limits in force as column, whether values must not be lower, and value."""
        given = self.settings
        # Trades that reach no level must not decide an objective that ignores them.
        resolve = given.min_prob_resolve
        if resolve is None:
            resolve = RESOLVED_OBJECTIVES.get(self.objective)
        every = {
            "rr_min": ("rr", True, given.rr_min), "rr_max": ("rr", False, given.rr_max),
            "min_prob_win": ("prob_tp_first", True, given.min_prob_win),
            "max_prob_no_hit": ("prob_no_hit", False, given.max_prob_no_hit),
            "min_prob_resolve": ("prob_resolve", True, resolve),
            "max_median_time": ("t_hit_resolve_median", False, given.max_median_time),
            "min_ev": ("ev", True, given.min_ev), "min_edge": ("edge_vs_breakeven", True, given.min_edge),
            "min_kelly": ("kelly", True, given.min_kelly),
        }
        return {name: limit for name, limit in every.items() if limit[2] is not None}

    def ranked(self, scored: pd.DataFrame) -> pd.DataFrame:
        """Pairs within the limits, best first. Equal ones follow the order of the grid."""
        if not len(scored):
            return scored
        if self.objective == "stability_adjusted_ev":
            scored = add_neighborhood_score(scored, penalty=self.settings.robust_penalty)
        keep = np.ones(len(scored), dtype=bool)
        for column, lowest, limit in self.limits().values():
            # Rounding to ticks can move a requested ratio slightly past an inclusive limit.
            slack = 0.01 * limit if column == "rr" else 1e-12
            keep &= scored[column] >= limit - slack if lowest else scored[column] <= limit + slack
        value = -scored["prob_sl_first"] if self.objective == "min_loss_prob" else scored[self.objective]
        return scored.assign(rank_value=value)[keep].sort_values(
            ["rank_value", "tp", "sl"], ascending=[False, True, True], ignore_index=True,
        )

    def loss_without_trend(
        self, models: Sequence[BarrierModel], row: pd.Series, weights: Optional[Sequence[float]] = None,
    ) -> float:
        """What a pair loses if the price has no trend: its costs, and more if stops fill beyond their level."""
        if not self.settings.gap_aware_stops:
            return self.cost
        return -float(self.score([model.with_trend(0.0) for model in models], _only(row), weights)["ev"].iloc[0])

    def verdict(self, row: pd.Series, model: BarrierModel, loss: Optional[float] = None) -> Verdict:
        if self.objective in ROBUST_OBJECTIVES and row["ev"] > 0 >= row[self.objective]:
            return Verdict(False, "avoid", (
                f"Its {self.objective} is {row[self.objective]:.2g}, so the gain does not survive the stressed cases."
            ))
        return judge(
            ev=row["ev"], ev_error=row["ev_se"], cost=self.cost if loss is None else loss, prob_tp=row["prob_tp_first"],
            prob_open=row["prob_no_hit"], trend_basis=model.inputs.trend_basis, t_value=model.past_trend.t_value,
            unit=self.geometry.mode, missing_costs=self.geometry.costs.missing, assumed_costs=self.geometry.costs.assumed,
        )

    def choice(self, ranked: pd.DataFrame, model: BarrierModel) -> Tuple[int, List[int]]:
        """Row of the best pair that deserves a look, or else of the least bad one, and all rows that deserve one."""
        viable = [i for i, (_, row) in enumerate(ranked.iterrows()) if self.verdict(row, model).viable]
        return viable[0] if viable else 0, viable


def _row(row: pd.Series) -> Dict[str, Any]:
    """One pair as an answer, without internal columns."""
    hidden = {"exposure", "rank_value"} | (set() if row["ev_se"] else {"ev_se", "prob_se"})
    return {name: value for name, value in row.to_dict().items() if name not in hidden}


def _refined(search: _Search, best: pd.Series, pairs: List[Tuple[float, float]]) -> pd.DataFrame:
    """Finer steps around the best pair, within the range that was searched."""
    settings = search.settings
    radius = settings.refine_radius

    def around(value: float, low: float, high: float) -> np.ndarray:
        return np.linspace(max(low, value * (1 - radius)), min(high, value * (1 + radius)), settings.refine_steps)

    low, high = np.min(pairs, axis=0), np.max(pairs, axis=0)
    stops = around(best["sl"], low[1], high[1])
    if settings.style == "ratio":
        ratios = around(best["rr"], settings.ratio_min, settings.ratio_max)
        return search.geometry.table((stop * ratio, stop) for stop in stops for ratio in ratios)
    return search.geometry.table((target, stop) for target in around(best["tp"], low[0], high[0]) for stop in stops)


def _optuna_search(
    search: _Search, score: Callable[[pd.DataFrame], pd.DataFrame], pairs: List[Tuple[float, float]],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Let Optuna choose distances within the range of the grid. Returns the pairs tried and a report."""
    import optuna

    settings, seed = search.settings, search.seed
    low, high = np.min(pairs, axis=0), np.max(pairs, axis=0)
    pareto = settings.optuna_pareto
    goals = settings.optuna_pareto_objectives or {
        "ev": "maximize", "prob_sl_first": "minimize", "t_hit_resolve_median": "minimize",
    }
    goals = {"prob_sl_first" if name == "prob_loss" else name: aim for name, aim in goals.items()}
    goals = goals if pareto else {"rank_value": "maximize"}
    tried: Dict[int, pd.DataFrame] = {}

    def goal_value(ranked: pd.DataFrame, name: str, aim: str) -> float:
        value = float(ranked[name].iloc[0]) if len(ranked) else math.nan
        worst = -_WORST if aim == "maximize" else _WORST
        return worst if math.isnan(value) else float(np.clip(value, -_WORST, _WORST))

    def objective(trial: Any) -> Any:
        stop = trial.suggest_float("sl", low[1], high[1])
        if settings.style == "ratio":
            target = stop * trial.suggest_float("rr", settings.ratio_min, settings.ratio_max)
        else:
            target = trial.suggest_float("tp", low[0], high[0])
        table = search.geometry.table([(target, stop)])
        ranked = search.ranked(score(table)) if len(table) else table
        if len(ranked):
            tried[trial.number] = ranked
        values = tuple(goal_value(ranked, name, aim) for name, aim in goals.items())
        if pareto:
            return values
        trial.report(values[0], step=0)
        if trial.should_prune():
            raise optuna.TrialPruned()
        return values[0]

    sampler, pruner = settings.sampler, "none" if pareto else settings.pruner
    if sampler == "cmaes" and pareto:
        sampler = "nsga2"
    elif sampler == "cmaes" and find_spec("cmaes") is None:
        raise ModuleNotFoundError("sampler=cmaes needs the cmaes package. Install it with: pip install cmaes")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    with python_warnings.catch_warnings():
        python_warnings.filterwarnings("ignore", message=r".*multivariate.*experimental.*")
        study = optuna.create_study(
            directions=list(goals.values()),
            sampler={
                "random": lambda: optuna.samplers.RandomSampler(seed=seed),
                "nsga2": lambda: optuna.samplers.NSGAIISampler(seed=seed),
                "cmaes": lambda: optuna.samplers.CmaEsSampler(seed=seed),
                "tpe": lambda: optuna.samplers.TPESampler(seed=seed, multivariate=True),
            }[sampler](),
            pruner={
                "none": optuna.pruners.NopPruner, "hyperband": optuna.pruners.HyperbandPruner,
                "percentile": lambda: optuna.pruners.PercentilePruner(50.0),
                "median": lambda: optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=0),
            }[pruner](),
        )
        study.optimize(objective, n_trials=settings.n_trials, timeout=settings.timeout, n_jobs=settings.n_jobs)
    report: Dict[str, Any] = {"completed_trials": len(study.trials), "sampler": sampler, "pruner": pruner}
    if pareto:
        report["pareto_objectives"] = goals
    numbers = [trial.number for trial in study.best_trials] if pareto else sorted(tried)
    found = [tried[number] for number in numbers if number in tried]
    if not found:
        return search.geometry.table([]), report
    order = ([*goals, "tp", "sl"], [aim == "minimize" for aim in goals.values()] + [True, True])
    return pd.concat(found).drop_duplicates(["tp_price", "sl_price"]).sort_values(
        order[0], ascending=order[1], ignore_index=True,
    ), report


def _observed_result(search: _Search, bars: pd.DataFrame, last_seen: int, row: pd.Series) -> Dict[str, Any]:
    """Trade one pair over the bars that followed a past close. The result is None if nobody knows which level came first.

    Uses each bar's open, high and low so that touches count as they would for a
    working order, and falls back to closes when the history lacks valid OHLC.
    """
    costs, sign = search.geometry.costs, 1 if search.geometry.long else -1
    names = ["open", "high", "low", "close"]
    window = bars.iloc[last_seen + 1:last_seen + 1 + search.horizon]
    scale = costs.closing_price / float(bars["close"].iloc[last_seen])
    basis, future = "historical_close_only", np.column_stack([window["close"].to_numpy(dtype=float) * scale] * 4)
    if set(names).issubset(bars):
        candles = window[names].to_numpy(dtype=float) * scale
        opening, high, low, close = candles.T
        if (np.isfinite(candles).all() and (low > 0).all() and (high >= np.maximum(opening, close)).all()
                and (low <= np.minimum(opening, close)).all()):
            basis, future = "historical_ohlc", candles
    label, price, ambiguous, _ = observed_exit(
        future, anchor=costs.closing_price, tp=row["tp_price"], sl=row["sl_price"],
        policy=search.settings.same_bar_policy,
    )
    result = (100 * sign * (price / costs.entry_price - 1) - costs.deducted) * search.geometry.units_per_pct
    return {
        "realized_ev": None if label == "tie" else result, "realized_outcome": label,
        "ambiguous_bar": ambiguous, "path_basis": basis,
    }


def _walk_forward(search: _Search, method: str, history: BarHistory, bars: pd.DataFrame) -> Dict[str, Any]:
    """Repeat the search at past closes, each time with the bars before it, and trade the best pair."""
    settings, horizon = search.settings, search.horizon
    last = len(bars) - horizon - 1
    first = max(50, len(bars) - max(horizon * settings.oos_folds, settings.oos_holdout_bars) - 1)
    if last < first:
        return {"error": "There are too few bars for the requested holdout and horizon."}
    count = min(settings.oos_folds, 1 + (last - first) // horizon)
    folds = []
    for i, seen in enumerate(np.linspace(last, first, count, dtype=int)[::-1].tolist()):
        known = history.part(0, seen + 1)
        try:
            table = search.geometry.table(candidate_pairs(settings, search.geometry, known, horizon))
            model = search.learn(method, known, n_sims=min(settings.oos_n_sims, settings.n_sims), seed_offset=100 + i)
            scored = search.score([model], table) if len(table) else table
            if search.objective in ROBUST_OBJECTIVES and len(scored):
                scored = search.with_scenarios(scored, model, known)
            ranked = search.ranked(scored)
        except (ValueError, RuntimeError):
            continue
        if len(ranked):
            best = ranked.iloc[search.choice(ranked, model)[0]]
            folds.append({
                "entry_index": seen, "tp": best["tp"], "sl": best["sl"], "expected_ev": best["ev"],
                **_observed_result(search, bars, seen, best),
            })
    results = np.array([fold["realized_ev"] for fold in folds if fold["realized_ev"] is not None])
    if not len(results):
        return {"error": "No pair could be tested on past bars."}
    error = {"realized_ev_se": results.std(ddof=1) / math.sqrt(len(results))} if len(results) > 1 else {}
    return {"folds_completed": len(results), "mean_realized_ev": results.mean(), **error, "folds": folds}


def _checks(search: _Search, model: BarrierModel, best: pd.Series, market: Market) -> Dict[str, Any]:
    """What the chosen pair depends on: the trend, its own levels, and the past."""
    settings, report = search.settings, {}
    if settings.enable_drift_stress:
        report["drift_stress"] = [
            {
                "multiplier": factor, "trend_pct_per_bar": 100 * factor * model.price_drift,
                **search.score([model.with_trend(factor * model.price_drift)], _only(best))[_SHOWN].iloc[0].to_dict(),
            }
            for factor in sorted(set(settings.drift_stress_multipliers))
        ]
    if settings.enable_sensitivity_analysis:
        report["sensitivity_analysis"] = {
            name: search.score([model], search.geometry.table(
                tuple(best[level] * (step if level == name else 1) for level in ("tp", "sl"))
                for step in (0.8, 0.9, 1.0, 1.1, 1.2)
            ))[["tp", "sl", *_SHOWN]].to_dict("records")
            for name in ("tp", "sl")
        }
    if settings.enable_oos_validation:
        report["walk_forward_oos"] = _walk_forward(search, model.method, market.history, market.frame)
    return report


def _beyond_the_range(
    search: _Search, score: Callable[[pd.DataFrame], pd.DataFrame], tried: pd.DataFrame, scored: pd.DataFrame,
    best: pd.Series, model: BarrierModel,
) -> Dict[str, Any]:
    """Whether the best pair lies at the edge of the levels ``tried``, and a pair one step outside would be better."""
    settings = search.settings
    flags, probes = boundary_check(best, list(zip(tried["tp"], tried["sl"])), settings.boundary_expansion)
    outside = search.geometry.table(probes if settings.style != "ratio" else [])
    if not len(outside):
        return flags
    everything = pd.concat([scored.assign(outside=False), score(outside).assign(outside=True)], ignore_index=True)
    ranked = search.ranked(everything)
    here = ranked[~ranked["outside"] & (ranked["tp_price"] == best["tp_price"]) & (ranked["sl_price"] == best["sl_price"])]
    others = ranked[ranked["outside"]]
    row, viable = search.choice(others, model)
    flags["better_beyond"] = False
    # A pair that is not worth a look is no improvement on one that is.
    if viable or len(others) and not search.verdict(best, model).viable:
        better = others.iloc[row]
        if better["rank_value"] > here["rank_value"].iloc[0]:
            flags |= {"better_beyond": True, "tp": better["tp"], "sl": better["sl"]}
    return flags


def _ensemble_methods(settings: SearchSettings) -> List[str]:
    performance = settings.ensemble_agg == "performance"
    names = settings.ensemble_methods or (AUTO_BARRIER_CANDIDATES if performance else DEFAULT_ENSEMBLE_METHODS)
    unknown = [name for name in names if name not in BARRIER_METHOD_SIM_PARAM_KEYS]
    if unknown:
        raise ValueError(barrier_method_error(", ".join(unknown)))
    if performance and settings.ensemble_weights:
        raise ValueError("Performance weighting cannot be combined with ensemble_weights.")
    return list(dict.fromkeys(names))


def _ensemble_models(
    search: _Search, history: BarHistory, methods: List[str],
) -> Tuple[Dict[str, BarrierModel], List[str]]:
    """Models that could be fitted, and a warning for each that could not."""
    models, failed = {}, []
    for method in methods:
        try:
            models[method] = search.learn(method, history, n_seeds=search.settings.n_seeds)
        except (ValueError, RuntimeError, ImportError) as exc:
            failed.append(f"{method} is not part of the ensemble: {exc}")
    if not models:
        raise ValueError(" ".join(failed))
    return models, failed


def _next_steps(status: str, search: _Search) -> List[str]:
    steps = {
        "no_candidates": ["Relax the limits that are listed in constraints_applied."] if search.limits() else [],
        "non_viable": [
            "Consider not trading. The average result is the trend times the time in trade, minus the costs, so more "
            "TP/SL levels rarely help.",
            "Try the other --direction or a longer --horizon. If you expect a trend yourself, pass it as mu, an annual "
            "log return, in --params.",
        ],
    }.get(status, [])
    costs = search.geometry.costs
    options = {"spread": "--spread-bps", "commission": "--commission-bps-per-side", "slippage": "--slippage-bps"}
    if unsure := [option for name, option in options.items() if name in (*costs.missing, *costs.assumed)]:
        steps.append(f"Set {', '.join(unsure)} to what you really pay, 0 for nothing.")
    return steps


def _check_request(
    method: str, objective: str, settings: SearchSettings, given: Dict[str, Any], entry: Optional[Dict[str, Any]],
) -> Optional[BarrierEntry]:
    """Refuse settings that exclude each other before anything is loaded. Returns an order that waits, if any."""
    order = BarrierEntry.model_validate(entry) if entry else None
    if order and order.spread and _names_the_spread(given):
        raise ValueError("Give the spread either in entry or as a cost, not both.")
    if settings.style == "preset" and settings.preset is None:
        raise ValueError("A preset is required when grid_style='preset'. Use one of: intraday, position, scalp, swing.")
    if settings.style != "preset" and settings.preset is not None:
        raise ValueError("A preset is only valid when grid_style='preset'.")
    robust = objective in ROBUST_OBJECTIVES
    if robust and (settings.optimizer != "grid" or method not in ("mc_gbm", "mc_gbm_bb", "bootstrap")):
        raise ValueError("Robust objectives require grid search with explicit GBM or bootstrap.")
    checks = settings.enable_drift_stress or settings.enable_oos_validation or settings.enable_sensitivity_analysis
    compare = _compares(method, settings, given)
    if compare and settings.enable_oos_validation:
        raise ValueError("Bars that chose the model cannot check the search as well. Leave out enable_oos_validation.")
    if not order or not order.expiry_bars:
        return None
    if method == "ensemble" or robust or checks or compare or calibration_windows(given):
        raise ValueError("A pending order needs a single model without scenarios, windows or checks on past bars.")
    return order


def _names_the_spread(given: Dict[str, Any]) -> bool:
    return any(given.get(f"spread_{unit}") is not None for unit in ("bps", "pct", "pips"))


def _compares(method: str, settings: SearchSettings, given: Dict[str, Any]) -> bool:
    """Whether models are compared on past bars first."""
    if method == "ensemble":
        return settings.ensemble_agg == "performance"
    return given.get("selection_mode") == "walk_forward"


def forecast_barrier_optimize(  # noqa: C901
    symbol: str,
    timeframe: TimeframeLiteral = "H1",
    horizon: int = 12,
    method: str = "mc_gbm_bb",
    direction: Literal["long", "short"] = "long",
    mode: Literal["pct", "ticks", "pips"] = "pct",
    objective: str = "ev",
    params: Optional[Dict[str, Any]] = None,
    top_k: Optional[int] = None,
    entry: Optional[Dict[str, Any]] = None,
    as_of: Optional[str] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
    **settings: Any,
) -> Dict[str, Any]:
    """Find the TP/SL pair with the best ``objective`` and say whether it is worth a look.

    ``settings`` are the same as in ``params``, which wins if both name one; see
    ``barrier_settings.SearchSettings`` and the parameters of the method. Distances and
    results are in ``mode`` units: percent, the broker's trade ticks, or pips.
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
        method_requested = normalize_barrier_method(method, allow_ensemble=True)
        if method_requested is None:
            return {"error": barrier_method_error(method, allow_ensemble=True)}
        if mode not in ("pct", "ticks", "pips"):
            return {"error": f"Invalid mode: {mode}. Use 'pct', 'ticks', or 'pips'."}
        if objective not in OBJECTIVES:
            return {"error": f"Invalid objective: {objective}. Use one of: {', '.join(OBJECTIVES)}."}
        if top_k is not None and int(top_k) < 1:
            return {"error": f"Invalid top_k: {top_k}. Must be >= 1."}
        given = {**{name: value for name, value in settings.items() if value is not None}, **_parse_kv_or_json(params)}
        ensemble = method_requested == "ensemble"
        accepted = SETTING_NAMES | barrier_simulation_param_keys(method_requested)
        parameter_error = unknown_mapping_keys_error(
            given, accepted if ensemble else accepted - ENSEMBLE_SETTINGS,
            subject=f"barrier optimizer params for method '{method_requested}'"
            + (" (volatility settings require mc_gbm or mc_gbm_bb)" if method_requested == "auto" else ""),
        )
        if parameter_error is not None:
            return parameter_error
        chosen = search_settings(given)
        if chosen.search_profile == "robust":
            given = {"enable_stability_analysis": True, **given}
            objective = "robust_ev" if objective == "ev" else objective
        order = _check_request(method_requested, objective, chosen, given, entry)
        methods = _ensemble_methods(chosen) if ensemble else [method_requested]
        robust, windows = objective in ROBUST_OBJECTIVES, calibration_windows(given)
        compare = _compares(method_requested, chosen, given)

        market = load_market(
            symbol, timeframe, direction, as_of=as_of, start=start, end=end, entry=entry,
            use_quote=chosen.use_live_price and not (order and _names_the_spread(given)),
            bars=max(bars_to_load(timeframe), *windows, bars_to_compare(timeframe, horizon) if compare else 0),
        )
        warnings: List[str] = market.warnings
        order = order and BarrierEntry.model_validate(market.entry)
        if mode == "ticks" and not market.tick_size:
            return {"error": "Tick size unavailable for this symbol; use mode=pct. ticks is the broker's trade tick, not a pip."}
        if mode == "pips" and not market.pip_size:
            return {"error": "Pip size unavailable for this symbol; mode=pips needs a forex pair. Use mode=pct or ticks."}
        long = direction == "long"
        costs, notes = market.charged(given, long=long)
        warnings += notes
        geometry = Geometry(costs, long, mode, market.tick_size, market.pip_size)
        experience = market.frame
        # Extra bars for a comparison of models must not change the answer itself.
        market = market.last(max(bars_to_load(timeframe), *windows, 0))
        history = market.history
        pairs = candidate_pairs(chosen, geometry, history, horizon)
        lowest, highest = np.min(pairs, axis=0), np.max(pairs, axis=0)

        evidence, reason, weights = None, None, None
        experiment = {
            "symbol": market.symbol, "timeframe": timeframe, "direction": direction, "horizon": horizon,
            "params": given, "same_bar_policy": chosen.same_bar_policy,
            "barrier": dict(zip(("take_profit", "stop_loss"), (lowest + highest) / 2), unit=mode),
        }
        if ensemble:
            given_weights = chosen.ensemble_weights or {}
            if compare:
                evidence = compare_models(experience, methods=methods, **experiment)
                given_weights = performance_weights(evidence)
                warnings += fallback_warning(evidence, "the median of the models")
            if given_weights or chosen.ensemble_agg == "weighted_mean":
                weights = {name: given_weights.get(name, 1.0) for name in methods}
            wanted = {
                "optimizer=optuna": chosen.optimizer == "optuna", "refine": "refine" in given and chosen.refine,
                "calibration_windows": windows,
                "checks": chosen.enable_drift_stress or chosen.enable_oos_validation or chosen.enable_sensitivity_analysis,
            }
            if any(wanted.values()):
                warnings.append(
                    f"An ensemble only searches the grid. Not used: {', '.join(name for name, on in wanted.items() if on)}."
                )
            chosen = chosen.model_copy(update={"optimizer": "grid", "refine": False})
        elif method_requested == "auto":
            method, reason, evidence = select_auto(experience, **experiment)
            methods = [method]
            warnings += fallback_warning(evidence, method)
        if chosen.same_bar_policy != "sl_first" and not (compare or chosen.enable_oos_validation):
            warnings.append(SAME_BAR_NOTE)

        seed = request_seed(
            given, market.symbol, timeframe, horizon, direction, objective, len(history.closes), history.closes[-1],
        )
        method_params = {name: value for name, value in given.items() if name not in SETTING_NAMES}
        search = _Search(geometry, chosen, method_params, objective, horizon, seed, order)
        try:
            if ensemble:
                models, failed = _ensemble_models(search, history, methods)
                warnings += failed
            else:
                models = {methods[0]: search.learn(methods[0], history, n_seeds=chosen.n_seeds)}
        except (ValueError, RuntimeError, ImportError) as exc:
            return {"error": f"{method_requested} failed: {exc}", "error_type": "simulation_failure"}
        shares = weights and [weights[name] for name in models]
        model = next(iter(models.values()))
        heading = market.heading(horizon, direction)
        if model.fills and not model.fills["paths_filled"]:
            return market.finish({
                **heading, "status": "no_fills", "status_reason": "The order was not filled on any simulated path.",
                "entry": market.entry, "method": model.method, **entry_report(model.fills, None),
                "warnings": warnings,
            })

        def score(table: pd.DataFrame) -> pd.DataFrame:
            scored = search.score(list(models.values()), table, shares)
            return search.with_scenarios(scored, model, history) if robust else scored

        table, optuna_report = geometry.table(pairs), None
        if len(table) and chosen.optimizer == "optuna":
            try:
                scored, optuna_report = _optuna_search(search, score, pairs)
            except ModuleNotFoundError as exc:
                return {"success": False, "error": str(exc), "error_code": "missing_dependency"}
        else:
            scored = score(table) if len(table) else table
        ranked = search.ranked(scored)
        if chosen.refine and len(ranked):
            finer = _refined(search, ranked.iloc[search.choice(ranked, model)[0]], pairs)
            known = set(zip(scored["tp_price"], scored["sl_price"]))
            finer = finer[[levels not in known for levels in zip(finer["tp_price"], finer["sl_price"])]]
            if len(finer):
                scored = pd.concat([scored, score(finer)], ignore_index=True)
                ranked = search.ranked(scored)

        chosen_row, viable = search.choice(ranked, model)
        limits = {name: value for name, (_, _, value) in search.limits().items()}
        found, best, checks = {}, None, {}
        if len(ranked):
            best = ranked.iloc[chosen_row]
            loss = search.loss_without_trend(list(models.values()), best, shares)
            verdict = search.verdict(best, model, loss)
            status = "ok" if verdict.viable else "non_viable"
            recommendation, explanation = verdict.recommendation, verdict.reason
            found["best"] = {"viable": verdict.viable, **_row(best), "ev_without_trend": -loss}
            if ensemble:
                found["best"]["member_metrics"] = {
                    name: search.score([member], _only(best))[_SHOWN].iloc[0].to_dict() for name, member in models.items()
                }
            else:
                checks = _checks(search, model, best, market)
                if windows:
                    found["stability"] = window_stability(history, given, lambda part: search.learn(
                        model.method, part, n_seeds=chosen.n_seeds,
                    ).score(best["tp_price"], best["sl_price"], **costs.trade))
                found["boundary_analysis"] = _beyond_the_range(search, score, table, scored, best, model)
            found["trend"] = trend_answer(
                model, exposure=float(best["exposure"]), cost_pct=loss / geometry.units_per_pct, long=long,
            )
        else:
            status, recommendation = "no_candidates", "avoid"
            named = ", ".join(f"{name}={value:g}" for name, value in limits.items())
            explanation = f"No pair meets the limits {named}." if len(table) else "No level lies beyond the spread and above zero."
        past = checks.get("walk_forward_oos", {}).get("mean_realized_ev", 0)
        if status == "ok" and past < 0:
            recommendation = "avoid"
            explanation += f" On past bars, the pairs that the same search chose lost {abs(past):.2g} {mode} per trade."

        simulated = next((member for member in models.values() if not member.exact), model)
        calculation = calculation_answer(simulated, given, n_sims=chosen.n_sims * chosen.n_seeds, seed=seed)
        warnings += calculation.pop("warnings", [])
        listed = viable if chosen.viable_only else range(len(ranked))
        steps = _next_steps(status, search)
        answer: Dict[str, Any] = {
            **heading, "status": status, "status_reason": explanation, "recommendation": recommendation, **found,
            "distance_unit": mode, "reference_price": costs.entry_price, "reference_price_source": market.source,
            "simulation_reference_price": costs.closing_price, "trading_costs": costs.answer(geometry.units_per_pct),
            "volatility_pct_per_bar": 100 * (model.inputs.sigma or history.volatility(horizon)),
            "checks": checks or None, "method": method_requested if ensemble else model.method,
            "model_selection": evidence, **calculation, "objective": objective,
            "candidates_evaluated": optuna_report["completed_trials"] if optuna_report else len(scored),
            "candidates_viable": len(viable), "constraints_applied": limits,
            "ranked_candidates": [_row(ranked.iloc[i]) for i in listed[:top_k]],
            "search_config": {
                "profile": chosen.search_profile, "grid_style": chosen.style, "optimizer": chosen.optimizer,
                "refine": chosen.refine, "tp_range": [lowest[0], highest[0]], "sl_range": [lowest[1], highest[1]],
            },
            "optuna": optuna_report, "remediation": {"next_steps": steps} if steps else None, "warnings": warnings,
        }
        if ensemble:
            answer["ensemble"] = {"methods": list(models), "agg": "weighted_mean" if weights else "median"}
            if weights:
                answer["ensemble"]["weights"] = {name: weights[name] / sum(shares) for name in models}
        elif method_requested == "auto":
            answer |= {"method_requested": "auto", "auto_reason": reason}
        if chosen.optuna_pareto and optuna_report:
            answer["pareto_front"] = [_row(row) for _, row in scored.head(chosen.pareto_limit).iterrows()]
        if entry:
            answer["entry"] = market.entry
        if order:
            answer |= entry_report(model.fills, answer.get("best"))
            if best is not None:
                answer["ev_per_order"] = best["ev"] * model.fills["prob_fill"]
        return market.finish(answer)
    except ValueError as exc:
        return refusal(exc)
    except (KeyError, AttributeError, IndexError):
        raise
    except Exception as exc:
        return {"error": f"Error optimizing barriers: {exc}"}
