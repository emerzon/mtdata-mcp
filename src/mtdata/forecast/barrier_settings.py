"""Settings of forecast_barrier_optimize that ``params`` accepts besides those of the method."""

from typing import Annotated, Any, Literal, Optional

from pydantic import (
    AliasChoices,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    ValidationError,
)

OBJECTIVES = (
    "robust_ev", "worst_case_ev", "ev_lower_bound", "stability_adjusted_ev", "edge", "prob_tp_first",
    "prob_resolve", "kelly", "kelly_cond", "ev", "ev_cond", "ev_per_bar", "profit_factor", "min_loss_prob", "utility",
)
ROBUST_OBJECTIVES = frozenset({"robust_ev", "worst_case_ev", "ev_lower_bound", "stability_adjusted_ev"})
# These two only count trades that reach a level, so a pair that hardly ever does could win.
RESOLVED_OBJECTIVES = {"profit_factor": 0.20, "min_loss_prob": 0.20}

# Levels to try for each search profile: TP and SL of a fixed grid, TP of the volatility
# grid (which has two more for SL), and ratios of a ratio grid.
_STEPS = {"fast": (4, 4, 4, 4), "medium": (7, 9, 7, 8), "long": (41, 51, 18, 24), "robust": (6, 6, 6, 6)}
_PROFILES: dict[str, dict[str, Any]] = {
    "fast": {"n_sims": 5_000, "n_trials": 24},
    "medium": {"n_sims": 10_000, "n_trials": 63},
    "long": {"n_sims": 20_000, "n_trials": 600, "refine": True},
    "robust": {
        "n_sims": 5_000, "n_trials": 36, "n_seeds": 2, "statistical_robustness": True,
        "max_prob_no_hit": 0.30, "min_prob_resolve": 0.70, "boundary_expansion": 0.15,
    },
}


def _names(value: Any) -> Any:
    """Accept names separated by commas instead of a list."""
    parts = value.split(",") if isinstance(value, str) else value
    return [str(part).strip().lower() for part in parts if str(part).strip()] if isinstance(parts, (list, tuple)) else value


_Names = Annotated[list[str], BeforeValidator(_names)]
_Positive = Annotated[float, Field(gt=0, allow_inf_nan=False)]
_Cost = Annotated[float, Field(ge=0, allow_inf_nan=False)]
_Share = Annotated[float, Field(ge=0, le=1)]
_Count = Annotated[int, Field(ge=1)]
MOST_PATHS = 1_000_000  # Simulated prices for 12 bars take 0.8 GB then.
_Paths = Annotated[int, Field(ge=1, le=MOST_PATHS)]
_Finite = Annotated[float, Field(allow_inf_nan=False)]


class SearchSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    search_profile: Literal["fast", "medium", "long", "robust"] = "medium"
    fast_defaults: bool = False
    # Distances to try, in the unit of ``mode``
    grid_style: Literal["auto", "fixed", "volatility", "ratio", "preset"] = "auto"
    preset: Optional[Literal["intraday", "position", "scalp", "swing"]] = Field(
        None, validation_alias=AliasChoices("grid_preset", "preset"),
    )
    tp_min: Optional[_Positive] = None
    tp_max: Optional[_Positive] = None
    sl_min: Optional[_Positive] = None
    sl_max: Optional[_Positive] = None
    tp_steps: Optional[_Count] = None
    sl_steps: Optional[_Count] = None
    ratio_min: _Positive = 0.5
    ratio_max: _Positive = 4.0
    ratio_steps: Optional[_Count] = None
    vol_window: Optional[Annotated[int, Field(ge=2)]] = None
    vol_min_mult: _Positive = 0.5
    vol_max_mult: _Positive = 2.0
    vol_steps: Optional[_Count] = None
    vol_sl_multiplier: _Positive = 4.0
    vol_sl_steps: Optional[_Count] = None
    vol_floor_pct: _Cost = 0.0
    vol_floor_ticks: _Cost = 0.0
    min_barrier_multiplier: _Cost = 2.0
    min_barrier_pct: Optional[_Cost] = None
    min_barrier_pips: Optional[_Cost] = None
    min_barrier_ticks: Optional[_Cost] = None
    refine: bool = False
    refine_radius: Annotated[float, Field(ge=0, lt=1)] = 0.3
    refine_steps: Annotated[int, Field(ge=2)] = 5
    # Limits that a pair has to meet
    rr_min: Optional[_Positive] = None
    rr_max: Optional[_Positive] = None
    min_prob_win: Optional[_Share] = None
    max_prob_no_hit: Optional[_Share] = None
    min_prob_resolve: Optional[_Share] = None
    max_median_time: Optional[_Positive] = None
    min_ev: Optional[_Finite] = None
    min_edge: Optional[_Finite] = None
    min_kelly: Optional[_Finite] = None
    viable_only: bool = True
    # Costs of a round trip
    spread_pct: Optional[_Cost] = None
    spread_bps: Optional[_Cost] = None
    spread_pips: Optional[_Cost] = None
    commission_pct: Optional[_Cost] = None
    commission_bps: Optional[_Cost] = None
    slippage_pct: Optional[_Cost] = None
    slippage_bps: Optional[_Cost] = None
    slippage_pips: Optional[_Cost] = None
    use_live_price: bool = Field(True, validation_alias=AliasChoices("use_live_price", "live_price"))
    gap_aware_stops: bool = False
    same_bar_policy: Literal["sl_first", "tp_first", "neutral"] = "sl_first"
    # Simulated methods only
    n_sims: Optional[_Paths] = Field(None, validation_alias=AliasChoices("n_sims", "sims"))
    n_seeds: _Count = 1
    # Search algorithm
    optimizer: Literal["grid", "optuna"] = "grid"
    n_trials: _Count = 63
    timeout: Optional[_Positive] = None
    n_jobs: _Count = 1
    sampler: Literal["tpe", "random", "cmaes"] = "tpe"
    pruner: Literal["median", "none", "hyperband", "percentile"] = "median"
    optuna_pareto: bool = False
    optuna_pareto_objectives: Optional[dict[str, Literal["maximize", "minimize"]]] = None
    pareto_limit: _Count = 20
    # Ensembles
    ensemble_methods: Optional[_Names] = None
    ensemble_agg: Literal["median", "weighted_mean", "performance"] = "median"
    ensemble_weights: Optional[dict[str, _Positive]] = None
    # Checks of the chosen pair
    robust_penalty: _Cost = 1.0
    boundary_expansion: Annotated[float, Field(ge=0, le=0.5)] = 0.0
    statistical_robustness: bool = False
    enable_drift_stress: bool = False
    drift_stress_multipliers: list[_Finite] = Field([0.0, 0.5, 1.0, 1.5], min_length=1)
    enable_sensitivity_analysis: bool = False
    enable_oos_validation: bool = False
    oos_folds: Annotated[int, Field(ge=2, le=10)] = 5
    oos_n_sims: Annotated[int, Field(ge=100, le=MOST_PATHS)] = 1_000
    oos_holdout_bars: _Count = 250

    @property
    def style(self) -> str:
        """Grid in use. Limits of the user select the fixed grid, a preset its own."""
        if self.grid_style != "auto":
            return self.grid_style
        if self.preset:
            return "preset"
        limits = (self.tp_min, self.tp_max, self.sl_min, self.sl_max)
        return "volatility" if all(limit is None for limit in limits) else "fixed"

    def steps(self) -> tuple[int, int]:
        """Number of TP levels (ratios in a ratio grid) and SL levels."""
        fixed_tp, fixed_sl, volatility_tp, ratios = _STEPS[self.search_profile]
        if self.style == "volatility":
            # A requested number of steps applies whichever grid is in use.
            tp = self.vol_steps or self.tp_steps or volatility_tp
            return tp, self.vol_sl_steps or self.sl_steps or tp + 2
        tp = self.ratio_steps or ratios if self.style == "ratio" else self.tp_steps or fixed_tp
        return tp, self.sl_steps or fixed_sl


def _names_of(field: str) -> set[str]:
    alias = SearchSettings.model_fields[field].validation_alias
    return set(alias.choices) if isinstance(alias, AliasChoices) else {field}


SETTING_NAMES = frozenset().union(*map(_names_of, SearchSettings.model_fields))
ENSEMBLE_SETTINGS = frozenset({"ensemble_agg", "ensemble_methods", "ensemble_weights"})


def search_settings(params: dict[str, Any]) -> SearchSettings:
    """Read the search settings out of ``params`` and complete them from the search profile."""
    given = {name: value for name, value in params.items() if name in SETTING_NAMES and value is not None}
    try:
        settings = SearchSettings.model_validate(given)
    except ValidationError as exc:
        issue = exc.errors()[0]
        raise ValueError(f"{'.'.join(map(str, issue['loc']))}: {issue['msg']} (got {issue['input']!r}).") from exc
    profile = "fast" if settings.fast_defaults else settings.search_profile
    chosen = {"search_profile": profile, **_PROFILES[profile]}
    if settings.statistical_robustness or chosen.get("statistical_robustness"):
        chosen |= dict.fromkeys(("enable_drift_stress", "enable_oos_validation", "enable_sensitivity_analysis"), True)
    own = settings.model_fields_set - {"search_profile"}
    return settings.model_copy(update={name: value for name, value in chosen.items() if name not in own})
