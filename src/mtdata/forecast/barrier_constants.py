"""Lightweight public constants shared by barrier tools and schema discovery."""

from typing import Any, Literal

BarrierMethodLiteral = Literal[
    "mc_gbm",
    "mc_gbm_bb",
    "hmm_mc",
    "garch",
    "bootstrap",
    "heston",
    "jump_diffusion",
    "auto",
]

BarrierProbMethodLiteral = Literal[
    "auto",
    "bootstrap",
    "garch",
    "heston",
    "hmm_mc",
    "jump_diffusion",
    "mc_gbm",
    "mc_gbm_bb",
    "closed_form",
]

BARRIER_MONTE_CARLO_METHODS: tuple[BarrierMethodLiteral, ...] = (
    "mc_gbm",
    "mc_gbm_bb",
    "hmm_mc",
    "garch",
    "bootstrap",
    "heston",
    "jump_diffusion",
    "auto",
)

BARRIER_PROB_METHODS: tuple[BarrierProbMethodLiteral, ...] = (
    "auto",
    "bootstrap",
    "garch",
    "heston",
    "hmm_mc",
    "jump_diffusion",
    "mc_gbm",
    "mc_gbm_bb",
    "closed_form",
)

BARRIER_COMMON_SIM_PARAM_KEYS = frozenset({
    "n_sims", "seed", "sims", "enable_stability_analysis", "calibration_windows", "stability_thresholds",
})
# Every method accepts a trend. Simulators other than GBM model volatility themselves,
# so only GBM takes it from outside.
BARRIER_DRIFT_KEYS = frozenset({"mu", "drift_mode", "drift_shrinkage"})
GBM_VOLATILITY_KEYS = frozenset({"sigma", "volatility_mode", "ewma_lambda"})
BARRIER_METHOD_SIM_PARAM_KEYS = {
    method: BARRIER_DRIFT_KEYS | keys
    for method, keys in {
        "mc_gbm": GBM_VOLATILITY_KEYS,
        "mc_gbm_bb": GBM_VOLATILITY_KEYS,
        "hmm_mc": {"n_states"},
        "garch": {"p", "q"},
        "bootstrap": {"block_size"},
        "heston": {"kappa", "rho", "theta", "v0", "xi"},
        "jump_diffusion": {"jump_lambda", "jump_mu", "jump_sigma", "jump_threshold", "lambda"},
    }.items()
}
# This model has an exact solution. Paths are only needed for orders that wait for a fill
# and for stops that fill at closes.
EXACT_METHOD = "mc_gbm_bb"
# Scored on forex, index, crypto and stock history from M5 to D1, constant volatility with
# touches inside bars was the most accurate model or level with the best one at every timeframe.
AUTO_BARRIER_METHOD = EXACT_METHOD
AUTO_BARRIER_REASON = "auto: most accurate method in historical tests"
# In the same tests, averaging it with a changing-volatility model was as accurate.
# Every larger combination was worse.
DEFAULT_ENSEMBLE_METHODS = ("mc_gbm_bb", "heston")
# Models compared when selection_mode=walk_forward or ensemble_agg=performance.
AUTO_BARRIER_CANDIDATES = ("mc_gbm_bb", "bootstrap", "mc_gbm")


def _method_param_keys(method: str) -> set[str]:
    # auto and ensemble may run models that ignore an outside volatility.
    if method == "auto":
        candidates = (BARRIER_METHOD_SIM_PARAM_KEYS[name] for name in AUTO_BARRIER_CANDIDATES)
        return {"selection_mode"}.union(*candidates) - GBM_VOLATILITY_KEYS
    if method == "ensemble":
        return set().union(*BARRIER_METHOD_SIM_PARAM_KEYS.values()) - GBM_VOLATILITY_KEYS
    if method == "closed_form":
        return set(BARRIER_DRIFT_KEYS | GBM_VOLATILITY_KEYS)
    return set(BARRIER_METHOD_SIM_PARAM_KEYS.get(method, ()))


def barrier_simulation_param_keys(method: str) -> set[str]:
    """Names that one barrier method accepts in ``params``."""
    shared = frozenset() if method == "closed_form" else BARRIER_COMMON_SIM_PARAM_KEYS
    return shared | _method_param_keys(method)


def _barrier_param_rows(method: str) -> list[dict[str, str]]:
    return [{"name": key, "type": "any"} for key in sorted(_method_param_keys(method))]


def barrier_method_catalog_rows() -> list[dict[str, Any]]:
    """Canonical barrier-method catalog used by schema/help and list_methods."""
    rows: list[dict[str, Any]] = []
    descriptions = {
        "auto": (
            "Select closed_form for single_price barriers, otherwise mc_gbm_bb. "
            "selection_mode=walk_forward compares models on recent history first."
        ),
        "closed_form": (
            "Odds of reaching one price level, calculated exactly with the model of "
            "mc_gbm_bb. Requires barrier.kind='single_price'."
        ),
        "mc_gbm": "Constant volatility, simulated and checked at bar closes only.",
        "mc_gbm_bb": (
            "Constant volatility, calculated exactly with touches inside bars (default)."
        ),
        "hmm_mc": "Simulated hidden Markov regimes with volatilities of their own.",
        "garch": "Simulated GARCH volatility.",
        "bootstrap": "Paths made from blocks of past returns.",
        "heston": "Simulated Heston stochastic volatility.",
        "jump_diffusion": "Simulated constant volatility with sudden jumps.",
    }
    for name in BARRIER_PROB_METHODS:
        if name == "closed_form":
            barrier_kinds = ["single_price"]
        elif name == "auto":
            barrier_kinds = ["single_price", "tp_sl"]
        else:
            barrier_kinds = ["tp_sl"]
        rows.append({
            "method": name,
            "available": True,
            "description": descriptions[name],
            "params": _barrier_param_rows(name),
            "tool": "forecast_barrier_prob",
            "namespace": "barrier",
            "category": "barrier",
            "barrier_kinds": barrier_kinds,
            "supports_ci": False,
        })
    return rows
