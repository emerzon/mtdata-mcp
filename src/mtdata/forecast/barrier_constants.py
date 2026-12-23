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
# Every simulator accepts a drift assumption. The others model volatility
# themselves, so only GBM takes it from outside.
BARRIER_DRIFT_KEYS = frozenset({"mu", "drift_mode", "drift_shrinkage", "ewma_lambda"})
GBM_VOLATILITY_KEYS = frozenset({"sigma", "volatility_mode"})
BARRIER_METHOD_SIM_PARAM_KEYS = {
    method: BARRIER_DRIFT_KEYS | keys
    for method, keys in {
        "mc_gbm": GBM_VOLATILITY_KEYS,
        "mc_gbm_bb": GBM_VOLATILITY_KEYS | {"bridge_mode"},
        "hmm_mc": {"n_states"},
        "garch": {"p", "q"},
        "bootstrap": {"block_size"},
        "heston": {"kappa", "rho", "theta", "v0", "xi"},
        "jump_diffusion": {"jump_lambda", "jump_mu", "jump_sigma", "jump_threshold", "lambda"},
    }.items()
}
# Scored on forex, index, crypto and stock history from M5 to D1, the bridged GBM
# was the most accurate simulator or level with the best one at every timeframe.
AUTO_BARRIER_METHOD = "mc_gbm_bb"
AUTO_BARRIER_REASON = "auto: most accurate simulator in historical tests"
# In the same tests, averaging it with a changing-volatility model was as accurate.
# Every larger combination was worse.
DEFAULT_ENSEMBLE_METHODS = ("mc_gbm_bb", "heston")
# Models compared when selection_mode=walk_forward or ensemble_agg=performance.
AUTO_BARRIER_CANDIDATES = ("mc_gbm_bb", "bootstrap", "mc_gbm")

BARRIER_SAMPLING_CI_METHODS = frozenset(
    {
        "auto",
        "bootstrap",
        "garch",
        "heston",
        "hmm_mc",
        "jump_diffusion",
        "mc_gbm",
        "mc_gbm_bb",
    }
)
BARRIER_SAMPLING_CI_METHOD = "simulation_sampling_interval"


def _method_param_keys(method: str) -> set[str]:
    # auto and ensemble may run models that ignore an outside volatility.
    if method == "auto":
        candidates = (BARRIER_METHOD_SIM_PARAM_KEYS[name] for name in AUTO_BARRIER_CANDIDATES)
        return {"selection_mode"}.union(*candidates) - GBM_VOLATILITY_KEYS
    if method == "ensemble":
        return set().union(*BARRIER_METHOD_SIM_PARAM_KEYS.values()) - GBM_VOLATILITY_KEYS
    return set(BARRIER_METHOD_SIM_PARAM_KEYS.get(method, ()))


def barrier_simulation_param_keys(method: str) -> set[str]:
    """Return simulator parameter names accepted by one barrier method."""
    return set(BARRIER_COMMON_SIM_PARAM_KEYS) | _method_param_keys(method)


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
            "Analytic GBM single-barrier hit probability. Requires "
            "barrier.kind='single_price'."
        ),
        "mc_gbm": "Geometric Brownian motion Monte Carlo barrier probabilities.",
        "mc_gbm_bb": (
            "GBM Monte Carlo with Brownian-bridge intra-bar hit detection."
        ),
        "hmm_mc": "Hidden Markov regime-switching Monte Carlo barrier probabilities.",
        "garch": "GARCH Monte Carlo barrier probabilities.",
        "bootstrap": "Block-bootstrap Monte Carlo barrier probabilities.",
        "heston": "Heston stochastic-volatility Monte Carlo barrier probabilities.",
        "jump_diffusion": "Jump-diffusion Monte Carlo barrier probabilities.",
    }
    for name in BARRIER_PROB_METHODS:
        supports_sampling_ci = name in BARRIER_SAMPLING_CI_METHODS
        if name == "closed_form":
            barrier_kinds = ["single_price"]
        elif name == "auto":
            barrier_kinds = ["single_price", "tp_sl"]
        else:
            barrier_kinds = ["tp_sl"]
        row: dict[str, Any] = {
            "method": name,
            "available": True,
            "description": descriptions.get(
                name, f"Barrier probability method '{name}'."
            ),
            "params": _barrier_param_rows(name),
            "tool": "forecast_barrier_prob",
            "namespace": "barrier",
            "category": "barrier",
            "barrier_kinds": barrier_kinds,
            "supports_ci": supports_sampling_ci,
        }
        if supports_sampling_ci:
            row["ci_method"] = BARRIER_SAMPLING_CI_METHOD
            row["ci_kind"] = "simulation_sampling"
        rows.append(row)
    return rows
