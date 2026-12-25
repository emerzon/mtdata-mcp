"""What a request to regime_detect may set for its method, and how many bars the methods look at by default."""

from __future__ import annotations

from typing import Annotated, Any, Dict, Literal, Mapping, NamedTuple, Optional

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, ValidationError

from ...shared.constants import MAX_HISTORY_BARS
from ...shared.error_envelope import build_error_payload
from ...shared.validators import (
    invalid_timeframe_error,
    unknown_mapping_keys_error,
    validation_problems,
)
from ...utils.coercion import exact_integer, finite_real

FEWEST_BARS = 20
TREND_BARS = 160
# Bars to analyse, and bars after which a new phase counts.
#
# At other moments than those that led to these numbers, 1,000 daily bars described the next 50 better than 200 did, by
# 0.026 +/- 0.010 in log likelihood per bar, and 500 bars of H4 better than 300, by 0.016 +/- 0.007. On H1, 1,000 bars
# were no better than 500 (-0.011 +/- 0.008).
_DEFAULTS = {
    "M1": (3_000, 30), "M2": (2_700, 24), "M3": (2_500, 18), "M4": (2_200, 15), "M5": (2_000, 12), "M6": (1_800, 11),
    "M10": (1_400, 9), "M12": (1_200, 9), "M15": (1_000, 8), "M20": (900, 7), "M30": (800, 6),
    "H1": (500, 4), "H2": (500, 3), "H3": (500, 3), "H4": (500, 3),
    "H6": (1_000, 2), "H8": (1_000, 2), "H12": (1_000, 2), "D1": (1_000, 2), "W1": (500, 2), "MN1": (500, 2),
}


def _number(value: Any) -> float:
    if (number := finite_real(value)) is None:
        raise ValueError("Expected a number.")
    return number


_Whole = Annotated[int, BeforeValidator(exact_integer)]
_Count = Annotated[_Whole, Field(ge=1)]
_States = Annotated[_Whole, Field(ge=2)]
_Bars = Annotated[_Whole, Field(ge=FEWEST_BARS, le=MAX_HISTORY_BARS)]
_Inference = Literal["filtered", "smoothed"]


class Refused(ValueError):
    """A request that has no answer. ``payload`` is what the caller gets."""

    def __init__(
        self, problem: str, *, code: str = "insufficient_data", payload: Optional[Dict[str, Any]] = None, **advice: Any,
    ) -> None:
        super().__init__(problem)
        if code == "insufficient_data":
            advice["remediation"] = "Set a larger lookback or an earlier start. Or choose a shorter timeframe, which has more bars."
        self.payload = payload or build_error_payload(problem, code=code, operation="regime_detect", **advice)


class _Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _Shared(_Settings):
    """Parameters of the tool. They are understood within params as well."""

    lookback: Optional[_Bars] = None
    min_regime_bars: Optional[_Count] = None


class _RuleBased(_Settings):
    window_bars: Optional[_Bars] = None


class _HiddenMarkov(_Settings):
    n_states: _States = 2
    inference: _Inference = "filtered"
    maxiter: _Count = 80


class _Mixture(_Settings):
    n_states: _States = 2


class _SwitchingAutoregression(_Settings):
    n_states: _States = 2
    order: _Count = 1
    inference: _Inference = "filtered"
    maxiter: _Count = 100


class _Clustering(_Settings):
    n_states: _States = 2
    window_size: Annotated[_Whole, Field(ge=5)] = 20
    algorithm: Literal["kmeans", "spectral"] = "kmeans"
    affinity: Literal["nearest_neighbors", "rbf"] = "nearest_neighbors"
    use_pca: bool = True
    n_components: _Count = 3


class _Garch(_Settings):
    p_order: _Count = 1
    q_order: _Count = 1


class _OnlineChanges(_Settings):
    hazard_lambda: Annotated[float, BeforeValidator(_number), Field(gt=1)] = 250.0


class _HindsightChanges(_Settings):
    penalty: Optional[Annotated[float, BeforeValidator(_number), Field(gt=0)]] = None


METHODS: Dict[str, type[_Settings]] = {
    "rule_based": _RuleBased, "hmm": _HiddenMarkov, "gmm": _Mixture, "ms_ar": _SwitchingAutoregression,
    "clustering": _Clustering, "garch": _Garch, "bocpd": _OnlineChanges, "pelt": _HindsightChanges,
}


# Methods whose phases must last some bars before they count, and those that have a value for every bar.
_WAITING = ("hmm", "gmm", "ms_ar", "clustering", "pelt", "all")
_WITH_SERIES = ("hmm", "gmm", "ms_ar", "clustering", "garch", "all")


class Request(NamedTuple):
    """How many bars to analyse, after how many a phase counts, and the settings of each method that runs."""

    bars: int
    lookback: Optional[int]
    min_regime_bars: int
    methods: Dict[str, Dict[str, Any]]


def read_request(
    method: str, timeframe: str, params: Optional[Mapping[str, Any]], *, has_start: bool, **shared: Any,
) -> Request:
    """Check what a request sets before anything is loaded. A setting that is null counts as left out.

    With a start, all bars since then are analysed, unless ``lookback`` asks for the last ones only.
    """
    if timeframe not in _DEFAULTS:
        raise Refused(invalid_timeframe_error(timeframe, _DEFAULTS), code="invalid_timeframe")
    if params is not None and not isinstance(params, Mapping):
        raise Refused("params must hold settings by name.", code="invalid_input")
    given = {key: value for key, value in (params or {}).items() if value is not None}
    within = {key: given.pop(key) for key in _Shared.model_fields if key in given}
    chosen = METHODS if method == "all" else {method: METHODS[method]}
    known = {name for model in chosen.values() for name in model.model_fields}
    if problem := unknown_mapping_keys_error(given, known, subject=f"regime params for method '{method}'"):
        raise Refused(problem["error"], payload=problem)
    shared = {key: value for key, value in shared.items() if value is not None}
    usual_bars, usual_wait = _DEFAULTS[timeframe]
    try:
        common = _Shared(**{**within, **shared})
        methods = {
            name: model(**{key: value for key, value in given.items() if key in model.model_fields}).model_dump()
            for name, model in chosen.items()
        }
    except ValidationError as exc:
        raise Refused(f"Wrong settings for {method}. {validation_problems(exc)}", code="invalid_input") from exc
    bars = common.lookback or usual_bars
    if trend := methods.get("rule_based"):
        trend["window_bars"] = trend["window_bars"] or common.lookback or (None if has_start else TREND_BARS)
        if method == "rule_based":
            bars = trend["window_bars"] or bars
    return Request(bars, common.lookback, common.min_regime_bars or usual_wait, methods)


def options_without_effect(
    method: str, detail: str, min_regime_bars: Optional[int], include_series: bool,
) -> list[str]:
    """A sentence for each option of a request that changes nothing in its answer."""
    problems = []
    if min_regime_bars and method not in _WAITING:
        problems.append(f"min_regime_bars has no effect with method={method}.")
    if include_series and method not in _WITH_SERIES:
        problems.append(f"include_series has no effect with method={method}.")
    elif include_series and detail != "full":
        problems.append("include_series has no effect without detail=full.")
    return problems


def settings_used(method: str, request: Request) -> Dict[str, Any]:
    waiting = {"min_regime_bars": request.min_regime_bars} if method in _WAITING else {}
    return {**waiting, **(request.methods if method == "all" else request.methods[method])}
