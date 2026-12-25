"""Volatility methods with their parameters. The defaults listed here are the ones in use."""

import difflib
from typing import Any, Dict, List, Mapping, Optional

from ..shared.constants import MAX_HISTORY_BARS
from ..shared.validators import unknown_mapping_keys_error
from ..utils.coercion import UNPARSED_BOOL, exact_integer, finite_real, parse_bool_like
from .forecast_registry import (
    ForecastRegistry,
    get_forecast_method_availability_snapshot,
)
from .requests import (
    DEFAULT_VOLATILITY_PROXY,
    VOLATILITY_METHODS,
    VOLATILITY_PROXY_METHODS,
    VOLATILITY_PROXY_VALUES,
)

RANGE_METHODS = ("parkinson", "gk", "rs", "yang_zhang")
WINDOW_METHODS = (*RANGE_METHODS, "rolling_std", "realized_kernel")
GARCH_METHODS = ("garch", "egarch", "gjr_garch", "garch_t", "egarch_t", "gjr_garch_t", "figarch")
KERNELS = ("tukey_hanning", "bartlett", "triangular", "parzen", "parzen_bartlett")
GARCH_MIN_RETURNS = 100


def _param(name: str, kind: str, default: Any, description: str) -> Dict[str, Any]:
    return {"name": name, "type": kind, "default": default, "description": description}


_LOOKBACK = _param(
    "lookback", "int", None, "Closed bars to use. By default at least 2,000, and at least four weeks.",
)
_TIME_OF_DAY = _param(
    "time_of_day", "bool", True,
    "Allow for how much the price usually moves at each hour, after pauses and on weekends. On D1, only weekends count.",
)


def _window_params(bars: int) -> List[Dict[str, Any]]:
    return [_param("window", "int", bars, "Latest bars to average. Shorter histories use what they have.")]


def _garch_params(method: str) -> List[Dict[str, Any]]:
    params = [
        _param("fit_bars", "int", 2000, "Latest returns used to fit the model."),
        _param("p", "int", 1, "Number of past shocks in the model."),
        _param("q", "int", 1, "Number of past variances in the model."),
        _param("mean", "str", "Zero", "Average return: 'Zero' or 'Constant'."),
    ]
    if not method.endswith("_t"):
        params.append(_param("dist", "str", "normal", "Distribution of the shocks: normal, studentst, skewt or ged."))
    if method.startswith(("egarch", "gjr_garch")):
        params.append(_param("o", "int", 1, "Number of asymmetry terms, which let falls and rises count differently."))
    return params


_DIRECT_METHODS: Dict[str, tuple[str, List[Dict[str, Any]]]] = {
    "adaptive": (
        "Average of squared returns that favours recent bars and leaves nothing to tune. The default.", [],
    ),
    "ewma": ("Exponentially weighted average of squared returns (RiskMetrics style).", [
        _param("lambda_", "float", 0.98, "Weight of each older return relative to the next one (0-1)."),
        _param("halflife", "float", None, "Bars after which a return counts half. Replaces lambda_."),
    ]),
    "parkinson": ("Parkinson estimator from highs and lows.", _window_params(100)),
    "gk": ("Garman-Klass estimator from open, high, low and close.", _window_params(100)),
    "rs": ("Rogers-Satchell estimator, which allows for a trend inside the bar.", _window_params(100)),
    "yang_zhang": ("Yang-Zhang estimator, which treats opening gaps and price ranges separately.", _window_params(100)),
    "rolling_std": ("Standard deviation of the latest returns.", _window_params(100)),
    "realized_kernel": ("Realized kernel, which corrects in part for returns that reverse in the next bars.", [
        *_window_params(150),
        _param("kernel", "str", "tukey_hanning", "Kernel: tukey_hanning, bartlett, triangular or parzen."),
        _param(
            "bandwidth", "int", 1,
            "Following bars whose reversals are corrected in part, with 1 those of the next bar by half. More bars correct "
            "more, but make the result noisier.",
        ),
    ]),
    "har_rv": ("HAR model: mixes the realized variance of the last hour, day, week, month and all history.", [
        _param(
            "rv_timeframe", "str", None,
            "Short bars used to measure realized variance. By default M5, but M15 for D1 and longer, and M1 below M5.",
        ),
        _param(
            "days", "int", 180,
            f"Calendar days of short bars used to fit the model, as far back as {MAX_HISTORY_BARS:,} bars reach.",
        ),
        _param("window_w", "int", 5, "Trading days in the weekly average."),
        _param("window_m", "int", 22, "Trading days in the monthly average."),
    ]),
    "garch": ("GARCH: volatility comes in clusters and returns to its average.", _garch_params("garch")),
    "egarch": ("Exponential GARCH, where falls and rises can count differently.", _garch_params("egarch")),
    "gjr_garch": ("GJR-GARCH, where falls can raise volatility more than rises.", _garch_params("gjr_garch")),
    "garch_t": ("GARCH that expects extreme returns (Student-t).", _garch_params("garch_t")),
    "egarch_t": ("EGARCH that expects extreme returns (Student-t).", _garch_params("egarch_t")),
    "gjr_garch_t": ("GJR-GARCH that expects extreme returns (Student-t).", _garch_params("gjr_garch_t")),
    "figarch": ("FIGARCH, where shocks fade very slowly.", _garch_params("figarch")),
}
_PROXY_DESCRIPTIONS = {
    "arima": "ARIMA model of a volatility proxy.",
    "sarima": "ARIMA model of a volatility proxy with a season of your choice. Slow with long seasons.",
    "ets": "Exponential smoothing of a volatility proxy.",
    "theta": "Theta method applied to a volatility proxy.",
}
# Volatility returns to normal instead of following a trend. Seasons are off because the
# time of day is already allowed for.
_ETS_TREND = _param("trend", "str", "none", "Trend: auto, add, mul or none.")
_SEASONALITY = _param(
    "seasonality", "int", None,
    "Bars after which a pattern repeats, or 0 for none. By default only a day, and only with time_of_day=false.",
)
_ENSEMBLE_PARAMS = [
    _param(
        "methods", "list[str]", [],
        "Methods to combine. By default adaptive, har_rv (without lookback) and egarch (with arch installed).",
    ),
    _param("aggregator", "str", "mean", "How to combine them: mean, median or weighted."),
    _param("weights", "list[float]", [], "One positive weight per method, for aggregator=weighted only."),
    _param("expose_components", "bool", True, "Show the forecast of each method."),
    _param("method_params", "dict", {}, "Parameters for single methods, by method name."),
]
_CONCEPTS = {
    "close_to_close": "rolling_std",
    "historical": "rolling_std",
    "historical_volatility": "rolling_std",
    "realized": "realized_kernel",
    "realized_volatility": "realized_kernel",
    "standard_deviation": "rolling_std",
    "stddev": "rolling_std",
}


def listed_methods(methods: Any) -> List[str]:
    """Read the names in a list, or in a text with commas or spaces, without repeats."""
    names = methods.replace(",", " ").split() if isinstance(methods, str) else methods if isinstance(methods, (list, tuple)) else []
    return list(dict.fromkeys(name for item in names if (name := str(item).strip().lower())))


def har_lookback_error(method: str, params: Mapping[str, Any], lookback: Optional[int]) -> Optional[Dict[str, Any]]:
    """Explain that HAR-RV measures its history in days, if a number of bars was asked for."""
    asked = lookback is not None or "lookback" in params
    if method == "ensemble":
        nested = params.get("method_params")
        own = nested.get("har_rv") if isinstance(nested, dict) else None
        asked = asked or (isinstance(own, dict) and "lookback" in own)
        asked = asked and "har_rv" in listed_methods(params.get("methods"))
    elif method != "har_rv":
        return None
    if not asked:
        return None
    return {
        "success": False,
        "error": (
            "HAR-RV does not accept lookback because its fit history is built from intraday bars over a "
            "calendar-day window. Omit lookback and set params.days (and optionally params.rv_timeframe) instead."
        ),
        "error_code": "har_rv_lookback_unsupported",
        "remediation": "Remove lookback and use params.days to set the calendar days used for the fit.",
    }


def method_params(method: str) -> List[Dict[str, Any]]:
    """Every parameter that a method accepts."""
    if method == "ensemble":
        return [*_ENSEMBLE_PARAMS, _LOOKBACK, _TIME_OF_DAY]
    if method in VOLATILITY_PROXY_METHODS:
        # The alpha of ARIMA sets confidence bands, which volatility forecasts do not have.
        left_out = ("seasonality",) if method == "ets" else ("seasonality", "alpha")
        own = [
            _ETS_TREND if method == "ets" and param["name"] == "trend" else param
            for param in ForecastRegistry.get(method).PARAMS if param["name"] not in left_out
        ]
        return [*own, *([] if method == "arima" else [_SEASONALITY]), _LOOKBACK, _TIME_OF_DAY]
    own = _DIRECT_METHODS[method][1]
    return [*own, _TIME_OF_DAY] if method == "har_rv" else [*own, _LOOKBACK, _TIME_OF_DAY]


def setting_types(method: str) -> Dict[str, str]:
    """All settings that the params of a method can have, with their types."""
    types = {str(param["name"]): str(param["type"]) for param in method_params(method)}
    return {**types, "proxy": "str"} if method in (*VOLATILITY_PROXY_METHODS, "ensemble") else types


def describe_methods(*, arch_available: bool) -> Dict[str, Any]:
    """List the methods for the public catalogue."""
    installed = get_forecast_method_availability_snapshot()
    methods: List[Dict[str, Any]] = []
    for name in VOLATILITY_METHODS:
        row: Dict[str, Any] = {"method": name, "available": True, "requires": []}
        if name in VOLATILITY_PROXY_METHODS:
            row["description"] = _PROXY_DESCRIPTIONS[name]
            row["available"] = bool(installed.get(name, False))
            if not row["available"]:
                row["requires"] = list(ForecastRegistry.get(name).required_packages)
            row.update(valid_proxies=list(VOLATILITY_PROXY_VALUES), default_proxy=DEFAULT_VOLATILITY_PROXY)
        elif name == "ensemble":
            row["description"] = "Combination of several volatility methods."
        else:
            row["description"] = _DIRECT_METHODS[name][0]
            if name in GARCH_METHODS and not arch_available:
                row.update(available=False, requires=["arch"])
        row["params"] = [dict(param) for param in method_params(name)]
        methods.append(row)
    return {"methods": methods}


def _whole_number(method: str, params: Dict[str, Any], key: str, minimum: int, maximum: int) -> None:
    try:
        params[key] = exact_integer(params[key])
    except ValueError:
        params[key] = None
    if params[key] is None or not minimum <= params[key] <= maximum:
        raise ValueError(f"{method} {key} must be an integer between {minimum} and {maximum:,}.")


def _flag(params: Dict[str, Any], key: str) -> None:
    params[key] = parse_bool_like(params[key])
    if params[key] is UNPARSED_BOOL:
        raise ValueError(f"{key} must be true or false.")


def _check_values(method: str, params: Dict[str, Any]) -> None:
    limits = {
        "window": (2 if method in ("rolling_std", "yang_zhang", "realized_kernel") else 1, MAX_HISTORY_BARS),
        "fit_bars": (GARCH_MIN_RETURNS, MAX_HISTORY_BARS), "bandwidth": (1, MAX_HISTORY_BARS),
        "days": (1, 10_000), "window_w": (2, 10_000), "window_m": (3, 10_000),
        # A fit takes about 0.4 s with 20 past shocks, 3 s with 60, and hours with a typing error.
        "p": (0, 20), "q": (0, 20), "o": (0, 20),
    }
    if method not in VOLATILITY_PROXY_METHODS:
        for key in limits.keys() & params.keys():
            _whole_number(method, params, key, *limits[key])
    for key in {"time_of_day", "expose_components"} & params.keys():
        _flag(params, key)
    if method == "har_rv" and not params["window_w"] < params["window_m"]:
        raise ValueError("HAR-RV requires window_w < window_m.")
    if method == "realized_kernel":
        params["kernel"] = str(params["kernel"]).strip().lower()
        if params["kernel"] not in KERNELS:
            raise ValueError("Unknown realized kernel. Use tukey_hanning, bartlett, triangular or parzen.")
    if method in GARCH_METHODS:
        params["mean"] = str(params["mean"]).strip().capitalize()
        if params["mean"] not in ("Zero", "Constant"):
            raise ValueError("GARCH mean must be Zero or Constant.")
        if method.endswith("_t"):
            params["dist"] = "studentst"
    if method == "ewma":
        for key, low, high in (("halflife", 0.0, float("inf")), ("lambda_", 0.0, 1.0)):
            value = finite_real(params[key])
            if params[key] is not None and (value is None or not low < value < high):
                limits = "greater than 0" if key == "halflife" else "strictly between 0 and 1"
                raise ValueError(f"EWMA {key} must be finite and {limits}.")
            params[key] = value


def method_settings(method: str, given: Mapping[str, Any]) -> Dict[str, Any]:
    """Complete a request's parameters with the defaults and check them.

    Raises ValueError for a value that the method cannot use.
    """
    settings = {param["name"]: param["default"] for param in method_params(method) if "default" in param}
    settings.update({key: value for key, value in given.items() if value is not None or key not in settings})
    _check_values(method, settings)
    return settings


def unknown_params_error(method: str, given: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Explain which parameters a method does not know. Whoever runs an unknown method explains that."""
    if method not in VOLATILITY_METHODS:
        return None
    return unknown_mapping_keys_error(given, setting_types(method), subject=f"{method} params")


def unknown_method_error(method: Any) -> Dict[str, Any]:
    """Explain why a name is not a volatility method, and suggest the closest one."""
    from .forecast_methods import get_method_supports

    name = str(method).strip()
    key = name.lower()
    valid = sorted(VOLATILITY_METHODS)
    spelled = key.replace("-", "_").replace(" ", "_")
    suggestion = _CONCEPTS.get(spelled) or next(iter(difflib.get_close_matches(spelled, valid, n=1, cutoff=0.55)), None)
    out: Dict[str, Any] = {"success": False, "valid_volatility_methods": valid}
    try:
        supports = get_method_supports(key)
    except Exception:
        supports = {}
    quantities = [name_ for name_ in ("price", "return", "volatility") if supports.get(name_)]
    if quantities:
        out.update(method=key, quantity="volatility", supported_quantities=quantities)
    if quantities and "volatility" not in quantities:
        return {
            **out,
            "error": (
                f"Method '{name}' does not support quantity='volatility'. Supported quantities: "
                f"{', '.join(quantities)}. Use forecast_volatility_estimate with a volatility method "
                "such as adaptive, garch, har_rv or ensemble."
            ),
            "error_code": "unsupported_quantity_method",
        }
    hint = f" Did you mean: {suggestion}?" if suggestion else ""
    if suggestion:
        out["suggested_method"] = suggestion
    if quantities:
        out["error"] = (
            f"Method '{name}' is registered for forecast_generate but is not a forecast_volatility_estimate "
            f"method. Use one of: {', '.join(valid)}.{hint}"
        )
        out["error_code"] = "unsupported_volatility_method"
        return out
    out["error"] = f"Invalid volatility method: {name}. Use one of: {', '.join(valid)}.{hint}"
    out["error_code"] = "invalid_volatility_method"
    return out
