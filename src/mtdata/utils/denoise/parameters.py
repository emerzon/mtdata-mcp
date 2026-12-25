"""Validate filter controls before fetching or transforming observations."""

from typing import Any

from ..coercion import exact_integer, finite_real
from .base import DenoiseParameterError

_INTEGER_MINIMUMS = {
    "span": 1, "window": 1, "period": 2, "order": 1, "polyorder": 0, "padlen": 0,
    "fast": 1, "slow": 1, "level": 1, "it": 0, "n_iter": 1,
    "seasonal": 3, "trend": 3, "low_pass": 3, "max_imfs": 1,
    "components": 1,
}
_WINDOW_MINIMUMS = {"ssa": 2, "savgol": 3, "hampel": 3, "beta": 3, "loess": 4}
_NULLABLE_COUNTS = {"padlen", "level", "seasonal", "trend", "low_pass"}
# A single context window is limited to the public candle history budget.
# Dense solves and iterative fits need lower caps.
_MAX_HISTORY = 100_000
COUNT_LIMITS = {
    **{(method, "window"): _MAX_HISTORY for method in (
        "sma", "median", "kama", "hampel", "beta", "ssa",
    )},
    **{(method, "period"): _MAX_HISTORY for method in ("stl", "supersmoother")},
    **{(method, "n_iter"): 1_000 for method in ("tv", "beta", "l1_trend")},
    ("loess", "it"): 100,
    ("butterworth", "padlen"): _MAX_HISTORY,
    ("butterworth", "order"): 32,
    ("whittaker", "order"): 16,
    ("savgol", "window"): 4_095,
    ("loess", "window"): 4_095,
    ("savgol", "polyorder"): 12,
    ("wavelet_packet", "level"): 16,  # 65,536 terminal nodes
}
_WORKSPACE_BYTES = 256 * 1024**2
# Up to this, 2,000 closes are within 0.1 usual one-bar moves of the exact curve. Beyond it, whittaker returned up to 1e18.
_STIFFEST_CURVE = 1e13

_POSITIVE = {
    "alpha", "sigma", "sigma_r", "sigma_s", "truncate", "n_sigmas", "eps", "weight", "rho",
    "tol", "threshold_scale", "measurement_var", "process_var",
}
_NONNEGATIVE = {"lamb", "threshold", "delta"}
_INTERVALS = {"cutoff_ratio": (0., 1.), "beta": (0., 2.)}
_THRESHOLD_MODES = ("soft", "hard", "greater", "less", "garrote", "garotte")
_BUTTERWORTH_ALIASES = {
    "l": "low", "lp": "low", "lowpass": "low",
    "h": "high", "hp": "high", "highpass": "high",
    "bp": "bandpass", "band": "bandpass", "pass": "bandpass",
    "bs": "bandstop", "bands": "bandstop", "stop": "bandstop",
}
PARAMETER_CHOICES = {
    ("butterworth", "btype"): ("low", "high", "bandpass", "bandstop"),
    ("stl", "component"): ("trend", "seasonal", "resid", "trend+seasonal", "trend_seasonal", "trend+resid", "trend_resid"),
    ("savgol", "mode"): ("interp", "mirror", "constant", "nearest", "wrap"),
    ("gaussian", "mode"): ("nearest", "reflect", "constant", "mirror", "wrap", "grid-mirror", "grid-constant", "grid-wrap"),
    ("wavelet", "mode"): _THRESHOLD_MODES,
    ("wavelet_packet", "mode"): _THRESHOLD_MODES,
}


def count_range(method: str, name: str) -> tuple[int, int] | None:
    """The smallest and the largest value of a setting that counts something."""
    if name not in _INTEGER_MINIMUMS:
        return None
    minimum = _WINDOW_MINIMUMS.get(method, 1) if name == "window" else _INTEGER_MINIMUMS[name]
    return minimum, COUNT_LIMITS.get((method, name), 2**31 - 1)


def require_filter_inputs(method: str, params: dict[str, Any]) -> None:
    """Check mandatory inputs at execution boundaries; allow incomplete presets."""
    if method == "stl" and params.get("period") is None:
        raise DenoiseParameterError(
            method, "period", None,
            "a whole number of at least 2, the length of the repeating pattern in bars, such as 24 for the day on H1",
        )


def validate_choices(method: str, params: dict[str, Any]) -> None:
    for name, raw in params.items():
        choices = PARAMETER_CHOICES.get((method, name))
        if choices is None:
            continue
        value = raw.strip().lower() if isinstance(raw, str) else ""
        if name == "btype":
            value = _BUTTERWORTH_ALIASES.get(value, value)
        if value not in choices:
            raise DenoiseParameterError(method, name, raw, "one of " + ", ".join(choices))
        params[name] = value
    if method == "butterworth":
        band = params["btype"] in {"bandpass", "bandstop"}
        if band != isinstance(params["cutoff"], list):
            expected = "two frequencies" if band else "a single frequency"
            raise DenoiseParameterError(method, "cutoff", params["cutoff"], f"{expected} for {params['btype']}")


def validate_scalars(method: str, params: dict[str, Any], defaults: dict[str, Any]) -> None:
    """Keep automatic settings distinct from explicitly supplied finite numbers."""
    for name, raw in params.items():
        default = defaults[name]
        if isinstance(default, bool):
            if not isinstance(raw, bool):
                raise DenoiseParameterError(method, name, raw, "true or false")
            continue
        if name in _INTEGER_MINIMUMS or name in {"keep_imfs", "drop_imfs"}:
            continue
        if isinstance(default, str) and default != "auto":
            continue
        if raw is None and (default is None or default == "auto"):
            if default == "auto":
                params[name] = "auto"
            continue
        if default == "auto" and isinstance(raw, str) and raw == "auto":
            continue
        if name == "cutoff" and isinstance(raw, (list, tuple)):
            pair = [finite_real(item) for item in raw]
            if len(pair) != 2 or None in pair or not 0 < pair[0] < pair[1] < 1:
                raise DenoiseParameterError(method, name, raw, "two frequencies with 0 < low < high < 1")
            params[name] = pair
            continue
        value = finite_real(raw)
        if value is None:
            raise DenoiseParameterError(method, name, raw, "a finite number")
        if name == "cutoff" and not 0 < value < 1:
            raise DenoiseParameterError(method, name, raw, "0 < cutoff < 1, a share of the fastest wave, which lasts 2 bars")
        if name in _POSITIVE and value <= 0:
            raise DenoiseParameterError(method, name, raw, "a positive number")
        if name in _NONNEGATIVE and value < 0:
            raise DenoiseParameterError(method, name, raw, "a nonnegative number")
        if name in _INTERVALS:
            low, high = _INTERVALS[name]
            if not low <= value <= high:
                raise DenoiseParameterError(method, name, raw, f"{low} <= {name} <= {high}")
        if name == "nu" and value < 1:
            raise DenoiseParameterError(method, name, raw, "nu >= 1")
        params[name] = value

    if "lamb" in params and params["lamb"] > (most := _STIFFEST_CURVE / 4 ** params.get("order", 2)):
        at = f" at order {params['order']}" if "order" in params else ""
        raise DenoiseParameterError(method, "lamb", params["lamb"], f"lamb <= {most:.3g}{at}")
    if method in {"bilateral", "gaussian"}:
        name = "sigma_s" if method == "bilateral" else "sigma"
        if params[name] * params["truncate"] > _MAX_HISTORY:
            raise DenoiseParameterError(
                method, name, params[name], f"{name} * truncate <= {_MAX_HISTORY} samples",
            )


def validate_counts(method: str, params: dict[str, Any]) -> None:
    """Canonicalize exact counts on the private, alias-resolved parameter copy."""
    for name, raw in params.items():
        if name not in _INTEGER_MINIMUMS:
            continue
        if raw is None and (name in _NULLABLE_COUNTS or (name == "period" and method == "stl")):
            continue
        if name == "max_imfs" and isinstance(raw, str) and raw == "auto":
            continue
        if name == "components":
            # SSA distinguishes an energy fraction (including float 1.0)
            # from a positive integer rank.
            fraction = finite_real(raw)
            if fraction is not None and (0 < fraction < 1 or (isinstance(raw, float) and fraction == 1)):
                params[name] = fraction
                continue
        minimum, maximum = count_range(method, name)
        try:
            value = exact_integer(raw)
        except ValueError:
            value = minimum - 1
        if not minimum <= value <= maximum:
            raise DenoiseParameterError(method, name, raw, f"an integer between {minimum} and {maximum}")
        params[name] = value

    if method == "kama" and params.get("fast", 2) > params.get("slow", 30):
        raise DenoiseParameterError(method, "fast", params.get("fast", 2), "fast <= slow")
    if method == "savgol" and params.get("polyorder", 2) >= params.get("window", 11):
        raise DenoiseParameterError(method, "polyorder", params.get("polyorder", 2), "polyorder < window")
    if method == "stl":
        for name in ("seasonal", "trend", "low_pass"):
            value = params.get(name)
            if value is None:
                continue
            if value % 2 == 0:
                raise DenoiseParameterError(method, name, value, "an odd integer")
            if name != "seasonal" and value <= (params.get("period") or 0):
                raise DenoiseParameterError(method, name, value, f"{name} > period")


def mode_indices(value: Any) -> list[int] | None:
    """Accept a scalar, a CSV string, or a sequence of distinct whole indices."""
    if value is None:
        return None
    if isinstance(value, str):
        value = value.replace(",", " ").split()
    values = value if isinstance(value, (list, tuple)) else [value]
    indices = [exact_integer(item) for item in values]
    if not indices or len(indices) != len(set(indices)):
        raise ValueError("Expected distinct mode indices.")
    return indices


def validate_selection(method: str, params: dict[str, Any]) -> None:
    for name in ("keep_imfs", "drop_imfs"):
        try:
            params[name] = mode_indices(params[name])
        except ValueError as exc:
            raise DenoiseParameterError(method, name, params[name], "distinct integer indices") from exc
    if params["keep_imfs"] and params["drop_imfs"]:
        raise DenoiseParameterError(method, "keep_imfs", params["keep_imfs"], "omit drop_imfs when specifying keep_imfs")


def validate_ssa_workspace(size: int, window: int) -> None:
    """Bound the major arrays, including full-SVD fallback storage."""
    if 4 * 8 * window * (size - window + 1) > _WORKSPACE_BYTES:
        raise DenoiseParameterError(
            "ssa", "window", window,
            f"estimated workspace <= {_WORKSPACE_BYTES // 1024**2} MiB for {size} samples; "
            "reduce window or request fewer samples",
        )
