"""Validate filter controls before fetching or transforming observations."""

from typing import Any

from ..coercion import exact_integer, finite_real
from .base import DenoiseParameterError

_INTEGER_MINIMUMS = {
    "span": 1, "window": 1, "period": 2, "order": 1, "polyorder": 0, "padlen": 0,
    "fast": 1, "slow": 1, "level": 1, "it": 0, "n_iter": 1, "trials": 1,
    "seasonal": 3, "trend": 3, "low_pass": 3, "max_imfs": 1, "random_state": 0,
    "k": 1, "init": 0, "dc": 0, "components": 1,
}
_WINDOW_MINIMUMS = {"preaverage": 2, "ssa": 2, "savgol": 3, "hampel": 3, "beta": 3}
_NULLABLE_COUNTS = {"padlen", "level", "seasonal", "trend", "low_pass", "random_state", "components"}
# A single context window is limited to the public candle history budget.
# Dense solves, adaptive covariance updates and iterative fits need lower caps.
_MAX_HISTORY = 100_000
COUNT_LIMITS = {
    **{(method, "window"): _MAX_HISTORY for method in (
        "sma", "median", "kama", "preaverage", "hampel", "beta", "ssa",
    )},
    **{(method, "period"): _MAX_HISTORY for method in ("stl", "supersmoother")},
    **{(method, "n_iter"): 1_000 for method in ("tv", "beta", "l1_trend")},
    ("loess", "it"): 100,
    ("butterworth", "padlen"): _MAX_HISTORY,
    ("butterworth", "order"): 32,
    ("whittaker", "order"): 16,
    ("lms", "order"): 4_096,
    ("rls", "order"): 256,
    ("savgol", "window"): 4_095,
    ("savgol", "polyorder"): 12,
    ("wavelet_packet", "level"): 16,  # 65,536 terminal nodes
    ("vmd", "k"): 256,
    ("eemd", "trials"): 1_000,
    ("ceemdan", "trials"): 1_000,
}
_WORKSPACE_BYTES = 256 * 1024**2

_POSITIVE = {
    "alpha", "sigma", "sigma_r", "sigma_s", "truncate", "n_sigmas", "eps", "weight", "rho",
    "tol", "frac", "keep_ratio", "threshold_scale", "measurement_var",
}
_NONNEGATIVE = {"tau", "lamb", "noise_strength", "threshold", "process_var", "initial_cov"}
_INTERVALS = {
    "cutoff_ratio": (0., 1.), "beta": (0., 2.), "leak": (0., 1.),
    "lambda_": (0.9, 0.999), "mu": (1e-4, 1.5),
}
_THRESHOLD_MODES = ("soft", "hard", "greater", "less", "garrote", "garotte")
_BUTTERWORTH_ALIASES = {
    "l": "low", "lp": "low", "lowpass": "low",
    "h": "high", "hp": "high", "highpass": "high",
    "bp": "bandpass", "band": "bandpass", "pass": "bandpass",
    "bs": "bandstop", "bands": "bandstop", "stop": "bandstop",
}
PARAMETER_CHOICES = {
    ("butterworth", "btype"): ("low", "high", "bandpass", "bandstop"),
    ("preaverage", "space"): ("level", "log"),
    ("stl", "component"): ("trend", "seasonal", "resid", "trend+seasonal", "trend_seasonal", "trend+resid", "trend_resid"),
    ("savgol", "mode"): ("interp", "mirror", "constant", "nearest", "wrap"),
    ("gaussian", "mode"): ("nearest", "reflect", "constant", "mirror", "wrap", "grid-mirror", "grid-constant", "grid-wrap"),
    ("wavelet", "mode"): _THRESHOLD_MODES,
    ("wavelet_packet", "mode"): _THRESHOLD_MODES,
}


def require_filter_inputs(method: str, params: dict[str, Any]) -> None:
    """Check mandatory inputs at execution boundaries; allow incomplete presets."""
    if method == "stl" and params.get("period") is None:
        raise DenoiseParameterError(method, "period", None, "STL requires a 'period' parameter of at least 2")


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
        if name in _INTEGER_MINIMUMS or name in {"keep_imfs", "drop_imfs", "keep_modes", "drop_modes"}:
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
        if name in _POSITIVE and value <= 0:
            raise DenoiseParameterError(method, name, raw, "a positive number")
        if name in _NONNEGATIVE and value < 0:
            raise DenoiseParameterError(method, name, raw, "a nonnegative number")
        if name in {"frac", "keep_ratio"} and value > 1:
            raise DenoiseParameterError(method, name, raw, "a fraction in (0, 1]")
        if name in _INTERVALS:
            low, high = _INTERVALS[name]
            if not low <= value <= high:
                raise DenoiseParameterError(method, name, raw, f"{low} <= {name} <= {high}")
        if name == "nu" and value < 1:
            raise DenoiseParameterError(method, name, raw, "nu >= 1")
        if name == "delta":
            minimum = 1e-6 if method == "rls" else 0.
            if value < minimum:
                raise DenoiseParameterError(method, name, raw, f"delta >= {minimum}")
        params[name] = value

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
        minimum = _INTEGER_MINIMUMS[name]
        if name == "window":
            minimum = _WINDOW_MINIMUMS.get(method, minimum)
        maximum = {"init": 2, "dc": 1, "random_state": 2**32 - 1}.get(name, 2**31 - 1)
        maximum = COUNT_LIMITS.get((method, name), maximum)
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
    family = "modes" if method == "vmd" else "imfs"
    keep, drop = f"keep_{family}", f"drop_{family}"
    for name in (keep, drop):
        if name in params:
            try:
                params[name] = mode_indices(params[name])
            except ValueError as exc:
                raise DenoiseParameterError(method, name, params[name], "distinct integer indices") from exc
    if params.get(keep) and params.get(drop):
        raise DenoiseParameterError(method, keep, params[keep], f"omit {drop} when specifying {keep}")
    if (params.get(keep) or params.get(drop)) and params.get("keep_ratio") not in (None, "auto"):
        raise DenoiseParameterError(method, "keep_ratio", params["keep_ratio"], "omit when selecting modes explicitly")


def validate_decomposition_workspace(method: str, size: int, **controls: int) -> None:
    """Bound the major backend arrays, including full-SVD fallback storage."""
    if method == "vmd":
        # vmdpy retains 500 iterations of complex spectra and dual variables
        # on the mirrored, even-length signal, plus the frequency history.
        key = "k"
        modes = controls[key]
        length = 2 * (size + size % 2)
        estimate = 500 * (16 * length * (modes + 1) + 8 * modes)
    elif method == "ssa":
        key = "window"
        window = controls[key]
        estimate = 4 * 8 * window * (size - window + 1)
    else:
        # PyEMD retains per-trial IMFs. CEEMDAN also decomposes the noise
        # independently of the requested reconstruction rank.
        key = "trials"
        modes = controls["max_imfs"] + 1
        if method == "ceemdan":
            modes = max(modes, size.bit_length() + 1)
        estimate = 2 * 8 * size * modes * controls[key]
    if estimate > _WORKSPACE_BYTES:
        raise DenoiseParameterError(
            method, key, controls[key],
            f"estimated workspace <= {_WORKSPACE_BYTES // 1024**2} MiB for {size} samples; "
            f"reduce {key} or request fewer samples",
        )
