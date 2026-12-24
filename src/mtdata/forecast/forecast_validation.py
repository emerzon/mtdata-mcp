"""
Forecast validation utilities and error handling.
"""

import difflib
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..utils.coercion import exact_integer, finite_real
from .forecast_methods import get_forecast_method_names, get_forecast_methods_snapshot

_ZERO_PHASE_DENOISE_WARNING = (
    "Zero-phase denoise uses future observations and is not usable for live trading."
)


def forecast_count(name: str, value: Any, *, minimum: int = 1, maximum: int = sys.maxsize) -> int:
    try:
        count = exact_integer(value)
    except ValueError:
        count = minimum - 1
    if not minimum <= count <= maximum:
        raise ValueError(f"{name} must be an integer between {minimum} and {maximum}.")
    return count


def analog_window(params: Dict[str, Any]) -> tuple[int, int]:
    return (
        forecast_count("window_size", params.get("window_size", 64), minimum=5),
        forecast_count("search_depth", params.get("search_depth", 5000)),
    )


def analog_overhead_bars(window_size: int, horizon: int) -> int:
    """Bars beyond the candidate starts: pattern tail, observed future and disjoint query."""
    return (2 * window_size) + horizon - 1


def ensemble_members(params: Dict[str, Any]) -> List[str]:
    """Names of the methods that an ensemble combines, each once."""
    given = params.get("methods")
    if given is None:
        return ["naive", "theta", "fourier_ols"]
    names = given.replace(",", " ").split() if isinstance(given, str) else given
    members = [str(name).strip().lower() for name in names] if isinstance(names, (list, tuple)) else []
    if not members or not all(members):
        raise ValueError("Ensemble methods must be a list of method names, for example naive,theta.")
    return list(dict.fromkeys(members))


def ensemble_mode(params: Dict[str, Any]) -> str:
    """How an ensemble weights its methods."""
    mode = str(params.get("mode") or "average").strip().lower()
    if mode not in ("average", "rmse_weighted"):
        raise ValueError("Ensemble mode must be average or rmse_weighted.")
    return mode


def ensemble_cv_window(params: Dict[str, Any], method_count: int, horizon: int) -> tuple[int, int]:
    """Use the same walk-forward budget for fetching history and fitting weights."""
    counts = []
    for key, default in (("cv_points", max(6, method_count * 2)), ("min_train_size", max(30, horizon * 3))):
        try:
            value = exact_integer(params.get(key, default))
        except ValueError:
            value = 0
        if value < 1:
            raise ValueError(f"Ensemble {key} must be a positive integer.")
        counts.append(value)
    return counts[0], counts[1]


def forecast_parameter_error(method: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Validate constructor keys consistently for generation and strategy research."""
    from mtdata.shared.error_envelope import build_error_payload

    from ..shared.validators import unknown_mapping_keys_error
    from .forecast_methods import get_method_param_names
    from .forecast_registry import ForecastRegistry

    allowed = get_method_param_names(method)
    if method == "statsforecast" or method.startswith("sf_"):
        from .methods.statsforecast import statsforecast_model_parameters

        model_name = params.get("model_name") or getattr(ForecastRegistry.get_class(method), "CAPABILITY_SELECTOR_VALUE", "AutoARIMA")
        try:
            model_parameters = statsforecast_model_parameters(str(model_name))
        except ValueError as exc:
            return build_error_payload(str(exc), code="invalid_forecast_model")
        allowed = ("model_name", *(p["name"] for p in model_parameters))
        missing = [p["name"] for p in model_parameters if p.get("required") and p["name"] not in params]
        if missing:
            return build_error_payload(
                f"StatsForecast {model_name} requires params: {', '.join(missing)}.",
                code="missing_forecast_parameter",
                details={"missing_parameters": missing, "model_name": model_name},
                remediation="Supply the required constructor parameters in params.",
            )
    return unknown_mapping_keys_error(params, allowed, subject=f"forecast params for method '{method}'")


def attach_denoise_causality_disclosure(
    payload: Dict[str, Any],
    denoise_spec: Any,
) -> None:
    if not isinstance(denoise_spec, dict):
        return
    method = str(denoise_spec.get("method") or "").strip().lower()
    if not method or method == "none":
        return
    causality = str(denoise_spec.get("causality") or "causal").strip().lower()
    payload["denoise_causality"] = causality
    payload["denoise_live_safe"] = causality != "zero_phase"
    if causality != "zero_phase":
        return

    payload["denoise_usage"] = "research_only"
    payload["history_policy_ok"] = False
    payload["history_policy_reason"] = "zero_phase_denoise_uses_future_observations"
    warnings = payload.get("warnings")
    if not isinstance(warnings, list):
        warnings = []
    if _ZERO_PHASE_DENOISE_WARNING not in warnings:
        warnings.append(_ZERO_PHASE_DENOISE_WARNING)
    payload["warnings"] = warnings


def finite_forecast_array(values: Any, shape: tuple[int, ...]) -> Optional[np.ndarray]:
    """Check the original observations before NumPy can turn flags into numbers."""
    try:
        if np.ma.is_masked(values) or (
            isinstance(values, (list, tuple)) and any(np.ma.is_masked(row) for row in values)
        ):
            return None
        raw = np.asarray(values, dtype=object)
        if raw.shape != shape:
            return None
        path = np.fromiter((finite_real(value) for value in raw.flat), dtype=float).reshape(shape)
    except (ValueError, TypeError, OverflowError):
        return None
    return path if np.isfinite(path).all() else None


def forecast_interval_paths(bounds: Any, points: Any) -> Optional[np.ndarray]:
    """Require one finite band containing each validated point in the same units."""
    if bounds is None or not len(points):
        return None
    paths = finite_forecast_array(bounds, (2, len(points)))
    if paths is None or not ((paths[0] <= points) & (points <= paths[1])).all():
        return None
    return paths


def matches_forecast_horizon(payload: Dict[str, Any], horizon: int) -> bool:
    """Legacy outputs may omit the horizon; a declared one must match exactly."""
    try:
        return exact_integer(payload.get("horizon", horizon)) == horizon
    except ValueError:
        return False


def _feature_columns(value: Any) -> Optional[List[str]]:
    if not isinstance(value, (list, tuple)) or any(not isinstance(s, str) or not s.strip() for s in value):
        return None
    return list(value) if len(set(value)) == len(value) else None


def validated_feature_usage(
    result: Dict[str, Any], *, horizon: int,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Verify the same prepared inputs and adapter evidence in inference and backtests."""
    diagnostics = result.get("diagnostics")
    if not isinstance(diagnostics, dict):
        return None, "forecast diagnostics are missing"
    prepared = diagnostics.get("feature_preparation")
    consumed = diagnostics.get("feature_consumption")
    if not isinstance(prepared, dict):
        return None, "feature preparation diagnostics are missing"
    if not isinstance(consumed, dict):
        return None, "runtime feature-consumption attestation is missing"
    if consumed.get("status") != "consumed":
        return None, "runtime feature-consumption status is not consumed"
    for kind in ("historical", "future"):
        if consumed.get(f"{kind}_consumed") is not True:
            return None, f"{kind} exogenous inputs were not attested as consumed"
    try:
        count = exact_integer(prepared.get("n_features"))
        consumed_count = exact_integer(consumed.get("n_features"))
        historical_rows = exact_integer(consumed.get("historical_rows"))
        target_points = exact_integer(diagnostics.get("target_points_used"))
        future_rows = exact_integer(consumed.get("future_rows"))
    except ValueError:
        return None, "runtime feature-consumption row or column counts are invalid"
    selected = _feature_columns(prepared.get("selected_columns"))
    if not selected or len(selected) != count:
        return None, "selected feature columns do not match prepared feature count"
    if consumed_count != count:
        return None, "adapter feature count differs from prepared feature count"
    adapter = _feature_columns(consumed.get("adapter_columns"))
    if adapter != [f"x{index}" for index in range(count)]:
        return None, "adapter columns do not match generic feature identity"
    if target_points <= 0 or historical_rows != target_points:
        return None, "historical exogenous row count differs from target row count"
    if future_rows != horizon:
        return None, "future exogenous row count differs from forecast horizon"

    usage = {
        "status": "consumed", "historical_consumed": True, "future_consumed": True,
        "historical_rows": historical_rows, "future_rows": future_rows, "n_features": count,
        "adapter_columns": adapter, "selected_columns": selected,
    }
    for key in ("include_columns", "indicator_columns", "calendar_columns"):
        columns = _feature_columns(prepared.get(key))
        if columns is None:
            return None, "prepared feature column categories are malformed"
        usage[key] = columns
    if usage["include_columns"] or usage["indicator_columns"]:
        try:
            lag = exact_integer(prepared.get("observed_feature_lag_bars"))
        except ValueError:
            lag = None
        if lag != 1:
            return None, "observed feature lag policy is missing or inconsistent"
        policy = prepared.get("observed_future_policy")
        if policy != "carry_forward" and not (horizon == 1 and policy == "next_bar_last_observation"):
            return None, "observed future feature policy is missing or inconsistent"
        usage.update(observed_feature_lag_bars=lag, observed_future_policy=policy)
    for key in ("dimred_method", "dimred_n_features"):
        if prepared.get(key) is not None:
            usage[key] = prepared[key]
    return usage, None


def observed_volatility(
    payload: Any, keys: tuple[str, ...], *, horizon: int,
) -> Optional[float]:
    """Read an observed sigma at the requested horizon, including genuine zeros."""
    if not isinstance(payload, dict) or payload.get("error") or payload.get("success", True) is not True:
        return None
    if str(payload.get("status", "")).lower() in {"failed", "error", "omitted", "partial"}:
        return None
    if not matches_forecast_horizon(payload, horizon):
        return None
    for key in keys:
        raw = payload.get(key)
        if raw is not None:
            sigma = finite_real(raw)
            return sigma if sigma is not None and sigma >= 0 else None
    return None


def forecast_history_blocked(payload: Dict[str, Any]) -> bool:
    """Recognize an explicit history failure in either forecast detail format."""
    window = payload.get("data_window")
    return (
        payload.get("history_policy_ok") is False
        or payload.get("denoise_live_safe") is False
        or payload.get("denoise_usage") == "research_only"
        or payload.get("last_price_stale") is True
        or payload.get("last_observation_stale") is True
        or payload.get("data_stale") is True
        or (isinstance(window, dict) and window.get("last_observation_stale") is True)
    )


def forecast_direction_blocked(payload: Dict[str, Any]) -> bool:
    """Recognize explicit suppressions without requiring flags on legacy results."""
    context = payload.get("forecast_vs_last_price")
    if isinstance(context, dict) and (
        context.get("direction_suppressed_reason")
        or context.get("direction_status") in ("unconfirmed", "suppressed")
        or (
            context.get("direction") != "neutral"
            and (context.get("direction_actionable", True) is not True
                 or context.get("direction_interval_excludes_last_price") is False)
        )
    ):
        return True
    return (
        forecast_history_blocked(payload)
        or forecast_calibration_blocked(payload)
        or payload.get("signal_status") == "not_actionable"
        or payload.get("forecast_status") == "non_informative"
        or payload.get("path_flat") is True
        or bool(payload.get("truncated"))
    )


def terminal_price_interval(
    lower: Any, upper: Any, *, steps: int,
) -> Optional[Tuple[float, float]]:
    """Read paired price bounds without combining steps or skipping a missing endpoint."""
    if not steps or not isinstance(lower, list) or not isinstance(upper, list):
        return None
    bounds = finite_forecast_array((lower, upper), (2, steps))
    if bounds is None or np.any(bounds[0] > bounds[1]):
        return None
    return float(bounds[0, -1]), float(bounds[1, -1])


def forecast_calibration_blocked(payload: Dict[str, Any]) -> bool:
    """A positive summary flag cannot override an explicit calibration failure."""
    counts: Dict[str, int] = {}
    for source in (payload, payload.get("conformal")):
        if source is None:
            continue
        if not isinstance(source, dict):
            return True
        usage = str(source.get("interval_usage") or "").strip().lower()
        if (
            source.get("calibration_sufficient", True) is not True
            or source.get("calibration_complete", True) is not True
            or usage in {"diagnostic_only", "research_only"}
            or source.get("ci_status") in ("incomplete_anchor_coverage", "insufficient_calibration")
            or (source is not payload and (
                source.get("ci_available", True) is not True or source.get("ci_status") not in (None, "", "available")
            ))
        ):
            return True
        for key in (
            "calibration_anchor_tests_failed", "calibration_anchor_tests_planned",
            "calibration_anchor_tests_succeeded", "min_calibration_points", "required_calibration_points",
        ):
            if key in source:
                try:
                    count = exact_integer(source[key])
                except ValueError:
                    return True
                if count != counts.setdefault(key, count) or (
                    count != 0 if key == "calibration_anchor_tests_failed" else count <= 0
                ):
                    return True
    planned = counts.get("calibration_anchor_tests_planned")
    succeeded = counts.get("calibration_anchor_tests_succeeded", planned)
    if planned is not None and succeeded != planned:
        return True
    minimum = counts.get("min_calibration_points", succeeded)
    if minimum is not None and (
        minimum < counts.get("required_calibration_points", 30)
        or (succeeded is not None and minimum > succeeded)
    ):
        return True
    return False


def _normalize_method_text(value: Any) -> str:
    return str(value or "").strip().lower().replace("-", "_").replace(" ", "_")


def _method_family(value: Any) -> Optional[str]:
    normalized = _normalize_method_text(value)
    if not normalized:
        return None
    for prefix in ("chronos", "timesfm", "sf_", "skt_", "mlf_"):
        if normalized.startswith(prefix):
            return prefix.rstrip("_")
    return None


def _method_description_map() -> Dict[str, str]:
    snapshot = get_forecast_methods_snapshot()
    methods = snapshot.get("methods", [])
    if not isinstance(methods, list):
        return {}
    out: Dict[str, str] = {}
    for item in methods:
        if not isinstance(item, dict):
            continue
        name = str(item.get("method") or "").strip()
        if not name:
            continue
        description = str(item.get("description") or item.get("display_name") or "").strip()
        if description:
            out[name] = description.splitlines()[0].strip()
    return out


def suggest_forecast_methods(method: Any, valid_methods: List[str], limit: int = 5) -> List[str]:
    normalized_needle = _normalize_method_text(method)
    if not normalized_needle:
        return []
    family = _method_family(method)
    candidates = [
        str(candidate).strip()
        for candidate in valid_methods
        if str(candidate).strip()
    ]
    if not any(token in normalized_needle for token in ("nan", "null")):
        candidates = [
            candidate
            for candidate in candidates
            if not any(
                token in _normalize_method_text(candidate)
                for token in ("nanmodel", "nullmodel")
            )
        ]
    if family:
        same_family = [
            candidate
            for candidate in candidates
            if _method_family(candidate) == family
        ]
        if same_family:
            candidates = same_family
    ranked: List[str] = []
    normalized_to_name: Dict[str, str] = {}
    for name in candidates:
        lowered = _normalize_method_text(name)
        normalized_to_name[lowered] = name
        concepts = {
            lowered,
            lowered.removeprefix("sf_"),
            lowered.removeprefix("skt_"),
            lowered.removeprefix("mlf_"),
        }
        if any(
            normalized_needle == concept or normalized_needle in concept
            for concept in concepts
            if concept
        ):
            if name not in ranked:
                ranked.append(name)
    fuzzy = difflib.get_close_matches(
        normalized_needle,
        list(normalized_to_name),
        n=limit,
        cutoff=0.72,
    )
    for normalized in fuzzy:
        name = normalized_to_name.get(normalized, normalized)
        if name not in ranked:
            ranked.append(name)
    return ranked[:limit]


def canonicalize_forecast_methods(
    methods: Optional[List[str]],
    *,
    valid_methods: Optional[List[str]] = None,
    require_known: bool = True,
) -> Tuple[Optional[List[str]], Optional[Dict[str, Any]]]:
    """Canonicalize method names case-insensitively and reject duplicates."""
    if not methods:
        return methods, None
    names = (
        list(valid_methods)
        if valid_methods is not None
        else list(get_forecast_method_names())
    )
    lookup = {str(name).lower(): str(name) for name in names if str(name).strip()}
    canonical: List[str] = []
    seen: set[str] = set()
    for raw in methods:
        method = str(raw or "").strip()
        if not method:
            continue
        resolved = lookup.get(method.lower())
        if resolved is None:
            if require_known:
                return None, {
                    "success": False,
                    "error": format_invalid_method_error(method, names),
                    "error_code": "unsupported_method",
                    "method": method,
                    "valid_methods_tool": "forecast_list_methods",
                }
            resolved = method.lower()
        else:
            availability_error = forecast_method_resolution_error(resolved)
            if (
                availability_error is not None
                and availability_error.get("error_code") == "method_dependency_missing"
            ):
                return None, availability_error
        key = resolved.lower()
        if key in seen:
            return None, {
                "success": False,
                "error": (
                    f"Duplicate forecast method {resolved!r} after "
                    "case-insensitive canonicalization. Pass each method once."
                ),
                "error_code": "duplicate_method",
                "method": resolved,
            }
        seen.add(key)
        canonical.append(resolved)
    return canonical, None


def remap_params_per_method(
    params_map: Optional[Dict[str, Any]],
    canonical_methods: List[str],
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """Align params_per_method keys with canonical method names."""
    if not params_map:
        return {}, None
    lookup = {str(name).lower(): str(name) for name in canonical_methods}
    out: Dict[str, Any] = {}
    for raw_key, value in params_map.items():
        key = str(raw_key or "").strip()
        if not key:
            continue
        canon = lookup.get(key.lower(), key)
        if canon in out:
            return {}, {
                "success": False,
                "error": (
                    f"Duplicate params_per_method key {canon!r} after "
                    "case-insensitive canonicalization."
                ),
                "error_code": "duplicate_method",
                "method": canon,
            }
        out[canon] = value
    return out, None


def format_invalid_method_error(method: Any, valid_methods: List[str]) -> str:
    from .methods.statsforecast import dropped_alias_note

    message = f"Invalid method: {method!s}."
    if note := dropped_alias_note(method):
        return f"{message} {note}"
    suggestions = suggest_forecast_methods(method, valid_methods)
    if suggestions:
        descriptions = _method_description_map()
        suggestion_text = []
        for name in suggestions:
            description = descriptions.get(name)
            if description:
                suggestion_text.append(f"{name} ({description})")
            else:
                suggestion_text.append(name)
        message += f" Did you mean: {'; '.join(suggestion_text)}?"
    message += " Run forecast_list_methods for the full catalog."
    return message


_METHOD_DEPENDENCY_INSTALL_HINTS = (
    (("neuralforecast",), 'pip install "neuralforecast>=1.0.0"'),
    (("chronos", "chronos-forecasting"), 'pip install "mtdata[forecast-foundation]"'),
    (("timesfm",), 'pip install "mtdata[forecast-timesfm]"'),
    (
        ("statsforecast", "sktime", "mlforecast", "lightgbm"),
        'pip install "mtdata[forecast-classical]"',
    ),
)


def _catalog_method_rows() -> List[Dict[str, Any]]:
    snapshot = get_forecast_methods_snapshot()
    methods = snapshot.get("methods", [])
    if not isinstance(methods, list):
        return []
    return [
        row
        for row in methods
        if isinstance(row, dict) and str(row.get("method") or "").strip()
    ]


def find_forecast_method_row(method: Any) -> Optional[Dict[str, Any]]:
    needle = _normalize_method_text(method)
    if not needle:
        return None
    for row in _catalog_method_rows():
        if _normalize_method_text(row.get("method")) == needle:
            return row
    return None


def unavailable_reason_from_row(row: Dict[str, Any]) -> str:
    reason = str(row.get("unavailable_reason") or "").strip()
    if reason:
        return reason
    requires = row.get("requires")
    if isinstance(requires, list):
        req_text = ", ".join(str(req) for req in requires if str(req).strip())
        if req_text:
            return "Requires: " + req_text
    return "Unavailable in the current environment."


def _install_hint_from_requires(requires: Any) -> Optional[str]:
    tokens: List[str] = []
    if isinstance(requires, list):
        tokens = [str(req).strip().lower() for req in requires if str(req).strip()]
    blob = " ".join(tokens)
    for needles, hint in _METHOD_DEPENDENCY_INSTALL_HINTS:
        if any(needle in blob for needle in needles):
            return hint
    return None


def format_unavailable_method_error(method: Any, row: Dict[str, Any]) -> str:
    name = str(row.get("method") or method)
    reason = unavailable_reason_from_row(row)
    message = f"Method {name!r} is unavailable: {reason}."
    hint = _install_hint_from_requires(row.get("requires"))
    if hint:
        message += f" Install with: {hint}"
    else:
        message += " Run forecast_list_methods --show-unavailable for install details."
    return message


def forecast_method_resolution_error(
    method: Any,
    *,
    unknown_code: str = "invalid_method",
) -> Optional[Dict[str, Any]]:
    """Return an error payload for an unknown or dependency-missing method."""
    rows = _catalog_method_rows()
    names = [str(row.get("method")) for row in rows if row.get("method")]
    row = find_forecast_method_row(method)
    if row is None:
        return {
            "success": False,
            "error": format_invalid_method_error(method, names),
            "error_code": unknown_code,
            "method": str(method or "").strip(),
            "related_tools": ["forecast_list_methods"],
            "valid_methods_tool": "forecast_list_methods",
        }
    if row.get("available") is False:
        requires = (
            [str(req) for req in (row.get("requires") or []) if str(req).strip()]
            if isinstance(row.get("requires"), list)
            else []
        )
        return {
            "success": False,
            "error": format_unavailable_method_error(method, row),
            "error_code": "method_dependency_missing",
            "method": str(row.get("method")),
            "unavailable_reason": unavailable_reason_from_row(row),
            "required_packages": requires,
            "related_tools": ["forecast_list_methods"],
            "valid_methods_tool": "forecast_list_methods",
        }
    return None
