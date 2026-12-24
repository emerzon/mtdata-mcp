"""Stable metadata for inspecting and replaying trained-model identity."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

from ..utils.time import bar_close_epoch, format_epoch_utc

_WINDOW_FIELDS = ("lookback", "as_of", "start", "end")


def json_safe(value: Any) -> Any:
    """A setting as the model store keeps it: plain values, and the keys of dictionaries in order."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if hasattr(value, "model_dump"):
        return json_safe(value.model_dump(mode="json"))
    if isinstance(value, Mapping):
        return {
            str(key): json_safe(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return json_safe(item())
        except (TypeError, ValueError):
            pass
    return str(value)


def build_model_reuse_metadata(
    fingerprint: Mapping[str, Any],
    data_scope: str,
    training_window: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build inspectable identity metadata and a replayable generate request."""
    canonical = json_safe(dict(fingerprint))
    params = dict(canonical.get("params") or {})
    training_context = params.pop("_training_context", None)
    quantity = str(params.pop("quantity", "price"))

    timeframe = str(canonical.get("timeframe") or "")
    scope = str(data_scope)
    suffix = f"_{timeframe}" if timeframe else ""
    symbol = scope[: -len(suffix)] if suffix and scope.endswith(suffix) else scope
    request: Dict[str, Any] = {
        "symbol": symbol,
        "timeframe": timeframe,
        "method": str(canonical.get("method") or ""),
        "horizon": int(canonical.get("horizon") or 0),
        "quantity": quantity,
        "params": params,
    }
    if isinstance(training_context, Mapping):
        for request_field, context_field in (
            ("denoise", "denoise"),
            ("features", "features"),
            ("target_spec", "target_spec"),
            ("dimred", "dimred"),
        ):
            value = training_context.get(context_field)
            if value not in (None, {}, []):
                request[request_field] = json_safe(value)
    for field in _WINDOW_FIELDS:
        value = (training_window or {}).get(field)
        if value is not None:
            request[field] = json_safe(value)

    return {"compatibility_fingerprint": canonical, "reuse_request": request}


def _settings(fingerprint: Mapping[str, Any]) -> Dict[str, Any]:
    """All parts of an identity on one level, with the bars of a model of the past in plain words."""
    values = json_safe(dict(fingerprint))
    params = values.pop("params", None) or {}
    context = params.pop("_training_context", None) or {}
    count, first, last = (context.pop(name, None) for name in ("target_points", "history_start_epoch", "training_end_epoch"))
    if last is not None:
        end = format_epoch_utc(bar_close_epoch(last, values["timeframe"]))
        context["period"] = f"{count} bars from {format_epoch_utc(first)} to {end}"
    return {**values, **context, **params}


def fingerprint_mismatches(
    stored: Optional[Mapping[str, Any]],
    requested: Mapping[str, Any],
) -> Dict[str, Dict[str, Any]]:
    """The settings in which a stored model differs from a request."""
    old, new = _settings(stored or {}), _settings(requested)
    return {
        name: {"stored": old.get(name), "requested": new.get(name)}
        for name in sorted({*old, *new}) if old.get(name) != new.get(name)
    }
