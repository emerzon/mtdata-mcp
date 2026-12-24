"""One training of a forecast method: what it learns from, and which model comes out.

forecast_train, forecast_generate and the training workers share this module, so that they give the
same model the same identity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Optional

import numpy as np
import pandas as pd

from ..shared.constants import TIMEFRAME_SECONDS
from ..utils.time import bar_close_epoch, format_epoch_utc
from .forecast_registry import ForecastRegistry
from .interface import ForecastMethod, TrainedModelHandle, TrainResult
from .model_compatibility import build_model_reuse_metadata

if TYPE_CHECKING:
    from .model_store import ModelStore


@dataclass(frozen=True)
class TrainingSpec:
    """A method, its settings and the history to learn from. Workers receive it pickled."""

    method: str
    data_scope: str
    timeframe: str
    horizon: int
    seasonality: int
    params: Dict[str, Any]
    series: pd.Series
    exog: Optional[np.ndarray]
    window: Dict[str, Any]
    context: Dict[str, Any]
    fingerprint: Dict[str, Any]
    params_hash: str

    @property
    def model_id(self) -> str:
        from .model_store import ModelStore

        return ModelStore.model_id(self.method, self.data_scope, self.params_hash)


def training_window(
    lookback: Optional[int] = None,
    as_of: Optional[str] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> Dict[str, Any]:
    """The part of the history that a request asks for."""
    given = {"lookback": lookback, "as_of": as_of, "start": start, "end": end}
    mode = "as_of" if as_of is not None else "range" if start is not None or end is not None else "latest"
    return {"mode": mode, **{name: value for name, value in given.items() if value is not None}}


def _plain(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def training_context(
    *,
    df: pd.DataFrame,
    series: pd.Series,
    base_col: str,
    quantity: str,
    window: Dict[str, Any],
    lookback_bars: int,
    exog: Optional[np.ndarray] = None,
    denoise: Any = None,
    features: Any = None,
    target_spec: Any = None,
    dimred_method: Optional[str] = None,
    dimred_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """What a model depends on besides the settings of its method."""
    context = {
        # Asked for, not received: a missing bar makes no other model.
        "lookback_bars": int(lookback_bars),
        "target_points": int(len(series)),
        "history_start_epoch": float(df["time"].iloc[0]),
        "training_end_epoch": float(df["time"].iloc[-1]),
        "base_col": str(base_col),
        "denoise": _plain(denoise),
        "features": _plain(features or {}),
        "target_spec": _plain(target_spec),
        "dimred": {"method": str(dimred_method), "params": _plain(dimred_params or {})} if dimred_method else None,
        "exog_columns": int(exog.shape[1]) if exog is not None and exog.ndim > 1 else 0,
        "training_window_mode": window["mode"],
    }
    transform = str((target_spec or {}).get("transform") or "").strip().lower()
    if quantity == "return" or transform in {"log", "log_return", "pct", "pct_change", "return"}:
        context["invalid_target_value_policy"] = "mask_v1"
    return context


def training_spec(
    forecaster: ForecastMethod,
    *,
    method: str,
    symbol: str,
    timeframe: str,
    horizon: int,
    seasonality: int,
    params: Dict[str, Any],
    quantity: str,
    series: pd.Series,
    exog: Optional[np.ndarray],
    window: Dict[str, Any],
    **preparation: Any,
) -> TrainingSpec:
    """Describe a training. ``preparation`` is what ``training_context`` needs to know in addition."""
    params = {**params, "quantity": quantity}
    context = training_context(series=series, quantity=quantity, window=window, exog=exog, **preparation)
    fingerprint = forecaster.training_fingerprint(
        horizon=horizon,
        seasonality=seasonality,
        params={**params, "_training_context": context},
        timeframe=timeframe,
        has_exog=exog is not None,
    )
    return TrainingSpec(
        method=method,
        data_scope=f"{symbol}_{timeframe}",
        timeframe=timeframe,
        horizon=horizon,
        seasonality=seasonality,
        params=params,
        series=series,
        exog=exog,
        window=window,
        context=context,
        fingerprint=fingerprint,
        params_hash=ForecastMethod.hash_fingerprint(fingerprint),
    )


def store_model(
    store: "ModelStore", spec: TrainingSpec, trained: TrainResult, *, source_task_id: Optional[str] = None
) -> TrainedModelHandle:
    """Keep a trained model for later requests with the same identity."""
    return store.save(
        method=spec.method,
        data_scope=spec.data_scope,
        params_hash=spec.params_hash,
        artifact_bytes=trained.artifact_bytes,
        metadata={
            **(trained.metadata or {}),
            "params_used": trained.params_used,
            "source_task_id": source_task_id,
            "training_context": spec.context,
            "training_window": spec.window,
            **build_model_reuse_metadata(spec.fingerprint, spec.data_scope, spec.window),
        },
    )


def training_end(model: TrainedModelHandle) -> Optional[str]:
    """When the last bar closed that a model learned from, if the model says so."""
    context = model.metadata.get("training_context")
    return format_epoch_utc(bar_close_epoch(context["training_end_epoch"], model.timeframe)) if context else None


def usable_until(model: TrainedModelHandle) -> Optional[str]:
    """When newer bars can make a model useless, or None if it belongs to a part of the past.

    While the market is closed, no new bars come and the model lasts longer.
    """
    context, timeframe = model.metadata.get("training_context"), model.timeframe
    window = model.metadata.get("training_window") or {}
    if not context or {"as_of", "end"} & set(window):
        return None
    goes_on = "start" not in window and ForecastRegistry.get(model.method).supports_live_model_update
    more_bars = bars_until_outdated(model.metadata["compatibility_fingerprint"]["seasonality"]) if goes_on else 0
    next_bar_opens = bar_close_epoch(context["training_end_epoch"], timeframe)
    return format_epoch_utc(bar_close_epoch(next_bar_opens, timeframe) + more_bars * TIMEFRAME_SECONDS[timeframe])


def bars_until_outdated(seasonality: int) -> int:
    """How many newer bars a model may meet if its method can go on with them: one season."""
    return max(1, int(seasonality))
