"""Tests for Phase 2 engine integration: async routing and _submit_async_training.

These test the wiring added to forecast_engine.py without needing real ML
libraries — all heavy deps are mocked.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Dict, Optional, Tuple
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

import mtdata.forecast.forecast_engine as fe
from mtdata.forecast.interface import (
    ArtifactCompatibilityError,
    ForecastMethod,
    ForecastResult,
    TrainedModelHandle,
    TrainResult,
)

# Canonical patch targets for lazy imports inside forecast_engine helpers.
_PATCH_MODEL_STORE = "mtdata.forecast.model_store.model_store"
_PATCH_GET_TM = "mtdata.forecast.task_manager.get_task_manager"


# ---------------------------------------------------------------------------
# Helpers — minimal ForecastMethod subclass for testing
# ---------------------------------------------------------------------------

class _StubTrainable(ForecastMethod):
    """Trainable method stub that returns canned results."""

    name = "stub_trainable"

    def __init__(
        self,
        *,
        category: str = "heavy",
        predict_result: Optional[ForecastResult] = None,
        live_model_update: bool = False,
    ):
        self._category = category
        self._live_model_update = live_model_update
        self._predict_result = predict_result or ForecastResult(
            forecast=np.array([10.0, 11.0, 12.0]),
            ci_values=(np.array([9.0, 10.0, 11.0]), np.array([11.0, 12.0, 13.0])),
            params_used={"method": "stub_trainable"},
            metadata={"src": "predict_with_model"},
        )

    @property
    def supports_training(self) -> bool:
        return True

    @property
    def supports_live_model_update(self) -> bool:
        return self._live_model_update

    @property
    def training_category(self) -> str:
        return self._category

    def forecast(self, series, horizon, seasonality, params, **kw) -> ForecastResult:
        return ForecastResult(
            forecast=np.array([1.0] * horizon),
            ci_values=None,
            params_used=params,
            metadata={"src": "forecast"},
        )

    def predict_with_model(self, model, series, horizon, seasonality, params, **kw) -> ForecastResult:
        return self._predict_result

    def train(self, series, horizon, seasonality, params, **kw):
        return TrainResult(
            artifact_bytes=b"fake_artifact",
            params_used=dict(params),
            metadata={"src": "train"},
        )

    def serialize_artifact(self, artifact):
        return artifact if isinstance(artifact, bytes) else b"serialized"

    def deserialize_artifact(self, raw: bytes):
        return raw


# ---------------------------------------------------------------------------
# Tests: _submit_async_training
# ---------------------------------------------------------------------------

class TestSubmitAsyncTraining:

    def test_returns_async_response(self):
        stub = _StubTrainable(category="heavy")
        mock_tm = MagicMock()
        mock_tm.submit.return_value = ("task-uuid-1", True)

        with patch(_PATCH_GET_TM, return_value=mock_tm):
            resp = fe._submit_async_training(stub, SimpleNamespace(method="nhits", data_scope="EURUSD_H1"))

        assert resp["status"] == "pending"
        assert resp["task_id"] == "task-uuid-1"
        assert resp["method"] == "nhits"
        assert resp["data_scope"] == "EURUSD_H1"
        assert "1-10 minutes" in resp["estimated_duration"]

    def test_returns_in_progress_when_not_new(self):
        stub = _StubTrainable(category="moderate")
        mock_tm = MagicMock()
        mock_tm.submit.return_value = ("task-uuid-2", False)

        with patch(_PATCH_GET_TM, return_value=mock_tm):
            resp = fe._submit_async_training(stub, SimpleNamespace(method="mlforecast", data_scope="GBPUSD_M15"))

        assert resp["status"] == "running"


# ---------------------------------------------------------------------------
# Tests: _AsyncTrainingStarted exception
# ---------------------------------------------------------------------------

class TestAsyncTrainingStarted:

    def test_carries_response_dict(self):
        resp = {"task_id": "abc", "status": "pending"}
        exc = fe._AsyncTrainingStarted(resp)
        assert exc.response is resp
        assert "async training started" in str(exc)


# ---------------------------------------------------------------------------
# Tests: ForecastGenerateRequest new fields
# ---------------------------------------------------------------------------

class TestForecastGenerateRequestFields:

    def test_async_mode_defaults_false(self):
        from mtdata.forecast.requests import ForecastGenerateRequest
        req = ForecastGenerateRequest(symbol="EURUSD", timeframe="H1", method="nhits")
        assert req.async_mode is False
        assert req.model_id is None
        assert req.model_cache == "use_existing"

    def test_async_mode_can_be_set(self):
        from mtdata.forecast.requests import ForecastGenerateRequest
        req = ForecastGenerateRequest(
            symbol="EURUSD", timeframe="H1", method="nhits",
            async_mode=True, model_id="nhits/EURUSD_H1/xyz",
        )
        assert req.async_mode is True
        assert req.model_id == "nhits/EURUSD_H1/xyz"

    @pytest.mark.parametrize(
        "kwargs, message",
        [
            ({"model_cache": "ephemeral", "model_id": "x/y/z"}, "model_id"),
            ({"model_cache": "ephemeral", "async_mode": True}, "async_mode"),
            ({"model_cache": "require_existing", "async_mode": True}, "async_mode"),
        ],
    )
    def test_incompatible_cache_options_are_rejected(self, kwargs, message):
        from mtdata.forecast.requests import ForecastGenerateRequest

        with pytest.raises(ValidationError, match=message):
            ForecastGenerateRequest(symbol="EURUSD", **kwargs)
