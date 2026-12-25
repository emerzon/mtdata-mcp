"""Training jobs with real workers, private stores and a method whose training is made up."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from mtdata.core import forecast as forecast_tools
from mtdata.core import forecast_tasks
from mtdata.forecast import forecast_engine, model_store, task_manager
from mtdata.forecast.forecast_registry import ForecastRegistry
from mtdata.forecast.job_store import JobStore
from mtdata.forecast.model_store import ModelStore
from mtdata.forecast.requests import ForecastGenerateRequest
from mtdata.forecast.task_manager import TaskManager
from mtdata.forecast.training import store_model
from mtdata.utils import mt5
from tests.forecast.training._made_up import Market, Workers, registered

made_up_methods = pytest.fixture(autouse=True)(registered)


@pytest.fixture
def store(tmp_path, monkeypatch):
    store = ModelStore(root=str(tmp_path / "models"))
    monkeypatch.setattr(model_store, "model_store", store)
    return store


@pytest.fixture
def jobs(tmp_path):
    return JobStore(path=str(tmp_path / "jobs.sqlite"))


@pytest.fixture
def manager(store, jobs, monkeypatch):
    manager = TaskManager(max_workers=3, heavy_limit=1, store=store, job_store=jobs)
    manager._mp_context = Workers()
    monkeypatch.setattr(task_manager, "_global_manager", manager)
    yield manager
    manager.shutdown()


@pytest.fixture
def quick_training(manager, monkeypatch):
    """Train without starting a new Python, which takes seconds."""

    def train(task_id, spec, category):
        trained = ForecastRegistry.get(spec.method).train(
            spec.series, spec.horizon, spec.seasonality, dict(spec.params),
            exog=spec.exog, timeframe=spec.timeframe, quantity=spec.quantity,
        )
        return {"status": "completed", "result": store_model(manager.store, spec, trained, source_task_id=task_id)}

    monkeypatch.setattr(manager, "_watch_worker", train)


@pytest.fixture
def market(monkeypatch):
    market = Market()
    monkeypatch.setattr(forecast_engine, "_fetch_history", market)
    monkeypatch.setattr(forecast_engine, "get_symbol_info_cached", lambda symbol: SimpleNamespace(digits=5))
    return market


@pytest.fixture
def tools(market, manager, monkeypatch):
    """The public tools without a terminal. Requests are for TEST on H1 unless they say otherwise."""
    monkeypatch.setattr(mt5, "ensure_mt5_connection_or_raise", lambda *_: None)
    monkeypatch.setattr(forecast_tools, "_forecast_connection_error", lambda: None)

    def public(tool, request_type, **defaults):
        return lambda **settings: tool(request=request_type(**{**defaults, **settings}), __cli_raw=True)

    return SimpleNamespace(
        generate=public(forecast_tools.forecast_generate, ForecastGenerateRequest, symbol="TEST", detail="standard"),
        train=public(forecast_tasks.forecast_train, forecast_tasks.ForecastTrainRequest, symbol="TEST"),
        status=public(forecast_tasks.forecast_task_status, forecast_tasks.ForecastTaskStatusRequest),
        wait=public(forecast_tasks.forecast_task_wait, forecast_tasks.ForecastTaskWaitRequest, timeout_seconds=60),
        cancel=public(forecast_tasks.forecast_task_cancel, forecast_tasks.ForecastTaskCancelRequest),
        cancel_all=public(forecast_tasks.forecast_task_cancel_all, forecast_tasks.ForecastTaskCancelAllRequest),
        cleanup=public(forecast_tasks.forecast_models_cleanup, forecast_tasks.ForecastModelsCleanupRequest),
        tasks=lambda **settings: forecast_tasks.forecast_task_list(**settings, __cli_raw=True)["tasks"],
        models=lambda **settings: forecast_tasks.forecast_models_list(**settings, __cli_raw=True)["models"],
    )
