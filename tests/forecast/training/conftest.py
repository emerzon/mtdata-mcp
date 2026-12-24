"""Training jobs with real workers, private stores and a method whose training is made up."""

from __future__ import annotations

import pytest

from mtdata.forecast.job_store import JobStore
from mtdata.forecast.model_store import ModelStore
from mtdata.forecast.task_manager import TaskManager
from tests.forecast.training._made_up import Workers, registered

made_up_methods = pytest.fixture(autouse=True)(registered)


@pytest.fixture
def store(tmp_path):
    return ModelStore(root=str(tmp_path / "models"))


@pytest.fixture
def manager(store, tmp_path):
    manager = TaskManager(
        max_workers=3, heavy_limit=1, store=store, job_store=JobStore(path=str(tmp_path / "jobs.sqlite")),
    )
    manager._mp_context = Workers()
    yield manager
    manager.shutdown(wait=True)
