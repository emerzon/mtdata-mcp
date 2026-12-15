from inspect import unwrap
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mtdata.core import forecast_tasks as tasks


def _task(name, status="running", created_at=1000.0):
    return SimpleNamespace(task_id=name, method="m", data_scope="s", status=status, created_at=created_at)


@pytest.fixture
def manager(monkeypatch):
    manager = Mock()
    monkeypatch.setattr(tasks, "_get_task_manager", lambda: manager)
    return manager


def _cancel(**kwargs):
    return unwrap(tasks.forecast_task_cancel_all)(tasks.ForecastTaskCancelAllRequest(dry_run=False, **kwargs))


def test_rejected_cancellation_stays_in_batch_results(manager):
    manager.list_tasks.return_value = [_task("queued", "pending"), _task("busy")]
    manager.cancel.side_effect = [
        {"task_id": "queued", "cancel_requested": True, "status": "cancelled"},
        {"task_id": "busy", "cancel_requested": False, "status": "not_cancelled"},
    ]
    result = _cancel()
    assert result["success"] is False
    assert result["partial_failure"] is True
    assert result["cancellation_complete"] is False
    assert result["cancelled"] == 1
    assert result["active_remaining"] == 1
    assert [item["task_id"] for item in result["results"]] == ["queued", "busy"]
    assert result["details"]["unconfirmed_task_ids"] == ["busy"]


@pytest.mark.parametrize("status", ["running", "completed", "failed", "cancelled"])
def test_cancellation_request_is_not_a_confirmed_cancellation(manager, status):
    manager.list_tasks.return_value = [_task("worker", "pending")]
    manager.cancel.return_value = {"task_id": "worker", "cancel_requested": True, "status": "cancelling"}
    manager.wait_for_status.return_value = _task("worker", status)
    result = _cancel()
    assert result["cancel_requested"] == 1
    assert result["cancelled"] == result["cancelled_by_status"]["pending"] == int(status == "cancelled")
    assert result["tasks"][0]["status"] == status
    assert result["active_remaining"] == int(status == "running")
