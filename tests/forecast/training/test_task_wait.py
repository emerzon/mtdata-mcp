from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mtdata.forecast import task_manager


@pytest.mark.parametrize("timeout, expected", [(0, []), (0.01, [0.01]), (0.3, [0.25, 0.05])])
def test_wait_caps_polling_at_monotonic_deadline(monkeypatch, timeout, expected):
    slept = []
    clock = SimpleNamespace(
        monotonic=lambda: sum(slept),
        time=Mock(side_effect=AssertionError("wall clock should not determine wait duration")),
    )
    monkeypatch.setattr(task_manager, "time", clock)
    monkeypatch.setattr(task_manager, "pause", slept.append)
    task = SimpleNamespace(status="running")
    manager = SimpleNamespace(get_status=lambda _: task)
    result = task_manager.TaskManager.wait_for_status(manager, "job", timeout_seconds=timeout)
    assert result is task
    assert slept == pytest.approx(expected)
