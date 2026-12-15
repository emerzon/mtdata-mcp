from inspect import unwrap
from types import SimpleNamespace
from unittest.mock import Mock, patch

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


def test_recent_cancellation_freezes_inclusive_window_and_excludes_unknown_clocks(manager, monkeypatch):
    clock = Mock(side_effect=[1060, 1061, 1062])
    monkeypatch.setattr(tasks, "time", SimpleNamespace(time=clock))
    manager.list_tasks.return_value = [
        _task("first"), _task("second"), _task("old", created_at=999),
        _task("future", created_at=1061), _task("bad", created_at=float("nan")),
    ]
    result = unwrap(tasks.forecast_task_cancel_all)(tasks.ForecastTaskCancelAllRequest(since_minutes=1))
    assert [item["task_id"] for item in result["tasks"]] == ["first", "second"]
    manager.cancel.assert_not_called()


@pytest.mark.parametrize("window", [float("inf"), float("nan")])
def test_task_windows_must_be_finite(window):
    with pytest.raises(ValueError):
        tasks.ForecastTaskCancelAllRequest(since_minutes=window)
    assert unwrap(tasks.forecast_task_list)(since_minutes=window)["error_code"] == "forecast_task_list_invalid_since"


@pytest.mark.parametrize("field", ["limit", "offset"])
@pytest.mark.parametrize("bad", [True, 1.5, "1.0000000000000001", float("inf"), -1])
def test_inventory_pagination_rejects_ambiguous_counts_before_lookup(manager, monkeypatch, field, bad):
    store = Mock()
    monkeypatch.setattr(tasks, "_get_model_store", lambda: store)
    for tool in (tasks.forecast_task_list, tasks.forecast_models_list):
        result = unwrap(tool)(**{field: bad})
        assert result["error_code"] == f"{tool.__name__}_invalid_{field}"
    with pytest.raises(ValueError):
        tasks.ForecastModelsCleanupRequest(**{field: bad})
    manager.list_tasks.assert_not_called()
    store.list_models.assert_not_called()


@pytest.mark.parametrize("bad", [True, False, float("nan"), "bad"])
def test_invalid_task_windows_do_not_select_tasks_or_models(bad):
    for model, kwargs in (
        (tasks.ForecastTaskCancelAllRequest, {"since_minutes": bad}),
        (tasks.ForecastTaskWaitRequest, {"task_id": "job", "timeout_seconds": bad}),
        (tasks.ForecastModelsCleanupRequest, {"older_than_days": bad}),
    ):
        with pytest.raises(ValueError):
            model(**kwargs)
    assert unwrap(tasks.forecast_task_list)(since_minutes=bad)["error_code"] == "forecast_task_list_invalid_since"


def test_cleanup_reports_each_failed_removal_and_preserves_successful_ones(monkeypatch):
    store = Mock(ttl_seconds=86400)
    store.list_models.return_value = [SimpleNamespace(model_id=name, method="m") for name in ("c", "a", "b")]
    store.describe_model.return_value = {"expired": True}
    store.delete.side_effect = [False, RuntimeError("lock unavailable"), True]
    monkeypatch.setattr(tasks, "_get_model_store", lambda: store)
    result = unwrap(tasks.forecast_models_cleanup)(tasks.ForecastModelsCleanupRequest(dry_run=False))
    assert result["error_code"] == "forecast_models_cleanup_incomplete"
    assert result["partial_failure"] is True
    assert result["details"]["not_deleted"] == ["a", "b"]
    assert result["deleted"] == 1
    assert [row["deleted"] for row in result["models"]] == [False, False, True]


@pytest.mark.parametrize("days, unknown", [
    (0, {}), (0, {"idle_seconds": float("inf")}), (0, {"idle_seconds": False}),
    (0, {"idle_seconds": "bad"}), (None, {"expired": "false"}), (None, OSError("busy")),
])
def test_cleanup_requires_observed_age_or_expiration(monkeypatch, days, unknown):
    store = Mock(ttl_seconds=86400)
    store.list_models.return_value = [SimpleNamespace(model_id=name, method="m") for name in ("a", "b")]
    store.describe_model.side_effect = [unknown, {"idle_seconds": 0, "expired": True}]
    store.delete.return_value = True
    monkeypatch.setattr(tasks, "_get_model_store", lambda: store)
    result = unwrap(tasks.forecast_models_cleanup)(
        tasks.ForecastModelsCleanupRequest(dry_run=False, older_than_days=days)
    )
    assert result["success"] is False
    assert result["unverified_examples"] == ["a"]
    assert result["matched"] == result["deleted"] == 1
    assert store.delete.call_args.args[0] == "b"


@pytest.mark.parametrize("update", ["renew", "replace"])
def test_cleanup_does_not_delete_model_changed_after_selection(monkeypatch, tmp_path, update):
    from mtdata.forecast.model_store import ModelStore

    store = ModelStore(root=str(tmp_path), ttl_seconds=1)
    monkeypatch.setattr(tasks, "_get_model_store", lambda: store)
    with patch("mtdata.forecast.model_store.time.time", return_value=1000):
        handle = store.save("m", "s", "p", b"old")
        store.save("m", "s", "stale", b"stale")
    describe = store.describe_model

    def concurrent_update(selected, **kwargs):
        info = describe(selected, **kwargs)
        if selected.model_id != handle.model_id:
            return info
        if update == "renew":
            assert store.mark_used(selected.model_id)
        else:
            store.save("m", "s", "p", b"new")
        return info

    monkeypatch.setattr(store, "describe_model", concurrent_update)
    result = unwrap(tasks.forecast_models_cleanup)(tasks.ForecastModelsCleanupRequest(dry_run=False))
    assert result["details"]["not_deleted"] == [handle.model_id]
    assert result["deleted"] == 1
    assert [h.model_id for h in store.list_models(include_expired=True)] == [handle.model_id]
    assert store.load_bytes(handle.model_id) == (b"old" if update == "renew" else b"new")


@pytest.mark.parametrize("missing", ["model.bin", "metadata.json"])
def test_task_state_requires_both_artifact_and_metadata(monkeypatch, tmp_path, missing):
    from mtdata.forecast.model_store import ModelStore

    store = ModelStore(root=str(tmp_path))
    monkeypatch.setattr(tasks, "_get_model_store", lambda: store)
    handle = store.save("m", "s", "p", b"model")
    (tmp_path / handle.model_id / missing).unlink()
    state = tasks._model_store_state_payload(handle)
    assert state["model_store_status"] == "missing"
    assert state["model_stored"] is False


def _train(manager, status):
    task = _task("fast", status)
    task.progress = None
    task.error = "training failed" if status == "failed" else None
    task.result = SimpleNamespace(model_id="mlf_rf/TEST_H1/id") if status == "completed" else None
    manager.submit_forecast_request.return_value = ("fast", False)
    manager.get_status.return_value = task if status else None
    with (
        patch("mtdata.utils.mt5.ensure_mt5_connection_or_raise"),
        patch("mtdata.forecast.forecast_validation.forecast_method_resolution_error", return_value=None),
    ):
        return unwrap(tasks.forecast_train)(tasks.ForecastTrainRequest(symbol="TEST", method="mlf_rf"))


@pytest.mark.parametrize("changes", [
    {"horizon": True}, {"lookback": "10.0000000000000001"}, {"lookback": False},
    {"params": {"seasonality": 2.5}}, {"params": {"seasonality": True}}, {"params": {"seasonality": -1}},
    {"symbol": " "}, {"method": " "}, {"as_of": " "}, {"start": "bad"}, {"as_of": "invalid"},
    {"as_of": "2099-01-01"}, {"start": "2024-04-01", "end": "2024-03-01"}, {"lookbak": 50},
])
def test_training_rejects_ambiguous_windows_and_controls(changes):
    with pytest.raises(ValueError):
        tasks.ForecastTrainRequest(**{"symbol": "TEST", "method": "mlf_rf", **changes})


def test_training_normalizes_whole_bars_and_preserves_broker_spelling():
    assert tasks.ForecastTrainRequest(symbol="X", method="mlf_rf", params={"seasonality": 0}).params == {
        "seasonality": 0,
    }
    request = tasks.ForecastTrainRequest(
        symbol=" EURUSD.m ", method=" mlf_rf ", lookback="150.0", params={"seasonality": "24.0"},
    )
    assert (request.symbol, request.method, request.lookback, request.params) == (
        "EURUSD.m", "mlf_rf", 150, {"seasonality": 24},
    )


def test_training_checks_support_before_connecting_or_queuing(manager):
    with patch("mtdata.utils.mt5.ensure_mt5_connection_or_raise") as connect:
        result = unwrap(tasks.forecast_train)(tasks.ForecastTrainRequest(symbol="TEST", method="naive"))
    assert result["error_code"] == "forecast_training_unsupported"
    assert "forecast_list_methods" in result["related_tools"]
    connect.assert_not_called()
    manager.submit_forecast_request.assert_not_called()


def test_training_submits_the_canonical_catalog_method(manager):
    task = _task("canonical")
    task.method = "mlf_rf"
    task.progress = None
    manager.submit_forecast_request.return_value = ("canonical", True)
    manager.get_status.return_value = task
    with (
        patch("mtdata.utils.mt5.ensure_mt5_connection_or_raise"),
        patch("mtdata.forecast.forecast_validation.forecast_method_resolution_error", return_value=None),
    ):
        result = unwrap(tasks.forecast_train)(tasks.ForecastTrainRequest(symbol="TEST", method="MLF-RF"))
    assert result["requested_method"] == "MLF-RF"
    assert manager.submit_forecast_request.call_args.kwargs["method_name"] == "mlf_rf"


@pytest.mark.parametrize("status", ["completed", "failed", "cancelled"])
def test_background_training_preserves_immediate_terminal_outcome(manager, monkeypatch, status):
    store = Mock()
    store.describe_model.return_value = {"file_count": 2, "expired": False}
    monkeypatch.setattr(tasks, "_get_model_store", lambda: store)
    result = _train(manager, status)
    assert result["status"] == status and result["success"] is (status == "completed")
    assert "process_lifetime_warning" not in result and "queued" not in result.get("message", "")
    if status == "completed":
        assert "can reuse" in result["message"]
    else:
        assert result["error_code"] == f"forecast_training_{status}"
    manager.wait_for_status.assert_not_called()


def test_existing_running_training_is_not_reported_as_newly_queued(manager):
    assert "Existing training task running" in _train(manager, "running")["message"]
    assert _train(manager, None)["error_code"] == "forecast_task_not_found"


@pytest.mark.parametrize("info", [
    OSError("store offline"), {}, {"file_count": True, "expired": False},
    {"file_count": 1.5, "expired": False}, {"file_count": 2, "expired": "false"}, {"file_count": 2},
])
def test_unverified_store_state_does_not_imply_deletion_or_reuse(manager, monkeypatch, info):
    store = Mock()
    store.describe_model.side_effect = [info, {"file_count": 2, "expired": True}]
    monkeypatch.setattr(tasks, "_get_model_store", lambda: store)
    unknown = _train(manager, "completed")
    assert unknown["success"] and unknown["model_store_status"] == "unknown"
    assert not unknown["model_reusable"] and "could not be verified" in unknown["message"]
    expired = _train(manager, "completed")
    assert expired["model_store_status"] == "expired" and "has expired" in expired["message"]
