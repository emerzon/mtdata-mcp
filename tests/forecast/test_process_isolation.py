from __future__ import annotations

import logging
import sys
import warnings
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mtdata.core import forecast as core_forecast
from mtdata.forecast import gpu_runtime
from mtdata.forecast.exceptions import StoredModelError
from mtdata.forecast.requests import ForecastGenerateRequest
from mtdata.shared.runtime_metadata import attach_mt5_source
from mtdata.utils import mt5
from tests._terminal import Terminal


class _DummyQueue:
    def __init__(self) -> None:
        self.messages = []

    def put(self, message):
        self.messages.append(message)


def test_process_isolation_mode_aliases(monkeypatch):
    monkeypatch.setenv("MTDATA_FORECAST_PROCESS_ISOLATION", "off")
    assert core_forecast._forecast_process_isolation_mode() == "off"

    monkeypatch.setenv("MTDATA_FORECAST_PROCESS_ISOLATION", "all")
    assert core_forecast._forecast_process_isolation_mode() == "all"

    monkeypatch.setenv("MTDATA_FORECAST_PROCESS_ISOLATION", "1")
    assert core_forecast._forecast_process_isolation_mode() == "all"

    monkeypatch.setenv("MTDATA_FORECAST_PROCESS_ISOLATION", "gpu")
    assert core_forecast._forecast_process_isolation_mode() == "gpu"

    monkeypatch.setenv("MTDATA_FORECAST_PROCESS_ISOLATION", "not-a-mode")
    assert core_forecast._forecast_process_isolation_mode() == "gpu"


@pytest.fixture
def built_for_gpu(monkeypatch):
    monkeypatch.delenv("MTDATA_FORECAST_PROCESS_ISOLATION", raising=False)
    monkeypatch.delenv("MTDATA_FORECAST_PROCESS_CHILD", raising=False)
    monkeypatch.setattr(gpu_runtime, "_pytorch_is_built_for_a_gpu", lambda: True)


@pytest.mark.parametrize("request_, isolated", [
    ({"method": "chronos2"}, True),
    ({"method": "pretrained:timesfm3"}, True),
    ({"method": "chronos2", "params": {"device": "cuda:1"}}, True),
    ({"method": "chronos2", "params": {"device": "cpu"}}, False),
    # Without a method, the library picks one of its own, and otherwise it is an ensemble.
    ({"library": "pretrained", "params": {}}, True),
    ({"library": "pretrained", "params": {"device": "cpu"}}, False),
    ({"params": {"methods": ["theta", "pretrained:timesfm"]}}, True),
    ({}, False),
    ({"quantity": "volatility"}, False),
    ({"method": "ensemble", "params": {"methods": ["theta", "pretrained:timesfm"]}}, True),
    ({"method": "ensemble", "params": {"methods": "theta,timesfm", "method_params": {"timesfm": {"device": "CPU"}}}}, False),
    ({"method": "ensemble"}, False),
    ({"library": "native", "method": "theta", "params": {}}, False),
])
def test_only_what_may_use_a_gpu_gets_its_own_process(built_for_gpu, monkeypatch, request_, isolated):
    payload = core_forecast._model_payload(ForecastGenerateRequest(symbol="EURUSD", **request_))
    assert core_forecast._should_isolate_forecast_operation("forecast_generate", payload) is isolated
    # Its own process gives the memory of the GPU back. Without a GPU, it only costs seconds.
    monkeypatch.setattr(gpu_runtime, "_pytorch_is_built_for_a_gpu", lambda: False)
    assert not core_forecast._should_isolate_forecast_operation("forecast_generate", payload)


@pytest.mark.parametrize("version_file, gpu", [
    ("cuda: Optional[str] = None\nhip: Optional[str] = None", False),
    ("cuda: Optional[str] = '12.8'\nhip: Optional[str] = None", True),
    ("cuda: Optional[str] = None\nhip: Optional[str] = '6.4'", True),
])
def test_installed_pytorch_says_whether_it_can_use_a_gpu(monkeypatch, tmp_path, version_file, gpu):
    (tmp_path / "torch").mkdir()
    (tmp_path / "torch" / "version.py").write_text(f"from typing import Optional\n{version_file}\n")
    monkeypatch.setattr(
        gpu_runtime.metadata, "distribution", lambda name: SimpleNamespace(locate_file=lambda file: tmp_path / file),
    )
    assert gpu_runtime._pytorch_is_built_for_a_gpu.__wrapped__() is gpu


def test_no_pytorch_needs_no_gpu(monkeypatch):
    monkeypatch.setattr(gpu_runtime.metadata, "distribution", Mock(side_effect=gpu_runtime.metadata.PackageNotFoundError))
    assert gpu_runtime._pytorch_is_built_for_a_gpu.__wrapped__() is False


def test_should_isolate_all_forecast_operations(monkeypatch):
    monkeypatch.setenv("MTDATA_FORECAST_PROCESS_ISOLATION", "all")
    monkeypatch.delenv("MTDATA_FORECAST_PROCESS_CHILD", raising=False)

    assert core_forecast._should_isolate_forecast_operation(
        "forecast_list_methods",
        {"detail": "compact"},
    )


def test_background_training_does_not_start_in_a_child_that_ends_with_the_answer(monkeypatch):
    monkeypatch.setenv(core_forecast._FORECAST_PROCESS_ISOLATION_ENV, "all")
    monkeypatch.delenv(core_forecast._FORECAST_PROCESS_CHILD_ENV, raising=False)

    assert not core_forecast._should_isolate_forecast_operation(
        "forecast_generate", {"method": "mlf_rf", "async_mode": True}
    )


def test_should_not_isolate_inside_child(monkeypatch):
    monkeypatch.setenv("MTDATA_FORECAST_PROCESS_ISOLATION", "all")
    monkeypatch.setenv("MTDATA_FORECAST_PROCESS_CHILD", "1")

    assert not core_forecast._should_isolate_forecast_operation(
        "forecast_generate",
        {"library": "pretrained", "method": "chronos2"},
    )


def test_cleanup_forecast_gpu_runtime_suppresses_resource_warnings(monkeypatch):
    def noisy_collect():
        warnings.warn(
            "unclosed database in <sqlite3.Connection object>",
            ResourceWarning,
        )
        return 0

    monkeypatch.setattr(gpu_runtime.gc, "collect", noisy_collect)

    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        gpu_runtime.cleanup_forecast_gpu_runtime()

    assert records == []


def test_direct_payload_dispatch_rebuilds_forecast_generate_request(monkeypatch):
    def fake_run_forecast_generate(request, **kwargs):
        return {
            "success": True,
            "symbol": request.symbol,
            "method": request.method,
            "has_forecast_impl": kwargs.get("forecast_impl") is not None,
        }

    monkeypatch.setattr(core_forecast, "run_forecast_generate", fake_run_forecast_generate)
    monkeypatch.setattr(core_forecast, "ensure_mt5_connection_or_raise", lambda: None)

    result = core_forecast._run_forecast_payload_direct(
        "forecast_generate",
        {
            "symbol": "EURUSD",
            "timeframe": "H1",
            "library": "native",
            "method": "theta",
            "horizon": 3,
        },
    )

    assert result == {
        "success": True,
        "symbol": "EURUSD",
        "method": "theta",
        "has_forecast_impl": True,
    }


def test_direct_payload_dispatch_preserves_forecast_list_pagination(monkeypatch):
    captured = {}

    def fake_list_methods(**kwargs):
        captured.update(kwargs)
        return {"success": True}

    monkeypatch.setattr(core_forecast, "_forecast_list_methods_impl", fake_list_methods)

    result = core_forecast._run_forecast_payload_direct(
        "forecast_list_methods",
        {
            "detail": "compact",
            "limit": 5,
            "offset": 10,
            "profile": "all",
            "search_term": "theta",
        },
    )

    assert result == {"success": True}
    assert captured["limit"] == 5
    assert captured["offset"] == 10
    assert captured["profile"] == "all"
    assert captured["search"] == "theta"


def test_child_entry_returns_ok_message(monkeypatch):
    monkeypatch.setattr(
        core_forecast,
        "_run_forecast_payload_direct",
        lambda operation, payload: {"success": True, "operation": operation},
    )
    queue = _DummyQueue()

    core_forecast._forecast_process_entry("forecast_list_methods", {}, queue)

    assert queue.messages == [
        {
            "status": "ok",
            "result": {"success": True, "operation": "forecast_list_methods"},
        }
    ]


def test_a_child_says_what_is_wrong_with_its_own_terminal(monkeypatch):
    """The calling process has another connection and cannot know it."""
    terminal = Terminal("2026-12-08 14:00").add("EURUSD").install(monkeypatch, server_tz="America/New_York+7")
    terminal.connected = False
    mt5.ensure_mt5_connection_or_raise()
    monkeypatch.setattr(core_forecast, "_run_forecast_payload_direct", lambda *_: {"success": True})
    queue = _DummyQueue()

    core_forecast._forecast_process_entry("forecast_generate", {}, queue)

    result = queue.messages[0]["result"]
    warning, = result["warnings"]
    assert warning["code"] == "mt5_broker_connection_error" and "no connection to the broker" in warning["message"]
    # If the calling process knows it, too, it has noticed it at another time.
    mt5.mt5_connection.broker_lost_at -= 600
    assert mt5.terminal_warnings()[0]["message"] != warning["message"]
    assert attach_mt5_source(result)["warnings"] == [warning]


def test_child_entry_returns_exception_message(monkeypatch):
    def fail(operation, payload):
        print("child progress marker")
        print("child warning marker", file=sys.stderr)
        raise RuntimeError("boom")

    monkeypatch.setattr(core_forecast, "_run_forecast_payload_direct", fail)
    queue = _DummyQueue()

    core_forecast._forecast_process_entry("forecast_generate", {}, queue)

    assert queue.messages[0]["status"] == "exception"
    assert queue.messages[0]["type"] == "RuntimeError"
    assert queue.messages[0]["message"] == "boom"
    assert queue.messages[0]["stdout_tail"] == "child progress marker"
    assert queue.messages[0]["stderr_tail"] == "child warning marker"
    assert "raise RuntimeError(\"boom\")" in queue.messages[0]["traceback"]


def test_child_process_keeps_the_details_of_an_unusable_model(monkeypatch):
    error = StoredModelError(
        "The stored model was trained with other settings: horizon.",
        remediation="Leave out model_id.",
        code="forecast_model_incompatible",
        details={"mismatches": {"horizon": {"stored": 12, "requested": 24}}},
    )
    monkeypatch.setattr(core_forecast, "_run_forecast_payload_direct", Mock(side_effect=error))
    queue = _DummyQueue()

    core_forecast._forecast_process_entry("forecast_generate", {}, queue)

    assert queue.messages == [
        {"status": "stored_model_error", "message": str(error), "fields": error.fields}
    ]


def test_child_exception_traceback_is_error_visible(caplog):
    message = {
        "status": "exception",
        "type": "ValueError",
        "message": "bad scale",
        "traceback": "Traceback from child.py, line 42",
        "stderr_tail": "model setup warning",
    }

    with (
        caplog.at_level(logging.ERROR, logger=core_forecast.__name__),
        pytest.raises(RuntimeError, match="failed with ValueError: bad scale"),
    ):
        core_forecast._raise_forecast_child_exception("forecast_generate", message)

    assert any(
        record.levelno == logging.ERROR
        and "Traceback from child.py, line 42" in record.message
        for record in caplog.records
    )
    assert any("model setup warning" in record.message for record in caplog.records)


def test_child_diagnostics_are_bounded_at_both_ends():
    diagnostic = "HEAD" + ("x" * 20_000) + "TAIL"

    bounded = core_forecast._bounded_diagnostic(diagnostic, limit=100)

    assert len(bounded) == 100
    assert bounded.startswith("HEAD")
    assert bounded.endswith("TAIL")
    assert "diagnostic truncated" in bounded
