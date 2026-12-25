"""Forecasts whose model is trained in the background (async_mode)."""

import threading
from unittest.mock import Mock

import numpy as np
import pytest
from pydantic import ValidationError

from mtdata.core._mcp_tools import shape_public_tool_output
from mtdata.forecast.interface import ForecastResult
from mtdata.forecast.requests import ForecastGenerateRequest
from mtdata.utils import mt5
from tests.forecast.training._made_up import MadeUp

pytestmark = pytest.mark.usefixtures("quick_training")


@pytest.fixture
def hold(manager, monkeypatch):
    """Let trainings wait until the returned function is called."""
    released, train = threading.Event(), manager._watch_worker
    monkeypatch.setattr(manager, "_watch_worker", lambda *args: released.wait(30) and train(*args))
    return released.set


@pytest.mark.parametrize("settings", [
    {},
    {"detail": "compact", "ci_alpha": 0.2, "quantity": "return"},
    {"detail": "full", "horizon": 3, "target_spec": {"column": "tick_volume"}},
])
def test_job_answers_like_the_request_would_have_without_waiting(tools, market, hold, settings):
    expected = tools.generate(method="made_up", **settings)
    started = tools.generate(method="made_up", async_mode=True, **settings)
    assert started["success"] is True and "forecast" not in started
    assert f"forecast_task_wait(task_id='{started['task_id']}') returns the forecast" in started["next_step"]
    # Most models are good for one bar only, so a second request would start all over again.
    market.next_bar()
    hold()
    answer = tools.wait(task_id=started["task_id"])["forecast_answer"]
    assert answer["forecast"] == expected["forecast"]
    assert answer["last_observation_time"] == expected["last_observation_time"]
    assert list(answer)[:5] == list(expected)[:5]
    assert set(expected) <= {*answer, "timezone", "source"}


def _public(tools, *, detail, detail_of_job):
    """The same forecast as a direct answer and as that of a job. Its bars are few, and years old.

    BTCUSD trades at all hours. TEST passes for a share, whose old bars are no fault while New York is closed.
    """
    settings = {"symbol": "BTCUSD", "method": "made_up", "detail": detail, "lookback": 380}
    direct = shape_public_tool_output(tools.generate(**settings), tool_name="forecast_generate", detail=detail)
    job = tools.wait(task_id=tools.generate(async_mode=True, **settings)["task_id"], detail=detail_of_job)
    return direct, shape_public_tool_output(job, tool_name="forecast_task_wait", detail=detail_of_job)["forecast_answer"]


@pytest.mark.parametrize("detail_of_job", ["compact", "full"])
def test_public_forecast_of_a_job_has_the_warnings_of_a_direct_one(tools, detail_of_job):
    direct, answer = _public(tools, detail="compact", detail_of_job=detail_of_job)
    assert [warning["code"] for warning in answer["warnings"]] == ["history_too_short", "data_stale"]
    assert answer == {key: value for key, value in direct.items() if key != "source"}


def test_full_forecast_in_a_full_answer_has_the_metadata_of_a_direct_one(tools):
    direct, answer = _public(tools, detail="full", detail_of_job="full")
    assert answer["meta"]["freshness"] == direct["meta"]["freshness"]
    assert answer["meta"]["freshness"][0]["status"] == "stale"


def test_full_forecast_in_a_short_answer_still_says_that_its_bars_are_old(tools):
    _, answer = _public(tools, detail="full", detail_of_job="compact")
    assert "data_stale" in [warning["code"] for warning in answer["warnings"]]


def test_forecast_of_a_job_names_what_was_wrong_with_the_terminal_when_its_bars_were_loaded(tools, hold, monkeypatch):
    """By the time that somebody reads the forecast, the terminal may have found its broker again."""
    problem = "The MT5 terminal has no connection to the broker."
    monkeypatch.setattr(mt5, "broker_connection_warning", lambda: problem)
    named = {"code": "mt5_broker_connection_error", "message": problem}
    assert tools.train(method="made_up", horizon=3)["warnings"] == [named]
    started = tools.generate(method="made_up", async_mode=True)
    monkeypatch.setattr(mt5, "broker_connection_warning", lambda: None)
    hold()
    job = tools.wait(task_id=started["task_id"])
    assert job["forecast_answer"]["warnings"].count(named) == 1
    assert problem not in str({**job, "forecast_answer": None})


def test_fitting_model_answers_at_once(tools):
    job = tools.wait(task_id=tools.generate(method="made_up", async_mode=True)["task_id"])
    assert job["forecast_answer"]["model_info"]["source"] == "background_training"
    answer = tools.generate(method="made_up", async_mode=True)
    assert answer["model_info"]["source"] == "model_store"
    assert "task_id" not in answer


def test_second_request_for_the_same_model_is_told_to_ask_again(tools, manager):
    manager._slots["light"] = threading.Semaphore(0)  # all workers are busy
    first = tools.generate(method="made_up", async_mode=True)
    second = tools.generate(method="made_up", async_mode=True, ci_alpha=0.5)
    assert second["task_id"] == first["task_id"]
    assert second["status"] == first["status"] == "pending"
    assert "Call forecast_generate again" in second["next_step"]
    manager._slots["light"].release()
    assert tools.wait(task_id=first["task_id"])["forecast_answer"]["ci_alpha"] == 0.1


@pytest.mark.parametrize("prediction, error", [
    (Mock(side_effect=ValueError("no such horizon")), "ValueError: no such horizon"),
    (Mock(return_value=ForecastResult(np.array([1.0]))), "Method 'made_up' must return exactly 12 finite forecast values."),
])
def test_failed_forecast_does_not_take_the_model_away(tools, store, monkeypatch, prediction, error):
    monkeypatch.setattr(MadeUp, "predict_with_model", prediction)
    answer = tools.wait(task_id=tools.generate(method="made_up", async_mode=True)["task_id"])
    assert answer["status"] == "completed"
    assert (answer["forecast_answer"]["success"], answer["forecast_answer"]["error"]) == (False, error)
    assert store.get(answer["model_id"]) is not None


@pytest.mark.parametrize("model_cache", ["ephemeral", "require_existing"])
def test_background_training_needs_a_store_to_write_to(model_cache):
    with pytest.raises(ValidationError, match="async_mode stores the model"):
        ForecastGenerateRequest(symbol="EURUSD", async_mode=True, model_cache=model_cache)


def test_model_id_needs_a_store_to_read_from():
    with pytest.raises(ValidationError, match="model_id cannot be used"):
        ForecastGenerateRequest(symbol="EURUSD", model_id="x/y/z", model_cache="ephemeral")
