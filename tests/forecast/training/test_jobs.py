"""Training jobs of one program: their queue, how they end, and what the tools say about them."""

import threading
import time
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mtdata.core import forecast_tasks
from mtdata.forecast.task_manager import (
    TaskManager,
    _format_worker_exit,
    _public_training_error,
)
from tests.forecast.training._made_up import WORKER_SECONDS, training


@pytest.fixture
def held(manager, monkeypatch):
    """Trainings without a process, which run until they are released or cancelled."""
    released = threading.Event()

    def watch(task_id, spec, category):
        manager._jobs.change(task_id, stage="fitting")
        while not (released.is_set() or manager._closing or manager._jobs.get(task_id).cancel_requested):
            time.sleep(0.01)
        return {"status": "completed" if released.is_set() else "cancelled"}

    monkeypatch.setattr(manager, "_watch_worker", watch)
    return released


def _wait_until(condition):
    deadline = time.monotonic() + WORKER_SECONDS
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert condition()


def _statuses(manager):
    return [job.status for job in reversed(manager.list_tasks())]


def test_every_end_of_a_worker_ends_its_job(manager, store, caplog):
    """Whatever a worker prints reaches the log and does not disturb the training."""
    good, bad, dead = (
        manager.submit(training(**params))[0] for params in ({}, {"error": "no such depth"}, {"exit_code": 3})
    )
    ends = [manager.wait_for_status(task, timeout_seconds=WORKER_SECONDS) for task in (good, bad, dead)]
    assert [job.status for job in ends] == ["completed", "failed", "failed"]
    assert store.load_bytes(ends[0].result.model_id)
    assert ends[1].error == "RuntimeError: no such depth"
    assert ends[2].error == "Training worker exited with code 3."
    # Operators find the traceback and the last words in the log.
    for text in ("Traceback", "a last word", "printed by a C library", "\u2713 printed by Python"):
        assert text in caplog.text
    assert not list(store.root.glob(".task-diagnostics/*"))
    assert all(job.created_at <= job.started_at <= job.completed_at for job in ends)


def test_job_that_ends_does_no_harm_to_one_that_starts(manager):
    """A worker opens its log about a second after its job began. Until then, only the folder is there."""
    ending = manager.submit(training(seconds=0.3))[0]
    _wait_until(lambda: manager.get_status(ending).stage == "fitting")
    starting = manager.submit(training())[0]
    for task in (ending, starting):
        job = manager.wait_for_status(task, timeout_seconds=WORKER_SECONDS)
        assert (job.status, job.error) == ("completed", None)


def test_training_that_takes_too_long_is_stopped(manager, monkeypatch):
    monkeypatch.setenv("MTDATA_TRAIN_TIMEOUT_FAST_SECONDS", "1")
    job = manager.wait_for_status(manager.submit(training(seconds=60))[0], timeout_seconds=WORKER_SECONDS)
    assert (job.status, job.error) == (
        "failed",
        "The training took longer than 1 seconds and was stopped. MTDATA_TRAIN_TIMEOUT_FAST_SECONDS sets the limit.",
    )


def test_ctrl_c_in_the_console_does_not_reach_a_training(manager):
    """Windows sends it to all processes of a console, and the shell uses it to stop waiting."""
    job = manager.wait_for_status(manager.submit(training(interrupted=True))[0], timeout_seconds=WORKER_SECONDS)
    assert (job.status, job.error) == ("completed", None)


def test_same_model_is_trained_once_at_a_time(manager, held):
    first = manager.submit(training(seconds=1))
    assert manager.submit(training(seconds=1)) == (first[0], False)
    assert manager.submit(training(seconds=2))[1] is True
    held.set()
    manager.wait_for_status(first[0])
    assert manager.submit(training(seconds=1))[1] is True


def test_another_request_that_was_faster_but_has_ended_makes_room(manager, held, monkeypatch):
    add = manager._jobs.add

    def add_after_another(job):
        monkeypatch.setattr(manager._jobs, "add", add)
        add(replace(job, task_id="faster"))
        try:
            add(job)
        finally:
            manager._jobs.change("faster", status="cancelled")

    monkeypatch.setattr(manager._jobs, "add", add_after_another)
    task, is_new = manager.submit(training())
    assert is_new
    _wait_until(lambda: manager.get_status(task).status == "running")


def test_heavy_trainings_have_their_own_queue(manager, held):
    for seconds in range(4):
        manager.submit(training(seconds=seconds))
    for seconds in range(2):
        manager.submit(training("made_up_heavy", seconds=seconds))
    _wait_until(lambda: _statuses(manager).count("running") == 4)
    time.sleep(0.05)
    assert _statuses(manager) == ["running"] * 3 + ["pending"] + ["running", "pending"]
    assert manager.runtime_snapshot()["workers"] == {"light_limit": 3, "heavy_limit": 1}
    held.set()
    _wait_until(lambda: _statuses(manager) == ["completed"] * 6)


@pytest.mark.parametrize("setting", ["MTDATA_TRAIN_WORKERS", "MTDATA_HEAVY_LIMIT"])
def test_limit_of_zero_means_one(store, jobs, monkeypatch, setting):
    monkeypatch.setenv(setting, "0")
    assert min(TaskManager(store=store, job_store=jobs).runtime_snapshot()["workers"].values()) == 1


def test_cancelled_job_leaves_the_queue_and_never_starts(manager, held, tools):
    tasks = [manager.submit(training(seconds=seconds))[0] for seconds in range(4)]
    _wait_until(lambda: _statuses(manager).count("running") == 3)
    waiting = next(task for task in tasks if manager.get_status(task).status == "pending")
    assert tools.cancel(task_id=waiting)["status"] == "cancelled"
    held.set()
    _wait_until(lambda: not manager._watchers)
    assert manager.get_status(waiting).status == "cancelled"
    assert manager.get_status(waiting).started_at is None


@pytest.mark.parametrize("obstacle", ["the method cannot be sent", "the store is no folder"])
def test_error_before_the_worker_starts_ends_the_job(manager, store, obstacle):
    if obstacle == "the store is no folder":
        store.root.write_text("")
        spec, reason = training(), "FileExistsError"
    else:
        spec, reason = training(seconds=lambda: 1), "PicklingError"
    job = manager.wait_for_status(manager.submit(spec)[0], timeout_seconds=WORKER_SECONDS)
    assert job.status == "failed"
    assert reason in job.error


def test_error_while_watching_stops_the_worker(manager, monkeypatch):
    worker = Mock(pid=1, is_alive=Mock(side_effect=[True, False]))
    manager._mp_context = SimpleNamespace(Pipe=lambda **_: (Mock(), Mock()), Process=lambda **_: worker)
    change = manager._jobs.change
    monkeypatch.setattr(
        manager._jobs, "change",
        lambda task_id, **values: change(task_id, **values) if "pid" not in values else 1 / 0,
    )
    job = manager.wait_for_status(manager.submit(training())[0])
    assert (job.status, job.error) == ("failed", "ZeroDivisionError: division by zero")
    worker.terminate.assert_called_once()


def test_closed_manager_accepts_no_training(manager):
    manager.shutdown()
    with pytest.raises(RuntimeError, match="closing"):
        manager.submit(training())


def test_ended_jobs_are_forgotten_after_a_while(manager, held, monkeypatch):
    held.set()
    old, new = (manager.submit(training(seconds=seconds))[0] for seconds in (1, 2))
    _wait_until(lambda: _statuses(manager) == ["completed"] * 2)
    manager._jobs.change(old, completed_at=time.time() - 7300)
    assert len(manager.list_tasks()) == 2
    monkeypatch.setenv("MTDATA_FORECAST_TASK_TTL_SECONDS", "7200")
    assert [job.task_id for job in manager.list_tasks()] == [new]


def test_answers_name_the_stage_and_the_time_instead_of_inventing_a_rest(manager, held, tools):
    task = tools.train(method="made_up")["task_id"]
    _wait_until(lambda: manager.get_status(task).stage == "fitting")
    manager._jobs.change(task, started_at=time.time() - 90)
    answer = tools.status(task_id=task, detail="full")
    assert (answer["status"], answer["stage"], answer["training_category"]) == ("running", "fitting", "fast")
    assert 90 <= answer["elapsed_seconds"] < 100
    assert not {"progress_fraction", "eta_seconds", "progress", "worker_pool", "worker_type"} & set(answer)
    row = tools.tasks()[0]
    assert (row["stage"], row["status"]) == ("fitting", "running")


def test_wait_that_runs_out_of_time_says_to_wait_again(held, tools):
    answer = tools.wait(task_id=tools.train(method="made_up")["task_id"], timeout_seconds=0)
    assert answer["error_code"] == "forecast_task_wait_timeout"
    assert "forecast_task_wait again" in answer["remediation"]
    assert "forecast_list_methods" not in str(answer)


def test_cancel_all_waits_once_for_all_jobs(manager, held, tools):
    for seconds in range(4):
        manager.submit(training(seconds=seconds))
    _wait_until(lambda: _statuses(manager).count("running") == 3)
    assert tools.cancel_all(dry_run=True)["matched"] == 4
    assert _statuses(manager).count("cancelled") == 0
    answer = tools.cancel_all(dry_run=False)
    assert (answer["cancelled"], answer["active_remaining"]) == (4, 0)
    assert {task["status"] for task in answer["tasks"]} == {"cancelled"}


def test_cancelling_does_not_wait_long_for_jobs_that_are_slow_to_stop(manager, tools, monkeypatch):
    released = threading.Event()
    monkeypatch.setattr(manager, "_watch_worker", lambda *_: released.wait(30) and {"status": "cancelled"})
    monkeypatch.setattr(forecast_tasks, "_CANCEL_WAIT_SECONDS", 1.0)
    task, *_ = (manager.submit(training(seconds=seconds))[0] for seconds in range(3))
    _wait_until(lambda: _statuses(manager) == ["running"] * 3)
    started = time.monotonic()
    answer = tools.cancel_all(dry_run=False)
    assert time.monotonic() - started < 2.8  # and not one second for each of them. A busy disk needs one, too.
    assert (answer["cancelled"], answer["active_remaining"]) == (0, 3)
    assert tools.cancel(task_id=task)["status"] == "cancelling"
    released.set()
    assert tools.wait(task_id=task)["status"] == "cancelled"


def test_cancelling_an_ended_or_unknown_job_says_so(manager, held, tools):
    held.set()
    task = tools.train(method="made_up")["task_id"]
    manager.wait_for_status(task)
    assert tools.cancel(task_id=task)["error"] == "The training has already ended: completed."
    assert tools.cancel(task_id="none")["error_code"] == "forecast_task_not_found"


@pytest.mark.parametrize("error, public", [
    (PermissionError(13, "Permission denied", r"C:\Users\Jane Doe\.mtdata\models\.lock"),
     "PermissionError: [Errno 13] Permission denied: '<local-path>'"),
    (RuntimeError(r"C:\Users\Jane Mary Doe\lib\a.py is broken. Look at D:\logs"),
     "RuntimeError: <local-path> is broken. Look at <local-path>"),
    (ValueError("no price in /home/jane/.mtdata/x.bin, 1/2 of the bars"),
     "ValueError: no price in <local-path> 1/2 of the bars"),
    (ValueError("first line\n  second line"), "ValueError: first line second line"),
    (MemoryError(), "MemoryError"),
])
def test_public_error_is_one_line_without_the_name_of_the_user(error, public):
    assert _public_training_error(error) == public


def test_worker_exit_names_the_cause():
    assert "SIGKILL" in _format_worker_exit(-9, platform_name="posix")
    assert "out-of-memory" in _format_worker_exit(-9, platform_name="posix")
    assert "0xC0000005" in _format_worker_exit(-1073741819, platform_name="nt")
    assert "access violation" in _format_worker_exit(-1073741819, platform_name="nt")
