"""Several programs share one list of training jobs."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest

from tests.forecast.training import _program
from tests.forecast.training._made_up import WORKER_SECONDS

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def program(tmp_path, jobs, store):
    """Start another program that trains for the given numbers of seconds with one worker."""
    started = []

    def start(*seconds):
        environment = {
            **os.environ, "PYTHONPATH": os.pathsep.join((str(ROOT), os.environ["PYTHONPATH"])),
            "MTDATA_FORECAST_JOBS_DB": str(jobs.path), "MTDATA_MODEL_STORE": str(store.root),
            "MTDATA_TRAIN_WORKERS": "1",
        }
        process = subprocess.Popen(
            [sys.executable, _program.__file__, str(tmp_path / "close"), *map(str, seconds)],
            env=environment, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True,
        )
        started.append(process)
        return process, json.loads(process.stdout.readline())

    yield start
    for process in started:
        process.kill()
        process.communicate()


def _wait_until(condition):
    deadline = time.monotonic() + WORKER_SECONDS
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.05)
    return condition()


def test_other_programs_leave_jobs_alone_but_can_cancel_them(program, manager, tmp_path):
    process, (running, waiting, last) = program(60, 61, 62)
    manager.shutdown()  # closes another program, which has no trainings of its own
    assert [manager.get_status(task).status for task in (running, waiting, last)] == ["running", "pending", "pending"]
    assert manager.runtime_snapshot()["queue_positions"] == {waiting: 1, last: 2}

    assert manager.cancel(waiting).status == "cancelled"
    worker = manager.get_status(running).pid
    assert manager.cancel(running).cancel_requested
    assert manager.wait_for_status(running, timeout_seconds=WORKER_SECONDS).status == "cancelled"
    assert not psutil.pid_exists(worker)

    # Closing the program stops its trainings instead of waiting for them.
    assert _wait_until(lambda: manager.get_status(last).stage == "fitting")
    worker, asked = manager.get_status(last).pid, time.monotonic()
    (tmp_path / "close").touch()
    process.wait(timeout=20)
    assert time.monotonic() - asked < 5
    assert not psutil.pid_exists(worker)
    job = manager.get_status(last)
    assert (job.status, job.error) == ("cancelled", "The program that ran this training was closed.")
    assert process.stdout.read() == ""  # what the workers printed is not in the output of their program


def test_job_of_a_killed_program_is_lost_and_makes_room(program, manager, tools):
    process, (task,) = program(60)
    worker = psutil.Process(manager.get_status(task).pid)
    process.kill()
    process.wait()
    worker.wait(timeout=20)  # its training would have gone on for much longer
    answer = tools.wait(task_id=task)
    assert (answer["status"], answer["error_code"]) == ("failed", "forecast_task_orphaned")
    assert answer["error"] == "The program that ran this training has ended."
    assert "stays open" in answer["remediation"]
