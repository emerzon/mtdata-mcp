import logging
import os
import sqlite3
import time

import psutil
import pytest

from mtdata.forecast import job_store
from mtdata.forecast.interface import TrainedModelHandle
from mtdata.forecast.job_store import ABANDONED, JobStore, TrainingJob

MINE = {"owner_pid": os.getpid(), "owner_started": psutil.Process().create_time()}


@pytest.fixture
def store(tmp_path):
    return JobStore(path=str(tmp_path / "jobs.sqlite"))


def _job(task_id="task", *, params_hash="hash", status="running", **values):
    return TrainingJob(task_id, "mlf_rf", "EURUSD_H1", params_hash, status, 1000.0, **{**MINE, **values})


def test_job_comes_back_as_it_was_added(store):
    model = TrainedModelHandle("mlf_rf/EURUSD_H1/hash", "mlf_rf", "EURUSD_H1", "hash", 1000.0, {"params_used": {"a": 1}})
    job = _job(stage="fitting", pid=4321, started_at=1001.0, result=model)
    store.add(job)
    assert store.get("task") == job
    assert store.get("none") is None


def test_change_can_depend_on_the_status(store):
    store.add(_job(status="pending"))
    assert store.change("task", only_if="pending", status="running")
    assert not store.change("task", only_if="pending", status="cancelled")
    assert store.get("task").status == "running"


def test_only_one_job_trains_a_model(store):
    store.add(_job("first", status="completed"))
    store.add(_job("second"))
    with pytest.raises(sqlite3.IntegrityError):
        store.add(_job("third", status="pending"))
    assert store.find_active("mlf_rf", "EURUSD_H1", "hash").task_id == "second"
    store.change("second", status="failed")
    assert store.find_active("mlf_rf", "EURUSD_H1", "hash") is None


@pytest.mark.parametrize("owner, status", [
    ({}, "running"),
    ({"owner_pid": 999_999}, "failed"),
    ({"owner_started": MINE["owner_started"] - 60}, "failed"),  # another program got the same ID
    ({"owner_pid": None, "owner_started": None, "pid": os.getpid()}, "running"),  # of an older version
    ({"owner_pid": None, "owner_started": None, "pid": 999_999}, "failed"),
])
def test_job_lives_as_long_as_its_program(store, owner, status):
    store.add(_job(**owner))
    assert store.get("task").status == status
    assert store.list_jobs(status=status)[0].error == (ABANDONED if status == "failed" else None)
    assert (store.find_active("mlf_rf", "EURUSD_H1", "hash") is None) == (status == "failed")


def test_job_that_ended_just_before_its_program_is_not_lost(store, monkeypatch):
    store.add(_job())

    def ends_with_its_job(job):
        store.change(job.task_id, status="completed")
        return False

    monkeypatch.setattr(job_store, "_program_runs", ends_with_its_job)
    assert (store.get("task").status, store.get("task").error) == ("completed", None)


def test_cleanup_forgets_only_what_ended_long_ago(store):
    now = time.time()
    for task_id, status, completed_at in (("old", "failed", now - 100), ("new", "completed", now), ("live", "running", None)):
        store.add(_job(task_id, params_hash=task_id, status=status, completed_at=completed_at))
    assert store.cleanup_completed(max_age_seconds=50) == 1
    assert {job.task_id for job in store.list_jobs()} == {"new", "live"}


def test_file_of_an_older_version_gets_the_missing_columns(tmp_path):
    path = tmp_path / "jobs.sqlite"
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE jobs (task_id TEXT PRIMARY KEY, method TEXT NOT NULL, data_scope TEXT NOT NULL, "
            "params_hash TEXT NOT NULL, status TEXT NOT NULL, progress_json TEXT, result_json TEXT, error TEXT, "
            "pid INTEGER, heartbeat_at REAL, cancel_requested INTEGER NOT NULL DEFAULT 0, model_id TEXT, "
            "created_at REAL NOT NULL, started_at REAL, completed_at REAL)"
        )
        connection.execute(
            "INSERT INTO jobs (task_id, method, data_scope, params_hash, status, progress_json, result_json, created_at) "
            """VALUES ('old', 'nhits', 'EURUSD_H1', 'h', 'completed', '{"step": 3, "total_steps": 3}', """
            """'{"model_id": "nhits/EURUSD_H1/h", "method": "nhits", "data_scope": "EURUSD_H1", "params_hash": "h", """
            """"created_at": 5.0, "metadata": {}, "gone": 1}', 1.0)"""
        )
    for _ in range(2):  # the second time, the columns are there
        job = JobStore(path=str(path)).get("old")
        assert (job.status, job.stage, job.result.model_id) == ("completed", None, "nhits/EURUSD_H1/h")


def test_corrupted_payload_json_does_not_break_reads(store):
    store.add(_job(stage="fitting"))
    with store._connect() as connection:
        connection.execute("UPDATE jobs SET progress_json = '{broken json', result_json = '[]'")
    assert (store.get("task").stage, store.get("task").result) == (None, None)


def test_corrupt_job_database_is_quarantined_and_recreated(tmp_path, caplog):
    database = tmp_path / "jobs.sqlite"
    corrupt_bytes = b"CORRUPTED-GARBAGE-DATA"
    database.write_bytes(corrupt_bytes)

    with caplog.at_level(logging.WARNING, logger="mtdata.forecast.job_store"):
        store = JobStore(path=str(database))

    quarantined = list(tmp_path.glob("jobs.sqlite.corrupt-*"))
    assert len(quarantined) == 1
    assert quarantined[0].read_bytes() == corrupt_bytes
    assert store.list_jobs() == []
    store.add(_job())
    assert store.get("task") is not None
    assert "has been quarantined" in caplog.text


def test_non_corruption_database_error_is_not_replaced(tmp_path, monkeypatch):
    database = tmp_path / "jobs.sqlite"
    database.write_bytes(b"preserve-me")

    def locked(_self):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(JobStore, "_init_db", locked)

    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        JobStore(path=str(database))

    assert database.read_bytes() == b"preserve-me"
    assert list(tmp_path.glob("jobs.sqlite.corrupt-*")) == []
