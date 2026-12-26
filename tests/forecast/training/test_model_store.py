"""Stored models on disk: complete, shared between programs, and removed when nobody uses them."""

import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import pytest

from mtdata.forecast import job_store, model_store
from mtdata.forecast.model_store import ModelStore

DAY = 86400.0


@pytest.fixture
def store(tmp_path):
    return ModelStore(root=str(tmp_path / "models"), ttl_seconds=7 * DAY)


def _used(store, handle, days_ago):
    then = time.time() - days_ago * DAY
    os.utime(store.model_path(handle).with_name("metadata.json"), (then, then))


def _files(store):
    """All files but the lock, which filelock 4 removes after use, while version 3 leaves it."""
    return {path.relative_to(store.root).as_posix() for path in store.root.rglob("*") if path.is_file()} - {".lock"}


def test_model_comes_back_as_it_was_saved(store):
    data = b"\x00\x01binary data\xff"
    handle = store.save("mlf_rf", "EURUSD_H1", "abc", data, {"epochs": 50})
    assert handle.model_id == "mlf_rf/EURUSD_H1/abc"
    assert store.load_bytes(handle.model_id) == data
    found = store.get(handle.model_id)
    assert (found.method, found.data_scope, found.timeframe, found.metadata) == ("mlf_rf", "EURUSD_H1", "H1", {"epochs": 50})
    assert _files(store) == {".cleaned", "mlf_rf/EURUSD_H1/abc/model.bin", "mlf_rf/EURUSD_H1/abc/metadata.json"}


def test_second_training_replaces_the_model(store):
    store.save("m", "S_H1", "p", b"old", {"version": 1})
    store.save("m", "S_H1", "p", b"new", {"version": 2})
    assert store.load_bytes("m/S_H1/p") == b"new"
    assert store.get("m/S_H1/p").metadata == {"version": 2}


@pytest.mark.parametrize("model_id", ["bad_id", "m/S_H1/none", "../S_H1/p", "m/../p", "m/S_H1/.."])
def test_missing_or_malformed_id_finds_nothing(store, model_id):
    store.save("m", "S_H1", "p", b"data")
    assert store.get(model_id) is None
    assert store.delete(model_id) is False
    with pytest.raises(FileNotFoundError):
        store.load_bytes(model_id)


def test_looking_for_a_model_does_not_create_a_store(store):
    assert store.get("m/S_H1/p") is None
    assert store.list_models() == []
    store.cleanup_daily()
    assert not store.root.exists()


@pytest.mark.parametrize("parts", [("..", "s", "h"), ("m", "s", ".."), ("a/b", "s", "h"), ("a\\b", "s", "h"), ("m", "s", "a/b")])
def test_model_cannot_be_saved_outside_the_store(store, parts):
    with pytest.raises(ValueError):
        store.save(*parts, b"data")


def test_symbols_with_special_characters_stay_apart(store):
    scopes = ["EUR/USD_H1", "EUR\\USD_H1", "EUR_USD_H1", "EURUSD+_H1", "Volatility 75 Index_H1"]
    models = [store.save("m", scope, "p", scope.encode()) for scope in scopes]
    assert len({model.model_id for model in models}) == len(scopes)
    assert [store.load_bytes(model.model_id).decode() for model in models] == scopes


def test_listing_can_be_limited_to_a_method(store):
    for method, scope in (("b", "S2_H1"), ("a", "S1_H1"), ("a", "S3_H1")):
        store.save(method, scope, "p", b"data")
    assert [model.model_id for model in store.list_models()] == ["a/S1_H1/p", "a/S3_H1/p", "b/S2_H1/p"]
    assert [model.data_scope for model in store.list_models(method="a")] == ["S1_H1", "S3_H1"]


def test_expired_model_is_hidden_until_it_is_removed(store):
    old, new = store.save("m", "S_H1", "old", b"old"), store.save("m", "S_H1", "new", b"new")
    _used(store, old, days_ago=8)
    _used(store, new, days_ago=6)
    assert store.get(old.model_id) is None
    assert store.get(old.model_id, include_expired=True).params_hash == "old"
    assert [model.params_hash for model in store.list_models()] == ["new"]
    info = store.describe_model(old)
    assert (info["expired"], round(info["idle_seconds"] / DAY), info["size_bytes"] > 3, info["file_count"]) == (True, 8, True, 2)
    assert store.cleanup_expired() == 1
    assert [model.params_hash for model in store.list_models(include_expired=True)] == ["new"]


def test_using_a_model_keeps_it_longer_but_loading_does_not(store):
    model = store.save("m", "S_H1", "p", b"data")
    _used(store, model, days_ago=6)
    store.load_bytes(model.model_id)
    assert store.describe_model(model)["idle_seconds"] > 5 * DAY
    store.mark_used(model.model_id)
    assert store.describe_model(model)["idle_seconds"] < 60
    store.mark_used("m/S_H1/none")  # says nothing


def test_ttl_of_zero_keeps_models_forever(tmp_path):
    store = ModelStore(root=str(tmp_path), ttl_seconds=0)
    model = store.save("m", "S_H1", "p", b"data")
    _used(store, model, days_ago=1000)
    assert store.cleanup_expired() == 0
    assert store.get(model.model_id) is not None
    assert store.describe_model(model)["expires_in_seconds"] is None


def test_cleanup_removes_what_ended_programs_left_behind(store):
    kept = store.save("m", "S_H1", "p", b"data")
    for name in ("model.bin", "tmp1234.tmp"):
        half = store.root / "m" / "S_H1" / f"half {name}"
        half.mkdir()
        (half / name).write_bytes(b"saved, but the metadata is missing")
    logs = [store.root / ".task-diagnostics" / name for name in ("old.log", "new.log")]
    for path in (*logs, store.root / ".locks" / "m" / "p.lock", store.root / ".deleted" / "x" / "model.bin"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    os.utime(logs[0], (0, 0))
    (store.root / "empty" / "S_H1").mkdir(parents=True)
    assert store.cleanup_expired() == 2
    assert _files(store) == {
        ".cleaned", ".task-diagnostics/new.log",
        *(f"{kept.model_id}/{name}" for name in ("model.bin", "metadata.json")),
    }
    assert not (store.root / "empty").exists()


@pytest.mark.parametrize("setting, path_of, default", [
    ("MTDATA_MODEL_STORE", model_store._env_root, "models"), ("MTDATA_FORECAST_JOBS_DB", job_store._env_db_path, "forecast/jobs.sqlite"),
])
def test_the_paths_of_the_settings_can_start_at_home(monkeypatch, setting, path_of, default):
    """The guide writes them like that. Models went to a folder with the name ~ wherever the program was started."""
    for text in ("~/.mtdata/" + default, ""):  # A blank value counts as not set.
        monkeypatch.setenv(setting, text)
        assert Path(path_of()) == Path.home() / ".mtdata" / default


def test_cleanup_leaves_the_files_of_others_alone(store):
    """MTDATA_MODEL_STORE may point to a folder that somebody uses for other things as well."""
    others = {"photos/2025/summer/a.jpg", "whisper/snapshots/1a2b/model.bin", "whisper/snapshots/1a2b/config.json", "x/y/z/deep/b.txt"}
    for name in others:
        (store.root / name).parent.mkdir(parents=True, exist_ok=True)
        (store.root / name).write_text("mine")
    assert store.cleanup_expired() == 0
    assert _files(store) == {".cleaned", *others}


def test_saving_cleans_up_once_a_day(store):
    old = store.save("m", "S_H1", "old", b"old")
    _used(store, old, days_ago=8)
    store.save("m", "S_H1", "second", b"data")
    assert store.model_path(old).exists()
    os.utime(store.root / ".cleaned", (0, 0))
    store.save("m", "S_H1", "third", b"data")
    assert not store.model_path(old).exists()


def test_unreadable_metadata_hides_a_model_but_never_deletes_it(store, caplog):
    model = store.save("m", "S_H1", "p", b"data")
    store.save("m", "S_H1", "good", b"data")
    path = store.model_path(model).with_name("metadata.json")
    for text in ("{corrupt json", "[]", '{"metadata": 42, "created_at": 123}', '{"created_at": "NaN"}', '{"created_at": -1}'):
        path.write_text(text)
        _used(store, model, days_ago=1000)
        assert [handle.params_hash for handle in store.list_models(include_expired=True)] == ["good"]
        assert store.cleanup_expired() == 0
    assert "Corrupt or unreadable model metadata" in caplog.text
    assert store.model_path(model).read_bytes() == b"data"


def test_half_replaced_model_is_not_loaded(store):
    model = store.save("m", "S_H1", "p", b"one")
    store.model_path(model).write_bytes(b"two")
    with pytest.raises(FileNotFoundError, match="incomplete"):
        store.load_bytes(model.model_id)


def test_model_that_cannot_be_removed_completely_disappears_from_the_listing(store):
    model = store.save("m", "S_H1", "p", b"data")
    with patch("mtdata.forecast.model_store.shutil.rmtree", side_effect=PermissionError("in use")):
        assert store.delete(model.model_id) is True
    assert store.list_models(include_expired=True) == []
    store.cleanup_expired()
    assert not store.model_path(model).parent.exists()


def test_many_threads_save_and_read_without_an_error(store):
    store.save("m", "S_H1", "p", b"model 0")
    errors = []

    def work(number):
        # All of this takes 0.4 s, but on a fully loaded computer, six threads waited longer than the usual 10 s. Each thread
        # has a timeout of its own.
        store._lock.timeout = 60
        try:
            for _ in range(3):
                store.save("m", "S_H1", "p", f"model {number}".encode(), {"number": number})
                assert store.load_bytes("m/S_H1/p").startswith(b"model ")
                assert store.get("m/S_H1/p") is not None
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(number,)) for number in range(8)]
    started = time.monotonic()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert time.monotonic() - started < 60
    data = store.load_bytes("m/S_H1/p").decode()
    assert store.get("m/S_H1/p").metadata == {"number": int(data.split()[1])}


def test_reading_waits_until_another_program_has_saved(store):
    store.save("m", "S_H1", "p", b"data")
    with ThreadPoolExecutor(2) as pool:
        with ModelStore(root=str(store.root))._lock:
            reads = [pool.submit(read, "m/S_H1/p") for read in (store.get, store.load_bytes)]
            time.sleep(0.1)
            assert not any(read.done() for read in reads)
        assert [read.result(10) is not None for read in reads] == [True, True]


OTHER_PROGRAM = """
import sys, time
from mtdata.forecast.model_store import ModelStore
store = ModelStore(root=sys.argv[1])
for number in range(1000):
    store.save("m", "S_H1", "p", bytes([number % 256]) * 200_000)
    if number == 0:
        print("saved", flush=True)
    time.sleep(0.005)
"""


def test_model_never_looks_missing_while_another_program_replaces_it(store):
    process = subprocess.Popen(
        [sys.executable, "-c", OTHER_PROGRAM, str(store.root)], stdout=subprocess.PIPE, text=True,
        cwd=Path(__file__).resolve().parents[3],
    )
    try:
        assert process.stdout.readline() == "saved\n"
        for _ in range(40):
            assert store.get("m/S_H1/p") is not None
            assert len(set(store.load_bytes("m/S_H1/p"))) == 1
        assert process.poll() is None
    finally:
        process.kill()
        process.communicate()
    store.save("m", "S_H1", "p", b"The lock of a killed program is free.")
