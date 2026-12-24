"""How long large models stay in memory."""

import gc
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pytest

from mtdata.forecast.model_cache import ModelCache


class Model:
    pass


def test_model_is_loaded_once():
    cache, load = ModelCache(), Mock(side_effect=Model)
    assert cache.get_or_load("a", load) is cache.get_or_load("a", load)
    load.assert_called_once_with()


def test_memory_holds_the_two_models_that_were_used_last():
    cache = ModelCache()
    models = {}
    for name in ("a", "b", "a", "c"):
        models[name] = weakref.ref(cache.get_or_load(name, Model))
        gc.collect()
    assert [name for name in "abc" if models[name]() is not None] == ["a", "c"]
    cache.clear()
    gc.collect()
    assert models["a"]() is None


def test_two_threads_that_need_the_same_model_load_it_once():
    cache, together = ModelCache(), threading.Barrier(2, timeout=30)
    load = Mock(side_effect=Model)

    def ask(_):
        together.wait()
        return cache.get_or_load("a", load)

    with ThreadPoolExecutor(2) as pool:
        first, second = pool.map(ask, range(2))
    assert first is second
    load.assert_called_once_with()


def test_a_download_does_not_block_the_other_models():
    cache, finish = ModelCache(), threading.Event()
    ready = cache.get_or_load("ready", Model)
    with ThreadPoolExecutor(1) as pool:
        slow = pool.submit(cache.get_or_load, "slow", lambda: finish.wait(30) and Model())
        assert cache.get_or_load("ready", Mock(side_effect=AssertionError("loaded again"))) is ready
        assert not slow.done()
        finish.set()
        assert isinstance(slow.result(30), Model)


def test_a_failed_download_is_tried_again():
    cache = ModelCache()
    with pytest.raises(OSError):
        cache.get_or_load("a", Mock(side_effect=OSError("no connection")))
    assert isinstance(cache.get_or_load("a", Model), Model)
