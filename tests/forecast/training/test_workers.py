"""What reaches a worker process, and what comes back."""

import pickle

from mtdata.forecast.forecast_registry import ForecastRegistry
from tests.forecast.training._made_up import WORKER_SECONDS, prices


def _trainable_methods():
    return [
        name for name in ForecastRegistry.get_all_method_names()
        if ForecastRegistry.get_method_info(name)["supports_training"]
    ]


def test_every_trainable_method_can_be_sent_to_a_worker(manager, monkeypatch):
    sent = []
    monkeypatch.setattr(manager, "_run_heavy_task", lambda task_id, spec, timeout: sent.append(spec))
    methods = _trainable_methods()
    for method in methods:
        manager.submit(method, prices(), 3, 1, {}, "EURUSD_H1")
    manager.shutdown(wait=True)
    assert [pickle.loads(pickle.dumps(spec)).method_name for spec in sorted(sent, key=lambda s: s.method_name)] == methods


def test_worker_trains_one_method_of_every_library(manager, store):
    methods = ("sf_theta", "skt_naive", "mlf_lightgbm")
    jobs = {method: manager.submit(method, prices(), 3, 1, {}, "EURUSD_H1")[0] for method in methods}
    for method, job in jobs.items():
        done = manager.wait_for_status(job, timeout_seconds=WORKER_SECONDS)
        assert (done.status, done.error) == ("completed", None)
        model = ForecastRegistry.get(method).deserialize_artifact(store.load_bytes(done.result.model_id))
        assert model is not None
