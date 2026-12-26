"""What forecast_models_list says about stored models, and whether that is true."""

import pandas as pd
import pytest

from mtdata.bootstrap.tools import bootstrap_tools
from mtdata.core import forecast_tasks
from mtdata.core.detail_levels import DETAIL_LEVELS
from mtdata.forecast import interface
from mtdata.forecast.interface import ForecastMethod
from tests.core._levels import levels_that_count
from tests.forecast.training._made_up import HOUR

pytestmark = pytest.mark.usefixtures("quick_training")


@pytest.fixture
def train(tools):
    def train(method="made_up", **settings):
        return tools.generate(method=method, model_cache="reuse", **settings)["model_info"]["model_id"]

    return train


def _hours_after(row, field):
    return (pd.Timestamp(row[field]) - pd.Timestamp(row["training_end"])) / pd.Timedelta(hours=1)


@pytest.mark.parametrize("detail", ["compact", "standard", "full"])
def test_listing_says_until_when_a_model_can_be_used(tools, train, market, detail):
    train(), train("made_up_live", params={"seasonality": 6})
    once, live = tools.models(detail=detail)
    assert pd.Timestamp(once["training_end"]).timestamp() == market.bars["time"][market.closed - 1] + HOUR
    assert (_hours_after(once, "usable_until"), _hours_after(live, "usable_until")) == (1, 7)
    assert once["horizon"] == 12
    assert 6.9 < once["expires_in_days"] <= 7
    assert "problem" not in once
    # Until then, newer bars do no harm. Then they do.
    for method, bars in (("made_up", 1), ("made_up_live", 7)):
        settings = {"params": {"seasonality": 6}} if method == "made_up_live" else {}
        market.next_bar(bars - 1)
        assert tools.generate(method=method, model_cache="require_existing", **settings)["success"]
        market.next_bar()
        assert not tools.generate(method=method, model_cache="require_existing", **settings)["success"]
        market.next_bar(-bars)


def test_every_published_level_says_more_about_models_and_jobs(tools):
    bootstrap_tools()
    job = tools.train(method="made_up", wait=True)["task_id"]
    for tool, arguments in {
        "forecast_models_list": {}, "forecast_task_list": {}, "forecast_task_status": {"task_id": job},
        "forecast_task_wait": {"task_id": job},
    }.items():
        assert levels_that_count(tool, **arguments) == DETAIL_LEVELS[tool].keys(), tool


@pytest.mark.parametrize("settings", [
    {},
    {"lookback": 50, "params": {"seconds": 0}, "quantity": "return"},
    {"as_of": "2024-01-10T00:00:00Z", "lookback": 50},
    {"start": "2024-01-02T00:00:00Z", "end": "2024-01-10T00:00:00Z"},
    {"denoise": {"method": "ema", "params": {"span": 5}}},
    {"target_spec": {"column": "tick_volume"}},
    {"method": "sf_theta"},
    {"method": "mlf_lightgbm", "dimred": {"method": "pca", "params": {"n_components": 1}},
     "features": {"include": ["open", "high"], "observed_future_policy": "carry_forward"}},
])
def test_reuse_request_of_the_listing_gives_the_same_forecast(tools, settings):
    first = tools.generate(**{"method": "made_up", "model_cache": "reuse", **settings})
    (row,) = tools.models(detail="full")
    again = tools.generate(**row["reuse_request"])
    assert again["model_info"]["source"] == "model_store"
    assert again["forecast"] == first["forecast"]
    assert ("usable_until" in row) == (not {"as_of", "start"} & set(settings))
    assert "compatibility_fingerprint" in row and "compatibility_fingerprint" not in row["metadata"]


def test_model_that_cannot_be_loaded_is_marked(tools, train, monkeypatch):
    train()
    monkeypatch.setattr(interface, "_python_runtime_version", lambda: "9.9")
    (row,) = tools.models()
    assert "trained with other versions: python 3" in row["problem"]
    assert "usable_until" not in row


def test_model_of_another_version_is_marked_because_it_fits_no_request(tools, train):
    with pytest.MonkeyPatch.context() as former:
        former.setattr(interface, "_CODE_VERSION", "former")
        former.setattr(ForecastMethod, "hash_fingerprint", staticmethod(lambda fingerprint: "former"))
        model_id = train()
    problem = "The stored model was made by another version of mtdata. Train it again."
    row, = tools.models()
    assert row["problem"] == problem and row.get("expires_in_days") is None  # It said that it was good for days.
    refused = tools.generate(method="made_up", model_id=model_id)
    assert (refused["error"], refused["error_code"]) == (problem, "forecast_model_unusable")


def test_damaged_file_and_unknown_method_are_marked(tools, train, store):
    train()
    store.model_path(store.list_models()[0]).write_bytes(b"MTDATA-ARTIFACT\x00\x00\x00\x00\x10nonsense")
    assert tools.models()[0]["problem"] == "The file of the stored model is damaged. Train it again."
    store.save("nhats", "TEST_H1", "p", b"data")
    assert "'nhats' does not exist" in tools.models(method="nhats")[0]["problem"]


@pytest.mark.parametrize("settings, use", [
    ({}, "for the same settings, at least until 2024-01-15T05:00:00Z. Newer bars can outdate it then."),
    ({"start": "2024-01-02T00:00:00Z"}, "at least until 2024-01-15T05:00:00Z. Newer bars can outdate it then."),
    ({"as_of": "2024-01-10T00:00:00Z"}, "for the same settings and the same part of the history."),
    ({"start": "2024-01-02T00:00:00Z", "end": "2024-01-10T00:00:00Z"}, "and the same part of the history."),
])
def test_finished_training_says_what_the_model_is_good_for(tools, settings, use):
    answer = tools.wait(task_id=tools.train(method="made_up", **settings)["task_id"])
    assert answer["message"].endswith(use)
    assert ("usable_until" in answer) == ("until" in use)


@pytest.mark.parametrize("status, message", [("missing", "is gone"), ("expired", "has expired"), ("unknown", "could not be read")])
def test_finished_training_does_not_promise_a_model_that_is_not_there(tools, monkeypatch, status, message):
    task = tools.train(method="made_up")["task_id"]
    tools.wait(task_id=task)
    monkeypatch.setattr(forecast_tasks, "_model_store_status", lambda handle: status)
    answer = tools.status(task_id=task)
    assert answer["model_store_status"] == status
    assert message in answer["message"]
    assert "usable_until" not in answer


def test_model_whose_folder_cannot_be_read_does_not_hide_the_others(tools, train, store, monkeypatch):
    train(), train("made_up_live")
    describe = store.describe_model
    monkeypatch.setattr(
        store, "describe_model",
        lambda model, **options: describe(model, **options) if model.method == "made_up_live" else (_ for _ in ()).throw(OSError("busy")),
    )
    broken, good = tools.models()
    assert broken["problem"] == "busy"
    assert "problem" not in good
