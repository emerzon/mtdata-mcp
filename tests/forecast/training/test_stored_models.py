"""When a forecast uses a stored model, and what it says if it cannot."""

import os
import time
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from filelock import Timeout

from mtdata.forecast import forecast_engine, forecast_preprocessing, interface
from mtdata.utils.time import format_epoch_utc
from tests.forecast.training._made_up import HOUR, MadeUp

pytestmark = pytest.mark.usefixtures("quick_training")


@pytest.fixture
def forecast(tools):
    """Forecast with a stored model if there is one, else train and store it."""
    return lambda method="made_up", **settings: tools.generate(method=method, **{"model_cache": "reuse", **settings})


def _closed_at(market, bars_ago=0):
    return format_epoch_utc(market.bars["time"].iloc[market.closed - 1 - bars_ago] + HOUR)


def test_plain_forecast_uses_a_trained_model_but_stores_none(tools, store):
    assert "model_info" not in tools.generate(method="made_up")
    assert store.list_models() == []
    trained = tools.wait(task_id=tools.train(method="made_up")["task_id"])
    assert tools.generate(method="made_up")["model_info"]["model_id"] == trained["model_id"]


def test_another_lookback_needs_another_model(forecast, store):
    short, usual = forecast(lookback=100), forecast()
    assert usual["model_info"]["source"] == "synchronous_training"
    assert usual["forecast"] != short["forecast"]
    assert forecast(lookback=1000)["model_info"]["model_id"] == usual["model_info"]["model_id"]
    assert len(store.list_models()) == 2


def test_model_id_brings_its_lookback(forecast):
    short = forecast(lookback=100)
    forecast()
    again = forecast(model_id=short["model_info"]["model_id"])
    assert again["forecast"] == short["forecast"]
    assert again["data_window"]["history_bars_used"] == 100


def test_short_answer_says_what_the_stored_model_learned_from(forecast, market):
    assert "model_info" not in forecast("made_up_live", detail="compact")
    trained_until = _closed_at(market)
    market.next_bar()
    answer = forecast("made_up_live", detail="compact")
    model = answer["model_info"]
    assert set(model) == {"model_id", "training_end", "training_bars"}
    assert model["training_bars"] == 340
    assert pd.Timestamp(model["training_end"]) == pd.Timestamp(trained_until)


def test_model_id_with_other_settings_names_the_difference(forecast):
    model_id = forecast(horizon=5, params={"seconds": 0})["model_info"]["model_id"]
    answer = forecast(horizon=6, lookback=50, model_id=model_id)
    assert answer["error_code"] == "forecast_model_incompatible"
    assert answer["error"].endswith("trained with other settings: horizon, lookback_bars, seconds.")
    assert answer["details"]["mismatches"]["horizon"] == {"stored": 5, "requested": 6}


def test_model_id_with_another_period_names_both_in_plain_words(forecast, market):
    since = "2024-01-10T00:00:00Z"
    model_id = forecast(start=since)["model_info"]["model_id"]
    market.next_bar()
    answer = forecast(start=since, model_id=model_id)
    assert answer["error"].endswith("trained with other settings: period.")
    assert answer["details"]["mismatches"] == {"period": {
        "stored": f"124 bars from {since} to {_closed_at(market, 1)}",
        "requested": f"125 bars from {since} to {_closed_at(market)}",
    }}
    # The same bars, but one request names them by as_of and the other one by their end.
    end = _closed_at(market)
    model_id = forecast(as_of=end, lookback=50)["model_info"]["model_id"]
    assert set(forecast(end=end, lookback=50, model_id=model_id)["details"]["mismatches"]) == {"training_window_mode"}


@pytest.mark.parametrize("by_id", [True, False])
def test_model_for_one_bar_says_so_after_the_next(forecast, market, by_id):
    model_id, trained_until = forecast()["model_info"]["model_id"], _closed_at(market)
    market.next_bar()
    answer = forecast(**({"model_id": model_id} if by_id else {"model_cache": "require_existing"}))
    assert answer["error_code"] == "forecast_model_unusable"
    assert answer["error"] == (
        f"The stored model learned from bars up to {trained_until}, and made_up cannot continue it with newer bars. "
        f"The last one closed at {_closed_at(market)}."
    )
    assert ("model_id" if by_id else "forecast_train") in answer["remediation"]
    assert forecast()["model_info"]["source"] == "synchronous_training"


@pytest.mark.parametrize("method, window, policy", [
    ("made_up", {}, "exact_training_anchor"),
    ("made_up_live", {}, "live_latest_artifact"),
    ("made_up_live", {"as_of": "2024-01-10T00:00:00Z"}, "exact_training_anchor"),
])
def test_reuse_policy_is_right_from_the_training_on(forecast, method, window, policy):
    answers = [forecast(method, **window)["model_info"] for _ in range(2)]
    assert [model["source"] for model in answers] == ["synchronous_training", "model_store"]
    assert [model["reuse_policy"] for model in answers] == [policy, policy]


def test_age_of_a_model_counts_bars_and_not_the_weekend(forecast, market):
    forecast("made_up_live")
    market.bars.loc[market.closed:, "time"] += 49 * HOUR
    market.next_bar()
    model = forecast("made_up_live")["model_info"]
    assert (model["source"], model["model_staleness_bars"]) == ("model_store", 1)


@pytest.mark.parametrize("lookback", [None, 5])
def test_live_model_is_outdated_after_one_season(forecast, market, lookback):
    forecast("made_up_live", lookback=lookback, params={"seasonality": 6})
    market.next_bar(7)
    answer = forecast("made_up_live", lookback=lookback, params={"seasonality": 6}, model_cache="require_existing")
    assert "more than 6 new bars are too many" in answer["error"]


def test_model_of_a_volume_goes_on_by_the_hour(forecast, market):
    settings = {"method": "made_up_live", "target_spec": {"column": "tick_volume"}, "horizon": 24}
    busy = (market.bars["time"] // HOUR % 24).between(13, 16)
    market.bars["tick_volume"] = 100.0 + 900.0 * busy
    first = forecast(**settings)
    market.next_bar(6)
    later = forecast(**settings)
    assert later["model_info"]["model_id"] == first["model_info"]["model_id"]
    assert later["model_info"]["model_staleness_bars"] == 6
    values = [row["value"] for row in later["forecast"]]
    np.testing.assert_allclose(values, 100.0 + 900.0 * busy[market.closed:market.closed + 24], rtol=0.4)
    # It learned what is usual for an hour, so it knows nothing about a volume without busy hours.
    market.bars["tick_volume"] = 100.0 + market.bars.index % 7
    assert "There is no stored model" in forecast(**settings, model_cache="require_existing")["error"]


def test_model_that_knows_later_bars_is_refused(forecast, market):
    forecast()
    trained_until = _closed_at(market)
    market.next_bar(-2)
    assert f"up to {trained_until}, but the last bar" in forecast(model_cache="require_existing")["error"]


def test_ephemeral_forecast_leaves_the_store_alone(forecast, store, monkeypatch):
    first = forecast(model_cache="ephemeral")
    assert "model_info" not in first
    assert store.list_models() == []
    forecast()
    monkeypatch.setattr(store, "load_bytes", Mock(side_effect=AssertionError("The store must not be read.")))
    assert forecast(model_cache="ephemeral")["forecast"] == first["forecast"]


@pytest.mark.parametrize("settings", [{"async_mode": True}, {"model_id": "theta/TEST_H1/0123456789abcdef"}])
def test_method_that_is_not_trained_refuses_settings_for_training(forecast, settings):
    answer = forecast("theta", **settings)
    assert answer["success"] is False
    assert "theta" in answer["error"] and ("trainable" in answer["error"] or "stored model" in answer["error"])


def test_expired_model_is_not_called_missing(forecast, store):
    model_id = forecast()["model_info"]["model_id"]
    then = time.time() - 8 * 86400
    os.utime(store.root / model_id / "metadata.json", (then, then))
    answer = forecast(model_id=model_id)
    assert answer["error"].startswith(f"The stored model '{model_id}' has expired. It was last used on ")
    assert "7 days without use" in answer["error"]
    missing = forecast(model_id=model_id[:-1] + "x")
    assert missing["error"] == f"There is no stored model '{model_id[:-1]}x'."


def test_reason_of_a_failed_prediction_reaches_the_user(forecast, store, monkeypatch, caplog):
    model = store.get(forecast()["model_info"]["model_id"])
    last_used = store.describe_model(model)["last_used"]
    monkeypatch.setattr(MadeUp, "predict_with_model", Mock(side_effect=RuntimeError("numba cache is damaged")))
    assert "RuntimeError: numba cache is damaged" in forecast(model_cache="require_existing")["error"]
    assert f"Stored model {model.model_id} cannot be used" in caplog.text
    # The failure does not count as a use, which would keep the model longer.
    assert store.describe_model(model)["last_used"] == last_used


LOCKED = "another program keeps the store locked, or its folder cannot be written"


@pytest.mark.parametrize("error, reason", [
    (OSError(28, "No space left on device"), "No space left on device"),
    (Timeout("C:/Users/me/.mtdata/models/.lock"), LOCKED),
])
def test_forecast_survives_a_store_that_cannot_be_written(forecast, monkeypatch, error, reason):
    expected = forecast(model_cache="ephemeral")["forecast"]
    monkeypatch.setattr("mtdata.forecast.model_store.atomic_write_bytes", Mock(side_effect=error))
    answer = forecast()
    assert answer["forecast"] == expected
    assert f"The model could not be stored: {reason}." in answer["warnings"]
    assert "model_info" not in answer


@pytest.mark.parametrize("error, reason", [
    (PermissionError(13, "Permission denied"), "Permission denied"),
    (Timeout("C:/Users/me/.mtdata/models/.lock"), LOCKED),
])
def test_forecast_survives_a_store_that_cannot_be_read(forecast, store, monkeypatch, error, reason):
    model_id = forecast()["model_info"]["model_id"]
    monkeypatch.setattr(store, "_read_handle", Mock(side_effect=error))
    assert forecast(model_cache="use_existing")["success"]
    for request in ({"model_id": model_id}, {"model_cache": "require_existing"}):
        assert forecast(**request)["error"] == f"The model store cannot be read: {reason}."


def test_model_of_another_library_version_is_trained_again(forecast, monkeypatch):
    first = forecast()
    monkeypatch.setattr(interface, "_python_runtime_version", lambda: "9.9")
    answer = forecast(model_cache="require_existing")
    assert "trained with other versions: python 3" in answer["error"] and "(now 9.9)" in answer["error"]
    assert forecast()["forecast"] == first["forecast"]


def test_model_does_not_outlive_a_change_of_the_code(forecast, monkeypatch, tmp_path):
    # A change of a default, such as the number of lags, left the identity as it was. Models trained before it were
    # used for up to a day of bars.
    first = forecast()
    monkeypatch.setattr(interface, "_CODE_VERSION", "newer")
    assert "made by another version of mtdata" in forecast(model_cache="require_existing")["error"]
    again = forecast()["model_info"]
    assert (again["source"], again["model_id"]) == ("synchronous_training", first["model_info"]["model_id"])
    assert forecast()["model_info"]["source"] == "model_store"

    method = tmp_path / "forecast" / "methods" / "trees.py"
    method.parent.mkdir(parents=True)
    method.write_text("LAGS = 24")
    before = interface._code_version(tmp_path)
    assert interface._code_version(tmp_path) == before
    method.write_text("LAGS = 10")
    assert interface._code_version(tmp_path) != before


@pytest.mark.parametrize("symbol", ["EURUSD+", "BTCUSD#", "US500.cash", "Volatility 75 Index"])
def test_model_id_works_for_every_symbol_name(forecast, symbol):
    model_id = forecast(symbol=symbol)["model_info"]["model_id"]
    assert forecast(symbol=symbol, model_id=model_id)["model_info"]["source"] == "model_store"


def test_model_id_of_another_symbol_is_refused(forecast):
    model_id = forecast(symbol="GBPUSD")["model_info"]["model_id"]
    answer = forecast(symbol="EURUSD", model_id=model_id)
    assert answer["error"] == f"The model ID '{model_id}' does not belong to made_up on EURUSD_H1."


@pytest.mark.parametrize("spelling, name", [("EUR/USD", "EURUSD"), ("us500.cash", "US500.cash")])
def test_training_and_forecast_use_the_name_of_the_broker(tools, monkeypatch, spelling, name):
    monkeypatch.setattr(forecast_engine, "resolve_forecast_symbol", lambda asked: (name, asked))
    started = tools.train(symbol=spelling, method="made_up")
    assert started["symbol_requested"].lower() == spelling.lower()
    trained = tools.wait(task_id=started["task_id"])
    assert trained["model_id"].startswith(f"made_up/{name}_H1/")
    answer = tools.generate(symbol=spelling, method="made_up", model_id=trained["model_id"])
    assert answer["model_info"]["source"] == "model_store"


def test_features_from_umap_need_a_fresh_model(tools, monkeypatch, store):
    class FirstColumns:
        def fit_transform(self, values):
            return values[:, :2]

        transform = fit_transform

    monkeypatch.setattr(forecast_preprocessing, "_create_dimred_reducer", lambda *_: (FirstColumns(), {}))
    request = {
        "method": "mlf_lightgbm",
        "features": {"include": ["open", "high", "low"], "observed_future_policy": "carry_forward"},
        "dimred": {"method": "umap"},
    }
    answer = tools.generate(**request, model_cache="reuse")
    in_background = tools.wait(task_id=tools.generate(**request, model_cache="reuse", async_mode=True)["task_id"])
    assert in_background["forecast_answer"]["forecast"] == answer["forecast"]
    assert "message" not in in_background
    for stored_nothing in (answer, in_background["forecast_answer"]):
        assert "model_info" not in stored_nothing
        assert "The model could not be stored: UMAP reduces the features differently every time." in stored_nothing["warnings"]
    assert store.list_models() == []
    assert "UMAP" in tools.generate(**request, model_cache="require_existing")["error"]
    assert "UMAP" not in str(tools.generate(**request).get("warnings"))
