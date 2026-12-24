"""What every route does with the answer of a tool."""

import numpy as np
import pandas as pd
import pytest

from mtdata.core import web_api
from mtdata.forecast.model_store import ModelStore

NUMPY = {
    "flag": np.bool_(True), "count": np.int64(3), "small": np.float32(0.5), "values": np.array([1.0, np.nan]),
    "missing": float("nan"), "nested": [{"worst": float("-inf")}], np.int64(5): pd.Timestamp("2026-01-05T08:00Z"),
}


@pytest.mark.parametrize(("path", "tool"), [
    ("/api/v1/tick", "_market_ticker_tool"), ("/api/v1/support-resistance", "support_resistance_levels"),
])
def test_numpy_values_and_nan_are_ordinary_json(client, monkeypatch, path, tool):
    """FastAPI knows no numpy values and answered 500 for a single one."""
    monkeypatch.setattr(web_api, tool, lambda **_: {"success": True, "supports": [NUMPY], "data": NUMPY})
    response = client.get(path, params={"symbol": "BTCUSD", "detail": "full"})
    assert response.status_code == 200, response.text
    answer = response.json()["data"]
    assert (answer["flag"], answer["count"], answer["small"]) == (True, 3, 0.5)
    assert (answer["values"], answer["missing"], answer["nested"]) == ([1.0, None], None, [{"worst": None}])
    assert answer["5"].startswith("2026-01-05T08:00:00")


def test_a_backtest_shows_every_forecast(broker, client):
    """detail=full is what the guide recommends for each forecast and trade. It ended in an internal error."""
    body = {"symbol": "BTCUSD", "methods": ["theta"], "steps": 5, "detail": "full"}
    direct = client.post("/api/v1/backtest", json=body)
    by_tool = client.post("/api/v1/tools/forecast_backtest_run/invoke", json={"arguments": body})
    assert (direct.status_code, by_tool.status_code) == (200, 200), direct.text
    assert '"direction_correct":' in direct.text and '"direction_correct":' in by_tool.text


def test_all_stored_models_can_be_listed(client, monkeypatch, tmp_path):
    """The route showed ten models and had no way to ask for the others."""
    store = ModelStore(root=tmp_path)
    for number in range(12):
        store.save(method="theta", data_scope="BTCUSD_H1", params_hash=f"h{number:02}", artifact_bytes=b"model")
    monkeypatch.setattr("mtdata.core.forecast_tasks._get_model_store", lambda: store)
    everything = client.get("/api/v1/models").json()
    assert everything["count"] == len(everything["models"]) == 12
    page = client.get("/api/v1/models", params={"limit": 5, "offset": 10}).json()
    assert (page["count"], page["pagination"]["total"]) == (2, 12)
    assert page["models"] == everything["models"][10:]


def test_the_session_strip_counts_all_open_positions(broker, client, monkeypatch):
    """60 open positions were shown as 50, the number of rows on a page."""
    monkeypatch.setattr("mtdata.core.news.news", lambda **_: {"success": True})
    for number in range(1, 61):
        broker.open(number, "BUY", 1_020.0)
    assert client.get("/api/v1/session-strip").json()["exposure_count"] == 60


def test_routes_still_check_their_input(client):
    response = client.get("/api/v1/history", params={"symbol": "BTCUSD", "limit": "many"})
    assert response.status_code == 422
    assert response.json()["details"]["issues"][0]["location"] == ["query", "limit"]
