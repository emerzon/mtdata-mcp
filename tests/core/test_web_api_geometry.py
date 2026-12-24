from __future__ import annotations

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from mtdata.core.web_api import app
from mtdata.core.web_api_geometry import (
    compact_confluence_payload,
    compact_volume_profile_payload,
)

_client = TestClient(app)


def test_compact_confluence_payload_keeps_zones() -> None:
    payload = compact_confluence_payload(
        {
            "symbol": "EURUSD",
            "pivot_timeframe": "D1",
            "sr_timeframe": "auto",
            "levels": [
                {
                    "role": "above",
                    "price": 1.1044,
                    "source_families": ["pivot_formula", "touch_derived"],
                    "record_count": 3,
                    "range": {"low": 1.1042, "high": 1.1046, "width": 0.0004},
                }
            ],
        }
    )
    level = payload["levels"][0]
    assert level["price"] == pytest.approx(1.1044)
    assert level["range"]["low"] == pytest.approx(1.1042)
    assert level["role"] == "above"
    assert level["type"] == "resistance"
    assert level["source_families"] == ["pivot_formula", "touch_derived"]
    assert level["record_count"] == 3


def test_compact_confluence_payload_rejects_non_finite_geometry() -> None:
    payload = compact_confluence_payload(
        {
            "levels": [
                {"price": float("inf")},
                {"price": 1.1, "range": {"low": float("-inf"), "high": float("nan")}},
            ]
        }
    )

    assert payload["levels"] == [{"price": 1.1}]


def test_compact_volume_profile_payload_keeps_the_three_prices() -> None:
    prices = {"symbol": "EURUSD", "poc": 1.1000, "vah": 1.1020, "val": 1.0980}
    payload = compact_volume_profile_payload({**prices, "position": "inside the value area"})
    assert payload == {"success": True, **prices}


def test_get_confluence_route_returns_compact_levels() -> None:
    with patch(
        "mtdata.core.web_api_geometry.call_tool_sync_structured",
        return_value={
            "success": True,
            "symbol": "EURUSD",
            "levels": [{"type": "support", "price": 1.09}],
        },
    ):
        response = _client.get("/api/v1/confluence", params={"symbol": "EURUSD"})
    assert response.status_code == 200
    assert response.json()["levels"][0]["price"] == pytest.approx(1.09)


def test_get_volume_profile_route_404_when_empty() -> None:
    with patch(
        "mtdata.core.web_api_geometry.call_tool_sync_structured",
        return_value={"success": True, "symbol": "EURUSD"},
    ):
        response = _client.get("/api/v1/volume-profile", params={"symbol": "EURUSD"})
    assert response.status_code == 404


def test_get_volume_profile_route_forwards_window_params() -> None:
    with patch(
        "mtdata.core.web_api_geometry.call_tool_sync_structured",
        return_value={
            "success": True,
            "symbol": "EURUSD",
            "poc": 1.1,
        },
    ) as mocked:
        response = _client.get(
            "/api/v1/volume-profile",
            params={
                "symbol": "EURUSD",
                "timeframe": "M15",
                "lookback": 300,
                "source": "ticks",
                "start": "2026-01-01",
                "end": "2026-01-02",
                "bucket_count": 40,
            },
        )
    assert response.status_code == 200
    assert mocked.call_args.kwargs["timeframe"] == "M15"
    assert mocked.call_args.kwargs["lookback"] == 300
    assert mocked.call_args.kwargs["source"] == "ticks"
    assert mocked.call_args.kwargs["start"] == "2026-01-01"
    assert mocked.call_args.kwargs["end"] == "2026-01-02"
    assert mocked.call_args.kwargs["bucket_count"] == 40


@pytest.mark.parametrize(("window", "timeframe"), [({}, "H1"), ({"start": "2026-01-01"}, None)])
def test_volume_profile_route_has_one_kind_of_window(window, timeframe) -> None:
    """The tool refuses a start together with a timeframe, so the default must not add one."""
    with patch(
        "mtdata.core.web_api_geometry.call_tool_sync_structured", return_value={"success": True, "poc": 1.1},
    ) as mocked:
        response = _client.get("/api/v1/volume-profile", params={"symbol": "EURUSD", **window})
    assert response.status_code == 200
    assert mocked.call_args.kwargs["timeframe"] == timeframe
