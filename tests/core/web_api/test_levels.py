"""Support, resistance, confluence and volume profiles for the chart: the routes answer like their tools."""

from datetime import datetime, timedelta, timezone

import pytest

from mtdata.core import web_api

from ...levels._terminal import legs
from ._broker import Broker


@pytest.fixture
def window(mt5_module, monkeypatch, broker):
    """Six past hours of a market that has one-minute bars."""
    Broker(legs([1_000, 1_100] * 6 + [1_050], bars=60), step=60).plug_in(mt5_module, monkeypatch)
    end = datetime.now(timezone.utc) - timedelta(hours=2)
    return {"start": f"{end - timedelta(hours=6):%Y-%m-%dT%H:%M}", "end": f"{end:%Y-%m-%dT%H:%M}"}


def _get(client, path, **params):
    response = client.get(f"/api/v1{path}", params={"symbol": "BTCUSD", **params})
    assert response.status_code == 200, response.text
    return response.json()


def _same_as_the_tool(client, path, tool, **params):
    arguments = {"symbol": "BTCUSD", **params}
    by_tool = client.post(f"/api/v1/tools/{tool}/invoke", json={"arguments": arguments}).json()["result"]
    by_route = _get(client, path, **params)
    # The quote is a moment newer at every call.
    return [{key: value for key, value in answer.items() if not key.endswith("_as_of")} for answer in (by_route, by_tool)]


@pytest.mark.parametrize(("path", "tool", "params"), [
    ("/support-resistance", "support_resistance_levels", {}),
    ("/support-resistance", "support_resistance_levels", {"lookback": 250, "tolerance_pct": 0.25, "detail": "full"}),
    ("/confluence", "confluence_levels", {}),
])
def test_a_route_answers_like_its_tool(broker, client, path, tool, params):
    """Support and resistance came with ten more fields, confluence with two empty ones and without its warnings."""
    by_route, by_tool = _same_as_the_tool(client, path, tool, **params)
    assert by_route == by_tool


@pytest.mark.parametrize("detail", ["compact", "standard"])
def test_a_volume_profile_says_what_it_is_made_of(window, client, detail):
    """The route kept three prices of an estimate and dropped its note, its warnings and the time that it covers."""
    params = {**window, "source": "m1_bars", "max_m1_bars": 100, "detail": detail}
    by_route, by_tool = _same_as_the_tool(client, "/volume-profile", "volume_profile_levels", **params)
    assert by_route == by_tool
    assert by_route["profile_source"] == "m1_bars" and by_route["note"].startswith("Estimated from one-minute bars")
    assert by_route["warnings"][0]["code"] == "max_m1_bars_reached"
    assert ("buckets" in by_route) is (detail == "standard")


def test_a_volume_profile_takes_a_start_and_an_end(window, client):
    """The route added its default timeframe, which the tool refuses together with a start."""
    profile = _get(client, "/volume-profile", **window)
    assert profile["window"] == {name: f"{at}Z" for name, at in window.items()}
    assert _get(client, "/volume-profile", **window, timeframe="")["poc"] == profile["poc"]


@pytest.mark.parametrize(("path", "tool", "empty", "one"), [
    ("/support-resistance", "support_resistance_levels", {"supports": [], "resistances": [], "ranges": []}, "ranges"),
    ("/confluence", "confluence_levels", {"levels": []}, "levels"),
])
def test_no_levels_are_not_found(client, monkeypatch, path, tool, empty, one):
    monkeypatch.setattr(web_api, tool, lambda **_: {"success": True, **empty})
    response = client.get(f"/api/v1{path}", params={"symbol": "BTCUSD"})
    assert (response.status_code, response.json()["error_code"]) == (404, f"{tool}_missing")
    # A single zone that contains the price is an answer.
    monkeypatch.setattr(web_api, tool, lambda **_: {"success": True, **empty, one: [{"value": 1_050.0}]})
    assert _get(client, path)[one] == [{"value": 1_050.0}]
