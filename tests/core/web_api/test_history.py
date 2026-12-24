"""GET /history: the bars of the chart and of scripts."""

from datetime import datetime, timedelta, timezone

import pytest


def _history(client, **params):
    response = client.get("/api/v1/history", params={"symbol": "BTCUSD", "timeframe": "H1", **params})
    assert response.status_code == 200, response.text
    return response.json()


@pytest.fixture
def two_days(broker):
    """A range that ended yesterday, and the opening times of its bars."""
    midnight = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    start, end = midnight - timedelta(days=3), midnight - timedelta(days=1)
    hours = [f"{start + timedelta(hours=hour):%Y-%m-%dT%H:%M}" for hour in range(48)]
    return {"start": f"{start:%Y-%m-%dT%H:%M}", "end": f"{end:%Y-%m-%dT%H:%M}"}, hours


def test_the_cursor_leads_through_a_whole_range(two_days, client):
    """The answer said "follow next_cursor", but the route ignored it and repeated the first page for ever."""
    window, hours = two_days
    page = _history(client, **window)
    seen = [row["time"] for row in page["data"]]
    assert len(seen) == 20
    while cursor := page.get("pagination", {}).get("next_cursor"):
        page = _history(client, **window, cursor=cursor)
        seen += [row["time"] for row in page["data"]]
        assert len(seen) <= len(hours)
    assert [at[:16] for at in seen] == hours


@pytest.mark.parametrize(("limit", "source", "count"), [({}, "default", 20), ({"limit": 7}, "user", 7)])
def test_the_answer_tells_whose_limit_was_used(two_days, client, limit, source, count):
    """It called the default of 20 bars a wish of the user."""
    answer = _history(client, **two_days[0], **limit)
    assert len(answer["data"]) == count
    assert answer["query_applied"]["limit_source"] == source
    assert answer["limit_explicit"] is (source == "user")
