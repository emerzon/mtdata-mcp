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
    page = _history(client, **window, limit=20)
    seen = [row["time"] for row in page["data"]]
    assert len(seen) == 20
    while cursor := page.get("pagination", {}).get("next_cursor"):
        page = _history(client, **window, limit=20, cursor=cursor)
        seen += [row["time"] for row in page["data"]]
        assert len(seen) <= len(hours)
    assert [at[:16] for at in seen] == hours


@pytest.mark.parametrize(("limit", "source", "count"), [({}, "default", None), ({"limit": 7}, "user", 7)])
def test_the_answer_tells_whose_limit_was_used(two_days, client, limit, source, count):
    """It called the default a wish of the user. Without a limit, a period comes in one piece."""
    window, hours = two_days
    answer = _history(client, **window, **limit, detail="full")
    assert len(answer["data"]) == (count or len(hours))
    assert answer["meta"]["request"]["query_applied"]["limit_source"] == source


def test_the_answer_names_the_decimals_of_a_price(broker, client):
    """Without them, the chart printed 1.07 at every level of EURUSD."""
    broker.info.digits = 3
    assert _history(client, limit=5)["price_precision"] == 3


def test_a_page_up_to_the_first_bar_of_the_chart_joins_it(broker, client):
    """The chart asks for older bars with the time at which its first one opens, and draws them without a hole."""
    def page(**end):
        answer = _history(client, limit=20, include_incomplete=False, timestamp_format="epoch", **end)
        return [row["time"] for row in answer["data"]]

    newest = page()
    older = page(end=f"{datetime.fromtimestamp(newest[0], timezone.utc):%Y-%m-%d %H:%M:%S}")
    assert [*older, *newest] == [newest[-1] - 3600 * hours for hours in reversed(range(40))]
