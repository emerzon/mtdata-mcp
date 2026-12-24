"""GET /session-strip and GET /news: what stands above the watchlist."""

from datetime import datetime, timedelta, timezone

import pytest

from mtdata.services.unified_news import NewsItem


def _ask(client, path, **params):
    response = client.get(f"/api/v1{path}", params=params)
    assert response.status_code == 200, response.text
    return response.json()


@pytest.fixture
def providers(monkeypatch):
    """Two headlines about the euro, five about everything, and a release in half an hour, behind the real news tool."""
    now = datetime.now(timezone.utc)

    def headline(title, hours, **more):
        return NewsItem(
            title=title, provider="finviz", source="Wire", published_at=now - timedelta(hours=hours), **more
        ).to_dict()

    release = NewsItem(
        title="US payrolls", provider="finviz", source="calendar", kind="economic_event",
        scheduled_at=now + timedelta(minutes=30, seconds=5), metadata={"impact": "high"},
    ).to_dict()
    answer = {
        "success": True, "symbol": "EURUSD", "impact_news": [], "upcoming_events": [release],
        "related_news": [
            headline("ECB keeps rates", 1, relevance_score=0.9), headline("Euro PMI up", 2, relevance_score=0.8),
        ],
        "general_news": [headline(f"Shares today {number}", number + 1) for number in range(5)],
    }
    monkeypatch.setattr("mtdata.core.news.fetch_unified_news", lambda **_: answer)
    return answer


def test_news_of_the_symbol_and_the_next_event_come_first(client, providers):
    """The strip began with general headlines, had no times, and the page showed three rows. So the event was hidden."""
    answer = _ask(client, "/news", symbol="EURUSD")
    first, second, event = answer["items"][:3]
    assert [row["title"] for row in (first, second, event)] == ["ECB keeps rates", "Euro PMI up", "US payrolls"]
    assert (first["bucket"], first["relative_time"]) == ("related_news", "1 hour ago")
    assert first["published_at"].endswith("Z")
    assert (event["bucket"], event["kind"], event["impact"]) == ("upcoming_events", "economic_event", "high")
    assert event["scheduled_at"].endswith("Z") and event["relative_time"].startswith("in 30 min")
    assert {row["bucket"] for row in answer["items"][3:]} == {"general_news"}
    assert "related_news" not in answer


def test_news_have_no_pages_that_the_route_cannot_show(client, providers):
    """The answer named the offset of a next page, but the route takes none."""
    row = providers["general_news"][0]
    providers["general_news"] = [{**row, "title": f"Shares today {number}"} for number in range(20)]
    answer = _ask(client, "/news", symbol="EURUSD")
    assert len(answer["items"]) == 10
    assert not {"pagination", "bucket_truncation", "row_key", "row_keys"} & answer.keys()


def test_failed_news_are_an_error_of_their_provider(client, monkeypatch):
    failure = {"success": False, "error": "Finviz wants a pause.", "error_code": "all_news_sources_failed"}
    monkeypatch.setattr("mtdata.core.news.fetch_unified_news", lambda **_: failure)
    response = client.get("/api/v1/news")
    assert (response.status_code, response.json()["error"]) == (502, "Finviz wants a pause.")


def test_news_of_an_unknown_symbol_are_not_found(broker, client):
    """The news tool has a code of its own for that, which was a 400, unlike on all other routes."""
    response = client.get("/api/v1/news", params={"symbol": "NO SUCH SYMBOL"})
    assert (response.status_code, response.json()["error_code"]) == (404, "news_symbol_unavailable")


def test_the_account_does_not_wait_for_the_news(broker, client, monkeypatch):
    """Equity and positions appeared after the slowest news website had answered, and 60 positions were shown as 50."""
    def fails(**_):
        raise AssertionError("the strip asked for news")

    monkeypatch.setattr("mtdata.core.news.fetch_unified_news", fails)
    for number in range(1, 61):
        broker.open(number, "BUY", 1_020.0)
    strip = _ask(client, "/session-strip", symbol="BTCUSD")
    assert strip["account"] == {
        "server": "Demo", "company": "Broker", "equity": 10_000.0, "balance": 10_000.0, "currency": "USD", "is_demo": True,
    }
    assert strip["exposure_count"] == 60
    assert "open" in strip["market_status"]["status"]
    assert "failed_sections" not in strip
    assert "market_status" not in _ask(client, "/session-strip")


def test_the_strip_tells_which_orders_the_broker_takes(broker, client, monkeypatch):
    """A symbol whose positions can only be closed, or only be long, must not pass for an open one."""
    status = {"status": "probably_open", "can_open_new_positions": True, "allowed_direction": "long"}
    monkeypatch.setattr(
        "mtdata.core.market_status.market_status", lambda **_: {"success": True, **status, "quote_age_seconds": 2},
    )
    assert _ask(client, "/session-strip", symbol="BTCUSD")["market_status"] == status


def test_a_failed_section_gives_its_reason_and_stops_no_other(broker, client, mt5_module):
    """Only the names of the failed sections were reported."""
    mt5_module.positions_get.side_effect = RuntimeError("pipe closed")
    strip = _ask(client, "/session-strip", symbol="NOPE")
    assert strip["account"]["equity"] == 10_000.0
    assert strip["partial_failure"] is True and set(strip["failed_sections"]) == {"exposure", "market_status"}
    assert "NOPE" in strip["failed_sections"]["market_status"]
