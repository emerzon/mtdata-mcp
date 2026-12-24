"""What compact and full detail show of an answer."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from mtdata.core.news import normalize_news_output
from mtdata.shared.output_contract import apply_output_verbosity


def _prepare_news_output(payload, *, detail: str):
    return apply_output_verbosity(
        normalize_news_output(payload, detail=detail),
        detail=detail,
        tool_name="news",
    )


def test_compact_empty_news_discloses_provider_attempts_and_fallback() -> None:
    payload = {
        "success": True,
        "symbol": "EURUSD",
        "sources_used": ["finviz", "mt5"],
        "general_news": [],
        "related_news": [],
        "impact_news": [],
        "upcoming_events": [],
        "recent_events": [],
        "market_context": [],
    }

    compact = normalize_news_output(payload, detail="compact")

    assert compact["status"] == "no_results"
    assert compact["providers_queried"] == ["finviz", "mt5"]
    assert "provider_failures" not in compact
    assert compact["related_tools"] == ["news", "calendar"]
    assert "view='market'" in compact["hint"]


def test_compact_raw_news_page_does_not_claim_no_results() -> None:
    payload = {
        "success": True,
        "count": 2,
        "items": [
            {"title": "Nasdaq 100 Halts Five-Day Slump", "time": "2026-08-21T13:00Z"},
            {"title": "Wall St opens higher", "time": "2026-08-21T13:05Z"},
        ],
        "pagination": {"offset": 0, "limit": 2, "returned": 2},
        "view": "market",
        "source": "finviz",
    }

    compact = normalize_news_output(payload, detail="compact")

    assert compact["success"] is True
    assert compact["count"] == 2
    assert len(compact["items"]) == 2
    assert compact.get("status") != "no_results"
    assert "hint" not in compact


def test_compact_news_error_is_not_labeled_no_results() -> None:
    payload = {
        "success": False,
        "error": "symbol was supplied but is empty; omit it for market-wide news.",
        "error_code": "empty_symbol_selector",
        "general_news": [],
        "related_news": [],
        "impact_news": [],
        "upcoming_events": [],
        "recent_events": [],
    }

    compact = normalize_news_output(payload, detail="compact")

    assert compact["success"] is False
    assert compact["error_code"] == "empty_symbol_selector"
    assert compact.get("status") != "no_results"
    assert "hint" not in compact


def test_compact_empty_raw_news_page_can_report_no_results() -> None:
    payload = {
        "success": True,
        "count": 0,
        "items": [],
        "view": "ticker",
        "source": "finviz",
    }

    compact = normalize_news_output(payload, detail="compact")

    assert compact["status"] == "no_results"
    assert compact["items"] == []


def test_news_output_hides_debug_fields_when_not_verbose() -> None:
    payload = {
        "success": True,
        "symbol": "EURUSD",
        "instrument": {"symbol": "EURUSD", "aliases": ["EURUSD", "EUR/USD"]},
        "sources_used": ["finviz", "mt5"],
        "source_details": {"finviz": {"selected_total": 1}},
        "matching": {"embeddings": {"enabled": True}},
        "general_news": [
            {
                "title": "Fed preview",
                "provider": "finviz",
                "source": "Reuters",
                "kind": "headline",
                "published_at": "2026-03-29T08:00:00Z",
                "url": "https://example.com/fed-preview",
                "summary": None,
                "category": "market_news",
                "relevance_score": 0.4,
                "importance_score": 5.2,
                "metadata": {"source_rank": 0, "relative_time": "9 days ago"},
            }
        ],
        "related_news": [],
        "market_context": [
            {
                "title": "EUR/USD market snapshot",
                "provider": "finviz",
                "source": "Finviz Forex",
                "kind": "market_snapshot",
                "published_at": "2026-03-29T08:05:00Z",
                "url": None,
                "summary": "Price: 1.1541",
                "category": "forex",
                "relevance_score": 8.3,
                "importance_score": 4.8,
                "metadata": {"ticker": "EUR/USD", "relative_time": "9 days ago"},
            }
        ],
        "impact_news": [],
    }

    result = _prepare_news_output(payload, detail="compact")

    assert "instrument" not in result
    assert "sources_used" not in result
    assert "source_details" not in result
    assert "matching" not in result
    assert result["providers_used"] == ["finviz"]
    assert result["general_news"] == [
        {
            "title": "Fed preview",
            "source": "Reuters",
            "kind": "headline",
            "published_at": "2026-03-29T08:00:00Z",
            "relative_time": "9 days ago",
            "url": "https://example.com/fed-preview",
        }
    ]
    assert result["general_news"][0]["url"].startswith("https://")
    assert "related_news" not in result
    assert "market_context" not in result
    assert "category" not in result["general_news"][0]


def test_news_compact_economic_events_expose_event_and_scheduled_at() -> None:
    payload = {
        "success": True,
        "upcoming_events": [
            {
                "title": "Money Supply (USD)",
                "kind": "economic_event",
                "scheduled_at": "2026-08-25T17:00:00Z",
                "provider": "finviz",
            }
        ],
    }

    result = _prepare_news_output(payload, detail="compact")

    assert result["upcoming_events"][0]["title"] == "Money Supply (USD)"
    assert result["upcoming_events"][0]["event"] == "Money Supply (USD)"
    assert result["upcoming_events"][0]["scheduled_at"] == "2026-08-25T17:00:00Z"


def test_news_compact_keeps_item_provider_when_feeds_are_merged() -> None:
    payload = {
        "success": True,
        "general_news": [
            {"title": "Fed preview", "provider": "finviz", "source": "Reuters"},
            {"title": "ECB preview", "provider": "mt5", "source": "Broker News"},
        ],
    }

    result = _prepare_news_output(payload, detail="compact")

    assert result["providers_used"] == ["finviz", "mt5"]
    assert [item["provider"] for item in result["general_news"]] == [
        "finviz",
        "mt5",
    ]


def test_news_output_keeps_debug_fields_when_verbose() -> None:
    payload = {
        "success": True,
        "symbol": "EURUSD",
        "instrument": {"symbol": "EURUSD"},
        "matching": {"embeddings": {"enabled": True}},
        "general_news": [
            {
                "title": "Fed preview",
                "provider": "finviz",
                "source": "Reuters",
                "kind": "headline",
                "published_at": "2026-03-29T08:00:00Z",
                "category": "market_news",
                "relevance_score": 0.4,
                "importance_score": 5.2,
                "metadata": {"source_rank": 0},
            }
        ],
        "related_news": [],
        "impact_news": [],
    }

    result = _prepare_news_output(payload, detail="full")

    assert "instrument" in result
    assert "matching" in result
    assert result["general_news"][0]["provider"] == "finviz"
    assert result["general_news"][0]["metadata"]["source_rank"] == 0


def test_news_output_derives_relative_time_from_published_at_when_needed() -> None:
    published_at = (datetime.now(timezone.utc) - timedelta(hours=2, minutes=10)).isoformat()
    payload = {
        "success": True,
        "symbol": "EURUSD",
        "general_news": [
            {
                "title": "Fed preview",
                "provider": "finviz",
                "source": "Reuters",
                "kind": "headline",
                "published_at": published_at,
                "category": "market_news",
                "relevance_score": 0.4,
                "importance_score": 5.2,
                "metadata": {"source_rank": 0},
            }
        ],
        "related_news": [],
        "impact_news": [],
    }

    result = _prepare_news_output(payload, detail="compact")

    item = result["general_news"][0]
    assert item["title"] == "Fed preview"
    assert item["source"] == "Reuters"
    assert item["kind"] == "headline"
    assert item["relative_time"].endswith("ago")
    assert item["published_at"] == published_at.replace("+00:00", "Z")


def test_news_output_uses_relative_time_for_future_events() -> None:
    published_at = datetime.now(timezone.utc).replace(second=0, microsecond=0) + timedelta(hours=3, minutes=15)
    payload = {
        "success": True,
        "symbol": "USDJPY",
        "general_news": [],
        "related_news": [
            {
                "title": "US CPI (USD)",
                "provider": "finviz",
                "source": "Finviz Economic Calendar",
                "kind": "economic_event",
                "published_at": published_at.isoformat().replace("+00:00", "Z"),
                "summary": "Expected: 3.2% | Prior: 3.1%",
                "category": "economic_calendar",
                "relevance_score": 9.1,
                "importance_score": 6.3,
                "metadata": {"impact": "high"},
            }
        ],
        "impact_news": [],
    }

    result = _prepare_news_output(payload, detail="compact")

    item = result["related_news"][0]
    assert item["title"] == "US CPI (USD)"
    assert item["relative_time"] == "in 3 hours"
    assert "time_utc" not in item
    assert item["scheduled_at"] == published_at.isoformat().replace("+00:00", "Z")
    assert "published_at" not in item
    assert item["source"] == "Finviz Economic Calendar"
    assert item["kind"] == "economic_event"
    assert item["relevance_score"] == 9.1


def test_news_date_only_events_use_calendar_relative_labels() -> None:
    payload = {
        "success": True,
        "symbol": "EURUSD",
        "general_news": [],
        "related_news": [],
        "impact_news": [],
        "upcoming_events": [
            {
                "title": "Jackson Hole Symposium (USD)",
                "provider": "finviz",
                "source": "Finviz Economic Calendar",
                "kind": "economic_event",
                "scheduled_at": "2026-08-27",
                "timestamp_precision": "date_only",
                "summary": None,
                "category": "economic_calendar",
                "relevance_score": 1.0,
                "importance_score": 1.0,
            }
        ],
    }

    result = _prepare_news_output(payload, detail="compact")

    item = result["upcoming_events"][0]
    assert item["scheduled_at"] == "2026-08-27"
    assert item["event_time_precision"] == "date_only"
    assert "hour" not in item["relative_time"]
    assert "minute" not in item["relative_time"]


def test_news_compact_related_items_explain_term_matches() -> None:
    payload = {
        "success": True,
        "symbol": "EURUSD",
        "related_news": [
            {
                "title": "ECB outlook shifts",
                "source": "Reuters",
                "kind": "headline",
                "relevance_score": 2.4,
                "metadata": {"match_reason": {"basis": "matched_terms", "terms": ["EUR", "ECB"]}},
            }
        ],
    }

    result = _prepare_news_output(payload, detail="compact")

    assert result["related_news"][0]["relevance_score"] == 2.4
    assert result["related_news"][0]["match_reason"] == {
        "basis": "matched_terms",
        "terms": ["EUR", "ECB"],
    }


def test_news_output_compaction_is_idempotent() -> None:
    payload = {
        "success": True,
        "symbol": "USDJPY",
        "general_news": [{"title": "Fed preview", "relative_time": "2 hours ago"}],
        "related_news": [
            {
                "title": "US CPI (USD)",
                "event": "US CPI (USD)",
                "scheduled_at": "2026-04-07T12:30:00Z",
                "relative_time": "in 2 hours",
                "kind": "economic_event",
                "summary": "Expected: 3.2% | Prior: 3.1%",
            }
        ],
        "impact_news": [{"title": "Oil jumps on war fears", "relative_time": "6 hours ago"}],
    }

    result = _prepare_news_output(payload, detail="compact")

    assert result == payload


def test_news_output_compacts_upcoming_events_bucket() -> None:
    published_at = datetime.now(timezone.utc).replace(second=0, microsecond=0) + timedelta(hours=2)
    payload = {
        "success": True,
        "symbol": "USDJPY",
        "general_news": [],
        "related_news": [],
        "impact_news": [],
        "upcoming_events": [
            {
                "title": "US CPI (USD)",
                "provider": "finviz",
                "source": "Finviz Economic Calendar",
                "kind": "economic_event",
                "published_at": published_at.isoformat(),
                "summary": "Expected: 3.2% | Prior: 3.1%",
                "category": "economic_calendar",
                "relevance_score": 9.1,
                "importance_score": 6.3,
                "metadata": {"event_for": "USD", "impact": "high"},
            }
        ],
    }

    result = _prepare_news_output(payload, detail="compact")

    item = result["upcoming_events"][0]
    assert item["title"] == "US CPI (USD)"
    assert item["event"] == "US CPI (USD)"
    assert item["source"] == "Finviz Economic Calendar"
    assert item["kind"] == "economic_event"
    assert item["impact"] == "high"
    assert item["scheduled_at"] == published_at.isoformat().replace("+00:00", "Z")
    assert "published_at" not in item
    assert item["relative_time"].startswith("in ")
    assert "time_utc" not in item
    assert item["summary"] == "Expected: 3.2% | Prior: 3.1%"


def test_news_output_compacts_recent_events_bucket() -> None:
    published_at = datetime.now(timezone.utc).replace(second=0, microsecond=0) - timedelta(hours=2)
    payload = {
        "success": True,
        "symbol": "USDJPY",
        "general_news": [],
        "related_news": [],
        "impact_news": [],
        "upcoming_events": [],
        "recent_events": [
            {
                "title": "US CPI (USD)",
                "provider": "finviz",
                "source": "Finviz Economic Calendar",
                "kind": "economic_event",
                "published_at": published_at.isoformat(),
                "summary": "Actual: 3.2% | Expected: 3.1% | Prior: 3.0%",
                "category": "economic_calendar",
                "relevance_score": 9.1,
                "importance_score": 6.3,
                "metadata": {"event_for": "USD", "impact": "high"},
            }
        ],
    }

    result = _prepare_news_output(payload, detail="compact")

    assert result["recent_events"] == [
        {
            "title": "US CPI (USD)",
            "event": "US CPI (USD)",
            "source": "Finviz Economic Calendar",
            "kind": "economic_event",
            "impact": "high",
            "scheduled_at": published_at.isoformat().replace("+00:00", "Z"),
            "relative_time": "2 hours ago",
            "summary": "Actual: 3.2% | Expected: 3.1% | Prior: 3.0%",
        }
    ]


def test_generic_output_contract_no_longer_special_cases_news() -> None:
    payload = {
        "success": True,
        "source_details": {"finviz": {"selected_total": 1}},
        "general_news": [
            {
                "title": "Fed preview",
                "provider": "finviz",
                "published_at": "2026-03-29T08:00:00Z",
            }
        ],
    }

    result = apply_output_verbosity(payload, detail="compact", tool_name="news")

    assert "source_details" in result
    assert result["general_news"][0]["provider"] == "finviz"
