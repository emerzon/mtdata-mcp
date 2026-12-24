"""The parameters of the news tool, and how it cuts pages out of the answer of the service."""

from __future__ import annotations

from datetime import datetime, timezone
from inspect import signature

import pytest

from mtdata.core.news import news


def _unwrap(fn):
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__
    return fn


def test_news_tool_has_only_optional_symbol_parameter() -> None:
    raw = _unwrap(news)
    params = list(signature(raw).parameters.values())

    assert [param.name for param in params] == [
        "symbol",
        "detail",
        "limit",
        "offset",
        "limit_per_bucket",
        "source",
        "view",
        "news_type",
        "page",
        "start",
        "end",
        "max_age",
    ]
    assert params[0].default is None
    assert params[1].default == "compact"
    assert params[2].default is None
    assert params[3].default == 0
    assert params[4].default is None
    assert params[5].default == "auto"
    assert params[6].default == "unified"
    assert params[7].default == "news"
    assert params[8].default == 1
    assert params[9].default is None
    assert params[10].default is None
    assert params[11].default is None


def test_news_tool_forwards_symbol(monkeypatch) -> None:
    raw = _unwrap(news)

    monkeypatch.setattr(
        "mtdata.core.news.fetch_unified_news",
        lambda symbol=None, source="auto", **_: {
            "success": True,
            "symbol": symbol,
            "general_news": [],
            "related_news": [],
        },
    )

    result = raw(symbol="EURUSD")

    assert result["success"] is True
    assert result["symbol"] == "EURUSD"
    assert result["data_fetched_at"].endswith("Z")
    assert "T" in result["data_fetched_at"]


def test_news_tool_preserves_symbol_validation_error(monkeypatch) -> None:
    raw = _unwrap(news)
    monkeypatch.setattr(
        "mtdata.core.news.fetch_unified_news",
        lambda symbol=None, source="auto", **_: {
            "success": False,
            "error": f"Symbol '{symbol}' was not found by the equity news provider.",
            "error_code": "news_symbol_unavailable",
            "symbol": symbol,
            "remediation": "Check the ticker spelling.",
        },
    )

    result = raw(symbol="ZZZZZ", limit=2)

    assert result["success"] is False
    assert result["error_code"] == "news_symbol_unavailable"
    assert result["symbol"] == "ZZZZZ"
    assert "limit_scope" not in result


def test_news_tool_limits_globally(monkeypatch) -> None:
    raw = _unwrap(news)

    payload = {
        "success": True,
        "general_news": [{"title": "g1"}, {"title": "g2"}],
        "related_news": [{"title": "r1"}, {"title": "r2"}],
        "impact_news": [{"title": "i1"}, {"title": "i2"}],
        "upcoming_events": [{"title": "u1"}, {"title": "u2"}],
        "recent_events": [{"title": "e1"}, {"title": "e2"}],
    }
    monkeypatch.setattr("mtdata.core.news.fetch_unified_news", lambda symbol=None, source="auto", **_: payload)

    limited = raw(limit=3)

    assert limited["related_news"] == [{"title": "r1"}]
    assert limited["upcoming_events"] == [{"title": "u1"}]
    assert limited["impact_news"] == [{"title": "i1"}]
    assert limited["row_keys"] == ["related_news", "upcoming_events", "impact_news"]
    assert "row_key" not in limited
    assert "general_news" not in limited
    assert "recent_events" not in limited
    assert limited["pagination"] == {
        "total": 10,
        "returned": 3,
        "offset": 0,
        "limit": 3,
        "has_more": True,
        "more_available": 7,
        "scope": "global",
    }
    # The pagination block is the only place for these numbers.
    assert not {"offset", "has_more", "truncated", "returned", "limit_scope"} & limited.keys()


def test_compact_broad_news_has_a_global_default_page(monkeypatch) -> None:
    raw = _unwrap(news)
    payload = {
        "success": True,
        "general_news": [{"title": f"g{i}"} for i in range(20)],
        "upcoming_events": [{"title": f"u{i}"} for i in range(20)],
        "recent_events": [{"title": f"e{i}"} for i in range(5)],
    }
    monkeypatch.setattr("mtdata.core.news.fetch_unified_news", lambda symbol=None, source="auto", **_: payload)

    compact = raw()
    full = raw(detail="full")
    explicit_global = raw(limit=15)
    explicit_per_bucket = raw(limit_per_bucket=12)

    assert compact["pagination"] == {
        "total": 45,
        "returned": 10,
        "offset": 0,
        "limit": 10,
        "has_more": True,
        "more_available": 35,
        "scope": "global",
    }
    assert compact["upcoming_events"] == [{"title": "u0"}, {"title": "u1"}, {"title": "u2"}]
    assert compact["bucket_truncation"] == {"general_news": 14, "upcoming_events": 17, "recent_events": 4}
    assert sum(len(full[key]) for key in payload if key.endswith(("news", "events"))) == 45
    assert explicit_global["pagination"]["returned"] == 15
    assert sum(
        len(explicit_per_bucket.get(key, []))
        for key in ("general_news", "upcoming_events", "recent_events")
    ) == 29


def test_news_tool_symbol_limit_is_a_global_row_cap(monkeypatch) -> None:
    raw = _unwrap(news)

    payload = {
        "success": True,
        "symbol": "EURUSD",
        "general_news": [{"title": "g1"}, {"title": "g2"}],
        "related_news": [{"title": "r1"}, {"title": "r2"}, {"title": "r3"}],
        "impact_news": [{"title": "i1"}],
        "upcoming_events": [{"title": "u1"}],
        "recent_events": [{"title": "e1"}],
    }
    monkeypatch.setattr("mtdata.core.news.fetch_unified_news", lambda symbol=None, source="auto", **_: payload)

    limited = raw(symbol="EURUSD", limit=2)

    assert limited["related_news"] == [{"title": "r1"}]
    assert limited["upcoming_events"] == [{"title": "u1"}]
    assert limited["row_keys"] == ["related_news", "upcoming_events"]
    assert "row_key" not in limited
    assert "general_news" not in limited
    assert "impact_news" not in limited
    assert "recent_events" not in limited
    assert limited["bucket_truncation"] == {
        "related_news": 2, "general_news": 2, "impact_news": 1, "upcoming_events": 0, "recent_events": 1,
    }  # fmt: skip
    assert limited["pagination"]["returned"] == 2
    assert limited["pagination"]["has_more"] is True
    assert limited["pagination"]["more_available"] == 6


def test_news_symbol_limit_one_keeps_direct_headline(monkeypatch) -> None:
    raw = _unwrap(news)

    payload = {
        "success": True,
        "symbol": "AAPL",
        "related_news": [{"title": "AAPL beats"}, {"title": "AAPL peers"}],
        "upcoming_events": [{"title": "CPI"}],
        "recent_events": [{"title": "NFP"}],
    }
    monkeypatch.setattr(
        "mtdata.core.news.fetch_unified_news",
        lambda symbol=None, source="auto", **_: payload,
    )

    limited = raw(symbol="AAPL", limit=1)

    assert limited["related_news"] == [{"title": "AAPL beats"}]
    assert "upcoming_events" not in limited
    assert "recent_events" not in limited
    assert limited["pagination"]["returned"] == 1

    two = raw(symbol="AAPL", limit=2)
    assert two["related_news"] == [{"title": "AAPL beats"}]
    assert two["upcoming_events"] == [{"title": "CPI"}]


def test_compact_symbol_news_uses_global_compact_budget(monkeypatch) -> None:
    raw = _unwrap(news)
    payload = {
        "success": True,
        "symbol": "EURUSD",
        "general_news": [{"title": f"g{i}"} for i in range(6)],
        "related_news": [],
        "impact_news": [{"title": f"i{i}"} for i in range(6)],
        "upcoming_events": [{"title": f"u{i}"} for i in range(6)],
        "recent_events": [{"title": f"e{i}"} for i in range(6)],
        "symbol_news_note": "No EURUSD-specific related news passed relevance gates.",
    }
    monkeypatch.setattr("mtdata.core.news.fetch_unified_news", lambda symbol=None, source="auto", **_: payload)

    compact = raw(symbol="EURUSD")
    full = raw(symbol="EURUSD", detail="full")

    compact_rows = sum(
        len(compact.get(key, []))
        for key in ("general_news", "impact_news", "upcoming_events", "recent_events")
    )
    assert compact_rows == 10
    assert compact["pagination"]["returned"] == 10
    assert compact["pagination"]["scope"] == "global"
    assert compact["upcoming_events"][0] == {"title": "u0"}
    assert compact["symbol_news_note"] == payload["symbol_news_note"]
    assert sum(len(full[key]) for key in payload if key.endswith(("news", "events"))) == 24


def test_compact_symbol_news_keeps_market_wide_headlines_when_unmatched(monkeypatch) -> None:
    payload = {
        "success": True,
        "symbol": "EURUSD",
        "relevance_status": "no_symbol_specific_news",
        "general_news": [
            {"title": "Dollar Gains Most in Four Weeks"},
            {"title": "Fed holds rates"},
        ],
        "related_news": [],
        "impact_news": [{"title": "US Aims to Revive Civil War-Era Court"}],
        "upcoming_events": [],
        "recent_events": [],
    }
    monkeypatch.setattr("mtdata.core.news.fetch_unified_news", lambda **_: payload)

    for detail in ("compact", "full"):
        answer = _unwrap(news)(symbol="EURUSD", detail=detail)
        assert answer["relevance_status"] == "no_symbol_specific_news"
        assert answer["general_news"][0]["title"] == "Dollar Gains Most in Four Weeks"
        assert answer["symbol_news_note"] == "No headline here is about EURUSD. The others are general news."


def test_news_tool_limit_reserves_recent_event_when_upcoming_empty(
    monkeypatch,
) -> None:
    raw = _unwrap(news)
    payload = {
        "success": True,
        "symbol": "EURUSD",
        "general_news": [{"title": f"g{i}"} for i in range(8)],
        "related_news": [],
        "impact_news": [],
        "upcoming_events": [],
        "recent_events": [{"title": "Retail Sales"}, {"title": "Michigan"}],
    }
    monkeypatch.setattr("mtdata.core.news.fetch_unified_news", lambda symbol=None, source="auto", **_: payload)

    limited = raw(symbol="EURUSD", limit=5)

    assert limited["recent_events"] == [{"title": "Retail Sales"}]
    assert "recent_events" in limited["row_keys"]
    assert limited["bucket_truncation"] == {"general_news": 4, "recent_events": 1}


def test_news_tool_supports_global_offset(monkeypatch) -> None:
    raw = _unwrap(news)

    payload = {
        "success": True,
        "general_news": [{"title": "g1"}, {"title": "g2"}],
        "related_news": [{"title": "r1"}, {"title": "r2"}],
        "impact_news": [{"title": "i1"}, {"title": "i2"}],
    }
    monkeypatch.setattr("mtdata.core.news.fetch_unified_news", lambda symbol=None, source="auto", **_: payload)

    page = raw(limit=2, offset=2)

    assert page["related_news"] == [{"title": "r2"}]
    assert page["general_news"] == [{"title": "g1"}]
    assert page["row_keys"] == ["related_news", "general_news"]
    assert "impact_news" not in page
    assert page["pagination"] == {
        "total": 6,
        "returned": 2,
        "offset": 2,
        "limit": 2,
        "has_more": True,
        "more_available": 2,
        "scope": "global",
    }


def test_news_reserved_event_pagination_slices_one_stable_sequence(monkeypatch) -> None:
    raw = _unwrap(news)
    payload = {
        "success": True,
        "general_news": [{"title": f"g{i}"} for i in range(8)],
        "upcoming_events": [{"title": "u0"}],
    }
    monkeypatch.setattr("mtdata.core.news.fetch_unified_news", lambda symbol=None, source="auto", **_: payload)

    pages = [raw(limit=3, offset=offset, detail="full") for offset in (0, 3, 6)]
    whole = raw(limit=9, offset=0, detail="full")

    def _titles(result):
        return [
            item["title"]
            for key in result["row_keys"]
            for item in result.get(key, [])
        ]

    paged_titles = [title for page in pages for title in _titles(page)]
    assert sorted(paged_titles) == sorted(_titles(whole))
    assert len(paged_titles) == len(set(paged_titles)) == 9
    assert paged_titles.count("u0") == 1


def test_news_tool_keeps_per_bucket_limit_mode(monkeypatch) -> None:
    raw = _unwrap(news)

    payload = {
        "success": True,
        "general_news": [{"title": "g1"}, {"title": "g2"}],
        "related_news": [{"title": "r1"}, {"title": "r2"}],
        "impact_news": [{"title": "i1"}, {"title": "i2"}],
        "upcoming_events": [{"title": "u1"}, {"title": "u2"}],
        "recent_events": [{"title": "e1"}, {"title": "e2"}],
    }
    monkeypatch.setattr("mtdata.core.news.fetch_unified_news", lambda symbol=None, source="auto", **_: payload)

    limited = raw(limit_per_bucket=1)

    assert limited["general_news"] == [{"title": "g1"}]
    assert limited["related_news"] == [{"title": "r1"}]
    assert limited["impact_news"] == [{"title": "i1"}]
    assert limited["upcoming_events"] == [{"title": "u1"}]
    assert limited["recent_events"] == [{"title": "e1"}]
    assert limited["pagination"]["returned"] == 5
    assert limited["pagination"]["has_more"] is True
    assert limited["pagination"]["next_offset"] == 1
    assert limited["pagination"]["scope"] == "per_bucket"


@pytest.mark.parametrize(
    ("argument", "message"),
    [
        ({"limit": 0}, "limit must be a positive integer."),
        ({"offset": -1}, "offset must be >= 0."),
        ({"limit_per_bucket": 0}, "limit_per_bucket must be a positive integer."),
    ],
)
def test_news_tool_rejects_invalid_limit(argument, message) -> None:
    answer = _unwrap(news)(**argument)

    assert (answer["error"], answer["error_code"]) == (message, "invalid_input")


def test_news_tool_compact_and_full_detail_contract(monkeypatch) -> None:
    raw = _unwrap(news)

    monkeypatch.setattr(
        "mtdata.core.news.fetch_unified_news",
        lambda symbol=None, source="auto", **_: {
            "success": True,
            "symbol": symbol,
            "instrument": {"symbol": symbol},
            "matching": {"embeddings": {"enabled": True}},
            "general_news": [
                {
                    "title": "Fed preview",
                    "provider": "finviz",
                    "published_at": "2026-03-29T08:00:00Z",
                    "metadata": {"relative_time": "9 days ago"},
                }
            ],
            "related_news": [],
            "impact_news": [],
        },
    )

    compact = raw(symbol="EURUSD", detail="compact")
    full = raw(symbol="EURUSD", detail="full")

    assert "instrument" not in compact
    assert "matching" not in compact
    assert "tool_scope" not in compact
    assert "timezone" not in compact
    assert compact["general_news"] == [
        {
            "title": "Fed preview",
            "published_at": "2026-03-29T08:00:00Z",
            "relative_time": "9 days ago",
        }
    ]
    assert compact["providers_used"] == ["finviz"]

    assert full["instrument"] == {"symbol": "EURUSD"}
    assert full["matching"] == {"embeddings": {"enabled": True}}
    assert full["tool_scope"] == "unified_trading_news"
    assert full["timezone"] == "UTC"
    assert full["general_news"][0]["provider"] == "finviz"


def test_news_recency_filter_excludes_old_headlines(monkeypatch) -> None:
    raw = _unwrap(news)
    monkeypatch.setattr(
        "mtdata.core.news.fetch_unified_news",
        lambda symbol=None, source="auto", **kwargs: {
            "success": True,
            "general_news": [
                {
                    "title": "stale",
                    "published_at": "2026-08-13T19:44:00Z",
                    "provider": "mt5",
                },
                {
                    "title": "fresh",
                    "published_at": "2026-08-26T12:10:00Z",
                    "provider": "mt5",
                },
            ],
        },
    )

    result = raw(
        start="2026-08-26T12:00:00Z",
        end="2026-08-26T13:00:00Z",
        limit=5,
        detail="full",
    )

    assert [item["title"] for item in result["general_news"]] == ["fresh"]
    assert result["recency"]["excluded_old_count"] == 1
    assert result["recency"]["start"] == "2026-08-26T12:00:00Z"
    assert result["recency"]["end"] == "2026-08-26T13:00:00Z"


def test_news_max_age_reports_no_recent_news(monkeypatch) -> None:
    raw = _unwrap(news)
    monkeypatch.setattr(
        "mtdata.core.news.datetime",
        type(
            "FrozenDateTime",
            (),
            {
                "now": staticmethod(
                    lambda tz=None: datetime(2026, 8, 26, 12, 0, tzinfo=timezone.utc)
                ),
                "strptime": datetime.strptime,
            },
        ),
    )
    monkeypatch.setattr(
        "mtdata.core.news.fetch_unified_news",
        lambda symbol=None, source="auto", **kwargs: {
            "success": True,
            "general_news": [
                {
                    "title": "old",
                    "published_at": "2026-08-13T19:44:00Z",
                    "provider": "mt5",
                }
            ],
        },
    )

    result = raw(max_age="1h", detail="full")

    assert "general_news" not in result or result.get("general_news") in (None, [])
    assert result["empty_reason"] == "no_recent_news"
    assert result["recency"]["max_age_seconds"] == 3600
    assert result["recency"]["excluded_old_count"] == 1


def test_news_ticker_view_rewrites_provider_operation(monkeypatch) -> None:
    raw = _unwrap(news)
    monkeypatch.setattr(
        "mtdata.core.finviz.finviz_news",
        lambda **_kwargs: {
            "success": False,
            "error": (
                "EURUSD is not a Finviz-supported equity ticker. "
                "finviz_news only supports US equities."
            ),
            "error_code": "finviz_unsupported_symbol",
            "operation": "finviz_news",
        },
    )

    result = raw(symbol="EURUSD", source="finviz", view="ticker", limit=5)

    assert result["success"] is False
    assert result["operation"] == "news"
    assert result["provider_operation"] == "finviz_news"
    assert result["view"] == "ticker"
    assert result["error_code"] == "finviz_unsupported_symbol"
    assert "view='unified'" in result["remediation"]
    assert "view='ticker'" in result["remediation"]
