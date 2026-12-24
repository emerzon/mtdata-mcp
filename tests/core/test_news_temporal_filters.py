from datetime import datetime, timezone

import pytest

from mtdata.core.news import news


def _raw_news(**kwargs):
    raw = news
    while hasattr(raw, "__wrapped__"):
        raw = raw.__wrapped__
    return raw(**kwargs)


def test_global_pages_disclose_rows_removed_by_the_bucket_cap(monkeypatch):
    data = {"success": True, "general_news": [{"title": "a"}, {"title": "b"}],
            "upcoming_events": [{"title": "c"}]}
    monkeypatch.setattr("mtdata.core.news.fetch_unified_news", lambda **kw: data)
    result = _raw_news(limit=2, limit_per_bucket=1)
    assert result["pagination"]["scope"] == "global_and_per_bucket"
    assert result["pagination"]["total"] == 2
    assert result["pagination"]["total_before_bucket_limit"] == 3
    assert result["pagination"]["has_more"] is False
    assert result["bucket_truncation"] == {"general_news": 1, "upcoming_events": 0}
    page = _raw_news(limit=1, offset=1, limit_per_bucket=1)
    assert page["upcoming_events"] == [{"title": "c"}]
    assert page["bucket_truncation"] == {"general_news": 2, "upcoming_events": 0}
    assert len(data["general_news"]) == 2


@pytest.mark.parametrize("detail", ["compact", "full"])
@pytest.mark.parametrize(
    "start,end",
    [
        ("2026-09-04T00:00:00Z", "2026-09-04T00:30:00Z"),
        ("2026-09-04T12:00:00Z", "2026-09-04T23:59:59Z"),
        ("2026-09-04", "2026-09-04"),
    ],
)
def test_time_filters_do_not_invent_publication_instants(monkeypatch, detail, start, end):
    monkeypatch.setattr(
        "mtdata.core.news.fetch_unified_news",
        lambda **kwargs: {
            "success": True,
            "general_news": [
                {
                    "title": "Market closes lower",
                    "publication_date": "2026-09-04",
                    "timestamp_precision": "date",
                    "source_timezone": "America/New_York",
                },
                {"title": "Known instant", "published_at": start + "T12:00:00Z" if len(start) == 10 else start},
            ],
        },
    )

    result = _raw_news(start=start, end=end, detail=detail, limit=5)

    assert [item["title"] for item in result["general_news"]] == ["Known instant"]
    assert result["recency"]["excluded_date_only_count"] == 1
    assert result["recency"]["excluded_untimestamped_count"] == 1
    assert result["pagination"]["returned"] == 1


def test_unfiltered_news_preserves_date_only_evidence(monkeypatch):
    monkeypatch.setattr(
        "mtdata.core.news.fetch_unified_news",
        lambda **kwargs: {
            "success": True,
            "general_news": [{"title": "Date only", "publication_date": "2026-09-04"}],
        },
    )
    result = _raw_news(detail="full")
    assert result["general_news"][0]["publication_date"] == "2026-09-04"
    assert "published_at" not in result["general_news"][0]
    assert "recency" not in result


@pytest.mark.parametrize("keep_recent", [False, True])
def test_max_age_ends_at_now_and_rejects_future_events(monkeypatch, keep_recent):
    class FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 9, 6, 2, 0, tzinfo=timezone.utc)

    monkeypatch.setattr("mtdata.core.news.datetime", FrozenDateTime)
    monkeypatch.setattr(
        "mtdata.core.news.fetch_unified_news",
        lambda **kwargs: {
            "success": True,
            "general_news": [
                {"title": "Old", "published_at": "2026-09-06T00:59:59Z"},
                *([{"title": "Recent", "published_at": "2026-09-06T01:00:00Z"}] if keep_recent else []),
            ],
            "upcoming_events": [{
                "kind": "economic_event",
                "event": "CPI",
                "scheduled_at": "2026-09-10T12:30:00Z",
            }],
        },
    )

    result = _raw_news(max_age="1h", detail="full", limit=3)

    assert not result.get("upcoming_events")
    assert result["pagination"]["returned"] == int(keep_recent)
    assert result["recency"]["start"] == "2026-09-06T01:00:00Z"
    assert result["recency"]["end"] == "2026-09-06T02:00:00Z"
    if not keep_recent:
        assert result["empty_reason"] == "no_recent_news"
        assert result["status"] == "no_results"


def test_max_age_keeps_exact_utc_midnight_without_lookahead(monkeypatch):
    class FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 1, 16, 0, 30, tzinfo=timezone.utc)

    monkeypatch.setattr("mtdata.core.news.datetime", FrozenDateTime)
    monkeypatch.setattr(
        "mtdata.core.news.fetch_unified_news",
        lambda **kwargs: {
            "success": True,
            "recent_events": [
                {
                    "kind": "economic_event",
                    "event": "Evening release",
                    "scheduled_at": "2026-01-16T00:00:00Z",
                    "event_time_precision": "exact",
                },
                {
                    "kind": "economic_event",
                    "event": "Date-only release",
                    "scheduled_at": "2026-01-16",
                    "event_time_precision": "date_only",
                },
                {
                    "kind": "economic_event",
                    "event": "Future release",
                    "scheduled_at": "2026-01-16T01:00:00Z",
                    "event_time_precision": "exact",
                },
            ],
        },
    )

    result = _raw_news(max_age="1h", detail="full", limit=5)

    assert [item["event"] for item in result["recent_events"]] == [
        "Evening release"
    ]
    assert result["pagination"]["returned"] == 1
    assert result["recency"]["excluded_date_only_count"] == 1
    assert result["recency"]["end"] == "2026-01-16T00:30:00Z"


def test_date_only_events_cannot_be_treated_as_midnight(monkeypatch):
    monkeypatch.setattr(
        "mtdata.core.news.fetch_unified_news",
        lambda **kwargs: {
            "success": True,
            "upcoming_events": [{
                "kind": "economic_event",
                "scheduled_at": "2026-09-10",
                "event_time_precision": "date_only",
            }],
        },
    )
    result = _raw_news(start="2026-09-10T00:00:00Z", end="2026-09-10T00:30:00Z")
    assert result["pagination"]["returned"] == 0
    assert result["recency"]["excluded_date_only_count"] == 1


def test_max_age_preserves_explicit_end(monkeypatch):
    class FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 9, 6, 2, 0, tzinfo=timezone.utc)

    monkeypatch.setattr("mtdata.core.news.datetime", FrozenDateTime)
    monkeypatch.setattr(
        "mtdata.core.news.fetch_unified_news",
        lambda **kwargs: {"success": True, "general_news": []},
    )
    result = _raw_news(max_age="1h", end="2026-09-06T03:00:00Z")
    assert result["recency"]["end"] == "2026-09-06T03:00:00Z"


@pytest.mark.parametrize(
    "age",
    [0, 0.1, "0.1s", "1.5s", "-1h", False, float("inf"), float("nan"), "NaT", "1" * 400, "999999d", "soon", "1 parsec"],
)
def test_invalid_age_cannot_open_a_zero_or_unbounded_window(monkeypatch, age):
    monkeypatch.setattr("mtdata.core.news.fetch_unified_news", lambda **kw: pytest.fail("invalid window"))
    result = _raw_news(max_age=age)
    assert result["error_code"] == "invalid_parameter"


@pytest.mark.parametrize(
    ("age", "seconds"),
    [
        (3600, 3600), ("3600", 3600), (90.0, 90), ("60m", 3600), ("1.5h", 5400), ("1.15m", 69), ("5 secs", 5),
        ("10mins", 600), ("2 hrs", 7200), ("1 Day", 86400), ("2w", 1209600), ("1d12h", 129600),
    ],
)  # fmt: skip
def test_max_age_takes_seconds_and_durations(monkeypatch, age, seconds):
    monkeypatch.setattr("mtdata.core.news.fetch_unified_news", lambda **kw: {"success": True})
    assert _raw_news(max_age=age)["recency"]["max_age_seconds"] == seconds


@pytest.mark.parametrize("detail", ["compact", "full"])
def test_bare_provider_dates_never_acquire_a_clock(monkeypatch, detail):
    monkeypatch.setattr("mtdata.core.news.fetch_unified_news", lambda **kw: {
        "success": True,
        "general_news": [{"title": "Wrap", "published_at": "2026-08-01"}],
        "upcoming_events": [{"kind": "economic_event", "scheduled_at": "2026-08-01"}],
    })
    unfiltered = _raw_news(detail=detail)
    assert unfiltered["upcoming_events"][0]["scheduled_at"] == "2026-08-01"
    assert unfiltered["general_news"][0]["publication_date"] == "2026-08-01"
    assert "published_at" not in unfiltered["general_news"][0]
    filtered = _raw_news(detail=detail, start="2026-08-01", end="2026-08-01", limit=2)
    assert filtered["pagination"]["returned"] == 0
    assert filtered["recency"]["excluded_date_only_count"] == 2


def test_filter_precedes_compact_title_grouping_and_provider_attribution(monkeypatch):
    monkeypatch.setattr("mtdata.core.news.fetch_unified_news", lambda **kw: {
        "success": True,
        "related_news": [
            {"title": "Apple beats earnings estimates", "published_at": "2026-08-02T15:00Z", "provider": "mt5"},
            {"title": "Apple beats earnings estimates", "published_at": "2026-08-01T15:00Z", "provider": "finviz"},
        ],
    })
    result = _raw_news(symbol="AAPL", end="2026-08-01")
    assert result["related_news"][0]["published_at"] == "2026-08-01T15:00:00Z"
    assert result["providers_used"] == ["finviz"]
    assert result["recency"]["excluded_after_end_count"] == 1
    assert result["recency"]["excluded_old_count"] == 0


def test_older_window_is_applied_before_ranking_and_bucket_caps(monkeypatch):
    from mtdata.services import unified_news as svc

    class Source:
        name = "finviz"

        def unavailable_reason(self):
            return None

        def steps(self, request):
            yield "general_news", lambda: [
                svc.NewsItem(f"Daily update {day}", self.name, "Wire",
                             published_at=datetime(2026, 8, day, 16, tzinfo=timezone.utc))
                for day in range(31, 0, -1)
            ]

    aggregator = svc.NewsAggregator()
    monkeypatch.setattr(aggregator, "_sources", {"finviz": Source()})
    monkeypatch.setattr(svc, "_news_aggregator", aggregator)
    result = _raw_news(start="2026-08-01", end="2026-08-02", limit=1, offset=1)
    assert result["general_news"][0]["title"] == "Daily update 1"
    assert result["pagination"]["total"] == 2
    assert result["recency"]["excluded_after_end_count"] == 29
