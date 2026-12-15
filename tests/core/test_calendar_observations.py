import json
from datetime import datetime, timezone

from mtdata.core.finviz.calendar import (
    _filter_finviz_calendar_items_by_instant,
    _normalize_finviz_calendar_payload,
    run_finviz_calendar,
)
from mtdata.services.finviz.api import get_economic_calendar
from mtdata.services.unified_news import FinvizNewsSource


def test_economic_filters_apply_to_the_full_period_before_local_paging(monkeypatch):
    events = [
        {"calendarId": i, "event": f"Release {i}", "date": "2026-01-05T09:00:00", "actual": "1%"}
        for i in range(505)
    ]
    events.append({"calendarId": 506, "event": "Late release", "date": "2026-01-05T16:00:00"})
    monkeypatch.setattr(
        "mtdata.services.finviz.api._fetch_finviz_economic_calendar_items",
        lambda **kwargs: events,
    )
    args = dict(start="2026-01-05T20:00:00Z", end="2026-01-05T22:00:00Z", limit=1)
    result = run_finviz_calendar(**args)
    assert [row["event"] for row in result["items"]] == ["Late release"]
    assert result["pagination"]["total"] == 1
    beyond = run_finviz_calendar(**args, page=2)
    assert beyond["items"] == []
    assert "Page 2" in beyond["message"]
    assert "hint" not in beyond


def test_economic_date_filter_and_order_use_new_york_day_and_absolute_instant(monkeypatch):
    events = [
        {"event": "Prior evening", "date": "2026-01-05T01:30:00Z"},
        {"event": "Evening", "date": "2026-01-06T01:30:00Z"},
        {"event": "Later", "date": "2026-01-05 21:00"},
        {"event": "Date token", "date": "2026-01-05T00:00:00Z"},
        {"calendarId": 8, "event": "Conflict", "date": "2026-01-05 12:00"},
        {"calendarId": 8, "event": "Conflict", "date": "2026-01-05 13:00"},
    ]
    monkeypatch.setattr(
        "mtdata.services.finviz.api._fetch_finviz_economic_calendar_items", lambda **kwargs: events,
    )
    result = get_economic_calendar(date_from="2026-01-05", date_to="2026-01-05")
    assert [row["event"] for row in result["items"]] == ["Date token", "Evening", "Later", "Conflict"]
    assert result["items"][-1]["date"] is None


def test_timestamp_filter_does_not_invent_midnight_for_date_or_session_buckets():
    midnight = {"scheduled_at": "2026-01-06T00:00:00Z", "event_time_precision": "exact"}
    rows = [
        {"scheduled_at": "2026-01-06", "event_time_precision": "date_only"},
        {"earnings_date": "2026-01-06", "event_time_precision": "session_bucket"},
        {"ex_dividend_date": "2026-01-06"},
        midnight,
    ]
    assert _filter_finviz_calendar_items_by_instant(
        rows, start_instant=datetime(2026, 1, 6, tzinfo=timezone.utc),
        end_instant=datetime(2026, 1, 6, 6, tzinfo=timezone.utc),
    ) == [midnight]


def test_intraday_earnings_filter_keeps_provider_page_continuation_without_claiming_a_match_count():
    result = _normalize_finviz_calendar_payload(
        {"success": True, "items": [{"earnings_date": "2026-01-05T08:30:00"}], "total": 5, "pages": 5},
        calendar_type="earnings", page=2, limit=1,
        start_instant=datetime(2026, 1, 5, 15, tzinfo=timezone.utc),
    )
    assert result["count"] == 0
    assert result["pagination"]["total"] is None
    assert result["pagination"]["provider_total"] == 5
    assert result["pagination"]["has_more"] is True
    assert "provider page" in result["message"]
    last = _normalize_finviz_calendar_payload(
        {"success": True, "items": [{"ex_dividend_date": "2026-01-05"}], "total": 5, "pages": 5},
        calendar_type="dividends", page=5, limit=1,
        start_instant=datetime(2026, 1, 5, 15, tzinfo=timezone.utc),
    )
    assert last["pagination"]["has_more"] is False


def test_earnings_uses_finite_amounts_and_unrounded_surprise_directions():
    result = _normalize_finviz_calendar_payload(
        {"success": True, "items": [
            {"symbol": "A", "epssurprise": float("nan"), "epsreportedsurprise": -1.0,
             "epsactual": float("inf"), "epsestimate": True, "salesactual": 1e308},
            {"symbol": "B", "epssurprise": 1e-8, "epsreportedsurprise": -1e-8,
             "salesactual": "1,234.5"},
        ]}, calendar_type="earnings", detail="full",
    )
    json.dumps(result, allow_nan=False)
    lost, real = result["items"]
    assert lost["sales_actual"] is None
    assert "eps_surprise_direction_conflict" not in lost
    assert real["sales_actual"] == 1_234_500_000
    assert real["eps_surprise_direction_conflict"] is True


def test_upcoming_distinguishes_zero_actuals_from_missing_and_elapsed_events():
    rows = [
        {"event": "Published", "date": "2099-01-05T12:00:00Z", "actual": 0},
        {"event": "Elapsed", "date": "2000-01-05T12:00:00Z"},
        {"event": "Unknown", "date": None},
    ]
    args = dict(upcoming_only=True, source_is_unpaged=True)
    empty = _normalize_finviz_calendar_payload({"items": rows}, **args)
    assert empty["filtered_released_count"] == 1
    rows.append({"event": "Upcoming", "date": "2099-01-05T16:00:00Z", "actual": "-"})
    upcoming = _normalize_finviz_calendar_payload({"items": rows}, **args)
    assert [item["event"] for item in upcoming["items"]] == ["Upcoming"]


def test_calendar_and_news_require_exact_provider_importance_levels(monkeypatch):
    items = [
        {"event": f"Event {i}", "date": "2026-01-05T13:00:00Z", "importance": value}
        for i, value in enumerate(["3", 3.0, 3.9, True, float("inf")])
    ]
    monkeypatch.setattr(
        "mtdata.services.finviz.api._fetch_finviz_economic_calendar_items", lambda **kw: items,
    )
    filtered = run_finviz_calendar(start="2026-01-05", end="2026-01-05", impact="high")
    assert [item["event"] for item in filtered["items"]] == ["Event 0", "Event 1"]
    full = _normalize_finviz_calendar_payload({"items": items}, detail="full")
    json.dumps(full, allow_nan=False)
    monkeypatch.setattr("mtdata.services.unified_news.get_economic_calendar",
                        lambda **kw: {"success": True, "items": items})
    events = FinvizNewsSource().fetch_calendar_candidates(20)
    expected = ["high", "high", None, None, None]
    assert [item.get("impact") for item in full["items"]] == expected
    assert [item.to_dict().get("impact") for item in events] == expected
