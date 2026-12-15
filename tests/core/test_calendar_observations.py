from mtdata.core.finviz.calendar import run_finviz_calendar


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
