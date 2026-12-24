"""The releases of the calendar in the ranked news."""

import pytest

from tests.services.news._feed import NOW, headline, release, titles


def test_without_a_symbol_the_releases_of_all_countries_are_listed(feed):
    feed.calendar = [
        release("CPI", "2026-12-02T12:00:00", forecast="2.7%"),
        release("GDP", "2026-12-02T09:00:00", "EUROZONEGDP", importance=2, actual="0.3%"),
    ]
    answer = feed.news(detail="full")
    assert titles(answer, "upcoming_events") == ["CPI (USD)"]
    assert titles(answer, "recent_events") == ["GDP (EUR)"]


def test_releases_have_utc_times_and_no_place_among_the_headlines(feed):
    feed.calendar = [
        release("PPI", "2026-12-03T08:30:00"),
        release("House Price Index", "2026-12-02T08:30:00", importance=2),
    ]
    feed.general = [headline("Israel launches strikes on Iran")]
    for symbol in ("US500", "AAPL"):
        feed.companies["AAPL"] = []
        answer = feed.news(symbol, detail="full")
        (event,) = answer["upcoming_events"]
        assert event["scheduled_at"] == "2026-12-03T13:30:00Z"
        assert "published_at" not in event
        assert answer["related_news"] == []
        assert titles(answer, "impact_news") == ["Israel launches strikes on Iran"]


def test_a_release_without_a_time_belongs_to_its_day_in_new_york(feed):
    # 1 December, 21:00 in New York, is 2 December in UTC.
    feed.set_time(NOW.replace(hour=2))
    feed.calendar = [
        release("Pending", "2026-12-01T00:00:00Z", actual="-"),
        release("Reported", "2026-12-01", actual=0),
        release("Tomorrow", "2026-12-02T00:00:00+08:00"),
        release("Exact", "2026-12-02T02:00:00Z"),
    ]
    for symbol in (None, "EURUSD"):
        answer = feed.news(symbol, detail="full")
        assert titles(answer, "upcoming_events") == ["Pending (USD)", "Tomorrow (USD)"]
        assert answer["upcoming_events"][1]["scheduled_at"] == "2026-12-02"
        assert titles(answer, "recent_events") == ["Reported (USD)", "Exact (USD)"]
        assert answer["recent_events"][0]["summary"].startswith("Actual: 0")


def test_the_period_of_a_release_has_a_date_of_its_own(feed):
    feed.calendar = [release("CPI", "2026-12-03T08:30:00", reference="12/19", actual="3.2%", forecast="3.1%")]
    (event,) = feed.news("USDJPY")["upcoming_events"]
    assert event["reference_date"] == "2026-12-19"
    assert "Reference:" not in event["summary"] and "Actual: 3.2%" in event["summary"]


def test_recurring_releases_stay_apart_and_doubles_do_not(feed):
    october = release("CPI", "2026-12-03T08:30:00", reference="Oct")
    november = release("CPI", "2026-12-04T08:30:00", reference="Nov")
    feed.calendar = [october, november, november]
    feed.general = [headline("CPI", 5)]
    answer = feed.news(detail="full")
    assert [row["scheduled_at"][:10] for row in answer["upcoming_events"]] == ["2026-12-03", "2026-12-04"]
    assert titles(answer, "general_news") == ["CPI"]


@pytest.mark.parametrize("symbol", [None, "EURUSD"])
def test_an_important_release_is_found_behind_a_hundred_others(feed, symbol):
    feed.calendar = [release(f"Survey {n}", "2026-12-03T04:00:00", importance=1) for n in range(105)]
    feed.calendar.append(release("CPI", "2026-12-04T08:30:00"))
    answer = feed.news(symbol, limit=2)
    assert titles(answer, "upcoming_events")[-1] == "CPI (USD)"
    assert answer["bucket_truncation"]["upcoming_events"] == 20 - len(answer["upcoming_events"])


def test_the_five_latest_releases_are_kept(feed):
    feed.set_time(NOW.replace(hour=21))  # 16:00 in New York
    feed.calendar = [release(f"CPI {n}", f"2026-12-02T{15 - n:02d}:00:00", actual=f"{n}.0%") for n in range(7)]
    answer = feed.news("USDJPY", detail="full")
    assert titles(answer, "recent_events") == [f"CPI {n} (USD)" for n in range(5)]
    assert all("Actual:" in row["summary"] for row in answer["recent_events"])
