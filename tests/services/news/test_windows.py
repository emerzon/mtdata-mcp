"""Which time the providers are asked for, and what a time window keeps."""

from datetime import datetime, timedelta, timezone

import pytest

from tests.services.news._feed import NOW, headline, mt5_headline, release, titles

DAY = 24 * 60


def at(day, clock="12:00"):
    """A time in December 2026, given in New York."""
    return datetime.fromisoformat(f"2026-12-{day:02d}T{clock}:00-05:00")


@pytest.mark.parametrize(
    ("released", "asked"),
    [
        (2, at(3, "00:30")),  # in the night after a Wednesday
        (2, at(3, "07:00")),
        (4, at(5)),  # on Saturday, Sunday and Monday morning
        (4, at(6)),
        (4, at(7, "07:00")),
        (24, at(28, "07:00")),  # Friday was Christmas
    ],
)
def test_the_releases_of_the_last_business_day_are_not_forgotten(feed, released, asked):
    feed.set_time(asked)
    feed.calendar = [release("Payrolls", f"2026-12-{released:02d}T08:30:00", actual="150K")]
    assert titles(feed.news("EURUSD"), "recent_events") == ["Payrolls (USD)"]


def test_the_releases_of_today_come_before_those_of_the_last_business_day(feed):
    feed.set_time(at(2, "10:35"))
    feed.calendar = [release(f"Big {n}", f"2026-12-01T{n + 8:02d}:30:00") for n in range(4)]
    feed.calendar += [release(f"Survey {n}", f"2026-12-02T10:{n}0:00", importance=1) for n in range(3)]
    shown = titles(feed.news("EURUSD", detail="full"), "recent_events")
    assert shown == ["Survey 2 (USD)", "Survey 1 (USD)", "Survey 0 (USD)", "Big 3 (USD)", "Big 2 (USD)"]


def test_a_past_window_finds_the_headlines_that_the_terminal_stored(feed):
    feed.mt5 = [mt5_headline(f"Story {n} of ten days", n * 5) for n in range(2880)]
    answer = feed.news(start="2026-11-25", end="2026-11-26", limit=5)
    assert answer["pagination"]["total"] == 20
    assert {row["published_at"][:10] for row in answer["general_news"]} <= {"2026-11-25", "2026-11-26"}


@pytest.mark.parametrize(("minutes", "found"), [(3 * DAY, True), (5 * DAY, False)])
def test_a_headline_about_the_symbol_is_searched_in_the_last_four_days(feed, minutes, found):
    feed.mt5 = [mt5_headline(f"Story {n} of this week", n * 5) for n in range(2000)]
    feed.mt5.append(mt5_headline("Riksbank holds, EUR/USD steady after ECB minutes", minutes))
    assert bool(feed.news("EURUSD").get("related_news")) is found
    assert feed.news("EURUSD", start="2026-11-20")["related_news"]


def test_start_and_max_age_both_count(feed):
    assert feed.news(start="2026-12-01", max_age="1h")["recency"]["start"] == "2026-12-02T14:00:00Z"
    assert feed.news(start="2026-12-02T14:30Z", max_age="1h")["recency"]["start"] == "2026-12-02T14:30:00Z"


@pytest.mark.parametrize(
    ("window", "days"),
    [
        ({"start": "2026-12-14T05:00Z", "end": "2026-12-19T04:59Z"}, [14, 18]),
        ({"start": "2026-12-14T05:00Z"}, [14, 18]),
        ({"end": "2026-12-15T04:59Z"}, [14]),
        ({"end": "2026-11-28T04:59Z"}, [-7]),
        ({"start": "2026-11-23T05:00Z", "end": "2026-11-24T04:59Z"}, [-7]),
    ],
)
def test_a_window_finds_its_releases(feed, window, days):
    first = at(1, "08:30").replace(tzinfo=None)
    feed.calendar = [release(f"CPI {day}", (first + timedelta(day - 1)).isoformat()) for day in (-7, 14, 18, 28)]
    if "start" not in window:
        feed.set_time(at(10))
    answer = feed.news(**window, detail="full")
    found = answer.get("recent_events", []) + answer.get("upcoming_events", [])
    assert [row["title"] for row in found] == [f"CPI {day} (USD)" for day in days]


@pytest.mark.parametrize(
    "window", [{"start": "2025-01-01"}, {"start": "2025-01-01", "end": "2027-12-31"}, {"max_age": "365d"}]
)
def test_a_long_window_reads_the_weeks_around_today_only(feed, window):
    feed.news(**window)
    weeks = [asked for asked in feed.asked if asked[0] == "calendar"]
    assert len(weeks) <= 3 and ("calendar", "2026-11-30", "2026-12-06") in weeks


@pytest.mark.parametrize(
    ("window", "code"),
    [
        ({"start": "2026-13-01"}, "invalid_date"),
        ({"end": "some day"}, "invalid_date"),
        ({"start": "2026-12-02", "end": "2026-12-01"}, "invalid_date_range"),
        ({"end": "2026-12-01", "max_age": "1h"}, "invalid_date_range"),
    ],
)
def test_a_window_that_makes_no_sense_is_refused_before_anything_is_loaded(feed, window, code):
    answer = feed.news(**window)
    assert (answer["success"], answer["error_code"]) == (False, code)
    assert feed.asked == []


@pytest.mark.parametrize(("max_age", "kept"), [("1d", {"02"}), ("3d", {"02", "01"}), ("6d", {"02", "01", "28"})])
def test_a_headline_with_only_a_date_counts_if_its_whole_day_lies_in_the_window(feed, max_age, kept):
    feed.general = [headline("From this morning", 60)]
    feed.general += [headline(f"Dated {date}", date=date) for date in ("Dec-02", "Dec-01", "Nov-28")]
    answer = feed.news(max_age=max_age, detail="full")
    dated = {row["publication_date"][-2:] for row in answer["general_news"] if "publication_date" in row}
    assert dated == kept
    assert answer["recency"]["excluded_date_only_count"] == 3 - len(kept)


def test_an_event_with_only_a_date_counts_if_its_whole_day_lies_in_the_window(feed):
    feed.calendar = [release("Holiday", "2026-12-03", allDay=True)]
    whole = {"start": "2026-12-03T00:00-05:00", "end": "2026-12-03T23:59-05:00"}
    assert titles(feed.news(**whole), "upcoming_events") == ["Holiday (USD)"]
    assert not feed.news(**whole | {"end": "2026-12-03T20:00-05:00"}).get("upcoming_events")


def test_an_older_date_ranks_lower(feed):
    feed.general = [headline("Dated long ago", date="Nov-19"), headline("Dated yesterday", date="Dec-01")]
    assert titles(feed.news(limit=1), "general_news") == ["Dated yesterday"]


def test_nothing_that_comes_during_the_request_is_too_new_for_max_age(feed, monkeypatch):
    moment = [NOW]

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            moment[0] += timedelta(seconds=1.5)
            return moment[0].astimezone(tz)

    for module in ("mtdata.core.news", "mtdata.services.unified_news", "mtdata.utils.time"):
        monkeypatch.setattr(f"{module}.datetime", Clock)
    feed.mt5 = [mt5_headline("Euro jumps", -20 / 60), mt5_headline("Dollar slips", 59)]
    feed.tables["futures"] = [{"Ticker": "ES", "Label": "S&P 500", "Price": 6000, "Perf Day": 0.01}]
    answer = feed.news("US500", max_age="1h", detail="full")
    assert titles(answer, "general_news") == ["Euro jumps", "Dollar slips"]
    assert titles(answer, "market_context") == ["S&P 500 market snapshot"]
    assert answer["recency"]["end"] == answer["data_fetched_at"]


def test_the_answer_says_which_time_the_providers_do_not_know(feed):
    feed.general = [headline("From this morning", 60), headline("The oldest of the page", 300)]
    feed.mt5 = [mt5_headline("The first of the file", 3 * DAY)]
    partly = feed.news(start="2026-11-20")
    assert partly["recency"]["headlines_since"] == {"finviz": "2026-12-02T10:00:00Z", "mt5": "2026-11-29T15:00:00Z"}
    assert "headlines_since" not in feed.news(max_age="4h")["recency"]
    assert "headlines_since" not in feed.news(detail="full")
    nothing = feed.news(start="2026-11-20", end="2026-11-25")
    assert (nothing["status"], nothing["empty_reason"]) == ("no_results", "not_covered")
    assert nothing["hint"] == "No provider has headlines from that time. The oldest are of 2026-11-29."
    quiet = feed.news(start="2026-11-30", end="2026-12-01")
    assert (quiet["status"], quiet["empty_reason"]) == ("no_results", "no_recent_news")
    assert quiet["recency"]["headlines_since"] == {"finviz": "2026-12-02T10:00:00Z"}
