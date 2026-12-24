"""Which rows a page has, and how pages fit together."""

import pytest

from mtdata.core._mcp_tools import shape_public_tool_output
from tests.services.news._feed import headline, release, titles

BUCKETS = ("related_news", "impact_news", "upcoming_events", "recent_events", "general_news")
EURO = (
    "Euro firms in quiet trade", "Lagarde defends digital currency plan", "German factory orders climb",
    "Euro zone lending slows", "French budget vote delayed", "Italian bonds gain", "Spanish unemployment falls",
    "ECB survey: wages cool",
    "Euro options point to calm", "Germany plans new grid fund", "ECB hires economist", "France sells state assets",
)  # fmt: skip


@pytest.fixture
def busy(feed):
    """A day with more news about the euro than fit on a page."""
    feed.general = [headline(title, 5 + n) for n, title in enumerate(EURO)]
    feed.general += [headline("ECB cuts rates by 50 basis points", 150)]
    shocks = ("Iran hit by missile strikes", "China halts oil imports", "Russia: war ends")
    feed.general += [headline(title, 90) for title in shocks]
    feed.general += [headline(f"Shop number {n} opens", n) for n in range(9)]
    feed.calendar = [
        release("Bill Auction", "2026-12-02T10:15:00", importance=1),
        release("Fed Speech", "2026-12-02T10:30:00", importance=2),
        release("Factory Orders", "2026-12-03T10:00:00", importance=2),
        release("Non Farm Payrolls", "2026-12-04T08:30:00"),
        release("Mortgage Index", "2026-12-02T07:00:00", importance=1, actual="1"),
        release("ADP Employment", "2026-12-02T08:15:00", importance=3, actual="2"),
        release("Oil Stocks", "2026-12-02T09:30:00", importance=2, actual="3"),
    ]
    return feed


def rows(answer):
    return [(key, title) for key in BUCKETS for title in titles(answer, key)]


def test_the_default_page_of_a_symbol_has_the_best_of_every_bucket(busy):
    answer = busy.news("EURUSD")
    assert {key: len(answer[key]) for key in answer["row_keys"]} == {
        "related_news": 4, "upcoming_events": 2, "impact_news": 2, "general_news": 1, "recent_events": 1,
    }  # fmt: skip
    # The rate cut is old, but it matters most. The next release and the biggest one are there, not the bill auction.
    assert "ECB cuts rates by 50 basis points" in titles(answer, "related_news")
    assert titles(answer, "upcoming_events") == ["Fed Speech (USD)", "Non Farm Payrolls (USD)"]
    assert titles(answer, "recent_events") == ["ADP Employment (USD)"]


def test_a_release_of_low_impact_comes_after_all_others(feed):
    feed.calendar = [
        release("6-Month Bill Auction", "2026-12-02T12:00:00", importance=1),
        release("Non Farm Payrolls", "2026-12-04T08:30:00"),
    ]
    assert titles(feed.news("EURUSD", limit=1), "upcoming_events") == ["Non Farm Payrolls (USD)"]


def test_rows_stand_in_order_of_time(busy):
    answer = busy.news("EURUSD", detail="full")
    times = {key: [row.get("published_at") or row["scheduled_at"] for row in answer[key]] for key in BUCKETS}
    assert times["related_news"] == sorted(times["related_news"], reverse=True)
    assert times["upcoming_events"] == sorted(times["upcoming_events"])
    assert times["recent_events"] == sorted(times["recent_events"], reverse=True)


def test_a_row_with_only_a_date_stands_behind_those_of_the_next_day(feed):
    feed.general = [headline("Euro A", date="Dec-01"), headline("Euro B", 60), headline("Euro C", 60 * 30)]
    # 60 * 30 minutes ago it was 1 December, 04:00 in New York.
    assert titles(feed.news("EURUSD"), "related_news") == ["Euro B", "Euro A", "Euro C"]


def test_without_a_symbol_general_news_takes_the_places_of_the_related(busy):
    answer = busy.news()
    shown = {key: len(answer[key]) for key in answer["row_keys"]}
    assert shown == {"general_news": 6, "upcoming_events": 3, "recent_events": 1}
    assert "ECB cuts rates by 50 basis points" in titles(answer, "general_news")


def test_a_shock_is_on_the_page_whatever_else_there_is(busy):
    busy.general += [headline(f"{title} again", n) for n, title in enumerate(EURO)]
    assert busy.news("EURUSD")["impact_news"]


def test_the_answer_says_how_many_rows_each_bucket_has_left(busy):
    answer = busy.news("EURUSD", limit=3)
    assert rows(answer) == [
        ("related_news", "ECB cuts rates by 50 basis points"),
        ("impact_news", "Iran hit by missile strikes"),
        ("upcoming_events", "Fed Speech (USD)"),
    ]
    assert answer["bucket_truncation"] == {
        "related_news": 12, "general_news": 5, "impact_news": 2, "upcoming_events": 3, "recent_events": 3,
    }  # fmt: skip


@pytest.mark.parametrize(
    ("symbol", "options"), [("EURUSD", {}), (None, {}), ("EURUSD", {"limit": 7}), ("EURUSD", {"limit": 1})]
)
def test_following_next_offset_shows_every_row_once(busy, symbol, options):
    seen, offset = [], 0
    while offset is not None:
        answer = shape_public_tool_output(busy.news(symbol, offset=offset, **options), tool_name="news", detail="compact")
        page = rows(answer)
        assert 0 < len(page) <= options.get("limit", 10)
        seen += page
        offset = answer["pagination"].get("next_offset")
    everything = rows(busy.news(symbol, detail="full"))
    assert sorted(seen) == sorted(everything)
    assert len(seen) == len({*seen}) == (28 if symbol else 27)


def test_with_a_limit_per_bucket_the_offset_counts_in_each_bucket(busy):
    seen, offset = [], 0
    while offset is not None:
        answer = busy.news("EURUSD", limit_per_bucket=2, offset=offset)
        answer = shape_public_tool_output(answer, tool_name="news", detail="compact")
        assert rows(answer) and all(len(answer.get(key, [])) <= 2 for key in BUCKETS)
        seen += rows(answer)
        offset = answer["pagination"].get("next_offset")
    assert sorted(seen) == sorted(rows(busy.news("EURUSD", detail="full")))
    # The longest bucket has 13 rows, all buckets have 28.
    for beyond in (14, 100):
        answer = busy.news("EURUSD", limit_per_bucket=2, offset=beyond)
        answer = shape_public_tool_output(answer, tool_name="news", detail="compact")
        assert (answer["empty_reason"], answer["pagination"]["suggested_offset"]) == ("page_beyond_total", 12)
        assert "status" not in answer


def test_an_answer_says_nothing_twice_and_has_no_empty_fields(feed):
    feed.general = [headline("Euro edges up"), headline("Shop opens", date="Dec-01")]
    feed.calendar = [
        release("Fed Interest Rate Decision", "2026-12-03T14:00:00", forecast="3.75%", previous="4.00%"),
        release("GDP Growth Rate QoQ Final", "2026-12-04T08:30:00", category="GDP Growth Rate"),
    ]
    compact = feed.news("EURUSD")
    assert compact["is_realtime"] is False
    assert not {"delivery", "freshness_warning", "market_wide_note"} & {*compact}
    (dated,) = compact["general_news"]
    assert {*dated} == {"title", "source", "kind", "publication_date", "url"}
    decision, growth = compact["upcoming_events"]
    assert decision == {
        "title": "Fed Interest Rate Decision (USD)",
        "event": "Fed Interest Rate Decision (USD)",
        "source": "Finviz Economic Calendar",
        "kind": "economic_event",
        "impact": "high",
        "scheduled_at": "2026-12-03T19:00:00Z",
        "relative_time": "in 1 day",
        "summary": "Forecast: 3.75% | Previous: 4.00%",
    }
    assert growth["summary"] == "Category: GDP Growth Rate"
    full = feed.news("EURUSD", detail="full")
    assert "matching" not in full  # there is no language model
    for row in full["related_news"] + full["upcoming_events"]:
        assert None not in row.values() and "priority" not in row
        assert not {*row} & {*row["metadata"]}
        # Releases are not rated. Zero would look as if they did not matter.
        assert ("importance_score" in row) == ("relevance_score" in row) == (row["kind"] == "headline")
    assert not {"timestamp_precision", "event_time_precision"} & {*full["upcoming_events"][0]}
