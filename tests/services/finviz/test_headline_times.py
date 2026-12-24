"""Finviz writes headline times as New York clock times, and "Today" for the day in New York."""

import pytest

from mtdata.core.news import news as news_tool
from mtdata.services.finviz import get_stock_news, get_stock_ratings
from tests.services.finviz._site import company_page


def headlines(symbol="AAPL"):
    return news_tool.__wrapped__(symbol=symbol, view="ticker", source="finviz")["items"]


@pytest.mark.parametrize(
    ("now", "cell", "published", "age"),
    [
        # Just after midnight, in the morning and in the afternoon: 12:40AM is never 12:40 at noon.
        ("2026-12-23 00:55", "Today 12:40AM", "2026-12-23T05:40:00+00:00", "15 minutes ago"),
        ("2026-12-23 10:00", "Today 12:40AM", "2026-12-23T05:40:00+00:00", "9 hours ago"),
        ("2026-12-23 17:00", "Today 12:40AM", "2026-12-23T05:40:00+00:00", "16 hours ago"),
        ("2026-12-23 20:00", "Today 04:10PM", "2026-12-23T21:10:00+00:00", "3 hours ago"),
        ("2026-12-24 00:30", "Dec-23-26 04:10PM", "2026-12-23T21:10:00+00:00", "8 hours ago"),
        ("2026-07-01 09:40", "Today 09:35AM", "2026-07-01T13:35:00+00:00", "5 minutes ago"),
    ],
)
def test_today_is_the_day_in_new_york_wherever_the_computer_is(site, new_york, now, cell, published, age):
    new_york(now)
    site.pages["/quote.ashx"] = company_page(news=[(cell, "Apple reports", "Reuters")])
    (row,) = headlines()
    assert (row["published_at"], row["relative_time"]) == (published, age)
    assert "timestamp_quality" not in row


def test_the_news_service_gets_the_same_times(site, new_york):
    new_york("2026-12-23 17:00")
    site.pages["/quote.ashx"] = company_page(news=[("Today 12:40AM", "First", "Reuters"), ("12:05AM", "Second", "CNBC")])
    assert [str(row["Date"]) for row in get_stock_news("AAPL")["news"]] == ["2026-12-23 00:40:00", "2026-12-23 00:05:00"]


def test_a_rating_of_today_has_the_date_of_new_york(site, new_york):
    new_york("2026-12-23 23:30")
    table = (
        '<table class="js-table-ratings"><tr><td>h</td></tr><tr><td>Today</td><td>Upgrade</td><td>DZ Bank</td>'
        "<td>Buy</td><td>$300</td></tr></table>"
    )
    site.pages["/quote.ashx"] = company_page() + table
    assert str(get_stock_ratings("AAPL")["ratings"][0]["Date"]) == "2026-12-23"
