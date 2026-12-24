"""The optional CNBC source, on a stand-in for the ycnbc package."""

import pytest

from mtdata.services import unified_news as service
from tests.services.news._feed import headline, titles


class Cnbc:
    """What the pages of CNBC hold. A page can also be an exception or the dictionary that ycnbc makes of an HTTP error."""

    def __init__(self):
        self.pages, self.quotes, self.asked = {}, {}, []

    def load(self, name, pages):
        self.asked.append(name)
        page = pages.get(name, [])
        if isinstance(page, Exception):
            raise page
        return page


@pytest.fixture
def cnbc(feed, monkeypatch):
    stand_in = Cnbc()

    class News:
        def __getattr__(self, page):
            return lambda: stand_in.load(page, stand_in.pages)

    class StocksUtil:
        def news(self, symbol):
            return stand_in.load(symbol, stand_in.quotes)

    monkeypatch.setattr(service, "_import_ycnbc", lambda: (News, StocksUtil))
    service._cnbc_page.cache.clear()
    yield stand_in
    service._cnbc_page.cache.clear()


def row(title, time="5 min ago"):
    return {"headline": title, "time": time, "link": f"/2026/12/02/{title.split()[0].lower()}.html"}


def test_its_headlines_join_the_others(feed, cnbc):
    feed.general = [headline("Fed holds rates", 30)]
    cnbc.pages = {"latest": [row("Oil prices reverse course as traders assess Iran conflict", "23 min ago")]}
    answer = feed.news(detail="full")
    assert "ycnbc" in answer["sources_used"]
    (news,) = [item for item in answer["general_news"] if item["provider"] == "ycnbc"]
    assert (news["published_at"], news["url"]) == ("2026-12-02T14:37:00Z", "https://www.cnbc.com/2026/12/02/oil.html")


@pytest.mark.parametrize(
    ("text", "field", "value"),
    [
        ("28 Min Ago", "published_at", "2026-12-02T14:32:00Z"),
        ("An Hour Ago", "published_at", "2026-12-02T14:00:00Z"),
        ("4 Hours Ago", "published_at", "2026-12-02T11:00:00Z"),
        # Clock times are those of New York.
        ("Dec 1, 2026 4:05 PM", "published_at", "2026-12-01T21:05:00Z"),
        ("Jul 1, 2026 4:05 PM", "published_at", "2026-07-01T20:05:00Z"),
        ("2026-12-01T21:05:00+0000", "published_at", "2026-12-01T21:05:00Z"),
        ("December 1, 2026", "publication_date", "2026-12-01"),
        ("Tue, Dec 1st 2026", "publication_date", "2026-12-01"),
        ("2 days ago", "publication_date", "2026-11-30"),
        ("Dec 30", "publication_date", "2025-12-30"),
    ],
)
def test_its_times_are_understood_and_none_is_made_up(feed, cnbc, text, field, value):
    cnbc.pages = {"latest": [row("Oil slips", text)]}
    (news,) = feed.news(source="ycnbc", detail="full")["general_news"]
    assert news[field] == value
    assert len({"published_at", "publication_date"} & {*news}) == 1


@pytest.mark.parametrize("text", ["", "42", "Pro"])
def test_a_text_that_is_no_time_gives_none(feed, cnbc, text):
    cnbc.pages = {"latest": [row("Oil slips", text)]}
    (news,) = feed.news(source="ycnbc", detail="full")["general_news"]
    assert not {"published_at", "publication_date"} & {*news}


def test_of_several_pages_the_one_that_reaches_back_least_says_since_when_it_knows_the_news(feed, cnbc):
    cnbc.pages = {"latest": [row("Oil slips", "2 hours ago")], "energy": [row("Gas firms", "3 days ago")]}
    recency = feed.news(source="ycnbc", start="2026-11-01")["recency"]
    assert recency["headlines_since"] == {"ycnbc": "2026-12-02T13:00:00Z"}


def test_the_quote_page_counts_for_its_symbol(feed, cnbc):
    cnbc.quotes = {".NDX": [row("Nasdaq 100 rebounds"), row("Chip makers shine", "9 min ago")]}
    answer = feed.news("NAS100", detail="full")
    assert {(item["title"], item["relevance_score"]) for item in answer["related_news"]} == {
        ("Nasdaq 100 rebounds", 2.0), ("Chip makers shine", 0.5),
    }  # fmt: skip
    assert answer["related_news"][0]["metadata"]["cnbc_symbol"] == ".NDX"


def test_a_headline_of_the_quote_page_that_names_the_symbol_is_not_put_last(feed, cnbc):
    feed.general = [headline("Wall Street ends mixed", 5)]
    cnbc.quotes = {".NDX": [row("Nasdaq 100 rebounds", "30 min ago"), row("Chip makers shine", "1 min ago")]}
    first = [titles(feed.news("NAS100", limit=limit), "related_news") for limit in (1, 2)]
    assert first == [["Nasdaq 100 rebounds"], ["Wall Street ends mixed", "Nasdaq 100 rebounds"]]


def test_a_page_that_fails_costs_only_that_page(feed, cnbc):
    cnbc.pages = {"latest": [row("Oil slips"), row("Gold firms")], "world_economy": RuntimeError("page changed")}
    cnbc.quotes = {".SPX": {"error": "403 Client Error"}}
    answer = feed.news("US500", source="ycnbc")
    assert titles(answer, "general_news") == ["Oil slips", "Gold firms"]
    failure = answer["provider_failures"]["ycnbc"]
    assert (answer["partial"], failure["endpoints"]) == (True, ["quote_news_.SPX", "world_economy"])
    assert {failure["error"]} <= {"403 Client Error", "page changed"} and failure["retryable"] is True


@pytest.mark.parametrize("failure", [TimeoutError("timed out"), {"error": "503 Server Error"}])
def test_the_general_pages_are_kept_for_some_minutes_but_not_failures(feed, cnbc, failure):
    cnbc.pages = {"latest": [row("Oil slips")], "energy": failure}
    for _ in range(2):
        assert feed.news(source="ycnbc")["provider_failures"]["ycnbc"]["endpoints"][0] == "energy"
    assert cnbc.asked.count("latest") == 1
    assert cnbc.asked.count("energy") == 2
