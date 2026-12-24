"""What the news tool takes from each provider, and what it says when one of them fails."""

import threading

import pytest

from mtdata.core.news import normalize_news_output
from mtdata.services import unified_news as service
from tests.services.news._feed import headline, mt5_headline, release, titles

RATE_LIMIT = {
    "success": False, "error": "Finviz wants a pause of 60 seconds before the next request.", "error_code": "finviz_rate_limited",
    "retryable": True, "retry_after_seconds": 60,
}  # fmt: skip


def raises(error):
    def fail(*_, **__):
        raise error

    return fail


def test_headlines_of_all_providers_are_mixed(feed):
    feed.general = [headline("Fed holds rates steady", 20)]
    feed.mt5 = [mt5_headline("US inflation release due later today", 10)]
    answer = feed.news(detail="full")
    assert answer["sources_used"] == ["finviz", "mt5"]
    assert [(row["provider"], row["source"], row["published_at"]) for row in answer["general_news"]] == [
        ("mt5", "Dow Jones", "2026-12-02T14:50:00Z"),
        ("finviz", "Reuters", "2026-12-02T14:40:00Z"),
    ]
    assert answer["relevance_status"] == "market_wide"
    only_mt5 = feed.news(source="mt5")
    assert titles(only_mt5, "general_news") == ["US inflation release due later today"]


@pytest.mark.parametrize("symbol", [None, "", "   "])
def test_without_a_symbol_the_news_are_market_wide(feed, symbol):
    feed.general = [headline(f"Headline {n} of thirty", n) for n in range(30)]
    result = service.fetch_unified_news(symbol)
    assert (result["symbol"], result["instrument"], result["related_news"]) == (None, None, [])
    assert [row["title"] for row in result["general_news"]] == [f"Headline {n} of thirty" for n in range(20)]


def test_broken_quotes_of_a_provider_are_repaired(feed):
    feed.general = [headline("HPE\u00d4\u00c7\u00d6s stock soars")]
    assert titles(feed.news(), "general_news") == ["HPE\u2019s stock soars"]


def test_dates_of_finviz_keep_their_precision(feed):
    feed.companies["AAPL"] = [
        headline("Apple closing wrap", date="Aug 19 '26"),
        headline("Apple night story", date="2026-08-19T00:00:00Z"),
        headline("Apple yearless", date="Nov-30"),
    ]
    rows = {row["title"]: row for row in feed.news("AAPL.NAS", detail="full")["related_news"]}
    wrap = rows["Apple closing wrap"]
    assert (wrap["publication_date"], wrap["timestamp_precision"], wrap["source_timezone"]) == (
        "2026-08-19", "date", "America/New_York",
    )  # fmt: skip
    assert "published_at" not in wrap
    assert rows["Apple night story"]["published_at"] == "2026-08-19T00:00:00Z"
    assert rows["Apple yearless"]["publication_date"] == "2026-11-30"


def test_relative_links_belong_to_the_page_they_stand_on(feed):
    feed.companies["AAPL"] = [
        headline(f"Apple story {source}", source=source, link="/news/381524/story") for source in ("Zacks", "Motley Fool", "Reuters")
    ]
    links = {row["url"] for row in feed.news("AAPL.NAS")["related_news"]}
    assert links == {"https://finviz.com/news/381524/story"}
    assert service.NewsItem("x", "finviz", "x").url is None
    assert service.NewsItem("x", "another", "x", url="/story/1").url is None
    assert service.NewsItem("x", "finviz", "x", url="javascript:alert(1)").url is None


def test_a_headline_from_the_future_is_marked_the_same_way_in_all_views(feed, monkeypatch):
    feed.mt5 = [mt5_headline("Euro jumps", -20), mt5_headline("Euro slips", -1)]
    ahead = {"published_at": "2026-12-02T15:20:00Z", "timestamp_quality": "future_provider_time", "future_by_seconds": 1200}
    jumps, slips = feed.news("EURUSD")["related_news"]
    assert jumps | ahead | {"relative_time": "in 20 minutes"} == jumps
    assert "timestamp_quality" not in slips
    page = {"success": True, "items": [headline("Euro jumps", -20)]}
    monkeypatch.setattr("mtdata.core.finviz.news.get_general_news", lambda **_: page)
    (row,) = feed.news(view="market")["items"]
    assert row | ahead | {"published_at": "2026-12-02T15:20:00+00:00", "relative_time": "in 20 minutes"} == row


def test_only_the_page_of_the_ticker_is_read_and_the_answer_names_it(feed):
    feed.companies["AAPL"] = [headline("Apple unveils new phone")]
    answer = feed.news("AAPL.NAS")
    assert [what for what in feed.asked if what[0] == "company"] == [("company", "AAPL")]
    assert (answer["symbol"], answer["requested_symbol"], answer["finviz_ticker"]) == ("AAPL.NAS", "AAPL.NAS", "AAPL")


def test_the_brokers_spelling_is_looked_up_after_connecting(feed, monkeypatch):
    feed.general = [headline("Fed holds rates steady")]
    listed = feed.broker["EURUSD"]
    listed.name = "EURUSDm"
    connected = []
    monkeypatch.setattr(service, "get_symbol_info_cached", lambda name: None)
    monkeypatch.setattr(service, "ensure_mt5_connection_or_raise", lambda: connected.append(True))
    monkeypatch.setattr(service, "resolve_broker_symbol_name", lambda name: "EURUSDm" if name == "EURUSDM" else name)
    monkeypatch.setattr(service.mt5, "symbol_info", lambda name: listed if name == "EURUSDm" else None)
    answer = feed.news("EURUSDM", detail="full")
    assert connected == [True]
    assert (answer["symbol"], answer["instrument"]["base_asset"]) == ("EURUSDm", "EUR")
    assert titles(answer, "related_news") == ["Fed holds rates steady"]


def test_an_unknown_symbol_is_refused(feed):
    answer = feed.news("ZZZZZ")
    assert (answer["success"], answer["error_code"], answer["symbol"]) == (False, "news_symbol_unavailable", "ZZZZZ")
    assert "symbols_list" in answer["remediation"] and "screener" in answer["related_tools"]


def test_a_share_that_only_the_broker_knows_is_not_refused(feed):
    feed.general = [headline("Shop opens")]
    answer = feed.news("AAPL.NAS")
    assert answer["relevance_status"] == "no_symbol_specific_news"
    assert not answer.get("partial")


@pytest.mark.parametrize("symbol", ["BRK.B", "XYZ.OQ"])
def test_a_page_that_did_not_come_does_not_make_the_symbol_unknown(feed, monkeypatch, symbol):
    def page(ticker, **_):
        if ticker in {"BRK-B", "XYZ"}:
            raise TimeoutError("timeout")
        return {"success": False, "error": "no page", "error_code": "finviz_symbol_not_found"}

    monkeypatch.setattr(service, "get_stock_news", page)
    if symbol == "XYZ.OQ":
        feed.broker[symbol] = feed.broker["AAPL.NAS"]
    answer = feed.news(symbol)
    assert answer["provider_failures"]["finviz"] == {
        "error": "timeout", "error_code": "provider_request_failed", "retryable": True, "endpoints": ["related_news"],
    }  # fmt: skip


def test_the_answer_says_which_part_is_missing(feed):
    feed.general = [headline("Fed holds rates steady")]
    feed.calendar = RATE_LIMIT
    full = feed.news(detail="full")
    assert (full["success"], full["partial"], full["status"]) == (True, True, "partial")
    assert titles(full, "general_news") == ["Fed holds rates steady"]
    assert full["provider_failures"]["finviz"]["upcoming_events"] == {
        "provider": "finviz", "endpoint": "upcoming_events", "error": RATE_LIMIT["error"], "error_code": "finviz_rate_limited",
        "retryable": True, "retry_after_seconds": 60,
    }  # fmt: skip
    assert full["warnings"] == ["finviz failed upcoming_events. Retry after 60 seconds."]
    compact = feed.news()
    assert (compact["partial"], compact["status"], compact["warnings"]) == (True, "partial", full["warnings"])
    assert compact["provider_failures"]["finviz"] == {
        "error": RATE_LIMIT["error"], "error_code": "finviz_rate_limited", "retryable": True, "endpoints": ["upcoming_events"],
        "retry_after_seconds": 60,
    }  # fmt: skip


def test_a_failed_price_table_does_not_cost_the_events(feed, monkeypatch):
    monkeypatch.setattr(service, "get_forex_performance", raises(TimeoutError("forex timeout")))
    feed.calendar = [release("CPI", "2026-12-04T08:30:00")]
    answer = feed.news("EURUSD", detail="full")
    assert titles(answer, "upcoming_events") == ["CPI (USD)"]
    assert answer["provider_failures"]["finviz"]["market_context"]["retryable"] is True


@pytest.mark.parametrize(
    ("error", "code", "retryable"),
    [(TimeoutError("timed out"), "provider_request_failed", True), (RuntimeError("boom"), "provider_request_failed", False)],
)
def test_if_nothing_comes_the_answer_is_an_error(feed, monkeypatch, error, code, retryable):
    for name in ("get_general_news", "get_economic_calendar", "get_mt5_news"):
        monkeypatch.setattr(service, name, raises(error))
    monkeypatch.setattr(service.MT5NewsSource, "unavailable_reason", lambda self: None)
    answer = feed.news()
    assert (answer["success"], answer["error_code"], answer["retryable"]) == (False, "all_news_sources_failed", retryable)
    assert answer["error"] == "All news sources failed"
    assert answer["source_details"]["finviz"]["success"] is False
    assert answer["provider_failures"]["mt5"]["general_news"] == {
        "provider": "mt5", "endpoint": "general_news", "error": str(error), "error_code": code, "retryable": retryable,
    }  # fmt: skip
    compact = normalize_news_output(answer, detail="compact")
    assert "source_details" not in compact
    assert compact["provider_failures"]["mt5"]["error"] == str(error)


def test_a_provider_that_is_not_there_is_named(feed):
    unknown = service.fetch_unified_news(source="yahoo")
    assert (unknown["error_code"], unknown["valid_values"]["source"]) == ("research_source_unavailable", ["auto", "finviz", "mt5"])
    cnbc = feed.news(source="ycnbc")
    assert (cnbc["success"], cnbc["error_code"]) == (False, "research_source_unavailable")
    assert "ycnbc package is not installed" in cnbc["error"]
    assert "news-ycnbc" in cnbc["remediation"] and cnbc["missing_extra"] == "news-ycnbc"


@pytest.mark.parametrize("first_fails", [True, False])
def test_requests_that_run_at_once_do_not_share_their_failures(feed, monkeypatch, first_fails):
    # The second request asks for headlines while the first one waits for its calendar.
    first_waits, second_has_asked = threading.Event(), threading.Event()

    def headlines(**_):
        first = threading.current_thread().name == "first"
        if not first:
            assert first_waits.wait(5)
        return dict(RATE_LIMIT) if first == first_fails else {"success": True, "items": [headline("Euro steady")]}

    def calendar(**_):
        if threading.current_thread().name == "first":
            first_waits.set()
            assert second_has_asked.wait(5)
        else:
            second_has_asked.set()
        return {"success": True, "items": []}

    monkeypatch.setattr(service, "get_general_news", headlines)
    monkeypatch.setattr(service, "get_economic_calendar", calendar)
    answers = {}
    threads = [
        threading.Thread(name=name, target=lambda name=name: answers.update({name: feed.news("EURUSD")})) for name in ("first", "second")
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    failed, healthy = ("first", "second") if first_fails else ("second", "first")
    assert answers[failed]["warnings"] == ["finviz failed general_news. Retry after 60 seconds."]
    assert "warnings" not in answers[healthy] and titles(answers[healthy], "related_news") == ["Euro steady"]
