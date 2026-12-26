"""What the news tool takes from each provider, and what it says when one of them fails."""

import threading
from types import SimpleNamespace

import pytest

from mtdata.core.news import normalize_news_output
from mtdata.services import unified_news as service
from tests.services.news._feed import headline, mt5_headline, release, titles

RATE_LIMIT = {
    "success": False, "error": "Finviz wants a pause of 60 seconds before the next request.",
    "error_code": "finviz_rate_limited", "retryable": True, "retry_after_seconds": 60,
}  # fmt: skip
CHANGED_PAGE = {"success": False, "error": "The page has changed.", "error_code": "finviz_parse_error", "retryable": False}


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


def test_a_row_without_a_title_is_no_headline(feed):
    feed.general = [headline(""), headline("Shop opens")]
    feed.companies["AAPL"] = [headline("  ")]
    answer = feed.news("AAPL.NAS")
    assert "related_news" not in answer and titles(answer, "general_news") == ["Shop opens"]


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
    publishers = ("Zacks", "Motley Fool", "Reuters")
    feed.companies["AAPL"] = [headline(f"Apple story {n}", source=n, link="/news/381524/story") for n in publishers]
    links = {row["url"] for row in feed.news("AAPL.NAS")["related_news"]}
    assert links == {"https://finviz.com/news/381524/story"}
    assert service.NewsItem("x", "finviz", "x").url is None
    assert service.NewsItem("x", "another", "x", url="/story/1").url is None


@pytest.mark.parametrize("view", ["unified", "market"])
@pytest.mark.parametrize("link", ["http://[broken", "javascript:alert(1)", "mailto:a@b.test"])
def test_a_link_that_leads_nowhere_costs_only_the_link(feed, monkeypatch, view, link):
    feed.general = [headline("Shop opens"), headline("Shop closes", link=link)]
    page = {"success": True, "items": feed.general}
    monkeypatch.setattr("mtdata.core.finviz.news.get_general_news", lambda **_: page)
    answer = feed.news(view=view)
    opens, closes = answer["items" if view == "market" else "general_news"]
    assert opens["url"] and "url" not in closes
    assert "provider_failures" not in answer


def test_a_date_that_no_calendar_has_costs_only_the_date(feed):
    feed.general = [headline("Shop opens"), headline("Shop closes", date="0001-01-01T00:00:00")]
    opens, closes = feed.news(detail="full")["general_news"]
    assert closes["title"] == "Shop closes" and "published_at" in opens and "published_at" not in closes


def test_a_headline_from_the_future_is_marked_the_same_way_in_all_views(feed, monkeypatch):
    feed.mt5 = [mt5_headline("Euro jumps", -20), mt5_headline("Euro slips", -1)]
    ahead = {"published_at": "2026-12-02T15:20:00Z", "timestamp_quality": "future_provider_time", "future_by_seconds": 1200}
    jumps, slips = feed.news("EURUSD")["related_news"]
    assert jumps | ahead | {"relative_time": "in 20 minutes"} == jumps
    assert "timestamp_quality" not in slips
    page = {"success": True, "items": [headline("Euro jumps", -20)]}
    monkeypatch.setattr("mtdata.core.finviz.news.get_general_news", lambda **_: page)
    (row,) = feed.news(view="market")["items"]
    assert row | ahead | {"relative_time": "in 20 minutes"} == row


@pytest.mark.parametrize(
    ("minutes", "age"), [(1, "1 minute ago"), (100, "1 hour ago"), (30 * 60, "1 day ago"), (9 * 24 * 60, "1 week ago")]
)
def test_all_views_write_the_age_of_a_headline_in_the_same_way(feed, monkeypatch, minutes, age):
    feed.general = [headline("Fed holds rates", minutes)]
    page = {"success": True, "items": feed.general}
    monkeypatch.setattr("mtdata.core.finviz.news.get_general_news", lambda **_: page)
    assert feed.news()["general_news"][0]["relative_time"] == feed.news(view="market")["items"][0]["relative_time"] == age


def test_only_the_page_of_the_ticker_is_read_and_the_answer_names_it(feed):
    feed.companies["AAPL"] = [headline("Apple unveils new phone")]
    answer = feed.news("AAPL.NAS")
    assert [what for what in feed.asked if what[0] == "company"] == [("company", "AAPL")]
    assert (answer["symbol"], answer["finviz_ticker"]) == ("AAPL.NAS", "AAPL")
    assert "symbol_news_note" not in answer


def test_a_share_listed_abroad_does_not_get_the_page_of_a_us_company(feed):
    feed.broker["BA.L"] = SimpleNamespace(
        name="BA.L", path="Shares\\UK\\BA.L", description="BAE Systems PLC", currency_profit="GBP"
    )
    feed.companies["BA"] = [headline("Boeing (BA) wins tanker order")]
    feed.general = [headline("BAE Systems wins frigate order"), headline("Shop opens")]
    answer = feed.news("BA.L")
    assert "company" not in [what[0] for what in feed.asked]
    assert titles(answer, "related_news") == ["BAE Systems wins frigate order"]
    assert "finviz_ticker" not in answer
    assert answer["symbol_news_note"].startswith("Finviz has company pages for US listings only.")


def test_the_brokers_spelling_is_looked_up_after_connecting(feed, monkeypatch):
    feed.general = [headline("Fed holds rates steady")]
    feed.broker["EURUSDm"] = feed.broker.pop("EURUSD")
    connected = []
    monkeypatch.setattr(service, "ensure_mt5_connection_or_raise", lambda: connected.append(True))
    monkeypatch.setattr(service, "resolve_broker_symbol_name", lambda name: "EURUSDm" if connected else name)
    answer = feed.news("EURUSDM", detail="full")
    assert (answer["symbol"], answer["instrument"]["base_asset"]) == ("EURUSDm", "EUR")
    assert titles(answer, "related_news") == ["Fed holds rates steady"]


def test_a_share_that_the_broker_does_not_list_is_found_by_the_name_that_finviz_gives_it(feed):
    feed.companies["MSFT"] = {"success": True, "company": "Microsoft Corp", "news": [headline("Microsoft lifts outlook")]}
    feed.general = [headline("Microsoft to cut 9,000 jobs", 9), headline("Shop opens")]
    feed.mt5 = [mt5_headline("Fine for Microsoft in France", 20)]
    answer = feed.news("MSFT", detail="full")
    assert titles(answer, "related_news") == [
        "Microsoft lifts outlook", "Microsoft to cut 9,000 jobs", "Fine for Microsoft in France",
    ]  # fmt: skip
    assert answer["instrument"]["description"] == answer["source_details"]["finviz"]["company"] == "Microsoft Corp"
    assert "finviz_ticker" not in answer  # it is the symbol


def test_an_unknown_symbol_is_refused(feed):
    answer = feed.news("ZZZZZ")
    assert (answer["success"], answer["error_code"], answer["symbol"]) == (False, "news_symbol_unavailable", "ZZZZZ")
    assert "symbols_list" in answer["remediation"] and "screener" in answer["related_tools"]


def test_a_share_that_only_the_broker_knows_is_not_refused(feed):
    feed.general = [headline("Shop opens")]
    answer = feed.news("AAPL.NAS")
    assert answer["relevance_status"] == "no_symbol_specific_news"
    assert answer["symbol_news_note"] == "No headline here is about AAPL.NAS. The others are general news."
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
    assert (answer["success"], answer["partial"]) == (True, True)
    failure = answer["provider_failures"]["finviz"]
    assert (failure["error"], failure["endpoints"][0]) == ("timeout", "related_news")


def test_the_answer_says_which_part_is_missing(feed):
    feed.general = [headline("Fed holds rates steady")]
    feed.calendar = RATE_LIMIT
    full = feed.news(detail="full")
    assert (full["success"], full["partial"], full["status"]) == (True, True, "partial")
    assert titles(full, "general_news") == ["Fed holds rates steady"]
    assert full["provider_failures"]["finviz"]["upcoming_events"] == {
        "provider": "finviz", "endpoint": "upcoming_events", "error": RATE_LIMIT["error"],
        "error_code": "finviz_rate_limited", "retryable": True, "retry_after_seconds": 60,
    }  # fmt: skip
    assert full["warnings"] == ["finviz failed upcoming_events. Retry after 60 seconds."]
    compact = feed.news()
    assert (compact["partial"], compact["status"], compact["warnings"]) == (True, "partial", full["warnings"])
    assert compact["provider_failures"]["finviz"] == {
        "error": RATE_LIMIT["error"], "error_code": "finviz_rate_limited", "retryable": True,
        "endpoints": ["upcoming_events"], "retry_after_seconds": 60,
    }  # fmt: skip


def test_different_failures_of_a_provider_are_summed_up_with_all_codes(feed):
    feed.general, feed.calendar = CHANGED_PAGE, RATE_LIMIT
    failure = feed.news()["provider_failures"]["finviz"]
    assert failure["error_codes"] == ["finviz_parse_error", "finviz_rate_limited"]
    assert (failure["error_code"], failure["retryable"]) == ("finviz_parse_error", True)


def test_a_company_page_without_headlines_is_no_failure(feed):
    feed.companies["AAPL"] = {"success": False, "error": "Finviz lists no news.", "error_code": "finviz_no_data"}
    answer = feed.news("AAPL.NAS")
    assert answer["partial"] is False and "warnings" not in answer


def test_an_outage_does_not_look_like_a_quiet_day(feed):
    feed.general = feed.calendar = CHANGED_PAGE
    feed.tables["forex"] = [{"Ticker": "EURUSD", "Price": 1.1}]
    for options in ({}, {"max_age": "1d"}):
        answer = feed.news("EURUSD", **options)  # the terminal answers, but has no headlines
        assert (answer["success"], answer["status"]) == (True, "partial")
        assert answer["warnings"] == ["finviz failed general_news, upcoming_events."]
        assert not {"hint", "empty_reason", "events_coverage"} & {*answer}
    prices_only = feed.news("EURUSD", source="finviz", detail="full")
    assert prices_only["error_code"] == "all_news_sources_failed"


@pytest.mark.parametrize(
    ("symbol", "missing"),
    [
        (None, ""), ("US500", ""), ("XAUUSD", ""), ("AAPL.NAS", ""),
        ("EURUSD", " Releases for EUR are not covered."), ("GER40", " Releases for EUR are not covered."),
        ("EURGBP", " Releases for EUR and GBP are not covered."),
    ],
)  # fmt: skip
def test_the_answer_says_which_releases_it_can_have(feed, symbol, missing):
    assert feed.news(symbol)["events_coverage"] == f"US releases from 2026-12-01 to 2026-12-09.{missing}"
    assert feed.news(symbol, max_age="1h")["events_coverage"] == f"US releases of 2026-12-02.{missing}"
    assert "events_coverage" not in feed.news(symbol, source="mt5")


@pytest.mark.parametrize("symbols", ["EURUSD,GBPUSD", "EURUSD; GBPUSD"])
@pytest.mark.parametrize("view", ["unified", "ticker"])
def test_only_one_symbol_is_taken_per_call(feed, symbols, view):
    answer = feed.news(symbols, view=view)
    assert (answer["success"], answer["error_code"]) == (False, "invalid_symbol")
    assert answer["error"] == "news takes one symbol, but 2 were given: EURUSD, GBPUSD."
    assert feed.asked == []


def test_two_symbols_with_a_space_between_them_are_none_that_the_broker_knows(feed):
    answer = feed.news("EURUSD GBPUSD")
    assert (answer["success"], answer["error_code"]) == (False, "news_symbol_unavailable")
    assert answer["error"].endswith("Ask for one symbol per call.") and feed.asked == []
    feed.broker["NATURAL GAS"] = SimpleNamespace(path="Energies", description="Natural Gas", currency_profit="USD")
    assert feed.news("Natural Gas")["success"] is True


def test_a_failed_price_table_does_not_cost_the_events(feed, monkeypatch):
    monkeypatch.setattr(service, "get_forex_performance", raises(TimeoutError("forex timeout")))
    feed.calendar = [release("CPI", "2026-12-04T08:30:00")]
    answer = feed.news("EURUSD", detail="full")
    assert titles(answer, "upcoming_events") == ["CPI (USD)"]
    assert answer["provider_failures"]["finviz"]["market_context"]["retryable"] is True


def test_the_price_table_is_only_loaded_for_full_detail(feed):
    feed.tables["forex"] = [{"Ticker": "EURUSD", "Price": 1.1, "Perf Day": 0.001}]
    feed.news("EURUSD")
    assert "forex" not in [what[0] for what in feed.asked]
    assert titles(feed.news("EURUSD", detail="full"), "market_context") == ["EURUSD market snapshot"]
    feed.asked.clear()
    past = feed.news("EURUSD", detail="full", end="2026-11-30")
    assert "forex" not in [what[0] for what in feed.asked] and past["recency"]["excluded_after_end_count"] == 0


@pytest.mark.parametrize("error", [RATE_LIMIT, TimeoutError("timed out")])
def test_a_provider_that_does_not_answer_is_not_asked_again_in_a_request(feed, monkeypatch, error):
    feed.mt5 = [mt5_headline("Apple rises")]
    monkeypatch.setattr(service, "get_general_news", raises(error) if isinstance(error, Exception) else lambda **_: error)
    answer = feed.news("AAPL.NAS")
    assert feed.asked == []
    assert titles(answer, "related_news") == ["Apple rises"]
    failure = answer["provider_failures"]["finviz"]
    assert failure["endpoints"] == ["general_news", "related_news", "upcoming_events"]
    assert failure["error"] == (str(error) if isinstance(error, Exception) else error["error"])


def test_a_page_that_has_changed_costs_only_that_page(feed):
    feed.companies["AAPL"] = CHANGED_PAGE
    feed.calendar = [release("CPI", "2026-12-04T08:30:00")]
    answer = feed.news("AAPL.NAS")
    assert answer["provider_failures"]["finviz"]["endpoints"] == ["related_news"]
    assert titles(answer, "upcoming_events") == ["CPI (USD)"]


@pytest.mark.parametrize(
    ("error", "code", "retryable"),
    [
        (TimeoutError("timed out"), "provider_request_failed", True),
        (RuntimeError("boom"), "provider_request_failed", False),
    ],
)
def test_if_nothing_comes_the_answer_is_an_error(feed, monkeypatch, error, code, retryable):
    for name in ("get_general_news", "get_economic_calendar", "read_news_file"):
        monkeypatch.setattr(service, name, raises(error))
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
    assert unknown["error_code"] == "research_source_unavailable"
    assert unknown["valid_values"]["source"] == ["auto", "finviz", "mt5"]
    cnbc = feed.news(source="ycnbc")
    assert (cnbc["success"], cnbc["error_code"]) == (False, "research_source_unavailable")
    assert "ycnbc package is not installed" in cnbc["error"]
    assert "pip install" in cnbc["remediation"] and "mtdata-mcp" not in cnbc["remediation"]
    assert cnbc["missing_extra"] == "news-ycnbc"


@pytest.mark.parametrize("first_fails", [True, False])
def test_requests_that_run_at_once_do_not_share_their_failures(feed, monkeypatch, first_fails):
    # The second request asks for headlines while the first one waits for its calendar.
    first_waits, second_has_asked = threading.Event(), threading.Event()

    def headlines(**_):
        first = threading.current_thread().name == "first"
        if not first:
            assert first_waits.wait(5)
        return dict(CHANGED_PAGE) if first == first_fails else {"success": True, "items": [headline("Euro steady")]}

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

    def ask():
        answers[threading.current_thread().name] = feed.news("EURUSD")

    threads = [threading.Thread(name=name, target=ask) for name in ("first", "second")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    failed, healthy = ("first", "second") if first_fails else ("second", "first")
    assert answers[failed]["warnings"] == ["finviz failed general_news."]
    assert "warnings" not in answers[healthy] and titles(answers[healthy], "related_news") == ["Euro steady"]
