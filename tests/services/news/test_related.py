"""Which headlines and releases belong to a symbol."""

from types import SimpleNamespace

import pytest

from tests.services.news._feed import headline, release, titles


def test_a_companys_page_counts_as_a_whole_with_the_rows_that_name_it_first(feed):
    feed.companies["AAPL"] = [
        headline("Netflix initiated, Instacart upgraded: today's top analyst calls", 1),
        headline("Apple shares fall 5%", 90),
        headline("Kestra Financial names Kelly Apple wealth management head", 2),
        headline("iPhone sales slow in China", 60),
    ]
    related = feed.news("AAPL.NAS", detail="full")["related_news"]
    kinds = {row["title"][:7]: row["kind"] for row in related}
    assert kinds == {
        "Netflix": "provider_associated", "Apple s": "direct_symbol", "Kestra ": "provider_associated",
        "iPhone ": "direct_symbol",
    }  # fmt: skip
    scores = {row["title"][:7]: row["relevance_score"] for row in related}
    assert min(scores["Apple s"], scores["iPhone "]) > max(scores["Netflix"], scores["Kestra "]) > 0
    reasons = {row["title"][:7]: row["match_reason"]["basis"] for row in feed.news("AAPL.NAS")["related_news"]}
    assert reasons == {
        "Netflix": "own_provider_page", "Apple s": "company_name", "Kestra ": "own_provider_page", "iPhone ": "brand_name",
    }  # fmt: skip


def test_a_fresh_headline_about_the_company_is_not_pushed_aside_by_many_older_ones(feed):
    old = [headline(f"Why war and tariffs matter for Apple, part {n}", 60 * 24 * 2 + n) for n in range(30)]
    feed.companies["AAPL"] = [*old, headline("Apple files a product update", 5)]
    assert titles(feed.news("AAPL.NAS", limit=1), "related_news") == ["Apple files a product update"]


def test_a_shock_on_the_companys_page_does_not_push_its_own_news_aside(feed):
    feed.companies["AAPL"] = [headline("Stocks plunge as Israel strikes Iran", 1), headline("Apple opens a store", 90)]
    assert titles(feed.news("AAPL.NAS", limit=1), "related_news") == ["Apple opens a store"]


def test_the_name_on_the_finviz_page_counts_if_the_broker_calls_the_share_otherwise(feed):
    feed.broker["AAPL.NAS"].description = "US share CFD 24h"
    feed.companies["AAPL"] = {"success": True, "company": "Apple Inc", "news": [headline("Apple opens a store")]}
    (row,) = feed.news("AAPL.NAS")["related_news"]
    assert (row["match_reason"], row["relevance_score"]) == ({"basis": "company_name"}, 3.0)


def test_the_market_feed_counts_for_a_share_only_if_it_names_the_company(feed):
    feed.general = [
        headline("Frost hits apple growers", 1),
        headline("Apple, Nvidia lead rally", 2),
        headline("What it means for savers now", 3),
        headline("Chip makers unveil new software", 4),
    ]
    assert titles(feed.news("AAPL.NAS"), "related_news") == ["Apple, Nvidia lead rally"]


def test_an_unknown_suffix_does_not_hide_the_ticker_in_other_feeds(feed):
    feed.broker["AAPL.OQ"] = feed.broker["AAPL.NAS"]
    feed.companies["AAPL"] = []
    feed.general = [headline("iPhone sales slow in China", 1), headline("Analyst names MSFT and AAPL", 2)]
    assert titles(feed.news("AAPL.OQ"), "related_news") == ["iPhone sales slow in China", "Analyst names MSFT and AAPL"]


@pytest.mark.parametrize("ticker", ["ON", "IT", "NOW", "ALL", "ARE", "KEY", "SO", "HAS"])
def test_tickers_that_are_words_do_not_match_every_headline(feed, ticker):
    feed.companies[ticker] = []
    feed.general = [headline("All eyes on payrolls: the key data so far has it that rates are now on hold")]
    answer = feed.news(ticker)
    assert answer["relevance_status"] == "no_symbol_specific_news"
    assert "related_news" not in answer


def test_both_sides_of_a_pair_count_and_the_publisher_does_not(feed):
    feed.general = [
        headline("Japanese yen jumps as BoJ's Ueda signals readiness to intervene", 9),
        headline("Fed officials stress patience on interest rates", 8),
        headline("Bakery chain expands", 7, source="Dow Jones Newswires, Tokyo"),
    ]
    related = feed.news("USDJPY", detail="full")["related_news"]
    assert {row["title"][:8]: row["relevance_score"] for row in related} == {"Japanese": 2.0, "Fed offi": 1.0}
    assert "related_news" not in feed.news("EURGBP")


def test_a_story_is_listed_in_one_bucket(feed):
    feed.companies["AAPL"] = [headline("Apple beats estimates", 5)]
    feed.general = [
        headline("Apple beats estimates", 5),
        headline("Israel launches strikes on Iran", 5),
        headline("Toy maker names new boss", 5),
    ]
    answer = feed.news("AAPL.NAS")
    assert titles(answer, "related_news") == ["Apple beats estimates"]
    assert answer["related_news"][0]["kind"] == "direct_symbol"
    assert titles(answer, "impact_news") == ["Israel launches strikes on Iran"]
    assert titles(answer, "general_news") == ["Toy maker names new boss"]


def test_impact_news_holds_shocks_and_no_films(feed):
    feed.general = [
        headline("Star Wars sequel tops holiday box office", 1),
        headline("EV price war squeezes carmakers", 2),
        headline("Actor recovers after heart attack during military drama shoot", 3),
        headline("Moody's strips United States of top credit rating", 30),
        headline("Major bank collapses, regulators step in", 40),
        headline("Russia halts gas flows to Europe", 50),
        headline("Taiwan reports missile launch", 60),
    ]
    answer = feed.news("BTCUSD", detail="full")
    assert titles(answer, "impact_news") == [
        "Moody's strips United States of top credit rating",
        "Major bank collapses, regulators step in",
        "Russia halts gas flows to Europe",
    ]


def test_big_events_lead_the_general_news_for_hours(feed):
    feed.general = [headline(f"Shop number {n} opens", n) for n in range(30)]
    feed.general += [headline("Wall Street suffers biggest one-day drop since 2020", 300), headline("Fed holds rates", 300)]
    feed.general += [headline("Old: Fed holds rates steady", 60 * 24 * 9)]
    shown = titles(feed.news(detail="full"), "general_news")
    assert {"Wall Street suffers biggest one-day drop since 2020", "Fed holds rates"} <= {*shown}
    assert "Old: Fed holds rates steady" not in shown


# Tickers as Finviz sends them.
US_RELEASES = {
    "Non Farm Payrolls": "NFP TCH", "Inflation Rate YoY": "CPI YOY", "Unemployment Rate": "USURTOT",
    "GDP Growth Rate": "GDP CQOQ", "ISM Manufacturing PMI": "NAPMPMI", "Retail Sales": "RSTAMOM", "Fed Decision": "FDTR",
    "Hourly Earnings": "UNITEDSTANONFAR",
}  # fmt: skip


@pytest.mark.parametrize("symbol", ["EURUSD", "USDJPY", "US500", "XAUUSD", "BTCUSD", "AAPL.NAS"])
def test_all_us_releases_count_for_whatever_is_settled_in_dollars(feed, symbol):
    feed.companies["AAPL"] = []
    feed.calendar = [release(event, "2026-12-04T08:30:00", ticker) for event, ticker in US_RELEASES.items()]
    feed.calendar.append(release("Machine Orders", "2026-12-04T08:30:00", "JAPANMACHINEORDERS"))
    feed.calendar.append(release("Factory Orders", "2026-12-04T08:30:00", "GERMANYFACTORYORDERS"))
    events = {row["event"] for row in feed.news(symbol, detail="full")["upcoming_events"]}
    foreign = {"USDJPY": {"Machine Orders (JPY)"}, "EURUSD": {"Factory Orders (EUR)"}}.get(symbol, set())
    assert events == {f"{event} (USD)" for event in US_RELEASES} | foreign


@pytest.mark.parametrize(
    ("symbol", "base", "missing"), [("XAUEUR", "XAU", " Releases for EUR are not covered."), ("ETHBTC", "ETH", "")]
)
def test_us_releases_count_for_gold_and_coins_in_any_currency(feed, symbol, base, missing):
    feed.broker[symbol] = SimpleNamespace(path="Spot", description="", currency_base=base, currency_profit=symbol[3:])
    feed.calendar = [release("Non Farm Payrolls", "2026-12-04T08:30:00", "NFP TCH")]
    answer = feed.news(symbol)
    assert titles(answer, "upcoming_events") == ["Non Farm Payrolls (USD)"]
    assert answer["events_coverage"] == f"US releases from 2026-12-01 to 2026-12-09.{missing}"


def test_us_releases_do_not_count_for_other_currencies(feed):
    feed.calendar = [
        release("Non Farm Payrolls", "2026-12-04T08:30:00", "NFP TCH"),
        release("Factory Orders", "2026-12-04T03:00:00", "GERMANYFACTORYORDERS"),
    ]
    assert [row["event"] for row in feed.news("GER40", detail="full")["upcoming_events"]] == ["Factory Orders (EUR)"]


# Rows as the library passes them on.
FUTURES = [
    {"Ticker": "GC", "Label": "Gold", "Group": "METALS", "Price": 4312.4, "Perf Day": 0.004, "Perf Week": -0.0123},
    {"Ticker": "SI", "Label": "Silver", "Group": "METALS", "Price": 61.2, "Perf Day": 0.011, "Perf Week": None},
    {"Ticker": "NQ", "Label": "Nasdaq 100", "Group": "INDICES", "Price": 25100.25, "Perf Day": 0.003, "Perf Week": 0.01},
    {"Ticker": "DX", "Label": "USD", "Group": "CURRENCIES", "Price": 98.4, "Perf Day": 0.002, "Perf Week": 0.0},
    {"Ticker": "ZL", "Label": "Soybean oil", "Group": "GRAINS", "Price": 51.3, "Perf Day": 0.001, "Perf Week": 0.0},
]


@pytest.mark.parametrize(
    ("symbol", "title", "summary"),
    [
        ("XAUUSD", "Gold market snapshot", "Price: 4312.4, Perf Day: 0.4%, Perf Week: -1.23%"),
        ("XAGUSD", "Silver market snapshot", "Price: 61.2, Perf Day: 1.1%"),
        ("NAS100", "Nasdaq 100 market snapshot", "Price: 25100.25, Perf Day: 0.3%, Perf Week: 1%"),
        ("USDX", "USD market snapshot", "Price: 98.4, Perf Day: 0.2%, Perf Week: 0%"),
        ("EURUSD", "EUR/USD market snapshot", "Price: 1.1717, Perf Day: 0.29%, Perf Week: -0.39%"),
        ("BTCUSD", "Bitcoin market snapshot", "Price: 73711.3, Perf Day: -1.27%, Perf Week: -2.67%"),
        ("USOIL", None, None),
    ],
)
def test_full_detail_has_the_instruments_own_market_row(feed, symbol, title, summary):
    feed.tables = {
        "futures": FUTURES,
        "forex": [
            {"Ticker": "BTCUSD", "Pair": "BTC/USD", "Price": 73711.3},
            {"Ticker": "EURGBP", "Pair": "EUR/GBP", "Price": 0.88},
            {"Ticker": "EURUSD", "Pair": "EUR/USD", "Price": 1.1717, "Perf Day": 0.0029, "Perf Week": -0.0039},
        ],
        "crypto": [
            {"Ticker": "BCHUSD", "Name": "Bitcoin Cash", "Price": 500.0, "Perf Day": 0.01, "Perf Week": 0.02},
            {"Ticker": "BTCUSD", "Name": "Bitcoin", "Price": 73711.3, "Perf Day": -0.0127, "Perf Week": -0.0267},
        ],
    }
    rows = feed.news(symbol, detail="full")["market_context"]
    assert [(row["title"], row["summary"]) for row in rows] == ([(title, summary)] if title else [])
    if symbol == "EURUSD":
        assert rows[0]["published_at"] and rows[0]["metadata"]["snapshot_time_inferred"] is True
        assert rows[0]["metadata"]["perf_day_pct"] == 0.29
        assert rows[0]["metadata"]["units"]["perf_week_pct"] == "percent (1.0 = 1%)"
