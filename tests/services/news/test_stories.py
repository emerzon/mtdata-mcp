"""One story from several publishers is one row, and two stories stay two."""

from datetime import datetime, timedelta, timezone

import pytest

from mtdata.services import unified_news as service
from tests.services.news._feed import ago, headline, mt5_headline, titles

# Written and labelled by three people. In the first pairs both titles tell the same event.
SAME = [
    ("ECB cuts rates by 25 basis points as inflation eases",
     "ECB cuts rates by 25 basis points as inflation eases - Reuters"),
    ("Nvidia Shares Hit Record High After Earnings Beat", "Nvidia shares hit record high after earnings beat"),
    ("Fed holds rates steady as expected", "Fed holds rates steady as expected, signals patience"),
    ("Nvidia to invest $5 billion in Intel", "Nvidia to invest $5 billion in Intel, shares jump"),
    ("Bank of England cuts rates to 3.75%", "Bank of England cuts rates to 3.75% in close vote - BBC"),
    ("US and China extend trade truce", "U.S. and China extend trade truce by six months"),
    ("Stocks rally after Fed decision on rates", "Stocks rally after the Fed decision on rates"),
    ("Oil prices jump after tanker attack", "UPDATE 3-Oil prices jump after tanker attack in Hormuz"),
    ("Tesla deliveries miss estimates", "Tesla deliveries miss estimates for third quarter"),
    ("Gold tops $4,500 for first time", "Gold Tops $4,500 for First Time as Dollar Slides"),
    ("Dow closes above 50,000", "Dow closes above 50,000 for the first time ever"),
    ("Japan's Nikkei ends at record", "Japan's Nikkei ends at record on tech gains"),
    ("UK inflation slows to 2.9% in November", "UK Inflation Slows to 2.9% in November, Boosting Rate-Cut Bets"),
    ("Dow tumbles 800 points as tariffs spook investors",
     "WRAPUP 3-Dow tumbles 800 points as tariffs spook investors, oil slides"),
    ("Treasury's bond-buyback plans lift stocks", "Treasury\u2019s bond-buyback plans lift stocks - MarketWatch"),
    ("UPDATE 1-Fed cuts rates by a quarter point", "UPDATE 2-Fed cuts rates by a quarter point - Reuters"),
]  # fmt: skip
DIFFERENT = [
    ("Fed raises rates by 25 basis points", "Fed cuts rates by 25 basis points"),
    ("Euro rises to three-week high against dollar", "Euro falls to three-week low against dollar"),
    ("Nvidia earnings beat estimates, shares rise", "Broadcom earnings beat estimates, shares rise"),
    ("US jobless claims rise to 230,000", "US jobless claims fall to 210,000"),
    ("Senate passes bill to avert government shutdown", "Senate rejects bill to avert government shutdown"),
    ("Judge blocks merger of grocery chains", "Judge allows merger of grocery chains"),
    ("UK economy grows in third quarter", "UK economy shrinks in third quarter"),
    ("Apple supplier wins order for new iPhone", "Apple supplier loses order for new iPhone"),
    ("Goldman raises S&P 500 target to 7,500", "Goldman raises S&P 500 target to 8,000"),
    ("US CPI rises 0.3% in November", "US PPI rises 0.3% in November"),
    ("EUR/USD Price Analysis: Bulls eye 1.2000", "GBP/USD Price Analysis: Bears eye 1.3000"),
    ("ECB official backs further rate cuts", "ECB official opposes further rate cuts"),
    ("Trump says he will fire the Fed chair", "Trump says he will not fire the Fed chair"),
    ("Greece will pay its debt in full", "Greece won't pay its debt in full"),
    ("Apple to buy Disney for $200 billion", "Apple to buy Disney for $200 billion? Not so fast"),
    ("Powell will resign as Fed chair in May", "White House denies Powell will resign as Fed chair in May"),
    # The same words in another order, and words inside that turn the headline around.
    ("Stocks fall as yields rise", "Stocks rise as yields fall"),
    ("Trump signs tariff order on steel", "Trump refuses to sign tariff order on steel"),
    ("Apple to buy startup Mistral", "Apple drops plan to buy startup Mistral"),
    ("Bank of Japan to raise rates in January", "Bank of Japan delays plan to raise rates in January"),
    ("EU to ban Russian gas imports", "EU rejects call to ban Russian gas imports"),
    ("Fed to cut rates in March", "Fed unlikely to cut rates in March"),
    ("OPEC agrees output cut", "OPEC fails to agree output cut"),
    ("Boeing to restart 737 production", "Boeing cancels plan to restart 737 production"),
    ("Senate to vote on budget bill", "Senate postpones vote on budget bill"),
    ("Nvidia to resume chip sales to China", "Nvidia halts plan to resume chip sales to China"),
    ("US to join climate pact", "US rules out plan to join climate pact"),
    ("Court upholds global tariffs", "Court stops short of ruling on global tariffs"),
    ("Tesla to recall 200,000 cars", "Tesla avoids order to recall 200,000 cars"),
    ("Greece to default on debt", "Greece dismisses talk it will default on debt"),
    ("UK to cut VAT on energy", "UK abandons plan to cut VAT on energy"),
    ("Deutsche Bank to merge with Commerzbank", "Deutsche Bank denies it will merge with Commerzbank"),
    ("Oil rises 2% on supply fears", "Oil falls 2% on demand fears"),
    ("Pfizer drug works in late-stage trial", "Pfizer drug misses goal in late-stage trial"),
    ("India to buy more Russian oil", "India to stop buying more Russian oil"),
    ("US payrolls rise by 150,000", "US payrolls rise by 50,000"),
    ("Gold hits record high", "Gold slips from record high"),
]  # fmt: skip


def merged(first, second, minutes=30):
    items = [service.NewsItem(title, "p", "s", published_at=ago(n * minutes)) for n, title in enumerate((first, second))]
    return len(service._merge_stories(items)) == 1


@pytest.mark.parametrize("pair", SAME)
def test_a_title_that_only_adds_words_is_the_same_story(pair):
    assert merged(*pair) and merged(*pair[::-1])


@pytest.mark.parametrize("pair", DIFFERENT)
def test_stories_that_say_something_else_are_not_merged(pair):
    assert not merged(*pair) and not merged(*pair[::-1])


def test_a_word_inside_a_title_costs_a_second_row():
    # That is the price for telling "Apple to buy Mistral" from "Apple drops plan to buy Mistral".
    assert not merged("Gold hits record high above $4,500", "Gold prices hit record high above $4,500")


def test_one_story_takes_one_row_with_the_first_report_and_names_the_others(feed):
    title = "ECB cuts rates by 25 basis points as inflation eases"
    feed.general = [
        headline(title, 5, source="marketwatch.com"),
        headline(f"{title} - Reuters", 24, source="finance.yahoo.com"),
        headline(f"UPDATE 2-{title}", 41, source="reuters.com"),
        headline(title, 58, source="bloomberg.com"),
        headline("Euro slips after decision", 3),
    ]
    feed.mt5 = [mt5_headline(title, 50)]
    for symbol, bucket in ((None, "general_news"), ("EURUSD", "related_news"), ("BTCUSD", "impact_news")):
        answer = feed.news(symbol)
        (row,) = [row for key in answer["row_keys"] for row in answer[key] if "ECB" in row["title"]]
        assert row in answer[bucket]
        assert (row["title"], row["source"], row["relative_time"]) == (title, "bloomberg.com", "58 minutes ago")
        assert row["merged_titles"] == [f"{title} - Reuters", f"UPDATE 2-{title}"]
    full = feed.news(detail="full")["general_news"][-1]["metadata"]
    assert len(full["alternate_urls"]) == 3
    assert {"provider": "mt5", "source": "Dow Jones"} in full["also_reported_by"]


def test_the_title_that_tells_of_a_shock_is_shown(feed):
    feed.general = [headline("Stocks fall sharply today", 40), headline("Stocks fall sharply today as missiles hit Iran", 20)]
    (row,) = feed.news("BTCUSD")["impact_news"]
    assert row["title"].endswith("missiles hit Iran") and row["merged_titles"] == ["Stocks fall sharply today"]


def test_the_same_address_is_the_same_story():
    link = "https://example.test/live"
    items = [service.NewsItem(title, "p", "s", url=link, published_at=ago(n)) for n, title in enumerate("AB")]
    (story,) = service._merge_stories(items)
    assert (story.title, story.metadata["merged_titles"]) == ("B", ["A"])


def test_bulletins_with_a_short_title_are_separate_unless_minutes_apart():
    start = datetime(2026, 8, 5, 15, tzinfo=timezone.utc)
    rows = [service.NewsItem("Market update", "mt5", "wire", published_at=start + timedelta(minutes=n)) for n in (0, 5, 60)]
    days = ("2026-08-01", "2026-08-02")
    rows += [service.NewsItem("Market update", "finviz", "wire", publication_date=day) for day in days]
    assert service._merge_stories(rows) == [rows[0], *rows[2:]]


def test_a_recurring_headline_is_news_again_the_next_day():
    title = "Fed officials signal patience on rates"
    assert merged(title, title, minutes=60 * 23)
    assert not merged(title, title, minutes=60 * 25)


def test_a_row_with_only_a_date_is_the_same_story_as_one_of_that_day(feed):
    # Finviz lists yesterday's market headlines without a time, and the company's page with one.
    feed.general = [headline("Apple shares fall 5% on weak sales", date="Dec-01")]
    feed.companies["AAPL"] = [headline("Apple shares fall 5% on weak sales", 60 * 20)]
    (row,) = feed.news("AAPL.NAS")["related_news"]
    assert (row["kind"], row["published_at"]) == ("direct_symbol", "2026-12-01T19:00:00Z")


def test_headlines_in_other_scripts_are_not_all_the_same():
    others = ("ЕЦБ снизил ставку", "Нефть дорожает", "欧元上涨", "美元下跌")
    items = [service.NewsItem(title, "mt5", "wire", published_at=ago(1)) for title in others]
    assert len(service._merge_stories(items)) == 4


def test_the_headlines_of_two_months_are_merged_in_a_moment():
    words = "euro yen gold oil stocks bonds banks rates jobs trade china japan france".split()
    reports = (f"{words[n % 13]} {words[n % 7]} report {n} says {words[n % 11]} moves" for n in range(16000))
    items = [service.NewsItem(title, "mt5", "wire", published_at=ago(n * 5)) for n, title in enumerate(reports)]
    begin = datetime.now()
    assert len(service._merge_stories(items)) == 16000
    assert (datetime.now() - begin).total_seconds() < 8  # 1 s; a look at the stories of all days took 20 s
