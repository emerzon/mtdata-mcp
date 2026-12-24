"""How well the word lists tell which market a headline is about, and how much it matters."""

from itertools import product

import pytest

from mtdata.services.news_markets import describe_instrument
from mtdata.services.news_words import (
    ECONOMY,
    MARKET,
    ORDINARY,
    SHOCK,
    headline_importance,
    related_words,
)
from tests.services.news._labelled import (
    ACCEPTED,
    BIG,
    BROKER_SYMBOLS_OF,
    LATER_SYMBOLS_OF,
    MARKETS_OF,
    SMALL,
    SYMBOLS_OF,
)


def related(symbol, title):
    return any(related_words(title, describe_instrument(symbol)))


def shares(pairs):
    """Of (found, wanted) pairs: how many of the found ones are wrong, and how many of the wanted ones are lost."""
    found = [wanted for hit, wanted in pairs if hit]
    wanted = [hit for hit, wanted in pairs if wanted]
    return 1 - sum(found) / len(found), 1 - sum(wanted) / len(wanted)


FIRST_SET = [
    (related(symbol, title), bool({*accepted.split()} & {*markets.split()}))
    for symbol, accepted in ACCEPTED.items()
    for title, markets in MARKETS_OF
]
_TWENTY = (
    "EURUSD GBPUSD USDJPY AUDUSD NZDUSD USDCAD USDCHF USDCNH USDSEK US500 NAS100 US30 GER40 XAUUSD XAGUSD USOIL NATGAS "
    "BTCUSD ETHUSD LTCUSD"
)
SECOND_SET, THIRD_SET, BROKER_SET = (
    [(related(symbol, title), symbol in symbols.split()) for symbol in of.split() for title, symbols in labelled]
    for of, labelled in (
        ("US500 US30 NAS100 GER40 EURUSD GBPUSD USDJPY USDSEK USDCNH XAUUSD USOIL BTCUSD LTCUSD", SYMBOLS_OF),
        (_TWENTY, LATER_SYMBOLS_OF),
        (_TWENTY, BROKER_SYMBOLS_OF),
    )
)


@pytest.mark.parametrize(
    ("labelled", "most_wrong"), [(FIRST_SET, 0.25), (SECOND_SET, 0.25), (THIRD_SET, 0.05), (BROKER_SET, 0.07)]
)
def test_few_related_headlines_are_lost(labelled, most_wrong):
    # The labels of the first two sets are strict: a Fed headline counts as unrelated to USDSEK. With the rules before, 41
    # of 63 were lost in the second set.
    wrong, lost = shares(labelled)
    assert lost <= 0.05
    assert wrong <= most_wrong


@pytest.mark.parametrize(
    ("symbol", "title"),
    [
        ("GER40", "German factory orders slump in October"),
        ("UK100", "British economy shrinks in third quarter"),
        ("JP225", "Japanese exports fall for a third month"),
        ("EURUSD", "European Central Bank raises rates to 2.25%"),
        ("USDJPY", "Japanese government intervenes in currency market"),
        ("NAS100", "Tech Stocks Tumble as AI Fears Spread"),
        ("US500", "Hot PCE report makes January rate hike likely"),
        ("EURUSD", "U.S. inflation cools to 2.4%"),
        ("XAUUSD", "FED CUTS RATES"),
        ("ETHUSDT", "ETH jumps after ETF rumor"),
        ("SOLUSDT", "SOL rallies on network activity"),
        ("BTCUSD", "Crypto market cap climbs as digital asset momentum returns"),
        ("USDX", "Dollar softens before payrolls"),
        ("EURUSD", "US job openings fall to four-year low"),
        ("US500", "US consumer confidence slumps in December"),
        ("XAUUSD", "US producer prices rise more than expected"),
        ("NAS100", "Magnificent Seven lose $1 trillion"),
        ("GER40", "Euro-area PMI slips below 50"),
        ("GBPUSD", "Gilts rally after budget"),
        ("USOIL", "Brent slips as Iraq restores exports"),
        # Headlines of brokers write the symbol.
        ("EURUSD.pro", "EURUSD: technical outlook"),
        ("XAUUSDm", "XAUUSD hits 4,500"),
        ("GOLD", "XAUUSD hits 4,500"),
        ("BTCUSD", "BTCUSD breaks 100,000"),
        ("US500.cash", "SPX500 slides below support"),
        ("NAS100", "USTEC, US30: levels to watch"),
        ("USOIL", "USOIL drops below 60"),
    ],
)
def test_other_forms_of_a_name_count(symbol, title):
    assert related(symbol, title)


@pytest.mark.parametrize(
    ("symbol", "title"),
    [
        # Inside other words.
        ("US500", "Mortgage charges and estimates: what yields for savers"),
        ("AUDUSD", "Fraud case against ex-banker dismissed"),
        ("ETHUSD", "Whether to buy or rent"),
        ("ETHUSDT", "Pete Hegseth's broker attempted to make defense investments"),
        ("SOLUSDT", "EUR/USD Price Forecast: Consolidates above one-week low"),
        ("US500", "Savers debate 500 basis points of fees"),
        # Another meaning.
        ("EURUSD", "Fed Up With Fees? Try These Accounts"),
        ("EURUSD", "Dollar General lifts forecast"),
        ("USOIL", "Olive oil prices tumble"),
        ("GBPUSD", "The 300-pound pumpkin that won"),
        ("XAGUSD", "Silver Lake to buy software maker"),
        ("US30", "Dow Chemical plant fire contained"),
        ("NAS100", "Biotech firm to list on Nasdaq"),
        ("EURUSD", "Canadian dollar slips as crude falls"),
        # Other symbols.
        ("EURUSD", "GBPUSD: technical outlook"),
        ("US500", "US30, GER40: levels to watch"),
        # Data of another country.
        ("US500", "UK inflation cools to 3.1%"),
        ("EURUSD", "Mexico inflation soars"),
        ("BTCUSD", "US Dollar Index trades firm above 100"),
        ("NAS100", "AI leaders rally after upbeat semiconductor outlook"),
        # The dollar index is no index of shares.
        ("USDX", "Wall Street ends mixed as retailers slip"),
    ],
)
def test_words_that_mean_something_else_do_not(symbol, title):
    assert not related(symbol, title)


def test_the_own_name_is_told_from_the_market():
    euro = describe_instrument("EURUSD")
    assert related_words("Euro slips as Fed holds rates", euro) == (["Euro"], ["Fed"])
    assert related_words("Fed holds rates", euro) == ([], ["Fed"])


def test_events_that_move_many_markets_rank_above_all_others():
    assert all(headline_importance(big) > headline_importance(small) for big, small in product(BIG, SMALL))
    assert {headline_importance(title) for title in BIG} == {SHOCK}


@pytest.mark.parametrize(
    ("title", "importance"),
    [
        ("Fed officials split on next move", ECONOMY),
        ("US CPI rises 0.3% in November", ECONOMY),
        ("New tariffs hit all imports", ECONOMY),
        ("Gold steadies near record", MARKET),
        ("Dow, S&P 500 and Nasdaq rise in final hour", MARKET),
        ("American Airlines shares plunge after outage", ORDINARY),
        ("Bank of America downgrades Intel", ORDINARY),
        ("US aims to revive Civil War-era court", ORDINARY),
        ("Software maker warns of attacks", ORDINARY),
        ("Moody's downgrades France", SHOCK),
        ("OPEC slashes output", SHOCK),
        ("Oil steady with vessel attacks and Hormuz flows in focus", SHOCK),
        ("Mexico inflation soars to two-year high", SHOCK),
        # A large move of something else, however near to the economy.
        ("Margin costs to tumble on Fed-rate bets in US clearing revamp", ECONOMY),
        ("US new-home sales slump to slowest pace in four years", ECONOMY),
    ],
)
def test_a_shock_takes_two_hints(title, importance):
    assert headline_importance(title) == importance
