"""What the words of a headline say: whether it is about an instrument, and how much it matters.

These are word lists, not a model. tests/services/news/test_headline_words.py measures them on labelled headlines.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Iterable, List, Tuple

from .news_markets import (
    COINS,
    COMMODITIES,
    CURRENCIES,
    INDICES,
    InstrumentContext,
)

_PLAIN_QUOTES = str.maketrans("‘’“”", "''\"\"")
# Phrases with a word of the lists that are about something else.
_OTHER_MEANINGS = re.compile(
    r"\b(?:"
    r"(?:dollar|euro) (?:general|tree|stores?|value|terms|hedges?|stablecoins?|20\d\d)|\w+illion-dollar"
    r"|\d[\d,.]*[- ]pounds?|pounds? (?:of|the)|fed up"
    r"|(?:olive|palm|soybean|cooking|vegetable|fish|snake|motor|essential) oils?|oil (?:paint\w*|changes?)"
    r"|gold(?:en)? (?:medal\w*|rush|cards?|standard|cup|coast)|silver (?:medal\w*|lining|screen|spoon|lake)"
    r"|dow (?:inc|chemical)|(?:price|bidding|turf|culture|talent|streaming|star) wars?|tug of war|civil war(?:-era)?"
    r"|war (?:chest|room|of words)"
    r"|(?:heart|panic|shark) attacks?|(?:car|plane|train|bus) crash\w*|crash (?:course|test|diet)s?"
    r"|(?:on|to) (?:the )?nasdaq|nasdaq(?=-listed|:)|(?:bitcoin|crypto) treasury|by default"
    # GBP/USD is news about the pound, not about the dollar.
    r"|usd(?=/)|(?<=/)usd"
    r")\b|(?:(?<=canadian)|(?<=australian)|(?<=zealand)|(?<=singapore)|(?<=hong kong)) dollars?",
    re.IGNORECASE,
)


def plain_title(title: str) -> str:
    """Write a headline as the word lists do: straight quotes, US for U.S., and no phrases such as "price war"."""
    text = title.translate(_PLAIN_QUOTES).replace("U.S.", "US").replace("U.K.", "UK")
    return _OTHER_MEANINGS.sub(" ", text)


@lru_cache(maxsize=256)
def _pattern(terms: Tuple[str, ...]) -> re.Pattern[str]:
    """Match whole terms, also in the plural and with 's. Words with a capital letter match only like that or all in
    capitals, so "Fed" matches FED, but not "fed"."""

    def spelled(word: str) -> str:
        text = re.escape(word)
        return f"(?i:{text})" if word.islower() else f"(?:{text}|{text.upper()})"

    # "rate cut" is also found in "rate-cut bets".
    alternatives = (r"[\s-]+".join(map(spelled, term.split())) for term in sorted(set(terms), key=len, reverse=True))
    return re.compile(rf"(?<![\w&])(?:{'|'.join(alternatives)})(?i:'s|s|es)?(?![\w&])")


def _found(terms: Iterable[str], text: str) -> List[str]:
    terms = tuple(filter(None, terms))  # nothing would match everywhere
    return list(dict.fromkeys(match[0] for match in _pattern(terms).finditer(text))) if terms else []


# Data, rates and bonds that move many markets. Without a country in the headline they are American.
_MAIN_DATA = (
    "inflation", "CPI", "PPI", "consumer price", "producer price", "unemployment", "jobs report", "jobs data", "GDP",
    "recession", "rate cut", "rate hike", "rate decision",
)  # fmt: skip
_DATA = (
    *_MAIN_DATA, "consumer confidence", "consumer sentiment", "job openings", "retail sales", "home sales",
    "housing starts", "durable goods", "factory orders", "trade deficit", "PMI", "ISM", "bond yield", "10-year yield",
)  # fmt: skip
_US_DATA = (
    "Treasury", "Treasuries", "US yield", "payroll", "nonfarm", "NFP", "ADP", "jobless claims", "JOLTS", "PCE",
    "Beige Book", "US economy",
)  # fmt: skip
_BONDS = ("yield", "bond market", "gilt", "bund", "interest rate", "global economy")
_BANKS = ("central bank", "central banker", *(word for words in CURRENCIES.values() for word in words.bank))
_OTHER_PLACES = (
    "Europe", "European", "EU", "NATO", "Russia", "Russian", "Moscow", "Kremlin", "Putin", "Ukraine", "Iran", "Iranian",
    "Tehran", "Israel", "Israeli", "Gaza", "Lebanon", "Middle East", "Hormuz", "Red Sea", "Saudi", "Taiwan", "Korea",
    "Korean", "India", "Indian", "Pakistan", "Turkey", "Turkish", "Venezuela", "Brazil", "Argentina", "border",
)  # fmt: skip
_STOCKS = ("Wall Street", "stock futures", "stock market", "stocks", "Hang Seng")
_FOREIGN = (*_OTHER_PLACES, *(w for code, words in CURRENCIES.items() if code != "USD" for part in words for w in part))
_PLACES = (*_OTHER_PLACES, *(word for words in CURRENCIES.values() for word in words.places))
_ECONOMY = (*_DATA, *_US_DATA, *_BONDS, *_BANKS)
_MARKETS = (
    *_STOCKS, *COINS["BTC"], *(word for words in CURRENCIES.values() for word in words.money),
    *(name for asset in (INDICES | COMMODITIES).values() for name in asset.names),
)  # fmt: skip


def us_data_words(text: str) -> List[str]:
    """Find words about the US economy in a plain headline."""
    return _found(_US_DATA, text) or ([] if _found(_FOREIGN, text) else _found(_DATA, text))


def related_words(title: str, context: InstrumentContext) -> Tuple[List[str], List[str]]:
    """Find the words that name the instrument itself, and those that name its market."""
    text = plain_title(title)
    market = _found(context.market_names, text) + (us_data_words(text) if context.follows_us_economy else [])
    return _found(context.names, text), list(dict.fromkeys(market))


# What happens in politics matters with any country.
_POLITICS = re.compile(
    r"\b(?:wars?|invasion|invad\w+|missiles?|air ?strikes?|launch\w* strikes|attacks?|troops|military"
    r"|strikes on|strikes(?= (?:Iran|Israel|Russia|Ukrain|Leban|Gaza))"
    r"|cease-?fire|truce|peace (?:deal|talks|plan)|sanctions?|embargo|blockade|coup|martial law|impeach\w*"
    r"|tariffs?|trade (?:deal|war|truce|talks)|export (?:ban|curb|control)s?"
    r"|(?:halt|suspend|ban)\w*\b.{0,20}\b(?:gas|oil|grain|exports?|imports?)"
    r"|(?:credit|sovereign|top|AAA) rating|(?:moody's|fitch)\b.{0,20}\bdowngrad\w+|default\w*"
    r"|debt (?:ceiling|limit|crisis))\b",
    re.IGNORECASE,
)
# What central banks do.
_DECISIONS = re.compile(
    r"\b(?:emergency|surpris\w+|interven\w+"
    r"|(?:rais(?:es?|ed|ing)|cut(?:s|ting)?|hik(?:es?|ed|ing)|lift(?:s|ed|ing)?|lower(?:s|ed|ing)|slash(?:es|ed|ing)?"
    r"|holds?|holding|held|keeps?|keeping|kept|leaves?|left)\b.{0,30}\brates?)\b",
    re.IGNORECASE,
)
# A large move matters for a market or a main figure: "American Airlines shares plunge" is news about one company, and
# "Margin costs to tumble on Fed bets" about none.
_LARGE_MOVES = re.compile(
    r"\b(?:crash\w*|plung\w+|plummet\w*|tumbl\w+|slump\w*|sell-?off|rout|meltdown|turmoil|panic|crisis|soar\w*|surg\w+"
    r"|spik\w+|contagion|circuit breakers?|(?:highest|lowest|weakest|strongest) since"
    r"|(?:worst|biggest|largest|steepest)\b.{0,20}\b(?:day|week|drop|fall|loss|decline|jump|gain|rally|rise)"
    r"|(?:cut|slash|rais|hik|boost)\w*\b.{0,20}\b(?:output|production))\b",
    re.IGNORECASE,
)
_SYSTEMIC = re.compile(
    r"\b(?:(?:bank|lender|brokerage|insurer|hedge fund|exchange)s?\b.{0,12}\b(?:collapses?|failures?|run)"
    r"|trading halted|(?:US|federal) government\b.{0,10}\bshut\w* ?down\w*|government shutdown)\b",
    re.IGNORECASE,
)
SHOCK, ECONOMY, MARKET, ORDINARY = 3, 2, 1, 0


def headline_importance(title: str) -> int:
    """Rate a headline: 3 for a shock that can move many markets, 2 for the economy, 1 for a market, 0 for the rest."""
    text = plain_title(title)
    if _SYSTEMIC.search(text):
        return SHOCK
    # A shock takes two hints: what happened, and which market, economy or country it happened to.
    for happened, places in (
        (_POLITICS, _ECONOMY + _MARKETS + _PLACES),
        (_DECISIONS, _ECONOMY + _MARKETS),
        (_LARGE_MOVES, _MAIN_DATA + _US_DATA + _BONDS + _MARKETS),
    ):
        rest = happened.sub(" ", text)
        if rest != text and _found(places, rest):
            return SHOCK
    if _found(_ECONOMY, text) or _POLITICS.search(text) and _found(("tariff",), text):
        return ECONOMY
    return MARKET if _found(_MARKETS, text) else ORDINARY
