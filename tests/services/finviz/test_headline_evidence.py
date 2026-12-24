"""Which headlines of a company's page name the company. Many tickers are ordinary words."""

import pytest

from mtdata.core.news import news as news_tool
from tests.services.finviz._site import company_page


@pytest.fixture
def basis(site):
    def run(ticker, company, title):
        site.pages["/quote.ashx"] = company_page(name=company, news=[("Dec-16-26 08:01AM", title, "Reuters")])
        (row,) = news_tool.__wrapped__(symbol=ticker, view="ticker", source="finviz")["items"]
        assert (row["kind"] == "direct_symbol") is row["relevance_basis"].startswith("headline_")
        return row["relevance_basis"]

    return run


@pytest.mark.parametrize(
    ("ticker", "company", "title"),
    [
        ("NOW", "ServiceNow Inc", "3 Stocks to Buy Now"),
        ("NOW", "ServiceNow Inc", "BUY THESE STOCKS NOW"),
        ("IT", "Gartner Inc", "Why It Pays to Own Bonds"),
        ("IT", "Gartner Inc", "IT Spending Set to Grow in 2027"),
        ("ALL", "Allstate Corp (The)", "All Eyes on the Fed"),
        ("ON", "ON Semiconductor Corp", "Tariffs Weigh on Chip Makers"),
        ("OPEN", "Opendoor Technologies Inc", "Stocks open higher"),
        ("OPEN", "Opendoor Technologies Inc", "STOCKS OPEN HIGHER"),
        ("AAPL", "Apple Inc", "Alphabet cloud margins expand"),
        ("CAT", "Caterpillar Inc", "$CATX jumps after trial data"),
        ("TGT", "Target Corp", "Three stocks that hit their target"),
    ],
)
def test_an_ordinary_word_is_no_evidence(basis, ticker, company, title):
    assert basis(ticker, company, title) == "finviz_ticker_page_association_unverified"


@pytest.mark.parametrize(
    ("ticker", "company", "title", "expected"),
    [
        ("NOW", "ServiceNow Inc", "ServiceNow raises guidance", "headline_company_name"),
        ("NOW", "ServiceNow, Inc.", "Why ServiceNow&#39;s shares fell", "headline_company_name"),
        ("AAPL", "Apple Inc", "APPLE SHARES FALL", "headline_company_name"),
        ("NVDA", "NVIDIA Corp", "Nvidia buybacks set a record", "headline_company_name"),
        ("GME", "Gamestop Corp", "Why GameStop jumped", "headline_company_name"),
        ("EBAY", "eBay Inc", "EBAY TO CUT JOBS", "headline_company_name"),
        ("ALL", "Allstate Corp (The)", "Allstate Declares Dividend", "headline_company_name"),
        ("NOW", "ServiceNow Inc", "Is $NOW a buy?", "headline_symbol_token"),
        ("NOW", "ServiceNow Inc", "Software names to watch (NYSE: NOW)", "headline_symbol_token"),
        ("IT", "Gartner Inc", "UPGRADES OF THE DAY (IT)", "headline_symbol_token"),
        ("AAPL", "Apple Inc", "AAPL launches new chips", "headline_symbol_token"),
        ("BRK.B", "Berkshire Hathaway Inc", "Is BRK.B undervalued?", "headline_symbol_token"),
    ],
)
def test_the_name_or_a_marked_ticker_is(basis, ticker, company, title, expected):
    assert basis(ticker, company, title) == expected
