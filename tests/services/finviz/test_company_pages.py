"""The page of a company on a stand-in site, read by finvizfinance itself."""

import pytest

from mtdata.core.equity_profile import equity_profile
from mtdata.core.news import news
from mtdata.services.finviz import (
    get_stock_description,
    get_stock_fundamentals,
    get_stock_insider_trades,
    get_stock_news,
    get_stock_peers,
    get_stock_ratings,
)
from tests.services.finviz._site import company_page


def test_the_metrics_of_all_tables_come_with_the_classification(site):
    site.pages["/quote.ashx"] = company_page([("P/E", "38.16"), ("Volatility", "1.91% 1.92%"), ("PEG", "-"), ("Trades", "\n")])
    result = get_stock_fundamentals("aapl.nas")
    assert site.requests[0].params == {"t": "AAPL"}
    assert result.pop("data_fetched_at").endswith("Z")
    assert result == {
        "success": True,
        "symbol": "AAPL",
        "fundamentals": {
            "Company": "Apple Inc",
            "Sector": "Technology",
            "Industry": "Consumer Electronics",
            "Country": "USA",
            "Exchange": "NASD",
            "P/E": "38.16",
            "Volatility W": "1.91%",
            "Volatility M": "1.92%",
            "PEG": None,
            "Trades": None,
        },
    }


def test_the_other_parts_of_the_page(site):
    site.pages["/quote.ashx"] = company_page(
        news=[("Dec-16-26 08:01AM", "Apple &amp; others rise", "Reuters"), ("06:45AM", "Older", "CNBC")],
        trades=[("Khan Sabih", "COO", "Nov 27 '26", "Sale", "356.26", "55,000", "19,594,300")],
        ratings=[("2026-10-20", "Downgrade", "Loop Capital", "Buy → Hold", "$330")],
    )
    assert get_stock_description("AAPL")["description"].startswith("Apple, Inc. engages")
    # Finviz lists the company itself among its peers.
    assert get_stock_peers("AAPL")["peers"] == ["MSFT", "SONY"]

    news = get_stock_news("AAPL", limit=1, page=2)
    assert news["total"] == 2 and news["pages"] == 2
    assert news["news"][0]["Title"] == "Older"
    assert str(news["news"][0]["Date"]) == "2026-12-16 06:45:00"
    assert news["news"][0]["Source"] == "CNBC"

    (trade,) = get_stock_insider_trades("AAPL")["insider_trades"]
    assert trade["Date"] == "2026-11-27"
    assert (trade["Relationship"], trade["Cost"], trade["#Shares"], trade["Value ($)"]) == ("COO", 356.26, 55000, 19594300)
    assert trade["SEC Form 4 Link"] == "http://www.sec.gov/0"

    (rating,) = get_stock_ratings("AAPL")["ratings"]
    assert (rating["Status"], rating["Outer"], rating["Rating"], rating["Price"]) == (
        "Downgrade", "Loop Capital", "Buy → Hold", "$330",
    )  # fmt: skip


both_tools = pytest.mark.parametrize(
    "tool, arguments", [(equity_profile, {}), (news, {"view": "ticker", "source": "finviz"})]
)


@pytest.mark.parametrize("symbol", ["TSCO.L", "ba.l", "RR.L", "MC.PA", "SAN.PA", "SAP.DE", "SHOP.TO", "7203_T.L-24"])
@both_tools
def test_a_share_listed_abroad_is_not_answered_with_a_us_company(site, tool, arguments, symbol):
    result = tool.__wrapped__(symbol=symbol, **arguments)
    assert result["success"] is False
    assert result["error_code"] == "finviz_unsupported_symbol"
    assert "is listed outside the US" in result["error"] and "US listings only" in result["error"]
    assert result["remediation"].startswith("If the company also has a US listing, pass that ticker")
    assert site.requests == []


@pytest.mark.parametrize("symbol", ["BTCUSD", "EURUSD", "BTC/USD", "NASDAQ:AAPL"])
@both_tools
def test_a_symbol_that_is_no_share_is_refused_before_a_request(site, tool, arguments, symbol):
    result = tool.__wrapped__(symbol=symbol, **arguments)
    assert result["error"] == f"{symbol} is not a US share, and Finviz has company pages for US shares only."
    assert (result["error_code"], result["details"]) == ("finviz_unsupported_symbol", {"symbol": symbol})
    assert result["operation"] == tool.__name__
    assert "finviz_ticker" not in result
    assert "news" in result["related_tools"]
    assert site.requests == []


def test_a_profile_needs_a_symbol(site):
    result = equity_profile.__wrapped__(symbol=" ")
    assert (result["error"], result["error_code"]) == ("A US ticker is needed, for example AAPL.", "finviz_symbol_required")


@pytest.mark.parametrize(
    "symbol, ticker",
    [("AAPL.NAS", "AAPL"), ("AAPL.NAS-24", "AAPL"), ("MSFT.O", "MSFT"), ("NVDA.TQ", "NVDA"), ("BRK.B", "BRK-B"), ("F.NYSE", "F")],
)
def test_us_suffixes_of_a_broker_are_understood(site, symbol, ticker):
    site.pages["/quote.ashx"] = company_page()
    result = equity_profile.__wrapped__(symbol=symbol)
    assert (result["requested_symbol"], result["finviz_ticker"]) == (symbol, ticker)
    assert site.requests[0].params == {"t": ticker}
