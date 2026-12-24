"""Performance tables, market-wide insider trades and headlines on a stand-in site."""

import pytest

from mtdata.core.asset_performance import asset_performance as performance_tool
from mtdata.services.finviz import get_general_news, get_insider_activity
from tests.services.finviz._site import performance_page

asset_performance = performance_tool.__wrapped__
AUDUSD = {
    "ticker": "AUDUSD", "label": "AUD/USD", "last": 0.68729, "perfDayPct": -0.76, "perfWeekPct": 0.18, "perfMtdPct": -2.24,
    "perfHalfYearPct": -5.1,
}  # fmt: skip
YIELD = {
    "ticker": "10Y", "label": "10 Year Yield", "group": "RATES", "last": 4.941, "perf5minPct": 0.1, "perfDayPct": 1.48,
    "perfWeekPct": -0.16, "perfYearPct": 20.83,
}  # fmt: skip
AUD = {
    "ticker": "6A", "label": "AUD", "group": "CURRENCIES", "last": 0.6867, "perf5minPct": 0, "perfDayPct": -0.77,
    "perfWeekPct": -1.32, "perfYearPct": 5.48,
}  # fmt: skip


def test_forex_shows_price_and_changes_in_percent(site):
    site.pages["/forex_performance.ashx"] = performance_page("forex", [AUDUSD])
    (row,) = asset_performance(universe="forex")["items"]
    assert row["symbol"] == "AUDUSD"
    assert (row["price"], row["perf_day_pct"], row["perf_week_pct"], row["perf_half_year_pct"]) == (0.68729, -0.76, 0.18, -5.1)
    (row,) = asset_performance(universe="forex", detail="full")["items"]
    assert row["perf_mtd_pct"] == -2.24


def test_futures_have_prices_and_all_periods(site):
    site.pages["/futures_performance.ashx"] = performance_page("futures", [AUD, YIELD])
    result = asset_performance(universe="futures", rank_by="year")
    first = result["items"][0]
    assert (first["symbol"], first["name"], first["group"], first["price"]) == ("10Y", "10 Year Yield", "RATES", 4.941)
    assert (first["perf_5min_pct"], first["perf_day_pct"], first["perf_week_pct"], first["perf_year_pct"]) == (0.1, 1.48, -0.16, 20.83)
    assert "price" not in result.get("data_limitations", {})


FUTURES = {
    "6A": "AUD", "6B": "GBP", "6C": "CAD", "6E": "EUR", "6J": "JPY", "6N": "NZD", "6S": "CHF", "DX": "USD", "GC": "Gold",
    "SI": "Silver", "HG": "Copper", "ZC": "Corn", "ES": "S&P 500", "NQ": "Nasdaq 100", "ZN": "10 Year Note", "10Y": "10 Year Yield",
}  # fmt: skip


@pytest.fixture
def future(site):
    rows = [{"ticker": ticker, "label": label, "last": 1.5, "perfDayPct": 0.4} for ticker, label in FUTURES.items()]
    site.pages["/futures_performance.ashx"] = performance_page("futures", rows)
    return lambda symbol: asset_performance(universe="futures", symbol=symbol)


@pytest.mark.parametrize(
    ("symbol", "tickers"),
    [
        ("gc", ["GC"]), ("Gold", ["GC"]), ("Nasdaq 100", ["NQ"]), ("nasdaq", ["NQ"]), ("S&P", ["ES"]), ("10 year", ["ZN", "10Y"]),
        ("10Y", ["10Y"]), ("USD", ["DX"]), ("EUR", ["6E"]), ("Co", ["HG", "ZC"]),
        ("EURUSD", ["6E"]), ("GBP/USD", ["6B"]), ("AUDUSD", ["6A"]), ("NZDUSD", ["6N"]),
        # The request may be the beginning of a name, but not the other way round.
        ("EURGBP", []), ("GBPJPY", []), ("GOLDMAN", []), ("SILVERGATE", []), ("G", []), ("&", []),
    ],
)  # fmt: skip
def test_futures_are_found_by_ticker_name_or_pair(future, symbol, tickers):
    result = future(symbol)
    assert [row["symbol"] for row in result["items"]] == tickers
    assert result["requested_symbol"] == symbol
    assert result.get("provider_symbol") == (tickers[0] if len(tickers) == 1 else None)
    assert (f"No Finviz futures row matched symbol {symbol}." in result["warnings"]) is not bool(tickers)
    assert not [warning for warning in result["warnings"] if "opposite sign" in warning]


@pytest.mark.parametrize(("pair", "ticker"), [("USDJPY", "6J"), ("USDCAD", "6C"), ("USD/CHF", "6S")])
def test_a_future_that_is_quoted_the_other_way_round_says_so(future, pair, ticker):
    result = future(pair)
    assert [row["symbol"] for row in result["items"]] == [ticker]
    code = pair[-3:]
    assert result["warnings"][-1] == (
        f"{ticker} is quoted in US dollars per {code}, the other way round than USD{code}, so its performance has the "
        "opposite sign."
    )


def test_coin_prices_keep_their_digits_and_a_rounded_zero_is_no_price(site):
    coins = [("XRPUSD", 1.0349), ("ADAUSD", 0.176149), ("TINYUSD", 1.5e-09), ("SHIBUSD", 0)]
    rows = [{"ticker": ticker, "label": ticker, "last": price, "perfDayPct": 1.5, "perfWeekPct": 2.5} for ticker, price in coins]
    site.pages["/crypto_performance.ashx"] = performance_page("crypto", rows)
    result = asset_performance(universe="crypto")
    assert [row.get("price") for row in result["items"]] == [1.0349, 0.176149, 1.5e-09, None]
    assert result["items"][3]["price_status"] == "unavailable_provider_rounded_zero"
    assert "SHIBUSD" in result["warnings"][0]


@pytest.mark.parametrize("universe", ["forex", "crypto", "futures"])
def test_a_table_that_cannot_be_read_is_an_error_that_a_retry_does_not_cure(site, universe):
    site.pages[f"/{universe}_performance.ashx"] = "<html><body>A new layout</body></html>"
    result = asset_performance(universe=universe)
    assert result["success"] is False
    assert result["error_code"] == "finviz_parse_error"
    assert result["retryable"] is False


def insider_table(rows):
    header = "<tr><th>Ticker</th><th>Owner</th><th>Relationship</th><th>Date</th><th>Transaction</th><th>Cost</th></tr>"
    lines = "".join(
        f"<tr>{ticker}<td>{owner}</td><td>CEO</td><td>Dec 22 '26</td><td>Sale</td><td>1.50</td></tr>" for ticker, owner in rows
    )
    return f"<table><tr><th>Unrelated</th></tr></table><table>{header}{lines}</table>"


def test_insider_tickers_come_from_the_markup_and_repeated_rows_count_once(site):
    # The text of the ticker cell holds a logo letter as well: "TTAK".
    tak = '<td data-boxover-ticker="TAK"><span>T</span>TAK</td>'
    nmm = '<td><span>N</span><a href="/stock?t=NMM">NMM</a></td>'
    site.pages["/insidertrading"] = insider_table([(tak, "A"), (tak, "A"), (nmm, "B")])
    result = get_insider_activity("latest", limit=10)
    assert [row["Ticker"] for row in result["insider_trades"]] == ["TAK", "NMM"]
    assert result["insider_trades"][0]["Date"] == "2026-12-22"
    assert (result["total"], result["duplicates_removed"]) == (2, 1)


def test_general_headlines_and_blogs(site):
    def table(title):
        return (
            f'<table><tr><td>1</td><td>10:00AM</td><td><a href="https://www.reuters.com/x">\n {title} </a></td></tr></table>'
        )

    both = table("Market rallies") + table("Why I like it")
    site.pages["/news.ashx"] = f'<div id="news"><table><tr><td>header</td></tr><tr><td>{both}</td></tr></table></div>'
    (headline,) = get_general_news("news")["items"]
    assert (headline["Title"], headline["Source"], headline["Date"]) == ("Market rallies", "www.reuters.com", "10:00AM")
    assert get_general_news("blogs")["items"][0]["Title"] == "Why I like it"
