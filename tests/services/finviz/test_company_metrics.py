"""The metrics of the company profile, from the texts of a stand-in page to named numbers."""

import pytest

from mtdata.core.equity_profile import equity_profile as profile_tool
from mtdata.services.finviz import client
from tests.services.finviz._site import company_page

# Cells of the page recorded on 24 December 2026.
APPLE = [
    ("Index", "DJIA, NDX, S&P 500, RUI"), ("Market Cap", "4976.25B"), ("Income", "132.18B"), ("Dividend Est.", "1.11 (0.32%)"),
    ("Dividend TTM", "1.07 (0.31%)"), ("Dividend Ex-Date", "Nov 12, 2026"), ("Dividend Gr. 3/5Y", "4.09% 4.51%"),
    ("Payout", "11.81%"), ("Employees", "167000"), ("IPO", "Dec 12, 1980"), ("P/E", "38.16"), ("Forward P/E", "32.68"),
    ("PEG", "3.82"), ("P/S", "10.39"), ("P/B", "44.39"), ("P/C", "87.73"), ("P/FCF", "36.58"), ("Option/Short", "Yes / No"),
    ("EPS (ttm)", "8.97"), ("EPS next Y", "10.48"), ("EPS next Q", "2.90"), ("EPS this Y", "4.80%"), ("EPS next Y", "11.33%"),
    ("EPS next 5Y", "8.56%"), ("EPS past 3/5Y", "13.54% 9.85%"), ("Earnings", "Nov 02 AMC"), ("EPS/Sales Surpr.", "5.56% 0.95%"),
    ("ROA", "34.61%"), ("Oper. Margin", "33.01%"), ("SMA20", "-0.43%"), ("Trades", "\n\n"), ("Short Float", "1.14%"),
    ("Short Ratio", "3.73"), ("Short Interest", "164.84M"), ("52W High", "360.83 -5.10%"), ("52W Low", "243.42 40.67%"),
    ("Volatility", "1.91% 1.92%"), ("ATR (14)", "6.88"), ("RSI (14)", "49.84"), ("Beta", "1.07"), ("Volume", "24,438,292"),
    ("Perf Week", "4.86%"), ("Recom", "2.27"), ("Target Price", "350.40"), ("Price", "342.43"), ("Change %", "0.26%"),
]  # fmt: skip


@pytest.fixture
def profile(site, new_york):
    new_york("2026-12-24 12:00")
    site.pages["/quote.ashx"] = company_page(APPLE)
    return lambda **arguments: profile_tool.__wrapped__(symbol="AAPL", **arguments)


def test_the_summary_has_change_and_rsi(profile):
    result = profile()
    assert result["fundamentals"] == {
        "company": "Apple Inc", "sector": "Technology", "industry": "Consumer Electronics",
        "market_cap": 4_976_250_000_000, "market_cap_formatted": "4.98T", "price": 342.43, "change_pct": 0.26,
        "pe_ratio": 38.16, "forward_pe": 32.68, "eps_ttm": 8.97, "high_52w_price": 360.83, "high_52w_distance_pct": -5.1,
        "low_52w_price": 243.42, "low_52w_distance_pct": 40.67, "rsi_14": 49.84,
    }  # fmt: skip
    assert result["units"]["change_pct"] == "percent (1.0 = 1%)"


def test_two_cells_named_eps_next_y_are_an_estimate_and_a_growth_rate(profile):
    result = profile(sections="valuation")
    assert result["fundamentals"]["eps_next_year_estimate"] == 10.48
    assert result["units"]["eps_next_year_estimate"] == "listing_currency_per_share"
    assert result["fundamentals"]["eps_next_year_growth_pct"] == 11.33
    assert result["units"]["eps_next_year_growth_pct"] == "percent (1.0 = 1%)"


def test_technical_and_dividends_leave_nothing_out(profile):
    technical = profile(sections="technical")["fundamentals"]
    assert (technical["rsi_14"], technical["volatility_w_pct"], technical["volatility_m_pct"]) == (49.84, 1.91, 1.92)
    assert profile(sections="dividends")["fundamentals"] == {
        "dividend_est": 1.11, "dividend_est_yield_pct": 0.32, "dividend_ttm": 1.07, "dividend_ttm_yield_pct": 0.31,
        "dividend_ex_date": "2026-11-12", "dividend_growth_3y_cagr_pct": 4.09, "dividend_growth_5y_cagr_pct": 4.51,
        "payout": 11.81,
    }  # fmt: skip


def test_all_sections_read_every_cell(profile):
    result = profile(sections="all", detail="full")
    metrics = result["fundamentals"]
    assert result["omitted_field_count"] == 0
    assert (metrics["options_available"], metrics["shortable"]) == (True, False)
    assert (metrics["earnings_date"], metrics["earnings_session"]) == ("2026-11-02", "amc")
    assert (metrics["eps_surprise_pct"], metrics["sales_surprise_pct"]) == (5.56, 0.95)
    assert (metrics["eps_past_3y_cagr_pct"], metrics["eps_past_5y_cagr_pct"]) == (13.54, 9.85)
    assert (metrics["operating_margin"], metrics["return_on_assets"], metrics["eps_next_5y_growth_pct"]) == (33.01, 34.61, 8.56)
    assert (metrics["ipo"], metrics["employees"], metrics["short_interest"]) == ("1980-12-12", 167_000, 164_840_000)
    assert metrics["income_formatted"] == "132.18B"
    assert result["units"]["recom"] == "analyst_consensus_1_strong_buy_to_5_sell"
    assert not [name for name in metrics if name.startswith("raw_")]


def test_a_cell_that_cannot_be_read_stays_as_text(site):
    site.pages["/quote.ashx"] = company_page(
        [("P/E", "about 30"), ("Dividend Est.", "see note 3 below"), ("EPS past 3/5Y", "- 9.85%"), ("Dividend TTM", "1.07")]
    )
    run = profile_tool.__wrapped__
    assert run(symbol="AAPL", sections="valuation")["fundamentals"] == {"raw_pe_ratio": "about 30"}
    assert run(symbol="AAPL", sections="dividends")["fundamentals"] == {
        "raw_dividend_est": "see note 3 below",
        "dividend_ttm": 1.07,
    }
    # One of the two numbers is missing on the page.
    assert run(symbol="AAPL", fields="eps_past_3_5_y")["fundamentals"] == {"eps_past_5y_cagr_pct": 9.85}


def test_a_missing_cell_is_left_out(site):
    # A fund, or a share in its first days.
    cells = [("Price", "24.10"), ("P/E", "-"), ("Volatility", "-"), ("52W High", "-"), ("Dividend Gr. 3/5Y", "- -"), ("Trades", "")]
    site.pages["/quote.ashx"] = company_page(cells)
    metrics = profile_tool.__wrapped__(symbol="NEW", sections="all")["fundamentals"]
    assert metrics.keys() == {"company", "sector", "industry", "country", "exchange", "price"}
    client._pages.clear()
    site.pages["/quote.ashx"] = company_page([("Price", "24.10"), ("Volatility", "")])
    assert "volatility" not in profile_tool.__wrapped__(symbol="NEW", sections="all")["fundamentals"]


def test_a_section_without_any_metric_is_no_empty_success(site):
    site.pages["/quote.ashx"] = company_page([("Price", "24.10"), ("Dividend TTM", "-"), ("Payout", "-")])
    result = profile_tool.__wrapped__(symbol="NEW", sections="dividends")
    assert (result["success"], result["error_code"]) == (False, "finviz_no_data")
    assert result["error"] == "Finviz lists no dividends metrics for NEW."
    assert profile_tool.__wrapped__(symbol="NEW", sections="dividends,technical")["fundamentals"] == {"price": 24.1}


def test_fields_take_our_names_and_the_labels_of_finviz(profile):
    chosen = profile(fields="P/E, rsi_14,SMA20,EPS next Y,pe_ratio,Missing")
    assert chosen["fundamentals"] == {
        "pe_ratio": 38.16,
        "rsi_14": 49.84,
        "sma20_distance_pct": -0.43,
        "eps_next_year_estimate": 10.48,
    }
    assert chosen["missing_fields"] == ["Missing"]
    assert chosen["partial_failure"] is True
    # Every name of an answer can be asked for, in any capitals.
    assert profile(fields="market_cap_formatted, HIGH_52W_PRICE")["fundamentals"] == {
        "market_cap": 4_976_250_000_000,
        "market_cap_formatted": "4.98T",
        "high_52w_price": 360.83,
    }

    unknown = profile(fields="nonsense,also_fake,nonsense")
    assert unknown["error_code"] == "finviz_fundamentals_fields_invalid"
    assert unknown["details"]["missing_fields"] == ["nonsense", "also_fake"]
    assert "pe_ratio" in unknown["valid_values"]["fields"]
    assert profile(fields=" , ")["error_code"] == "finviz_fundamentals_fields_invalid"


def test_sections_can_be_combined(profile):
    metrics = profile(sections="ownership,technical")["fundamentals"]
    assert metrics["short_float"] == 1.14 and metrics["beta"] == 1.07
    assert "pe_ratio" not in metrics


def test_the_text_answer_keeps_all_digits(site):
    site.pages["/quote.ashx"] = company_page([("Price", "9512.40"), ("52W High", "9964.77 -4.54%"), ("EPS (ttm)", "457.63")])
    text = profile_tool(symbol="NVR")
    assert "9964.77" in text and "457.63" in text


@pytest.mark.parametrize(
    ("price", "flag", "note"),
    [
        ("308.82", "new_52w_high", "above the reported 52-week high: a new high"),
        ("190.00", "new_52w_low", "below the reported 52-week low: a new low"),
        ("305.50", None, None),
    ],
)
def test_a_price_outside_the_yearly_range_is_a_new_extreme(site, new_york, price, flag, note):
    new_york("2026-12-22 11:00")
    site.pages["/quote.ashx"] = company_page([("Price", price), ("52W High", "305.50 1.07%"), ("52W Low", "193.50 59.60%")])
    result = profile_tool.__wrapped__(symbol="AAPL")
    flags = {name: value for name, value in result["fundamentals"].items() if name.startswith("new_52w")}
    assert flags == ({flag: True} if flag else {})
    # A split looks the same, so the answer says so, but it does not call the data bad.
    warnings = [f"The price is {note}, unless the level is out of date or not yet adjusted for a split."] if note else []
    assert result.get("warnings", []) == warnings
    assert "trust" not in result
