"""Ratings, peers and insider trades of a company, and the trades of the whole market, asked through the public tools."""

import pytest

from mtdata.core.asset_performance import asset_performance
from mtdata.core.equity_profile import equity_profile
from tests.services.finviz._site import company_page, insider_page

SALE = ("Cook Timothy D", "CEO", "Dec 16 '26", "Sale", "350.00", "1,000", "350,000")
BUY = ("Levinson Arthur D", "Director", "Dec 10 '26", "Buy", "300.00", "100", "30,000")
PLAN = ("Newstead Jennifer", "Officer", "Dec 22 '26", "Proposed Sale", "342.01", "22,564", "7,717,114")


@pytest.fixture
def profile(site):
    def run(sections, page=None, **arguments):
        if page is not None:
            site.pages["/quote.ashx"] = company_page(**page)
        return equity_profile.__wrapped__(symbol="AAPL", sections=sections, **arguments)

    return run


def test_the_insider_summary_covers_all_trades_and_not_only_the_shown_ones(profile):
    trades = [SALE] * 2 + [PLAN] + [BUY] * 34
    default = profile("insider", {"trades": trades})["insider"]
    assert [row["transaction_class"] for row in default["items"]] == ["executed_sale"] * 2 + ["proposed_sale"] + ["purchase"] * 2
    assert default["summary"] == {
        "scope": "all_rows_on_provider_page",
        "first_transaction_date": "2026-12-10",
        "last_transaction_date": "2026-12-22",
        "buy_transactions": 34,
        "sell_transactions": 2,
        "proposed_sale_transactions": 1,
        "option_exercise_transactions": 0,
        "other_transactions": 0,
        "purchases_usd": 1_020_000,
        "executed_sales_usd": 700_000,
    }
    for arguments in ({"limit": 1}, {"limit": 3, "offset": 36}, {"limit": 100, "detail": "full"}):
        assert profile("insider", **arguments)["insider"]["summary"] == default["summary"]


def test_a_total_with_an_unknown_value_is_unknown(profile):
    summary = profile("insider", {"trades": [SALE, (*SALE[:6], "")]})["insider"]["summary"]
    assert summary["sell_transactions"] == 2
    assert summary["executed_sales_usd"] is None and summary["purchases_usd"] == 0


def test_a_trade_that_is_listed_twice_counts_once(site, profile):
    page = company_page(trades=[SALE, BUY])
    start = page.index("<tr><td>Cook")
    line = page[start : page.index("</tr>", start) + len("</tr>")]
    site.pages["/quote.ashx"] = page.replace(line, line * 2)
    section = profile("insider")["insider"]
    assert [row["owner"] for row in section["items"]] == ["Cook Timothy D", "Levinson Arthur D"]
    assert (section["summary"]["sell_transactions"], section["summary"]["executed_sales_usd"]) == (1, 350_000)


def test_insider_rows_name_the_role(profile):
    section = profile("insider", {"trades": [SALE]})["insider"]
    assert section["items"] == [
        {
            "owner": "Cook Timothy D",
            "relationship": "CEO",
            "transaction_date": "2026-12-16",
            "filed_at": "2026-12-23T18:31:00-05:00",
            "transaction": "Sale",
            "price_per_share": 350.0,
            "shares": 1000.0,
            "value_usd": 350_000.0,
            "transaction_class": "executed_sale",
        }
    ]
    assert section["hint"] == "For the insider trades of the whole market use asset_performance --universe insider."
    (full,) = profile("insider", detail="full")["insider"]["items"]
    assert (full["sec_form_4_link"], full["shares_total"]) == ("http://www.sec.gov/0", 1000)
    assert not {"date", "cost"} & full.keys()


@pytest.mark.parametrize(
    ("traded", "filed", "filed_at"),
    [
        ("Dec 30 '26", "Jan 04 06:30 PM", "2027-01-04T18:30:00-05:00"),
        ("Jan 02 '27", "Dec 31 04:22 PM", "2026-12-31T16:22:00-05:00"),
        ("Apr 27 '26", "Apr 27 06:30 PM", "2026-04-27T18:30:00-04:00"),
    ],
)
def test_the_year_of_a_filing_follows_from_the_trade(profile, traded, filed, filed_at):
    trade = (*SALE[:2], traded, *SALE[3:], filed)
    assert profile("insider", {"trades": [trade]})["insider"]["items"][0]["filed_at"] == filed_at


RATINGS = [
    ("2026-11-11", "Upgrade", "China Renaissance", "Hold → Buy", "$425"),
    ("2026-10-13", "Reiterated", "TD Cowen", "Buy", "$360 → $355"),
    ("2026-10-02", "Reiterated", "Citigroup", "Buy", ""),
]


def test_ratings_have_price_targets_as_numbers(profile):
    section = profile("ratings", {"ratings": RATINGS})["ratings"]
    assert section["items"] == [
        {
            "date": "2026-11-11", "status": "Upgrade", "firm": "China Renaissance", "rating": "Hold → Buy",
            "price_target_new": 425.0,
        },
        {
            "date": "2026-10-13", "status": "Reiterated", "firm": "TD Cowen", "rating": "Buy",
            "price_target_new": 355.0, "price_target_previous": 360.0, "price_target_change_pct": -1.39,
        },
        {"date": "2026-10-02", "status": "Reiterated", "firm": "Citigroup", "rating": "Buy"},
    ]  # fmt: skip
    assert section["units"] == {
        "price_target_change_pct": "percent (1.0 = 1%)",
        "price_target_previous": "USD_per_share",
        "price_target_new": "USD_per_share",
    }
    full = profile("ratings", detail="full")["ratings"]["items"][1]
    assert full["price_target_display"] == "$360 -> $355"


def test_the_arrow_of_a_target_is_understood_in_a_wrong_encoding(profile):
    section = profile("ratings", {"ratings": [(*RATINGS[1][:4], "$330 \u00d4\u00e5\u00c6 $380")]})["ratings"]
    assert (section["items"][0]["price_target_previous"], section["items"][0]["price_target_new"]) == (330.0, 380.0)


def test_no_older_rating_is_called_the_latest(profile):
    section = profile("ratings", {"ratings": RATINGS}, offset=1)["ratings"]
    assert section["items"][0]["date"] == "2026-10-13"
    assert "summary" not in section


@pytest.mark.parametrize("section", ["ratings", "peers", "insider"])
def test_offset_leads_through_all_rows_of_a_section(profile, section):
    page = {
        "ratings": [(f"2026-11-{day}", "Upgrade", f"Firm {day}", "Buy", "$1") for day in range(23, 10, -1)],
        "peers": "AAPL," + ",".join(f"P{i}" for i in range(13)),
        "trades": [(f"Owner {i}", *SALE[1:]) for i in range(13)],
    }
    everything = profile(section, page, limit=100)[section]["items"]
    assert len(everything) == 13
    found, offset = [], 0
    while True:
        part = profile(section, offset=offset)[section]
        assert part["pagination"]["total"] == 13
        assert part.keys() <= {"items", "count", "pagination", "units", "summary", "hint"}
        found += part["items"]
        if not part["pagination"]["has_more"]:
            break
        offset += part["count"]
    assert found == everything


def test_the_description_is_shortened_at_the_end_of_a_sentence(profile):
    text = "Apple makes phones." + " It sells them everywhere." * 40
    compact = profile("description", {"description": text})["description"]
    assert compact["text"].endswith("everywhere.") and len(compact["text"]) <= 600
    assert (compact["description_truncated"], compact["description_full_length"]) == (True, len(text))
    assert profile("description", detail="full")["description"] == {"text": text}


@pytest.mark.parametrize(
    ("arguments", "unused"),
    [
        ({"limit": 1}, ["limit"]),
        ({"offset": 7}, ["offset"]),
        ({"sections": "valuation,description", "limit": 10, "offset": 5}, ["limit", "offset"]),
        ({"sections": "peers", "fields": "pe_ratio"}, ["fields"]),
        ({"sections": "dividends", "fields": "pe_ratio"}, ["fields"]),
        ({"sections": "summary,dividends", "fields": "pe_ratio"}, ["fields"]),
    ],
)
def test_parameters_without_effect_are_refused_before_a_request(site, arguments, unused):
    result = equity_profile.__wrapped__(symbol="AAPL", **arguments)
    assert result["success"] is False
    assert result["error_code"] == "incompatible_parameters"
    assert result["details"]["invalid"] == unused
    assert f"do not use {', '.join(unused)}." in result["error"]
    assert site.requests == []


def test_fields_go_with_the_summary_and_with_rows(profile):
    result = profile("summary,peers", {}, fields="pe_ratio", limit=1)
    assert result["fundamentals"] == {"pe_ratio": 38.16}
    assert result["peers"]["items"] == ["MSFT"]


def test_what_all_sections_share_stands_once_at_the_top(profile):
    page = {"trades": [SALE], "ratings": RATINGS}
    result = profile("summary,description,ratings,peers,insider", page, detail="standard")
    assert (result["symbol"], result["detail"]) == ("AAPL", "compact")
    assert result["data_fetched_at"].endswith("Z")
    for section in ("description", "ratings", "peers", "insider"):
        assert not {"symbol", "detail", "data_fetched_at", "row_key", "success"} & result[section].keys()


def market(site, *rows, **arguments):
    site.pages["/insidertrading"] = insider_page(rows)
    return asset_performance.__wrapped__(universe="insider", **arguments)


def test_the_trades_of_the_market_keep_proposals_apart(site):
    result = market(site, ("AAPL", *SALE), ("AAPL", *PLAN), ("AAPL", *SALE[:4], "351", "2", "702"), ("NMM", *BUY))
    assert [row["symbol"] for row in result["items"]] == ["AAPL", "AAPL", "AAPL", "NMM"]
    assert (result["items"][0]["owner"], result["items"][0]["relationship"]) == ("Cook Timothy D", "CEO")
    summary = result["summary"]
    assert (summary["sell_transactions"], summary["proposed_sale_transactions"], summary["buy_transactions"]) == (2, 1, 1)
    assert summary["top_executed_sales"] == [{"symbol": "AAPL", "transactions": 2, "shares": 1002.0, "value_usd": 350_702.0}]
    assert summary["top_proposed_sales"][0]["value_usd"] == 7_717_114.0
    assert summary["top_purchases"][0]["symbol"] == "NMM"
    assert result["ordering"] == "filed_at_descending"
    assert result["hint"] == "For one company use equity_profile SYMBOL --sections insider."


def test_a_page_of_the_market_and_its_links(site):
    rows = [("AAPL", f"Owner {i}", *SALE[1:]) for i in range(5)]
    result = market(site, *rows, limit=2, page=2, detail="full")
    assert [row["owner"] for row in result["items"]] == ["Owner 2", "Owner 3"]
    assert result["items"][0]["sec_form_4_link"] == "http://www.sec.gov/2"
    assert (result["pagination"]["total"], result["pagination"]["offset"]) == (5, 2)
