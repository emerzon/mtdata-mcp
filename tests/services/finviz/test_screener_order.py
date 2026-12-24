"""The names that the screener's order and signal take, and where they are listed."""

import pytest
from finvizfinance.constants import filter_dict, order_dict, signal_dict

from mtdata.core.finviz.common import _normalize_finviz_output_key
from mtdata.core.screener import screener as screener_tool
from tests.services.finviz._site import VIEWS, screener

screen = screener_tool.__wrapped__


@pytest.fixture
def code_of(site):
    """Tells which sort code reaches Finviz for an order."""
    site.pages["/screener.ashx"] = screener([])

    def run(order):
        result = screen(order=order)
        assert result["success"] is True, result
        assert result["order"] == order
        return site.requests[-1].params["o"]

    return run


def test_every_label_and_code_of_finviz_is_understood(code_of):
    for label, code in order_dict.items():
        assert code_of(label) == code_of(code) == code_of(f"+{label.lower()}") == code
        assert code_of(f"-{label.upper()}") == code_of(f"-{code}") == f"-{code}"


@pytest.mark.parametrize(
    ("order", "code"),
    [
        ("pe", "pe"), ("P/E", "pe"), ("-pe_ratio", "-pe"), ("-dividend_yield", "-dividendyield"), ("beta", "beta"),
        ("-performance_year", "-perf52w"), ("-performance (year)", "-perf52w"), ("rsi_14", "rsi"), ("-market_cap", "-marketcap"),
        ("short_float", "shortinterestshare"), ("change_pct", "change"), ("symbol", "ticker"),
    ],
)  # fmt: skip
def test_columns_of_the_answers_can_be_sorted_by(code_of, order, code):
    assert code_of(order) == code


def test_every_column_has_an_order(code_of):
    columns = {_normalize_finviz_output_key(label) for labels in VIEWS.values() for label in labels}
    # As the rows of a screen name them.
    columns = columns - {"change", "high_52w", "low_52w"} | {"change_pct", "high_52w_distance_pct", "low_52w_distance_pct"}
    codes = {column: code_of(column) for column in columns}
    assert len(set(codes.values())) == len(columns)


def test_an_empty_order_is_the_default_one(site):
    site.pages["/screener.ashx"] = screener([])
    assert screen(order="")["order"] == "-marketcap"
    assert site.requests[-1].params["o"] == "-marketcap"


@pytest.mark.parametrize("order", ["nonsense", "-", "price desc"])
def test_an_unknown_order_is_answered_with_all_names(site, order):
    result = screen(order=order)
    assert result["success"] is False
    assert result["error_code"] == "finviz_invalid_parameter"
    assert result["error"] == f"The screener cannot sort by '{order}'."
    assert result["valid_values"]["order"] == list(order_dict)
    assert "leading minus" in result["remediation"]
    assert site.requests == []


def test_a_signal_narrows_the_screen_together_with_filters(site):
    site.pages["/screener.ashx"] = screener([{"Ticker": "A"}])
    for signal in ("Top Gainers", "top gainers", "ta_topgainers"):
        result = screen(signal=signal, filters="cap_mega")
        assert (result["signal"], result["filters"]) == ("Top Gainers", {"Market Cap.": "Mega ($200bln and more)"})
    # The three are the same question.
    (request,) = site.requests
    assert (request.params["s"], request.params["f"]) == ("ta_topgainers", "cap_mega")
    assert "signal" not in screen()
    assert "s" not in site.requests[-1].params


def test_an_unknown_signal_is_answered_with_all_names(site):
    result = screen(signal="Golden Cross")
    assert (result["error_code"], result["error"]) == ("finviz_invalid_parameter", "Finviz has no signal 'Golden Cross'.")
    assert result["valid_values"]["signal"] == list(signal_dict)
    assert screen(list_filters=True, signal="Top Gainers")["details"]["invalid"] == ["signal"]
    assert site.requests == []


def catalogue(**arguments):
    return screen(list_filters=True, **arguments)


def test_the_catalogue_lists_the_names_like_the_values_of_a_filter(site):
    first = catalogue(limit=3)
    assert first["items"] == [
        {"parameter": "order", "value_count": len(order_dict)},
        {"parameter": "signal", "value_count": len(signal_dict)},
        {"filter": "Exchange", "prefix": "exch", "value_count": len(filter_dict["Exchange"]["option"])},
    ]
    assert first["pagination"]["total"] == len(filter_dict) + 2
    (names,) = catalogue(filter_name="order", value_limit=100)["items"]
    assert names["values"][6] == {"value": "Price/Earnings", "token": "pe"}
    assert [value["value"] for value in names["values"]] == list(order_dict)
    (signals,) = catalogue(filter_name="signal", value_limit=1)["items"]
    assert signals["values"] == [{"value": "Top Gainers", "token": "ta_topgainers"}]
    assert site.requests == []


def test_one_filter_is_shown_with_its_values(site):
    (row,) = catalogue(filter_name="Exchange")["items"]
    assert (row["filter"], row["prefix"]) == ("Exchange", "exch")
    assert {"value": "NASDAQ", "token": "exch_nasd"} in row["values"]
    (page,) = catalogue(filter_name="ind", value_limit=5, value_offset=10)["items"]
    assert page["filter"] == "Industry" and len(page["values"]) == 5
    assert page["value_pagination"]["offset"] == 10 and page["value_pagination"]["has_more"] is True


def test_a_search_ranks_names_before_values(site):
    rows = catalogue(search="rsi")["items"]
    assert rows[0]["filter"] == "RSI (14)"
    assert "values" not in rows[0]
    dividend, order = catalogue(search="dividend yield")["items"]
    assert dividend["filter"] == "Dividend Yield"
    assert order["matched_values"] == [{"value": "Dividend Yield", "token": "dividendyield"}]


def test_a_misspelt_filter_gets_suggestions(site):
    result = catalogue(filter_name="Exchnage")
    assert result["success"] is False
    assert result["error_code"] == "finviz_filters_list_filter_not_found"
    assert {"filter": "Exchange", "prefix": "exch"} in result["details"]["suggestions"]
