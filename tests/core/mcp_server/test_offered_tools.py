"""How to find a tool among all that the server offers."""

from __future__ import annotations

import json

import pytest

from mtdata.bootstrap.tools import bootstrap_tools
from mtdata.core._mcp_tools import get_tool_functions
from mtdata.core.tool_search import find_tools
from mtdata.shared.tool_categories import TOOL_CATEGORIES, tool_catalog_category
from tests.core.mcp_server._client import call, text_of

bootstrap_tools()


def test_every_tool_has_a_category():
    assert set(TOOL_CATEGORIES) == set(get_tool_functions())
    assert {tool_catalog_category(name) for name in ("volume_profile_levels", "confluence_levels")} == {"analysis"}


@pytest.mark.parametrize("question, tools", [
    ("volatility forecast", "forecast_volatility_estimate"), ("stop loss", "trade_modify trade_place"),
    ("headlines", "news"), ("cancel order", "trade_close"), ("order book", "market_depth_fetch"),
    ("support and resistance", "support_resistance_levels"), ("win rate", "trade_journal_analyze trade_risk_analyze"),
    ("bid ask", "market_ticker"), ("open positions", "trade_get_open"), ("position size", "trade_risk_analyze"),
    ("wait for candle close", "wait_event"), ("trading hours", "market_status"), ("train model", "forecast_train"),
    ("earnings", "calendar"), ("vola", "forecast_volatility_estimate volatility_term_structure"),
])
def test_plain_words_find_the_right_tool(question, tools):
    """The words had to occur in this order, so that two of three questions found nothing."""
    assert set(find_tools(search=question)[:3]) & set(tools.split())


def test_a_search_shows_the_best_and_says_when_nothing_fits():
    found = json.loads(text_of(call("tools_list", search="price", json=True)))
    assert len(found["tools"]) == 10 and found["pagination"]["has_more"] is True
    nothing = json.loads(text_of(call("tools_list", search="qwertz", json=True)))
    assert nothing["tools"] == [] and nothing["note"].startswith("No tool fits this search.")


def test_without_a_question_all_tools_are_listed_by_category():
    rows = json.loads(text_of(call("tools_list", json=True)))["tools"]
    assert len(rows) == len(get_tool_functions()) - 1
    categories = [row["category"] for row in rows]
    assert categories == sorted(categories, key=categories.index) and len(set(categories)) == 12


def test_a_page_of_whole_schemas_fits_into_a_conversation():
    """It had 307,000 characters for 20 tools, and told each parameter three times."""
    text = text_of(call("tools_list", detail="full", limit=200, json=True))
    page = json.loads(text)
    assert len(page["tools"]) == 5 and page["pagination"]["has_more"] is True
    assert all("input_schema" in row and not {"cli", "parameters"} & row.keys() for row in page["tools"])
    assert len(text) < 60_000
