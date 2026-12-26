"""Which tools the server offers, and how to find one among them."""

from __future__ import annotations

import asyncio
import json

import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from mtdata.bootstrap.tools import bootstrap_tools
from mtdata.core import server
from mtdata.core._mcp_instance import mcp
from mtdata.core._mcp_server import ToolServer
from mtdata.core._mcp_tools import TOOLS_LEFT_OUT, get_tool_functions
from mtdata.core.tool_search import _ALSO_SAID, find_tools
from mtdata.shared.tool_categories import TOOL_CATEGORIES, tool_catalog_category
from tests.core._terminal import Terminal, connect
from tests.core.mcp_server._client import call, text_of

_mt5_stub = Terminal()

bootstrap_tools()


@pytest.fixture
def start(monkeypatch):
    """Start a server with a choice of tools. The one of the other tests keeps all of them."""
    def _start(choice: str = "") -> ToolServer:
        chosen = ToolServer("chosen")
        chosen._tool_manager._tools = dict(mcp._tool_manager._tools)
        monkeypatch.setattr(server, "mcp", chosen)
        monkeypatch.setenv("MTDATA_MCP_TOOLS", choice)
        server._offer_tools()
        return chosen

    yield _start
    TOOLS_LEFT_OUT.clear()


def ask(chosen: ToolServer, name: str, **arguments) -> tuple[set[str], str]:
    """Return the tools that a client sees, and the answer to one call."""
    async def _ask():
        async with create_connected_server_and_client_session(chosen) as client:
            tools = {tool.name for tool in (await client.list_tools()).tools}
            return tools, text_of(await client.call_tool(name, arguments))

    return asyncio.run(_ask())


@pytest.mark.parametrize("choice", ["", "all"])
def test_all_tools_are_offered_except_those_that_are_switched_off(monkeypatch, start, choice):
    """A client could load market_depth_fetch, which refused every call."""
    monkeypatch.delenv("MTDATA_ENABLE_MARKET_DEPTH_FETCH", raising=False)
    offered, answer = ask(start(choice), "market_depth_fetch", symbol="EURUSD")

    assert offered == set(get_tool_functions()) - {"market_depth_fetch"}
    assert answer == "This server does not offer market_depth_fetch. The setting MTDATA_ENABLE_MARKET_DEPTH_FETCH adds it."

    TOOLS_LEFT_OUT.clear()
    monkeypatch.setenv("MTDATA_ENABLE_MARKET_DEPTH_FETCH", "1")
    assert "market_depth_fetch" in ask(start(choice), "tools_list")[0]


def test_a_choice_of_tools_leaves_room_for_the_conversation(start):
    chosen = start("symbols, news, market_ticker")
    offered, answer = ask(chosen, "tools_list", search="stop loss", json=True)

    assert offered == {name for name in TOOL_CATEGORIES if TOOL_CATEGORIES[name] in ("symbols", "news")} | {
        "market_ticker", "tools_list",
    }
    catalog = json.loads(answer)
    assert "MTDATA_MCP_TOOLS adds them" in catalog["note"]
    assert {row["offered"] for row in catalog["tools"]} == {False}
    assert "does not offer trade_place. The setting MTDATA_MCP_TOOLS adds it" in ask(chosen, "trade_place")[1]


def test_hints_do_not_send_anyone_to_a_tool_that_is_not_offered(monkeypatch, start):
    connect(monkeypatch, _mt5_stub)
    chosen = start("market_ticker,forecast_generate")
    failed = ask(chosen, "market_ticker", symbol="NOPE")[1]
    refused = ask(chosen, "forecast_generate", symbol="XRPUSD", denoise={"method": "ema", "causality": "both"})[1]
    assert "symbols_list (not offered here, MTDATA_MCP_TOOLS adds it)" in failed
    assert "The tool did not run." in refused and "not offered here" in refused


def test_a_choice_that_names_nothing_stops_the_start(start):
    with pytest.raises(ValueError, match="MTDATA_MCP_TOOLS names no tool or category: tradin. Categories are: data"):
        start("market,tradin")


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
    ("correlated symbols", "correlation_matrix"), ("hedge", "correlation_matrix"),
    ("which market moves first", "cross_correlation"), ("cointegrated pairs", "cointegration_test"),
])
def test_plain_words_find_the_right_tool(question, tools):
    """The words had to occur in this order, so that two of three questions found nothing."""
    assert set(find_tools(search=question)[:3]) & set(tools.split())


@pytest.mark.parametrize("question, tool", [
    ("Is the market livelier than usual?", "volatility_term_structure"), ("Which bars stand out?", "outliers_detect"),
    ("Does anything repeat?", "seasonality_detect"), ("Does the price return to a mean?", "stationarity_test"),
    ("When does a market move?", "temporal_analyze"), ("How big can this trade be?", "trade_risk_analyze"),
    ("How much am I risking right now?", "trade_risk_analyze"), ("Plan a trade", "trade_idea_compose"),
    ("How much can my open positions lose in a day?", "trade_var_cvar_calculate"), ("Find a market", "symbols_list"),
    ("What happens to open positions under these price shocks?", "trade_stress_test"), ("read a quote", "market_ticker"),
    ("Is the market calm or volatile now, and since when?", "regime_detect"),
    ("Would a forecast method have been useful in the past?", "forecast_backtest_run"),
    ("Would other settings have forecast better?", "forecast_tune_optuna"),
    ("Trade a rule on past prices and see whether it beat chance", "strategy_validate"),
    ("How much price tends to move", "forecast_volatility_estimate"),
    ("What came after each past bar", "labels_triple_barrier"),
    ("Did the range hold in the past?", "forecast_conformal_intervals"),
    ("Pause until a candle closes or an order fills", "wait_event"), ("Look up options on US shares", "options_chain"),
    ("Take-profit / stop-loss hit odds", "forecast_barrier_prob"),
    ("How sure is a forecast?", "forecast_conformal_intervals"),
    # What traders say, which the texts of the tools do not.
    ("move the stop to break even", "trade_modify"), ("how did my trades do this week", "trade_journal_analyze"),
    ("biggest movers today", "symbols_top_markets"), ("how many lots should I buy", "trade_risk_analyze"),
    ("head and shoulders", "patterns_detect"), ("is the market trending or ranging", "regime_detect"),
    ("which forecast methods exist", "forecast_list_methods"), ("is gold open right now", "market_status"),
    ("what if the market drops 10 percent", "trade_stress_test"), ("trailing stoploss", "trade_modify"),
    ("stress", "trade_stress_test"), ("cross", "cross_correlation"),  # They lost their last letter, and found nothing.
])
def test_the_questions_of_the_guides_find_their_tool(question, tool):
    """The words of the question decide, and not small ones such as "how" and "my"."""
    assert tool in find_tools(search=question)[:5]


def test_the_words_of_traders_belong_to_tools_that_exist():
    assert _ALSO_SAID.keys() < get_tool_functions().keys()


def test_a_search_shows_the_best_and_says_when_nothing_fits():
    found = json.loads(text_of(call("tools_list", search="price", json=True)))
    assert len(found["tools"]) == 10 and found["pagination"]["has_more"] is True
    nothing = json.loads(text_of(call("tools_list", search="qwertz", json=True)))
    assert nothing["tools"] == [] and nothing["note"].startswith("No tool fits this search.")


@pytest.mark.parametrize("blank", ["", "  ", None])
def test_a_blank_search_counts_as_not_given(blank):
    assert find_tools(search=blank or "") == find_tools()
    assert call("tools_list", search=blank).content == call("tools_list").content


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
