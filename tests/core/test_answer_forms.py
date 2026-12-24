"""What the public tools say on a made-up terminal, as JSON and as the text of the CLI and of MCP."""

from __future__ import annotations

import argparse
import asyncio
from copy import deepcopy
from datetime import datetime, timedelta, timezone

import pytest
from mcp.server.fastmcp import FastMCP

from mtdata.bootstrap.tools import bootstrap_tools
from mtdata.core import _mcp_tools
from mtdata.core import news as news_tool
from mtdata.core._mcp_instance import mcp
from mtdata.core.cli.api import _render_cli_result
from mtdata.services.unified_news import NewsItem
from mtdata.utils import mt5
from tests.core._terminal import Result, Terminal

_mt5_stub = Terminal()

SYMBOL = "XRPUSD"
CANDIDATE = {"symbol": SYMBOL, "stop_loss": 1.065, "take_profit": 1.08}
SIZING = {"method": "fixed_fraction", "risk_pct": 1.0}


@pytest.fixture(autouse=True)
def terminal(monkeypatch):
    """The terminal as it was opened, and nothing that is remembered of others."""
    bootstrap_tools()
    monkeypatch.setattr(mt5.mt5_connection, "connected", False)
    monkeypatch.setattr(mt5, "_MT5_READ_MIN_SPACING", 0.0)
    _mt5_stub.open()
    for forget in (mt5.clear_symbol_info_cache, mt5.clear_mt5_timestamp_mode_cache):
        forget()
    yield _mt5_stub
    for forget in (mt5.clear_symbol_info_cache, mt5.clear_mt5_timestamp_mode_cache):
        forget()


def ask(server, name, **arguments):
    """What an MCP server sends back for one call."""
    return "".join(block.text for block in asyncio.run(server.call_tool(name, arguments)))


def raw_answer(name, **arguments):
    """What a tool returns before anything is left out or turned into text."""
    return asyncio.run(mcp._tool_manager.get_tool(name).fn(**arguments, __cli_raw=True))


def forms(monkeypatch, capsys, name, raw, detail="compact"):
    """One answer as the JSON of MCP, the text of MCP and the text of the CLI."""
    server = FastMCP("one answer")
    monkeypatch.setattr(_mcp_tools, "_ORIG_TOOL_DECORATOR", server.tool)
    monkeypatch.setattr(_mcp_tools, "_upsert_tool_registration", lambda *_args, **_kwargs: None)

    def tool(detail: str = "compact"):
        return deepcopy(raw)

    tool.__name__ = name
    _mcp_tools._recording_tool_decorator()(tool)
    _render_cli_result(deepcopy(raw), args=argparse.Namespace(detail=detail), cmd_name=name)
    return ask(server, name, detail=detail, json=True), ask(server, name, detail=detail), capsys.readouterr().out.strip()


def test_text_tells_a_working_limit_order_from_a_filled_one(terminal):
    terminal.reply = lambda request: Result(10009, 0, 95_001, request["volume"], 0.0, 0.0, 0.0, "", 7, 0, request)

    text = ask(mcp, "trade_place", **CANDIDATE, order_type="BUY_LIMIT", volume=0.1, price=1.066, dry_run=False)

    assert "execution_status: accepted" in text
    assert "fill_status: not_filled" in text
    assert "order_status: working" in text
    assert "requested_price: 1.066" in text
    assert "\nprice:" not in text


def test_text_shows_the_verdict_and_the_levels_of_a_risk_check():
    text = ask(mcp, "trade_risk_analyze", **CANDIDATE, direction="long", entry=1.07, sizing=SIZING)

    evaluation = text[text.index("trade_evaluation:"):text.index("position_sizing:")]
    assert "\n  sl: 1.065" in evaluation
    assert "\n  tp: 1.08" in evaluation
    for verdict in ("candidate_valid: true", "candidate_status: valid", "sizing_eligible: true", "margin_free: "):
        assert verdict in text


def test_text_shows_how_much_an_event_matters_and_where_a_headline_leads(monkeypatch):
    tomorrow = (datetime.now(timezone.utc) + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    event = {"provider": "finviz", "source": "Economic Calendar", "kind": "economic_event", "scheduled_at": tomorrow, "timestamp_precision": "date_only"}
    monkeypatch.setattr(news_tool, "fetch_unified_news", lambda *_args, **_kwargs: {
        "success": True,
        "symbol": SYMBOL,
        "sources_used": ["finviz"],
        "related_news": [NewsItem(
            title="Euro slips", provider="finviz", source="Example", published_at=tomorrow - timedelta(days=2), url="https://example.org/a", relevance_score=3.2,
        ).to_dict()],
        "upcoming_events": [
            NewsItem(title="US CPI", metadata={"impact": "high"}, **event).to_dict(),
            NewsItem(title="Import prices", metadata={"impact": "low"}, **event).to_dict(),
        ],
    })

    rows = {line.split(",")[0].strip(): line for line in ask(mcp, "news", symbol=SYMBOL).splitlines()}

    assert ",high" in rows["US CPI"]
    assert ",low" in rows["Import prices"]
    assert "https://example.org/a" in rows["Euro slips"]


@pytest.mark.parametrize("name, arguments", [
    ("forecast_list_methods", {"limit": 3}),
    ("forecast_list_library_models", {"library": "native", "limit": 3}),
    ("support_resistance_levels", {"symbol": SYMBOL, "detail": "standard"}),
    ("trade_close", {"target": "pending", "close_all": True}),
    ("forecast_generate", {"symbol": SYMBOL, "detail": "full"}),
])
def test_mcp_prints_the_text_of_the_cli(monkeypatch, capsys, name, arguments):
    _json, mcp_text, cli_text = forms(
        monkeypatch, capsys, name, raw_answer(name, **arguments), arguments.get("detail", "compact"),
    )

    assert mcp_text == cli_text
