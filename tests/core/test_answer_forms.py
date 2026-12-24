"""What the public tools say on a made-up terminal, as JSON and as the text of the CLI and of MCP."""

from __future__ import annotations

import argparse
import json
from collections import namedtuple
from copy import deepcopy
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from mcp.server.fastmcp import FastMCP

from mtdata.core import _mcp_tools
from mtdata.core import news as news_tool
from mtdata.core.cli.api import _render_cli_result
from mtdata.core.output_serialization import sanitize_json
from mtdata.services.unified_news import NewsItem
from tests.core._terminal import (
    TICK_TYPE,
    Result,
    Terminal,
    connect,
    json_answer,
    raw_answer,
    text_answer,
)

_mt5_stub = Terminal()

SYMBOL = "XRPUSD"
CANDIDATE = {"symbol": SYMBOL, "stop_loss": 1.065, "take_profit": 1.08}
SIZING = {"method": "fixed_fraction", "risk_pct": 1.0}


@pytest.fixture(autouse=True)
def terminal(monkeypatch):
    return connect(monkeypatch, _mt5_stub)


Forms = namedtuple("Forms", "mcp_json cli_json mcp_text cli_text")


def forms(monkeypatch, capsys, name, raw, detail="compact"):
    """One answer as an MCP client and a user of the CLI get it."""
    server = FastMCP("one answer")
    monkeypatch.setattr(_mcp_tools, "_ORIG_TOOL_DECORATOR", server.tool)
    monkeypatch.setattr(_mcp_tools, "_upsert_tool_registration", lambda *_args, **_kwargs: None)

    def tool(detail: str = "compact"):
        return deepcopy(raw)

    tool.__name__ = name
    _mcp_tools._recording_tool_decorator()(tool)

    def of_mcp(as_json):
        return text_answer(name, server, detail=detail, json=as_json)

    def of_cli(as_json):
        _render_cli_result(deepcopy(raw), args=argparse.Namespace(detail=detail, json=as_json), cmd_name=name)
        return capsys.readouterr().out.strip()

    return Forms(strict_json(of_mcp(True)), strict_json(of_cli(True)), of_mcp(False), of_cli(False))


def strict_json(text):
    def refuse(token):
        raise ValueError(f"{token} is not JSON")

    return json.loads(text, parse_constant=refuse)


def test_text_tells_a_working_limit_order_from_a_filled_one(terminal):
    terminal.reply = lambda request: Result(10009, 0, 95_001, request["volume"], 0.0, 0.0, 0.0, "", 7, 0, request)

    text = text_answer("trade_place", **CANDIDATE, order_type="BUY_LIMIT", volume=0.1, price=1.066, dry_run=False)

    assert "execution_status: accepted" in text
    assert "fill_status: not_filled" in text
    assert "order_status: working" in text
    assert "requested_price: 1.066" in text
    assert "\nprice:" not in text


def test_an_order_without_protection_says_so_in_codes():
    """The made-up broker fills the order, but shows no position for it."""
    answer = json_answer("trade_place", **CANDIDATE, order_type="BUY", volume=0.1, dry_run=False)

    assert [warning["code"] for warning in answer["warnings"]] == [
        "protection_unverified", "auto_close_failed", "guardrails_not_configured",
    ]
    assert all(warning["message"] for warning in answer["warnings"])


def test_a_warning_without_a_code_of_its_own_gets_none():
    answer = json_answer("trade_place", **CANDIDATE, order_type="BUY", volume=0.1, dry_run=True)

    assert answer["warnings"][0]["message"].startswith("Dry run only.")
    assert all("code" not in warning for warning in answer["warnings"])


def test_text_shows_the_verdict_and_the_levels_of_a_risk_check():
    text = text_answer("trade_risk_analyze", **CANDIDATE, direction="long", entry=1.07, sizing=SIZING)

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

    rows = {line.split(",")[0].strip(): line for line in text_answer("news", symbol=SYMBOL).splitlines()}

    assert ",high" in rows["US CPI"]
    assert ",low" in rows["Import prices"]
    assert "https://example.org/a" in rows["Euro slips"]


@pytest.mark.parametrize("age, code", [(25, "quote_not_live"), (120, "data_delayed"), (700, "data_stale")])
@pytest.mark.parametrize("name", ["market_ticker", "market_status", "market_snapshot", "symbols_describe"])
def test_an_old_quote_has_one_warning_and_the_same_code_in_every_tool(terminal, name, age, code):
    terminal.quote_age = age
    only = {"sections": "quote,status"} if name == "market_snapshot" else {}

    warnings = json_answer(name, symbol=SYMBOL, **only)["warnings"]

    assert [warning["code"] for warning in warnings] == [code]
    assert "is live" not in warnings[0]["message"]


def test_a_session_warns_once_about_an_old_quote(terminal):
    terminal.quote_age = 120

    answer = json_answer("trade_session_context", symbol=SYMBOL)

    assert [warning["code"] for warning in answer["quote"]["warnings"]] == ["data_delayed"]
    assert "warnings" not in answer["quote_quality"]


def test_zeros_that_explain_an_empty_result_are_shown(monkeypatch, terminal):
    monkeypatch.setattr("mtdata.services.data_service.ticks.FETCH_RETRY_DELAY", 0.0)
    for request in ("copy_ticks_from", "copy_ticks_range"):  # a broker that keeps no old quotes
        monkeypatch.setattr(terminal, request, lambda *_args: np.array([], dtype=TICK_TYPE))

    answer = json_answer("trade_execution_quality")

    assert answer["sample"]["matched_fills"] == 0
    assert answer["data_quality"]["benchmark"]["arrival_quote_coverage"] == 0


def test_a_portfolio_names_its_symbols_only_if_some_are_missing():
    answer = json_answer("portfolio_risk_decompose", lookback=300, simulations=500)

    assert answer["summary"]["symbols"] == 2
    assert "symbols_modeled" not in answer["data_quality"]


def test_the_sentences_of_a_report_show_its_prices_exactly():
    report = json_answer("report_generate", symbol=SYMBOL, template="basic", include_sections="pivot", detail="standard")

    pivot = report["summary_structured"]["pivot"]
    sentence = next(line for line in report["summary"] if line.startswith("pivot "))
    assert f"PP={pivot['PP']} (R1={pivot['R1']}, S1={pivot['S1']})" in sentence


def values_of(answer):
    """All values of an answer, those of its sections included."""
    items = answer.values() if isinstance(answer, dict) else answer if isinstance(answer, list) else ()
    for item in items:
        yield item
        yield from values_of(item)


@pytest.mark.parametrize("name, arguments", [
    ("data_fetch_candles", {"symbol": SYMBOL, "limit": 3}),
    ("data_fetch_ticks", {"symbol": SYMBOL, "limit": 3}),
    ("market_ticker", {"symbol": SYMBOL}),
    ("trade_get_open", {}),
    ("trade_history", {"limit": 3}),
])
def test_the_full_answer_loses_nothing_that_the_tool_returned(name, arguments):
    raw = sanitize_json(raw_answer(name, **arguments, detail="full"))

    full = _mcp_tools.shape_public_tool_output(raw, tool_name=name, detail="full")

    held = list(values_of(full))
    lost = {
        key for key, value in raw.items()
        if key not in full and value is not None and not all(item in held for item in [*values_of(value)] or [value])
    }
    assert lost <= {"data_stale", "freshness"}  # meta.freshness.status says both


@pytest.mark.parametrize("name, arguments, fields", [
    ("market_ticker", {"symbol": SYMBOL}, "bid,ask"),
    ("market_status", {}, "markets"),
    ("market_snapshot", {"symbol": SYMBOL}, "snapshot"),
    ("symbols_describe", {"symbol": SYMBOL}, "details"),
    ("trade_history", {}, "items"),
])
def test_a_selection_is_a_part_of_the_default_answer(name, arguments, fields):
    raw = raw_answer(name, **arguments)

    default = _mcp_tools.shape_public_tool_output(raw, tool_name=name)
    selected = _mcp_tools.shape_public_tool_output(raw, tool_name=name, output_fields=fields)

    assert set(fields.split(",")) <= selected.keys() <= default.keys()
    assert all(default[key] == value for key, value in selected.items())


def test_a_selection_finds_what_only_the_full_answer_has():
    selected = json_answer("market_ticker", symbol=SYMBOL, output_fields="point,meta.source.server")

    assert selected["point"] == 0.00001
    assert selected["meta"]["source"] == {"server": "Fake-Demo"}
    assert selected["usable_for_live_trading"] is True
    assert "point" not in json_answer("market_ticker", symbol=SYMBOL)


@pytest.mark.parametrize("name, arguments", [
    ("forecast_backtest_run", {"symbol": SYMBOL, "steps": 5, "methods": ["naive", "drift"], "detail": "full"}),
    ("forecast_generate", {"symbol": SYMBOL, "detail": "full"}),
    ("forecast_list_methods", {"limit": 3}),
    ("forecast_list_library_models", {"library": "native", "limit": 3}),
    ("support_resistance_levels", {"symbol": SYMBOL, "detail": "standard"}),
    ("trade_close", {"target": "pending", "close_all": True}),
    ("trade_get_open", {"detail": "full"}),
])
def test_mcp_and_cli_give_the_same_answer(monkeypatch, capsys, name, arguments):
    answer = forms(monkeypatch, capsys, name, raw_answer(name, **arguments), arguments.get("detail", "compact"))

    assert answer.mcp_text == answer.cli_text
    assert answer.mcp_json == answer.cli_json
