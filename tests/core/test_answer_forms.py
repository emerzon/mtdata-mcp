"""What the public tools say on a made-up terminal, as JSON and as the text of the CLI and of MCP."""

from __future__ import annotations

import argparse
import json
import re
from collections import namedtuple
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pytest
from mcp.server.fastmcp import FastMCP

from mtdata.bootstrap.settings import mt5_config
from mtdata.core import _mcp_tools
from mtdata.core import news as news_tool
from mtdata.core._mcp_instance import mcp
from mtdata.core.cli.api import _render_cli_result
from mtdata.core.output_serialization import sanitize_json
from mtdata.core.tool_texts import as_arguments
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
from tests.core._text_reader import fields_of_json, fields_of_text, shows

_mt5_stub = Terminal()

SYMBOL = "XRPUSD"
ONE = {"symbol": SYMBOL}
THREE = {"symbols": "XRPUSD,ETHUSD,BTCUSD"}
CANDIDATE = {"symbol": SYMBOL, "stop_loss": 1.065, "take_profit": 1.08}
SIZING = {"method": "fixed_fraction", "risk_pct": 1.0}
BARRIERS = {"kind": "tp_sl", "unit": "pct", "take_profit": 0.4, "stop_loss": 0.3}

# Calls of the tools that need no data from the web, as tool or as tool:variant.
CALLS = {
    "causal_discover_signals": THREE,
    "cointegration_test": THREE,
    "confluence_levels": ONE,
    "correlation_matrix": THREE,
    "cross_correlation": {"symbols": "XRPUSD,ETHUSD"},
    "data_fetch_candles": {**ONE, "limit": 4, "indicators": "rsi(14),macd,bbands"},
    "data_fetch_candles:summary": {**ONE, "limit": 50, "detail": "summary"},
    "data_fetch_ticks": {**ONE, "limit": 5},
    "data_fetch_ticks:summary": {**ONE, "limit": 50, "detail": "summary"},
    "denoise_describe": {"method": "ema"},
    "denoise_list_methods": {},
    "forecast_backtest_run": {**ONE, "steps": 5, "methods": "naive,drift"},
    "forecast_barrier_backtest": {**ONE, "barrier": BARRIERS, "steps": 10, "n_sims": 200},
    "forecast_barrier_optimize": {**ONE, "search_profile": "fast"},
    "forecast_barrier_prob": {**ONE, "barrier": BARRIERS},
    "forecast_conformal_intervals": {**ONE, "steps": 10, "horizon": 4, "method": "drift"},
    "forecast_generate": ONE,
    "forecast_generate:return": {**ONE, "quantity": "return", "horizon": 4},
    "forecast_generate:volatility": {**ONE, "quantity": "volatility", "method": "ensemble"},
    "forecast_list_library_models": {"library": "native", "limit": 5},
    "forecast_list_methods": {"limit": 6},
    "forecast_models_cleanup": {},
    "forecast_models_list": {},
    "forecast_task_list": {},
    "forecast_volatility_estimate": ONE,
    "indicators_describe": {"name": "rsi"},
    "indicators_list": {"limit": 5},
    "labels_triple_barrier": {**ONE, "barrier": BARRIERS, "limit": 8},
    "market_microstructure_analyze": ONE,
    "market_radar": THREE,
    "market_relative_strength": {"limit": 2},
    "market_scan": {"limit": 2},
    "market_snapshot": ONE,
    "market_status": {},
    "market_status:symbol": ONE,
    "market_status:symbols": {"symbol": "XRPUSD,NOPE"},
    "market_ticker": ONE,
    "options_barrier_price": {"spot": 100, "strike": 100, "barrier": 120, "maturity_days": 30, "volatility": 0.2},
    "options_provider_status": {},
    "outliers_detect": ONE,
    "patterns_detect": ONE,
    "patterns_detect:all": {**ONE, "mode": "all"},
    "patterns_detect:classic": {
        **ONE, "mode": "classic", "lookback": 500, "top_k": 10, "include_completed": True, "config": {"scan_historical": True},
    },
    "pivot_compute_points": ONE,
    "portfolio_risk_decompose": {"lookback": 300, "simulations": 500},
    "regime_detect": ONE,
    "regime_detect:hmm": {**ONE, "method": "hmm"},
    "report_generate": ONE,
    "seasonality_detect": ONE,
    "stationarity_test": ONE,
    "strategy_backtest": {**ONE, "lookback": 1000},
    "strategy_validate": {**ONE, "lookback": 1500, "strategy": "sma_cross"},
    "support_resistance_levels": ONE,
    "support_resistance_levels:standard": {**ONE, "detail": "standard"},
    "symbols_describe": ONE,
    "symbols_list": {"limit": 2},
    "symbols_top_markets": {"limit": 2},
    "temporal_analyze": ONE,
    "tools_list": {"detail": "compact"},  # At detail=full only the CLI has its own forms.
    "tools_list:standard": {"detail": "standard", "limit": 5},
    "trade_account_info": {},
    "trade_close": {"ticket": 70_001},
    "trade_close:pending": {"target": "pending", "close_all": True},
    "trade_execution_quality": {},
    "trade_get_open": {},
    "trade_get_pending": {},
    "trade_history": {},
    "trade_history:orders": {"history_kind": "orders", "limit": 5},
    "trade_idea_compose": ONE,
    "trade_journal_analyze": {},
    "trade_modify": {"ticket": 70_001, "stop_loss": 1.06},
    "trade_place": {**CANDIDATE, "volume": 0.1, "order_type": "BUY"},
    "trade_risk_analyze": {},
    "trade_risk_analyze:candidate": {**CANDIDATE, "direction": "long", "entry": 1.07, "sizing": SIZING},
    "trade_session_context": ONE,
    "trade_stress_test": {"shock_pct": -2},
    "trade_var_cvar_calculate": {"lookback": 300},
    "volatility_term_structure": ONE,
    "volume_profile_levels": {**ONE, "timeframe": "M1", "lookback": 60},
    "wait_event": {"max_wait_seconds": 1},
}
NOT_CALLED = {
    "asset_performance", "calendar", "equity_profile", "news", "options_chain", "options_expirations",
    "options_heston_calibrate", "screener",  # need the web
    "forecast_models_delete", "forecast_optimize_hints", "forecast_task_cancel", "forecast_task_cancel_all",
    "forecast_task_status", "forecast_task_wait", "forecast_train", "forecast_tune_genetic", "forecast_tune_optuna",
    "market_depth_fetch",  # need a stored model, a running job, more time, or a broker with an order book
}
# The compact text has at most 3,000 characters, but these answers have more to say.
LONGEST = {
    "patterns_detect:all": 4_500,
    "strategy_backtest": 3_300,
    "tools_list": 9_500,
    "trade_history": 5_000,
}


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
        # The one difference that is wanted: the CLI speaks of --detail full where MCP clients read detail=full.
        return as_arguments(capsys.readouterr().out.strip())

    return Forms(strict_json(of_mcp(True)), strict_json(of_cli(True)), of_mcp(False), of_cli(False))


def strict_json(text):
    def refuse(token):
        raise ValueError(f"{token} is not JSON")

    return json.loads(text, parse_constant=refuse)


@pytest.mark.parametrize("call", CALLS)
def test_json_and_both_texts_say_the_same(monkeypatch, capsys, call):
    name, arguments = call.split(":")[0], CALLS[call]
    takes_detail = "detail" in mcp._tool_manager.get_tool(name).parameters["properties"].keys() - arguments.keys()
    for detail in ["compact", "full"] if takes_detail else [arguments.get("detail", "compact")]:
        raw = raw_answer(name, **{**arguments, "detail": detail} if takes_detail else arguments)

        answer = forms(monkeypatch, capsys, name, raw, detail)

        assert "error" not in answer.mcp_json
        assert_all_say_the_same(answer)
        assert names_that_cannot_be_selected(name, raw, answer) == []
        assert not re.search(r"(?<![\w-])--[a-z]|mtdata-cli", answer.mcp_text)  # Only the command line knows these.
        if detail == "compact":
            assert len(answer.mcp_text) <= LONGEST.get(call, 3_000)
        if detail == "full":
            assert names_lost(sanitize_json(raw), answer.mcp_json) <= {"data_stale", "freshness"}  # in meta.freshness


@pytest.mark.parametrize("name, arguments", [
    ("market_status", {"symbol": "NOPE", "detail": "full"}),
    ("temporal_analyze", {"symbol": SYMBOL, "offset": -1}),
    ("data_fetch_candles", {"symbol": SYMBOL, "start": "2099-01-01"}),
    ("trade_history", {"start": "2099-01-01"}),
    ("trade_place", {**CANDIDATE, "volume": 1_000.0, "order_type": "BUY"}),
    ("trade_risk_analyze", {**CANDIDATE, "stop_loss": 1.075, "direction": "long", "entry": 1.07, "sizing": SIZING}),
])
def test_an_error_is_the_same_in_every_form(monkeypatch, capsys, name, arguments):
    answer = forms(monkeypatch, capsys, name, raw_answer(name, **arguments), arguments.get("detail", "compact"))

    assert answer.mcp_json["success"] is False
    assert answer.mcp_json.keys() >= {"error", "error_code", "request_id"}
    assert_all_say_the_same(answer)


@pytest.mark.parametrize("zone, ending", [("UTC", "Z"), ("Etc/UTC", "Z"), ("Africa/Abidjan", "+00:00"), ("Asia/Tokyo", "+09:00")])
def test_clocks_are_written_like_all_times_wherever_the_computer_is(monkeypatch, zone, ending):
    """The other tests see only the time zone of the computer that they run on."""
    monkeypatch.setattr(mt5_config, "client_tz_name", zone)
    monkeypatch.setattr(mt5_config, "server_tz_name", zone)

    context = raw_answer("market_status", symbol=SYMBOL, detail="full")["timezone_context"]
    of_client = raw_answer("market_status", symbol=SYMBOL, timezone_display="local", detail="full")["timezone_context"]["market_now"]
    exchanges = raw_answer("market_status", timezone_display="server")["markets"]

    clocks = [context["client_now"], context["server_now"], context["market_now"], of_client]
    clocks += [market[name] for market in exchanges for name in ("display_time", "next_open", "next_close") if name in market]
    assert [clock for clock in clocks if not re.fullmatch(r"[\d-]{10}T\d\d:\d\d:\d\d" + re.escape(ending), clock)] == []


@pytest.mark.parametrize(
    "name", ["confluence_levels", "market_ticker", "pivot_compute_points", "symbols_describe", "temporal_analyze"],
)
def test_times_are_utc_unless_the_user_sets_a_time_zone(monkeypatch, name):
    """These tools took the clock of the PC, so their hours and periods did not fit those of all other tools."""
    monkeypatch.setattr(mt5_config, "client_tz_name", None)
    monkeypatch.setattr("mtdata.bootstrap.settings._detect_local_client_tz", lambda: ZoneInfo("America/Chicago"))

    for detail in ("compact", "full"):
        assert not re.search(r"\d\d:\d\d-0[56]:00", json.dumps(json_answer(name, symbol=SYMBOL, detail=detail)))
    monkeypatch.setattr(mt5_config, "client_tz_name", "America/Chicago")
    assert re.search(r"\d\d:\d\d-0[56]:00", json.dumps(json_answer(name, symbol=SYMBOL, detail="full")))


def test_no_tool_is_forgotten():
    tools = {tool.name for tool in mcp._tool_manager.list_tools()}

    assert tools - {call.split(":")[0] for call in CALLS} - NOT_CALLED == set()


def assert_all_say_the_same(answer):
    assert answer.mcp_json == answer.cli_json
    assert answer.mcp_text == answer.cli_text
    values, shown = dict(fields_of_json(answer.mcp_json)), fields_of_text(answer.mcp_text)
    assert [place for place in values if place not in shown] == []
    assert [place for place, value in values.items() if not shows(shown[place], value)] == []
    assert [place for place, value in values.items() if is_a_number_as_text(place, value)] == []
    assert [place for place, value in values.items() if is_an_age_with_decimals(place, value)] == []
    # The hours of an exchange are in its own time, which in London is the same as UTC in winter.
    assert [place for place, value in values.items() if "+00:00" in str(value) and "markets[" not in place] == []


def names_that_cannot_be_selected(name, raw, answer):
    """Whoever reads a name in an answer may ask for this field alone in the next call."""
    places = {*dict(fields_of_json(answer.mcp_json)), *fields_of_text(answer.mcp_text)}
    names = {re.sub(r"\[\d+\](\.items(?=\[|$))?", "", place) for place in places}
    selections = {
        field: _mcp_tools._select_output_fields(
            answer.mcp_json, field, tool_name=name, fuller_forms=lambda: [sanitize_json(raw)],
        ) for field in names
    }
    return sorted(field for field, selection in selections.items() if "unresolved_output_fields" in selection)


def is_a_number_as_text(place, value):
    looks = isinstance(value, str) and re.fullmatch(r"-?\d+(\.\d+)?|nan|inf|true|false", value.lower())
    return looks and not place.endswith(("_exact", "version", "_id"))  # A random id can consist of digits alone.


def is_an_age_with_decimals(place, value):
    return place.endswith("age_seconds") and isinstance(value, float) and value > 1 and value % 1 > 0


def names_lost(raw, full):
    """What a tool returned, but its public answer holds neither at the same place nor in any section."""
    held = list(values_of(full))
    return {
        name for name, value in raw.items()
        if name not in full and value is not None and not all(item in held for item in [*values_of(value)] or [value])
    }


def values_of(answer):
    """All values of an answer, those of its sections included."""
    items = answer.values() if isinstance(answer, dict) else answer if isinstance(answer, list) else ()
    for item in items:
        yield item
        yield from values_of(item)


def test_text_tells_a_working_limit_order_from_a_filled_one(terminal):
    terminal.reply = lambda request: Result(10009, 0, 95_001, request["volume"], 0.0, 0.0, 0.0, "", 7, 0, request)

    text = text_answer("trade_place", **CANDIDATE, order_type="BUY_LIMIT", volume=0.1, price=1.066, dry_run=False)

    assert "\nticket: 95001\n" in text and "\nprice: 1.066\n" in text and "\norder_status: working\n" in text
    assert "deal" not in text and "slippage" not in text


def test_an_order_without_protection_says_so_in_codes(monkeypatch):
    """The made-up broker fills the order, but shows no position for it."""
    monkeypatch.setattr("mtdata.core.trading.protection._POSITION_WAITS", (0.0,))

    answer = json_answer("trade_place", **CANDIDATE, order_type="BUY", volume=0.1, dry_run=False)

    assert (answer["error_code"], answer["protection_status"]) == ("protection_not_verified", "protection_unverified")
    assert "trade_get_open" in answer["remediation"] and "stop_loss=1.065" in answer["remediation"]
    assert [warning["code"] for warning in answer["warnings"]] == ["guardrails_not_configured"]


def test_a_warning_without_a_code_of_its_own_gets_none(terminal):
    long_ago = int(terminal.opened) - 30 * 86_400
    terminal.positions = [row._replace(time=long_ago, time_msc=long_ago * 1000) for row in terminal.positions]

    (warning,) = json_answer("trade_history")["warnings"]

    assert warning["message"].startswith("The default 7-day history window") and "code" not in warning


@pytest.mark.parametrize("detail", ["compact", "full"])
def test_equal_warnings_about_two_positions_are_both_shown(terminal, detail):
    terminal.positions = [position._replace(type=7) for position in terminal.positions]

    warnings = json_answer("trade_stress_test", shock_pct=-2, detail=detail)["warnings"]

    assert [warning["ticket"] for warning in warnings] == [70_001, 70_002]
    assert {warning["message"] for warning in warnings} == {"Unable to determine position side."}


def test_text_of_a_risk_check_begins_with_the_verdict_and_the_volume():
    text = text_answer("trade_risk_analyze", **CANDIDATE, direction="long", entry=1.07, sizing=SIZING)

    assert text.startswith("success: true\ncandidate_valid: true\nsizing_eligible: true\nposition_sizing:\n  suggested_volume: 0.")
    for line in ("  sl: 1.065", "  tp: 1.08", "  margin_free: ", "as_of: "):
        assert f"\n{line}" in text


def test_text_shows_how_much_an_event_matters_and_where_a_headline_leads(monkeypatch):
    tomorrow = (datetime.now(timezone.utc) + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    event = {
        "provider": "finviz", "source": "Economic Calendar", "kind": "economic_event", "scheduled_at": tomorrow,
        "timestamp_precision": "date_only",
    }
    monkeypatch.setattr(news_tool, "fetch_unified_news", lambda *_args, **_kwargs: {
        "success": True,
        "symbol": SYMBOL,
        "sources_used": ["finviz"],
        "related_news": [NewsItem(
            title="Euro slips", provider="finviz", source="Example", published_at=tomorrow - timedelta(days=2),
            url="https://example.org/a", relevance_score=3.2,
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


@pytest.mark.parametrize("age, codes", [(25, []), (120, ["data_delayed"]), (700, ["data_stale"])])
@pytest.mark.parametrize("name", ["market_ticker", "market_snapshot", "symbols_describe"])
def test_a_quote_older_than_a_minute_has_one_warning_and_the_same_code_in_every_tool(terminal, name, age, codes):
    terminal.quote_age = age
    only = {"sections": "quote,status"} if name == "market_snapshot" else {}

    warnings = json_answer(name, symbol=SYMBOL, **only).get("warnings", [])

    assert [warning["code"] for warning in warnings] == codes
    assert not any("is live" in warning["message"] for warning in warnings)


def test_the_change_of_today_has_a_name_of_its_own():
    """symbols_describe called it price_change_pct, the name that scans use for the last complete bar. On daily bars that
    is yesterday, so one tool showed a rise and the other a fall."""
    described = json_answer("symbols_describe", symbol=SYMBOL)["details"]

    assert "day_change_pct" in described and "price_change_pct" not in described
    assert "price_change_pct" in json_answer("market_scan", symbols=SYMBOL, timeframe="D1")["data"][0]


def test_a_session_warns_once_about_an_old_quote(terminal):
    terminal.quote_age = 120

    answer = json_answer("trade_session_context", symbol=SYMBOL)

    assert [warning["code"] for warning in answer["quote"]["warnings"]] == ["data_delayed"]
    assert answer["quote_quality"]["freshness_status"] == "delayed"
    assert "warnings" not in answer["quote_quality"]
    assert "warnings" not in answer


def test_zeros_that_explain_an_empty_result_are_shown(monkeypatch, terminal):
    monkeypatch.setattr("mtdata.services.data_service.ticks.FETCH_RETRY_DELAY", 0.0)
    for request in ("copy_ticks_from", "copy_ticks_range"):  # a broker that keeps no old quotes
        monkeypatch.setattr(terminal, request, lambda *_args: np.array([], dtype=TICK_TYPE))

    answer = json_answer("trade_execution_quality")

    assert answer["fills_without_quote"] == answer["fills"] > 0
    assert {row["measured"] for row in answer["slippage"] if row["kind"] == "market"} == {0}


def test_a_portfolio_names_its_symbols_only_if_some_are_missing():
    answer = json_answer("portfolio_risk_decompose", lookback=300, simulations=500)

    assert answer["summary"]["symbols"] == 2
    assert "symbols_modeled" not in answer["data_quality"]


def test_the_sentences_of_a_report_show_its_prices_exactly():
    report = json_answer("report_generate", symbol=SYMBOL, template="basic", include_sections="pivot", detail="standard")

    pivot = report["summary_structured"]["pivot"]
    sentence = next(line for line in report["summary"] if line.startswith("pivot "))
    assert f"PP={pivot['PP']} (R1={pivot['R1']}, S1={pivot['S1']})" in sentence


def test_the_sentences_of_a_report_round_what_is_only_an_estimate():
    report = json_answer(
        "report_generate", symbol=SYMBOL, template="basic", include_sections="context,volatility", detail="standard",
    )

    estimates = {line.split("=")[0]: line.split("=")[1] for line in report["summary"] if "RSI=" in line or "sigma=" in line}
    assert estimates.keys() == {"RSI", "h12 sigma"}
    assert all(len(number.replace(".", "").lstrip("0")) <= 3 for number in estimates.values())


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


@pytest.mark.parametrize("name, field", [
    ("market_ticker", "bid"), ("market_snapshot", "snapshot.bid"), ("trade_session_context", "quote.bid"),
])
def test_a_selected_price_comes_with_the_warning_about_its_quote(terminal, name, field):
    terminal.quote_age = 120

    text = text_answer(name, symbol=SYMBOL, output_fields=field)

    assert "bid: 1.06998" in text
    assert "usable_for_live_trading: false" in text
    assert "data_delayed" in text


def test_a_selection_finds_what_only_the_full_answer_has():
    selected = json_answer("market_ticker", symbol=SYMBOL, output_fields="point,meta.source.server")

    assert selected["point"] == 0.00001
    assert selected["meta"]["source"] == {"server": "Fake-Demo"}
    assert selected["usable_for_live_trading"] is True
    assert "point" not in json_answer("market_ticker", symbol=SYMBOL)
