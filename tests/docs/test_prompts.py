"""The prompts of agents that trade live."""

from __future__ import annotations

import ast
import json
import re
from functools import cache
from pathlib import Path
from typing import Any

import pytest

from mtdata.bootstrap.tools import bootstrap_tools
from mtdata.core.schema_attach import get_public_tool_schemas
from mtdata.core.trading.use_cases.keys import shared_store
from mtdata.shared.error_envelope import is_wrong_request
from tests.core._terminal import json_answer
from tests.trading._broker import BUY, Broker
from tests.trading.ideas._market import add_bars

ROOT = Path(__file__).resolve().parents[2]
PROMPTS = ROOT / "prompts"

NAMES = [path.stem for path in sorted(PROMPTS.glob("*.md"))]
# What the words in capitals stand for, on the broker below. A prompt may not use others without a word.
VALUES = {
    "SYMBOL": "EURUSD", "HIGHER_TF": "H4", "PRIMARY_TF": "H1", "EXECUTION_TF": "M15", "TRADING_MODE": "intraday",
    "ENTRY": 1.083, "STOP": 1.08, "TARGET": 1.09, "VOLUME": 0.05, "TICKET": 1001, "ORDER_TICKET": 1003,
    "DAY_START": "2026-12-21T22:00:00Z", "true": True, "false": False,
}
# What a tool needs if a prompt only names it.
NEEDED: dict[str, dict[str, Any]] = {
    "correlation_matrix": {"symbols": "EURUSD,GBPUSD"}, "cross_correlation": {"symbols": "EURUSD,GBPUSD"},
    "equity_profile": {"symbol": "AAPL"}, "options_chain": {"symbol": "AAPL"}, "indicators_describe": {"name": "rsi"},
    "forecast_barrier_prob": {"barrier": {"unit": "price", "take_profit": 1.09, "stop_loss": 1.08}},
    "forecast_backtest_run": {"steps": 5},  # as many are enough here
    "trade_close": {"ticket": 1001}, "trade_modify": {"ticket": 1001, "stop_loss": 1.081}, "trade_stress_test": {"shock_pct": -2},
    "trade_place": {"volume": 0.05, "order_type": "BUY", "stop_loss": 1.08}, "wait_event": {"timeframe": "M15"},
}
# These need the web, or a setting that is off by default.
WITHOUT_ANSWER = {"asset_performance", "calendar", "equity_profile", "market_depth_fetch", "options_chain"}


def stage(patch: pytest.MonkeyPatch) -> Broker:
    """EURUSD at 1.0850 with a position and a waiting order, GBPUSD with a position without a stop, and a past."""
    broker = Broker().add(price=1.085).add("GBPUSD", price=1.25).install(patch)
    patch.setattr("mtdata.core.data.wait_events.loop.pause", broker.wait)
    for symbol in ("EURUSD", "GBPUSD"):
        for timeframe in (1, 5, 15, 16385, 16388, 16408):
            add_bars(broker, symbol, timeframe)
    broker.open(BUY, 0.1, 1.084, sl=1.08, tp=1.09)
    broker.open(BUY, 0.1, 1.24, symbol="GBPUSD", magic=77)
    broker.orders.append(broker._order(broker._next(), 2, "EURUSD", 0.1, price_open=1.083, sl=1.08, tp=1.09, magic=77))
    for hour in range(6):
        broker.traded(f"2026-12-22 0{hour}:30", 10.0 + hour)
        broker.traded(f"2026-12-21 1{hour}:30", -9.0 - hour)
    broker.booked(8, -1.5)
    return broker


@cache
def code_in(name: str) -> list[str]:
    """The pieces of code in a prompt, blocks first, with real values for its parameters."""
    text = (PROMPTS / f"{name}.md").read_text(encoding="utf-8")
    text = text.replace("{{SYMBOL}}", "EURUSD").replace("{{MAX_TOTAL_LOTS}}", "1")
    block = re.compile(r"```\w*\n(.*?)```", re.S)
    return [*block.findall(text), *re.findall(r"`([^`]+)`", block.sub("", text))]


@cache
def calls_in(name: str) -> list[tuple[str, dict[str, Any]]]:
    """The tools that a prompt calls or names, each with its arguments. An example of an order counts as one, too."""
    bootstrap_tools()
    schemas, calls = get_public_tool_schemas(), []
    for code in code_in(name):
        try:
            nodes = [node.value for node in ast.parse(code).body if isinstance(node, ast.Expr)]
        except SyntaxError:
            continue
        for node in nodes:
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in schemas:
                assert not node.args, f"{name}: {code}"
                tool, given = node.func.id, {keyword.arg: keyword.value for keyword in node.keywords}
            elif isinstance(node, ast.Dict) and '"order_type"' in code:
                tool, given = "trade_place", {key.value: value for key, value in zip(node.keys, node.values)}
            elif isinstance(node, ast.Name) and node.id in schemas:
                tool, given = node.id, {}
            else:
                continue
            values = {key: eval(compile(ast.Expression(value), name, "eval"), {}, VALUES) for key, value in given.items()}
            symbol = {"symbol": "EURUSD"} if "symbol" in schemas[tool].get("required", ()) else {}
            calls.append((tool, {**symbol, **(NEEDED.get(tool, {}) if not given else {}), **values}))
    return calls


@cache
def _answer(tool: str, arguments: str) -> dict[str, Any]:
    if "idempotency_key" in arguments:
        shared_store().clear()
    with pytest.MonkeyPatch.context() as patch:
        stage(patch)
        return json_answer(tool, **json.loads(arguments))


def answer_to(tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """What an MCP client gets for a call on a fresh broker."""
    return _answer(tool, json.dumps(arguments, sort_keys=True, default=str))


@pytest.mark.parametrize("name", NAMES)
def test_every_call_in_a_prompt_works(name):
    """trader.md had three dots for the risk of a trade, and timeframes that nobody could fill in."""
    refused = {}
    for tool, arguments in calls_in(name):
        answer = answer_to(tool, arguments)
        if not answer.get("success") and (tool not in WITHOUT_ANSWER or is_wrong_request(answer["error_code"])):
            refused[tool, str(arguments)] = answer.get("error")
    assert refused == {}


def test_trader_sends_its_order_with_the_second_call_and_only_once():
    """Nothing in trader.md said that an order needs dry_run=false."""
    preview, live = (arguments for tool, arguments in calls_in("trader") if tool == "trade_place" and "take_profit" in arguments)
    assert preview.items() < live.items()
    shared_store().clear()
    with pytest.MonkeyPatch.context() as patch:
        broker = stage(patch)
        assert json_answer("trade_place", **preview)["preview_ok"] is True and broker.sent == []
        assert json_answer("trade_place", **live)["success"] is True
        assert json_answer("trade_place", **live)["duplicate"] is True
        assert len(broker.sent) == 1 and broker.book[-1] == ("BUY", 0.05, 1.08, 1.09)


@pytest.mark.parametrize("name", NAMES)
def test_every_prompt_has_the_risk_limits_of_the_playbook(name):
    """trader.md had none, and the daily limit counted from the balance in one place and from the equity in the others."""
    limits = {}
    for prompt in (name, "mtdata_tool_playbook"):
        text = (PROMPTS / f"{prompt}.md").read_text(encoding="utf-8")
        found = re.findall(r"([\d.]+)% of (?:the |current |day-start )*(equity|balance)", text)
        limits[prompt] = {(float(percent), base) for percent, base in found}
    allowed = limits.pop("mtdata_tool_playbook")
    assert allowed == {(0.5, "equity"), (1.0, "equity"), (3.0, "equity"), (2.0, "balance")}
    assert all(allowed >= found >= allowed - {(3.0, "equity")} for found in limits.values()), limits
    sizes = [arguments["sizing"]["risk_pct"] for _, arguments in calls_in(name) if "sizing" in arguments]
    assert all(0.0 < size <= 0.5 for size in sizes)


def test_the_loss_of_the_day_counts_from_midnight_at_the_broker():
    """No answer seems to say when that is, and at midnight UTC two hours of losses are missing."""
    calls = [arguments for _, arguments in calls_in("trader")]
    running = next(arguments for arguments in calls if arguments.get("timeframe") == "D1")
    since = next(arguments for arguments in calls if "start" in arguments)
    began = answer_to("data_fetch_candles", running)["data"][0]["time"]
    assert began == VALUES["DAY_START"].replace(":00Z", "Z") == "2026-12-21T22:00Z"
    # Six wins of 10 to 15 since then. The losses are from the afternoon before.
    assert answer_to("trade_history", since)["summary"]["net_pnl"] == 75.0


def test_calls_in_prompts_name_arguments_that_the_tools_have():
    """Two agents asked for a position size with names that the tool did not have, and got none without a word."""
    bootstrap_tools()
    schemas, calls, wrong = get_public_tool_schemas(), 0, []
    for prompt in PROMPTS.glob("*.md"):
        text = re.sub(r'"[^"\n]*"', '""', prompt.read_text(encoding="utf-8"))
        for tool, arguments in re.findall(r"\b(\w+)\(([^()]*)\)", text):
            if tool in schemas:
                calls += 1
                names = re.findall(r"(\w+)\s*=", arguments)
                wrong += [(prompt.name, tool, name) for name in names if name not in schemas[tool]["properties"]]
    assert wrong == []
    assert calls > 30


def test_names_in_prompts_are_tools_parameters_or_fields_of_answers():
    """Everything that begins like the name of a tool, and everything that is set to a value."""
    bootstrap_tools()
    schemas = get_public_tool_schemas()
    known = schemas.keys() | {name for schema in schemas.values() for name in schema["properties"]}
    source = "".join(path.read_text(encoding="utf-8") for path in (ROOT / "src").rglob("*.py"))
    like_tools = "|".join(sorted({name.split("_")[0] for name in schemas}))
    wrong, found = [], 0
    for prompt in PROMPTS.glob("*.md"):
        text = prompt.read_text(encoding="utf-8")
        names = {*re.findall(rf"\b(?:{like_tools})_[a-z0-9_]+\b", text), *re.findall(r"`([a-z]\w*)=", text)}
        found += len(names)
        wrong += [(prompt.name, name) for name in names if name not in known and f'"{name}"' not in source]
    assert wrong == []
    assert found > 100
