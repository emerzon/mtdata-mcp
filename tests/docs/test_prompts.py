"""The prompts of agents that trade live."""

from __future__ import annotations

import ast
import json
import re
from functools import cache
from pathlib import Path
from typing import Any, Iterator

import jsonschema
import pytest

from mtdata.bootstrap.tools import bootstrap_tools
from mtdata.core.schema_attach import get_public_tool_schemas
from mtdata.core.trading.use_cases.keys import shared_store
from tests._terminal import SECONDS
from tests.core._terminal import json_answer
from tests.trading._broker import BUY, Broker
from tests.trading.ideas._market import add_bars

PROMPTS = Path(__file__).resolve().parents[2] / "prompts"

NAMES = [path.stem for path in sorted(PROMPTS.glob("*.md"))]
BLOCK = re.compile(r"```\w*\n(.*?)```", re.S)
# What the words in capitals stand for, on the broker below. A prompt may not use others without a word.
VALUES = {
    "SYMBOL": "EURUSD", "HIGHER_TF": "H4", "PRIMARY_TF": "H1", "EXECUTION_TF": "M15", "TRADING_MODE": "intraday",
    "ENTRY": 1.083, "STOP": 1.08, "TARGET": 1.09, "VOLUME": 0.05, "TICKET": 1001, "ORDER_TICKET": 1003,
    "true": True, "false": False,
}
# What a tool needs if a prompt only names it.
NEEDED: dict[str, dict[str, Any]] = {
    "correlation_matrix": {"symbols": "EURUSD,GBPUSD"}, "cross_correlation": {"symbols": "EURUSD,GBPUSD"},
    "forecast_barrier_prob": {"barrier": {"unit": "price", "take_profit": 1.09, "stop_loss": 1.08}},
    "indicators_describe": {"name": "rsi"}, "market_status": {"symbol": "EURUSD"},
    "trade_stress_test": {"shock_pct": -2}, "wait_event": {"timeframe": "M15"},
    "trade_close": {"ticket": 1001}, "trade_modify": {"ticket": 1001, "stop_loss": 1.081},
    "trade_place": {"volume": 0.05, "order_type": "BUY", "stop_loss": 1.08},
}
FASTER = {"forecast_backtest_run": {"steps": 5}}  # Its answer has the same fields as after 50.
# These need the web, or a setting that is off by default. They are not called.
WITHOUT_ANSWER = {"asset_performance", "calendar", "equity_profile", "market_depth_fetch", "news", "options_chain"}
# Words of the prompts' own: states, setups, and what an agent reports.
OWN = {
    "armed", "blocked", "boundary_test", "breach", "candidate", "cooldown", "emergency", "healthy", "observe",
    "range_valid",
    "boundary_rejection", "breakout_retest", "liquidity_momentum_continuation", "sweep_reclaim", "trend_pullback",
    "bearish", "bullish", "mixed", "none", "unclear", "intraday", "scalp", "swing", "warning",
}


def stage(patch: pytest.MonkeyPatch) -> Broker:
    """EURUSD at 1.0850 with a position and a waiting order, GBPUSD with a position without a stop, and a past."""
    broker = Broker().add(price=1.085).add("GBPUSD", price=1.25).install(patch)
    patch.setattr("mtdata.core.data.wait_events.loop.pause", broker.wait)
    for symbol in ("EURUSD", "GBPUSD"):
        for timeframe in (1, 5, 15, 16385, 16388, 16408):
            broker.now += SECONDS[timeframe]  # One bar more, which begins during a wait.
            add_bars(broker, symbol, timeframe)
            broker.now -= SECONDS[timeframe]
    broker.open(BUY, 0.1, 1.084, sl=1.08, tp=1.09)
    broker.open(BUY, 0.1, 1.24, symbol="GBPUSD", magic=77)
    waiting = broker._order(broker._next(), 2, "EURUSD", 0.1, price_open=1.083, sl=1.08, tp=1.09, magic=77)
    broker.orders.append(waiting)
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
    return [*BLOCK.findall(text), *re.findall(r"`([^`]+)`", BLOCK.sub("", text))]


def value_of(code: ast.expr) -> Any:
    return eval(compile(ast.Expression(code), "a prompt", "eval"), {}, VALUES)


@cache
def calls_in(name: str) -> list[tuple[str, dict[str, Any]]]:
    """The tools that a prompt calls or names, each with its arguments. An example of an order counts as one, too."""
    bootstrap_tools()
    schemas, calls = get_public_tool_schemas(), []
    for code in code_in(name):
        if code.startswith('{"type"'):  # one more event to wait for
            code = f'wait_event(symbol=SYMBOL, timeframe="M1", watch_for=[{code}])'
        try:
            nodes = [node.value for node in ast.parse(code).body if isinstance(node, ast.Expr)]
        except SyntaxError:
            assert code.split("(")[0] not in schemas, f"{name}: {code}"
            continue
        for node in nodes:
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in schemas:
                assert not node.args, f"{name}: {code}"
                tool, given = node.func.id, {keyword.arg: keyword.value for keyword in node.keywords}
            elif isinstance(node, ast.Dict) and '"order_type"' in code:
                tool, given = "trade_place", {key.value: value for key, value in zip(node.keys, node.values)}
            elif isinstance(node, ast.Name) and node.id in schemas:
                tool, given = node.id, {}
            else:  # Of all calls, only those of an indicator have no names, as in rsi(14).
                assert not isinstance(node, ast.Call) or node.args and not node.keywords, f"{name}: no tool for {code}"
                continue
            values = {key: value_of(value) for key, value in given.items()}
            symbol = {"symbol": "EURUSD"} if "symbol" in schemas[tool].get("required", ()) else {}
            calls.append((tool, {**symbol, **values} if given else default_arguments(tool)))
    return calls


def default_arguments(tool: str) -> dict[str, Any]:
    symbol = {"symbol": "EURUSD"} if "symbol" in get_public_tool_schemas()[tool].get("required", ()) else {}
    return {**symbol, **NEEDED.get(tool, {})}


@cache
def _answer(tool: str, arguments: str) -> dict[str, Any]:
    if "idempotency_key" in arguments:
        shared_store().clear()
    with pytest.MonkeyPatch.context() as patch:
        stage(patch)
        return json_answer(tool, **json.loads(arguments), **FASTER.get(tool, {}))


def answer_to(tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """What an MCP client gets for a call on a fresh broker."""
    return _answer(tool, json.dumps(arguments, sort_keys=True, default=str))


def packs_in(name: str) -> list[str]:
    """The lists of indicators in a prompt."""
    return [code for code in code_in(name) if re.fullmatch(r"\w+\([\d,]+\)(,\w+(\([\d,]+\))?)+", code)]


@cache
def options_in(name: str) -> tuple[dict[str, list[Any]], set[str]]:
    """The options that a prompt gives without their tool, with their values, and all other names in its code."""
    parameters = {option for schema in get_public_tool_schemas().values() for option in schema["properties"]}
    options, names = {}, set()
    for code in code_in(name):
        if re.match(r"[a-z]\w*=", code):
            for word in ast.parse(f"f({code})", mode="eval").body.keywords:
                bare = isinstance(word.value, ast.Name) and word.value.id not in VALUES  # as in result=closed
                value = word.value.id if bare else value_of(word.value)
                if word.arg in parameters:
                    options.setdefault(word.arg, []).append(value)
                else:
                    names |= {word.arg, *([value] if isinstance(value, str) else [])}
        elif re.fullmatch(r"[a-z]\w*(\.\w+)*(: \w+)?", code):
            names |= {*code.split(": ")} - {"null"}
    return options, names


def fields_of(answer: Any, *path: str) -> Iterator[str]:
    """The fields of an answer or a schema, each alone and with those around it, such as trade_ready.blockers."""
    for name, value in answer.items() if isinstance(answer, dict) else ():
        yield from (".".join([*path, name][start:]) for start in range(len(path) + 1))
        yield from fields_of(value, *path, name)
    for item in answer if isinstance(answer, list) else ():
        yield from fields_of(item, *path)


def words_of(answer: Any) -> Iterator[str]:
    """The values that are a single word, such as the codes of errors."""
    if isinstance(answer, dict | list):
        for item in answer.values() if isinstance(answer, dict) else answer:
            yield from words_of(item)
    elif isinstance(answer, str) and re.fullmatch(r"\w+", answer):
        yield answer


@pytest.mark.parametrize("name", NAMES)
def test_the_guide_for_assistants_lists_every_prompt(name):
    """No page named the folder, so a newcomer wrote prompts without the tested rules."""
    assert f"(../prompts/{name}.md)" in (PROMPTS.parent / "docs" / "MCP.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("name", NAMES)
def test_every_call_in_a_prompt_works(name):
    """trader.md had three dots for the risk of a trade, and timeframes that nobody could fill in."""
    refused = {}
    for tool, arguments in calls_in(name):
        if tool in WITHOUT_ANSWER:
            jsonschema.validate(arguments, {**get_public_tool_schemas()[tool], "additionalProperties": False})
        elif not (answer := answer_to(tool, arguments)).get("success"):
            refused[tool, str(arguments)] = answer.get("error")
    assert refused == {}


def test_trader_sends_its_order_with_the_second_call_and_only_once():
    """Nothing in trader.md said that an order needs dry_run=false."""
    preview, live = (given for tool, given in calls_in("trader") if tool == "trade_place" and "take_profit" in given)
    assert preview.items() < live.items()
    shared_store().clear()
    with pytest.MonkeyPatch.context() as patch:
        broker = stage(patch)
        assert json_answer("trade_place", **preview)["preview_ok"] is True and broker.sent == []
        assert json_answer("trade_place", **live)["success"] is True
        assert json_answer("trade_place", **live)["duplicate"] is True
        assert len(broker.sent) == 1 and broker.book[-1] == ("BUY", 0.05, 1.08, 1.09)


@pytest.mark.parametrize("name", NAMES)
def test_an_agent_finds_every_field_that_its_prompt_names(name):
    """trader.md sent agents to fields that come only with full detail, which it did not ask for, or never.

    A field has to be in the answer to a call of the prompt, or of the playbook, which all follow. What only a refused
    order or another special case shows has to stand in a guide.
    """
    calls = [call for call in calls_in(name) + calls_in("mtdata_tool_playbook") if call[0] not in WITHOUT_ANSWER]
    calls.append(("trade_place", {"symbol": "EURUSD", "volume": 0.05, "order_type": "BUY"}))  # is refused without a stop
    schemas = get_public_tool_schemas()
    texts = [*schemas.values(), *(answer_to(tool, arguments) for tool, arguments in calls)]
    known = {*schemas, *fields_of(texts), *words_of(texts), *re.findall(r"[a-z]\w*", " ".join(packs_in(name)))}
    unknown = options_in(name)[1] - known - OWN
    more = {
        (tool, field) for tool in {tool for tool, _ in calls} if "detail" in schemas[tool]["properties"]
        for field in unknown & {*fields_of(answer_to(tool, {**default_arguments(tool), "detail": "full"}))}
    }
    assert more == set(), "These need detail=full."
    guides = " ".join(path.read_text(encoding="utf-8") for path in PROMPTS.parent.glob("docs/**/*.md"))
    explained = {word for code in re.findall(r"`([^`\n]+)`", guides) for word in re.findall(r"[\w.]+", code)}
    assert unknown - explained - {part for word in explained for part in word.split(".")} == set()


@pytest.mark.parametrize("name", NAMES)
def test_every_name_in_a_prompt_is_marked_as_code(name):
    """The other tests look at nothing else."""
    text = BLOCK.sub("", (PROMPTS / f"{name}.md").read_text(encoding="utf-8"))
    assert re.findall(r"\b[a-z]+_\w+", re.sub(r"`[^`]+`", "", text)) == []


@pytest.mark.parametrize("name", NAMES)
def test_every_option_in_a_prompt_takes_its_value(name):
    """An option without its tool is right if one of the tools takes it like this."""
    for option, values in options_in(name)[0].items():
        checks = [
            jsonschema.Draft202012Validator({**schema["properties"][option], "$defs": schema.get("$defs", {})})
            for schema in get_public_tool_schemas().values() if option in schema["properties"]
        ]
        for value in values:
            assert any(check.is_valid(value) for check in checks), (option, value)


def test_every_pack_of_indicators_can_be_calculated():
    packs = {pack for name in NAMES for pack in packs_in(name)}
    assert len(packs) > 10
    for pack in packs:
        answer = answer_to("data_fetch_candles", {"symbol": "EURUSD", "limit": 2, "indicators": pack})
        assert answer.get("success"), (pack, answer.get("error"))


@pytest.mark.parametrize("name", NAMES)
def test_every_prompt_has_the_risk_limits_of_the_playbook(name):
    """trader.md had none, and the daily limit counted from the equity in some places and from the balance in others."""
    limits = {}
    for prompt in (name, "mtdata_tool_playbook"):
        text = (PROMPTS / f"{prompt}.md").read_text(encoding="utf-8")
        found = re.findall(r"([\d.]+)% of (?:the |current |day-start )*(equity|balance)", text)
        limits[prompt] = {(float(percent), base) for percent, base in found}
    allowed = limits.pop("mtdata_tool_playbook")
    assert allowed == {(0.5, "equity"), (1.0, "equity"), (3.0, "equity"), (2.0, "balance")}
    left_out = {(3.0, "equity")} if name == "trader" else set()  # It leaves the whole account to the playbook.
    assert all(found == allowed - left_out for found in limits.values()), limits
    sizes = [arguments["sizing"]["risk_pct"] for _, arguments in calls_in(name) if "sizing" in arguments]
    assert all(0.0 < size <= 0.5 for size in sizes)


def test_trader_knows_the_answer_if_the_smallest_lot_risks_too_much():
    """The answer also tells how to risk more. trader.md spoke of a volume of 0, which it does not have."""
    size = next(arguments for _, arguments in calls_in("trader") if "sizing" in arguments)
    answer = answer_to("trade_risk_analyze", {**size, "stop_loss": 0.9})
    assert answer["success"] is False and "suggested_volume" not in fields_of(answer)
    assert f"error_code={answer['error_code']}" in code_in("trader")


@pytest.mark.parametrize("name", ["trader", "agent_risk_supervisor"])
def test_the_loss_of_the_day_counts_from_midnight_at_the_broker(name):
    """From midnight UTC, two hours are missing."""
    since = next(arguments for tool, arguments in calls_in(name) if tool == "trade_history" and "start" in arguments)
    answer = answer_to("trade_history", since)
    # Six wins of 10 to 15 since then. The losses are from the afternoon before.
    assert (answer["period_start"], answer["summary"]["net_pnl"]) == ("2026-12-21T22:00:00Z", 75.0)
