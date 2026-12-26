"""The published rules and the tools agree: what one refuses, the other refuses as well."""

from __future__ import annotations

import inspect
import itertools
import json
from datetime import datetime, timedelta, timezone
from typing import Any, Iterator

import pytest
from jsonschema import Draft202012Validator

from mtdata.bootstrap.tools import bootstrap_tools
from mtdata.core._mcp_tools import get_tool_functions, request_model_of
from mtdata.core.schema_attach import get_public_tool_schemas
from tests.core._terminal import Terminal, connect
from tests.core.mcp_server._client import call, text_of
from tests.core.test_schema_cross_field_contracts import SCHEMA_CONTRACT_CASES

_mt5_stub = Terminal()

bootstrap_tools()
SCHEMAS = get_public_tool_schemas()
NEED_THE_WEB = {"asset_performance", "calendar", "news", "report_generate", "screener"}
# Tools read blank names as none, and the made-up terminal has no groups.
READ_DIFFERENTLY = {
    "backtest-method-names", "tune-method-names", "cointegration-engle-minimum", "cointegration-johansen-significance",
}


@pytest.mark.parametrize("tool, arguments", [
    pytest.param(tool, refused, id=case) for case, tool, _, refused in SCHEMA_CONTRACT_CASES
    if tool not in NEED_THE_WEB and case not in READ_DIFFERENTLY
])
def test_a_tool_refuses_what_its_schema_refuses(monkeypatch, tool, arguments):
    """A rule that is stricter than the tool keeps clients that check it from a call that would work."""
    connect(monkeypatch, _mt5_stub)
    known = json.loads(json.dumps(arguments).replace("EURUSD", "XRPUSD").replace("GBPUSD", "BTCUSD"))

    answer = call(tool, **known)
    assert answer.isError
    assert not {"symbol_not_found", "symbol_group_error", "tool_execution_error"} & set(text_of(answer).split())


def test_older_candles_can_be_fetched_without_a_start(monkeypatch):
    connect(monkeypatch, _mt5_stub)
    ten_days_ago = datetime.now(timezone.utc) - timedelta(days=10)
    query = {"symbol": "XRPUSD", "end": f"{ten_days_ago:%Y-%m-%d}", "limit": 5, "json": True}
    first = json.loads(text_of(call("data_fetch_candles", **query)))
    follow_up = {**query, "cursor": first["pagination"]["next_cursor"]}

    assert Draft202012Validator(SCHEMAS["data_fetch_candles"]).is_valid(follow_up)
    second = json.loads(text_of(call("data_fetch_candles", **follow_up)))
    assert second["data"][-1]["time"] < first["data"][0]["time"]


SAMPLES = {
    "symbol": "EURUSD", "symbols": "EURUSD,GBPUSD", "start": "2026-01-01", "end": "2026-02-01", "as_of": "2026-03-01",
    "expiration": "GTC", "side": "buy", "method": "theta", "methods": ["theta"], "denoise": "kalman", "engine": "native",
    "barrier": {"kind": "tp_sl", "unit": "pct", "take_profit": 0.5, "stop_loss": 0.5}, "shocks": {"*": -2.0},
    "candidates": [{"id": "a", "type": "builtin_strategy", "strategy": "ema_cross"}],
    "watch_for": [{"type": "order_filled"}], "anchors": "2026-01-02T10:00:00Z,2026-01-03T10:00:00Z", "sizing": {"method": "fixed_fraction", "risk_pct": 1.0},
}


def _values(name: str, node: dict[str, Any], definitions: dict[str, Any]) -> Iterator[Any]:
    """Yield values that a parameter accepts according to its schema."""
    while "$ref" in node:
        node = {**definitions[node["$ref"].rpartition("/")[2]], **{key: node[key] for key in node if key != "$ref"}}
    if name in SAMPLES and "enum" not in node:
        yield SAMPLES[name]
        return
    yield from (node[key] for key in ("default", "minimum", "maximum") if key in node)
    if "default" in node and {option.get("type") for option in node.get("anyOf", ())} == {"array", "string"}:
        yield ",".join(map(str, node["default"]))
        return
    yield from node.get("enum", ())
    for option in (*node.get("anyOf", ()), *node.get("oneOf", ())):
        yield from _values(name, option, definitions)
    if "enum" not in node:
        yield from {"boolean": (True, False), "integer": (1, 5, 50, 300), "number": (0.5, 5), "string": ("x",)}.get(
            node.get("type"), (),
        )


def test_request_models_accept_what_their_schemas_allow():
    """Every value alone, and every pair of values. A new rule or default in one place only shows up here.

    The pairs were once drawn by chance. So a new parameter of one tool could turn this test red for another one.
    """
    # A schema cannot compare two numbers.
    relations = (
        "spacing must be greater", "fast_period must be less", "oversold must be less", "a window_bars of at least",
    )
    accepted, refused = 0, []
    for tool, schema in SCHEMAS.items():
        model = request_model_of(inspect.unwrap(get_tool_functions()[tool]))
        if model is None:
            continue
        validator, definitions = Draft202012Validator(schema), schema.get("$defs", {})
        pool = {
            name: values for name, node in schema["properties"].items()
            if name in model.model_fields and (values := list(_values(name, node, definitions)))
        }
        needed = {name: pool[name][0] for name in schema.get("required", ())}
        alone = ({name: value} for name in pool for value in pool[name])
        pairs = (
            {first: one, second: other} for first, second in itertools.combinations(pool, 2)
            for one, other in itertools.product(pool[first], pool[second])
        )
        for chosen in itertools.chain(alone, pairs):
            arguments = {**needed, **chosen}
            try:
                model.model_validate(arguments)
                accepted += 1
            except ValueError as exc:  # Only now ask the schema, because that takes much longer.
                if not any(relation in str(exc) for relation in relations) and validator.is_valid(arguments):
                    refused.append((tool, arguments, str(exc).splitlines()[2]))
    assert refused == []
    assert accepted > 40_000


def _refused_defaults(schema: dict[str, Any], choice: dict[str, Any]) -> set[str]:
    """Parameters whose published default is refused together with a choice."""
    defaults = {name: node["default"] for name, node in schema["properties"].items() if node.get("default") is not None}
    pending, found = list(Draft202012Validator(schema).iter_errors({**defaults, **choice})), set()
    while pending:
        error = pending.pop()
        pending.extend(error.context or ())
        name = next(iter(error.absolute_path), None)
        if name in defaults.keys() - choice.keys() and error.instance == defaults[name]:
            found.add(name)
    return found


def test_a_choice_does_not_forbid_the_defaults_of_other_parameters():
    """Some clients send all defaults. bootstrap_historical once demanded a half-life of 60 after the default became 30."""
    contradictions = {
        (tool, name, value): sorted(refused)
        for tool, schema in SCHEMAS.items() for name, node in schema["properties"].items()
        for option in (node, *node.get("anyOf", ())) for value in option.get("enum", ())
        if (refused := _refused_defaults(schema, {name: value}) - _refused_defaults(schema, {}))
    }
    assert contradictions == {("calendar", "view", "period"): ["kind"]}  # Only earnings have periods.
