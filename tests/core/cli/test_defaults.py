"""What the program hands to a tool, if the user gives only what the tool needs."""

from __future__ import annotations

import inspect

import pytest
from pydantic import BaseModel

from mtdata.bootstrap.tools import bootstrap_tools
from mtdata.core._mcp_instance import mcp
from mtdata.core.cli import api
from mtdata.core.cli.catalog import known_command_names
from mtdata.core.cli.parsing.discovery import get_function_info
from tests.core._terminal import Terminal, connect
from tests.core.cli._program import run

_mt5_stub = Terminal()

NEEDED = {
    "symbol": "EURUSD", "symbols": "EURUSD,GBPUSD", "ticket": "1", "volume": "0.1", "order_type": "BUY",
    "barrier": "kind=tp_sl,unit=pct,take_profit=1,stop_loss=1", "method": "theta", "library": "native", "name": "rsi",
    "task_id": "x", "model_id": "a/b/c", "spot": "100", "strike": "100", "maturity_days": "10",
}
# A tool that needs one of several options, or another value under the same name.
ALSO = {
    "strategy_validate": ("--strategy", "ema_cross"), "trade_stress_test": ("--shock-pct", "-1"),
    "causal_discover_signals": ("--symbols", "EURUSD,GBPUSD"), "cointegration_test": ("--symbols", "EURUSD,GBPUSD"),
    "correlation_matrix": ("--symbols", "EURUSD,GBPUSD"),
}
OTHER = {("options_barrier_price", "barrier"): "110"}


@pytest.fixture
def calls(monkeypatch) -> dict[str, dict]:
    """The arguments that reach each tool."""
    received: dict[str, dict] = {}

    def record(func, *, args, cmd_name, kwargs):
        received[cmd_name] = kwargs
        return {"success": True}

    monkeypatch.setattr(api, "_invoke_cli_tool_function", record)
    return received


def test_every_tool_gets_its_own_defaults(calls) -> None:
    tools = api.discover_tools()
    different = {}
    for name in known_command_names():
        info = get_function_info(tools[name]["func"])
        needed = [param["name"] for param in info["params"] if param["required"]]
        values = {key: OTHER.get((name, key)) or NEEDED[key] for key in needed}
        given = [word for key in needed for word in (f"--{key.replace('_', '-')}", values[key])]
        given.extend(ALSO.get(name, ()))

        ended = run(name, *given)

        assert ended.status == 0, (name, ended)
        if model := info.get("request_model"):
            request = calls[name][info["request_param_name"]]
            typed = {key: value for key, value in request if key in needed or f"--{key.replace('_', '-')}" in given}
            different[name] = {key: value for key, value in request if value != getattr(model(**typed), key)}
        else:
            parameters = inspect.signature(tools[name]["func"]).parameters
            different[name] = {
                key: value for key, value in calls[name].items()
                if key in parameters and key not in needed and value != parameters[key].default
            }
    # A single command ends with its process, so it waits for the training.
    assert different.pop("forecast_train") == {"wait": True}
    assert not {name: values for name, values in different.items() if values}


def test_a_single_price_needs_no_method(monkeypatch) -> None:
    connect(monkeypatch, _mt5_stub)

    ended = run("forecast_barrier_prob", "XRPUSD", "--barrier", "kind=single_price,level=1.08", "--json")

    assert (ended.status, ended.answer["method"]) == (0, "closed_form")


def test_the_published_schema_leaves_the_method_to_the_kind_of_barrier() -> None:
    bootstrap_tools()
    method = mcp._tool_manager.get_tool("forecast_barrier_prob").parameters["properties"]["method"]

    assert "default" not in method
    assert "closed_form for a single price" in method["description"]


def test_a_change_that_names_no_change_sends_nothing(monkeypatch) -> None:
    terminal = connect(monkeypatch, _mt5_stub)

    for ticket in ("70001", "71001"):
        ended = run("trade_modify", "--ticket", ticket, "--dry-run", "false", "--json")

        assert ended.status != 0
        assert ended.answer["error_code"] == "no_modification_fields"
        assert "clear_stop_loss" in ended.answer["error"]
    assert terminal.sent == []
