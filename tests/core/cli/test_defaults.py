"""What the program hands to a tool, if the user gives only what the tool needs."""

from __future__ import annotations

from mtdata.bootstrap.tools import bootstrap_tools
from mtdata.core._mcp_instance import mcp
from tests.core._terminal import Terminal, connect
from tests.core.cli._program import run

_mt5_stub = Terminal()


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
