"""An option that is given twice contradicts itself. The program says so instead of taking the last value."""

from __future__ import annotations

import argparse

import pytest

from mtdata.core.cli.api import _add_tool_command_arguments, discover_tools
from mtdata.core.cli.parsing.discovery import get_function_info
from tests.core._terminal import Terminal, connect
from tests.core.cli._program import run

_mt5_stub = Terminal()

ORDER = ("trade_place", "XRPUSD", "--volume", "0.01", "--stop-loss", "1.0", "--take-profit", "2.0")
SIZE = ("trade_risk_analyze", "XRPUSD", "--direction", "long", "--entry", "1.07", "--stop-loss", "1.06")


@pytest.fixture(autouse=True)
def terminal(monkeypatch) -> Terminal:
    return connect(monkeypatch, _mt5_stub)


@pytest.mark.parametrize(
    ("command", "problem"),
    [
        ((*ORDER, "--side", "sell", "--order-type", "BUY", "--dry-run", "false"), "--order-type repeats --side."),
        ((*ORDER, "--side", "buy", "--dry-run", "true", "--dry-run", "false"), "--dry-run is given twice."),
        (("trade_stress_test", "--shocks", "XRPUSD=-2", "--shocks", "BTCUSD=-1"), "--shocks is given twice."),
        (
            ("data_fetch_candles", "XRPUSD", "--include-incomplete", "--no-include-incomplete"),
            "--no-include-incomplete repeats --include-incomplete.",
        ),
        (("forecast_generate", "XRPUSD", "--method", "naive", "--method", "drift"), "--method is given twice."),
        (("market_ticker", "XRPUSD", "--output-fields", "bid", "--output-fields", "ask"), "--output-fields is given twice."),
        ((*SIZE, "--sizing", "risk_pct=1", "--sizing-params", "risk_pct=2"), "--sizing-params repeats risk_pct of --sizing."),
        (
            ("data_fetch_candles", "XRPUSD", "--denoise", '{"method":"ema","params":{"span":9}}', "--denoise-params", "span=5"),
            "--denoise-params repeats span of --denoise.",
        ),
        ((*SIZE, "--set", "sizing.risk_pct=1", "--set", "sizing.risk_pct=2"), "--set sizing.risk_pct contradicts another --set."),
        ((*SIZE, "--set", "sizing.risk_pct=1", "--set", "sizing.risk_pct.max=2"), "--set sizing.risk_pct.max contradicts another --set."),
    ],
)
def test_two_values_for_the_same_thing_are_a_usage_error(terminal, command, problem) -> None:
    ended = run(*command, "--json")

    assert ended.status == 2
    assert ended.answer["error"] == f"{problem} Give it once."
    assert terminal.sent == []


def test_a_time_frame_after_the_command_replaces_the_one_before_it() -> None:
    ended = run("--timeframe", "H1", "data_fetch_candles", "XRPUSD", "--limit", "2", "--timeframe", "M5", "--json")

    assert (ended.status, ended.answer["timeframe"]) == (0, "M5")


def test_set_can_be_repeated_and_replaces_a_part_of_an_option() -> None:
    ended = run(
        *SIZE, "--sizing", "method=fixed_fraction,risk_pct=1",
        "--set", "sizing.risk_pct=0.5", "--set", "sizing.method=fixed_fraction", "--json",
    )

    assert ended.status == 0
    assert ended.answer["position_sizing"]["requested_risk_pct"] == 0.5


def test_only_set_can_be_repeated_in_any_command() -> None:
    for name, tool in discover_tools().items():
        parser = argparse.ArgumentParser(add_help=False)
        _add_tool_command_arguments(parser, cmd_name=name, func_info=get_function_info(tool["func"]))
        for action in parser._actions:
            if action.option_strings and action.dest != "set_overrides":
                given = argparse.Namespace(_given_options={action.dest: "--other"})
                with pytest.raises(argparse.ArgumentError, match="repeats --other"):
                    action(parser, given, "", action.option_strings[0])
