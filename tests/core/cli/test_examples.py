"""The printed examples work as they stand."""

from __future__ import annotations

import re
import shlex

import pytest

from mtdata.core.cli import api
from mtdata.core.cli.catalog import known_command_names
from mtdata.core.cli.help import EXAMPLES, example_lines
from tests.core._terminal import Terminal, connect
from tests.core.cli._program import run
from tests.core.test_answer_forms import NOT_CALLED

_mt5_stub = Terminal()
# The made-up terminal has other markets than the examples.
STAND_INS = {
    "EURUSD": "XRPUSD", "GBPUSD": "ETHUSD", "USDJPY": "BTCUSD", "XAUUSD": "BTCUSD", r"Forex\Majors": "Crypto",
}


def _examples(command: str) -> list[list[str]]:
    tool = api.discover_tools(api.cli_tool_module_names(command))[command]
    params = api._command_parser("mtdata-cli", command, tool)[1]["params"]
    return [shlex.split(line)[1:] for line in example_lines("mtdata-cli", command, params)]


@pytest.mark.parametrize("command", known_command_names())
def test_every_example_is_a_valid_command(monkeypatch, command) -> None:
    monkeypatch.setattr(api, "_invoke_cli_tool_function", lambda *_args, **_settings: {"success": True})
    if command == "market_depth_fetch":
        monkeypatch.setenv("MTDATA_ENABLE_MARKET_DEPTH_FETCH", "1")

    for words in _examples(command):
        ended = run(*words, "--json")

        assert (ended.status, ended.answer.get("error")) == (0, None), words
        assert set(re.findall("<.+?>", " ".join(words))) <= {"<task_id>", "<model_id>"}


@pytest.mark.parametrize("command", sorted(EXAMPLES.keys() - NOT_CALLED - {"wait_event"}))
def test_examples_succeed_on_made_up_bars(monkeypatch, command) -> None:
    if command == "forecast_generate":
        pytest.importorskip("mlforecast")
        pytest.importorskip("lightgbm")
    connect(monkeypatch, _mt5_stub)
    # A pending order has a price that can be changed, and a position can be closed in part.
    ticket = "71001" if command == "trade_modify" else "70001"

    for words in _examples(command):
        for name, stand_in in {**STAND_INS, "123456789": ticket}.items():
            words = [word.replace(name, stand_in) for word in words]
        ended = run(*words, "--json")

        assert ended.answer.get("error") is None, words
        # The range of the forecast holds the price, so the idea is to do nothing, which gives 1.
        assert ended.status == (1 if command == "trade_idea_compose" else 0)


def test_a_help_page_shows_examples_before_the_options() -> None:
    page = run("wait_event", "--help").out

    assert page.index("\n  mtdata-cli wait_event EURUSD --timeframe H1\n") < page.index("\noptions:\n")
