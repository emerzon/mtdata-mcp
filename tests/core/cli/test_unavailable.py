"""What goes wrong before a tool runs is reported like the error of a tool, and never as an unknown command."""

from __future__ import annotations

import pytest

from mtdata.bootstrap import settings
from mtdata.core.cli import api
from tests.core.cli._program import run


@pytest.fixture
def broken_library(monkeypatch) -> None:
    """One library cannot be loaded, as after a failed upgrade. Only the tools for quotes do without it."""
    load = api.bootstrap_tools

    def load_some(modules=None):
        if modules != ("mtdata.core.market_depth",):
            raise ImportError("No module named 'scipy'")
        return load(modules)

    monkeypatch.setattr(api, "bootstrap_tools", load_some)


def test_a_command_whose_library_is_missing_says_so(broken_library) -> None:
    ended = run("regime_detect", "EURUSD", "--json")

    assert ended.status == 1
    assert ended.answer["error_code"] == "tool_unavailable"
    assert ended.answer["error"] == "regime_detect could not be loaded. ImportError: No module named 'scipy'"
    assert ended.answer["operation"] == "regime_detect"


def test_the_text_names_the_library_as_well(broken_library) -> None:
    ended = run("regime_detect", "EURUSD")

    assert (ended.status, ended.err) == (1, "")
    assert "No module named 'scipy'" in ended.out


def test_a_batch_goes_on_with_the_commands_that_still_work(broken_library) -> None:
    batch = run("shell", "--json", stdin="regime_detect EURUSD\nmarket_ticker EURUSD\nregime_detect EURUSD\n")

    assert batch.status == 1
    codes = [record["result"]["error_code"] for record in batch.records]
    assert (codes[0], codes[2]) == ("tool_unavailable", "tool_unavailable")
    assert codes[1] != "tool_unavailable"


def test_a_batch_goes_on_after_a_command_that_breaks_before_it_runs(monkeypatch) -> None:
    build = api._command_parser

    def break_for_ticks(program, command, tool):
        if command == "data_fetch_ticks":
            raise RuntimeError("a mistake in the program")
        return build(program, command, tool)

    monkeypatch.setattr(api, "_command_parser", break_for_ticks)

    first, second = run("shell", "--json", stdin="data_fetch_ticks EURUSD\ndenoise_describe ema\n").records

    assert (first["status"], first["result"]["error_code"]) == (1, "unexpected_error")
    assert "a mistake in the program" in first["result"]["error"]
    assert second["status"] == 0


def test_a_search_in_the_help_reports_it_too(broken_library) -> None:
    ended = run("--help", "forecast", "--json")

    assert (ended.status, ended.answer["error_code"]) == (1, "tool_unavailable")


def test_the_debug_mode_shows_where_the_library_failed(broken_library, monkeypatch) -> None:
    monkeypatch.setenv("MTDATA_CLI_DEBUG", "1")

    ended = run("regime_detect", "EURUSD", "--json")

    assert ended.answer["error_code"] == "tool_unavailable"
    assert "Traceback" in ended.err and "load_some" in ended.err


@pytest.mark.parametrize("command", [["market_ticker", "EURUSD"], ["market_ticker", "--help"], ["shell"]])
def test_a_wrong_setting_is_named_in_the_format_of_the_answer(monkeypatch, command) -> None:
    monkeypatch.setattr(settings, "_ENV_LOADED", False)
    monkeypatch.setenv("CLIENT_TZ", "Foo/Bar")

    ended = run(*command, "--json")

    assert (ended.status, ended.err) == (2, "")
    assert ended.answer["error_code"] == "invalid_configuration"
    assert ended.answer["error"].startswith("Invalid CLIENT_TZ='Foo/Bar'; expected an installed IANA timezone")
    assert "error_code: invalid_configuration" in run(*command).out


def test_help_on_all_commands_needs_no_settings(monkeypatch) -> None:
    monkeypatch.setattr(settings, "_ENV_LOADED", False)
    monkeypatch.setenv("CLIENT_TZ", "Foo/Bar")

    assert run("--help").status == 0
