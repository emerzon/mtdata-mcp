"""What the program writes beside the answer: nothing, its progress, or with MTDATA_CLI_DEBUG=1 everything."""

import argparse
import io
import json
import logging
import sys
import warnings
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace

import pytest

from mtdata.core.cli import json_requested
from mtdata.core.cli.api import _invoke_cli_tool_function
from mtdata.core.cli.runtime import (
    _caught_exceptions,
    _configure_cli_logging,
    _debug,
    _debug_enabled,
)
from tests.core._terminal import Terminal, connect
from tests.core.cli._program import offer, run

_mt5_stub = Terminal()


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch):
    monkeypatch.delenv("MTDATA_CLI_DEBUG", raising=False)


@pytest.fixture
def broken_quotes(monkeypatch) -> None:
    """The terminal fails when it is asked for a quote or a symbol."""
    def fail(*_args):
        raise RuntimeError("the feed broke")

    connect(monkeypatch, _mt5_stub)
    for name in ("symbol_info", "symbol_info_tick", "copy_ticks_from", "copy_ticks_range"):
        monkeypatch.setattr(_mt5_stub, name, fail)


@pytest.mark.parametrize(("value", "expected"), [
    (None, False), ("", False), ("0", False), ("false", False), ("no", False), ("n", False), ("off", False),
    ("OFF", False), ("none", False), ("1", True), ("true", True), ("yes", True), ("on", True),
])
def test_only_a_clear_yes_switches_the_debug_mode_on(monkeypatch, capsys, value, expected):
    if value is not None:
        monkeypatch.setenv("MTDATA_CLI_DEBUG", value)

    assert _debug_enabled() is expected
    _debug("a message")
    assert ("a message" in capsys.readouterr().err) is expected


@pytest.mark.parametrize("command", [
    "market_ticker XRPUSD", "data_fetch_ticks XRPUSD",
    "trade_place XRPUSD --volume 0.1 --order-type BUY --stop-loss 1.0 --take-profit 1.2",
])
def test_the_debug_mode_shows_where_an_error_comes_from(monkeypatch, broken_quotes, command):
    """Tools turn exceptions into answers, so that nothing else tells the place."""
    quiet = run(*command.split(), "--json")
    monkeypatch.setenv("MTDATA_CLI_DEBUG", "1")
    loud = run(*command.split(), "--json")

    assert quiet.err == ""
    assert "the feed broke" in loud.answer["error"]
    assert "Traceback" in loud.err and "RuntimeError: the feed broke" in loud.err
    assert "in fail" in loud.err  # The function of this test that raised it.
    assert "event=finish" in loud.err


def test_exceptions_that_libraries_handle_themselves_are_left_out(monkeypatch):
    """A forecast has thousands of them. The folder of an environment can be called mtdata, too."""
    monkeypatch.setenv("MTDATA_CLI_DEBUG", "1")
    monkeypatch.setenv("MTDATA_OUTPUT_FORMAT", "nonsense")
    library = compile("try: int('x')\nexcept ValueError: pass", "C:/envs/mtdata/Lib/library.py", "exec")

    with _caught_exceptions() as caught:
        exec(library)
        assert json_requested([])  # Handles the error about the format.

    (problem,) = caught
    assert "MTDATA_OUTPUT_FORMAT" in str(problem)


def test_the_debug_mode_shows_what_libraries_write_but_not_in_the_answer(monkeypatch):
    def market_ticker(symbol: str, **_shared) -> dict:
        print("written by a library")
        logging.getLogger("mtdata.some.module").debug("a detail")
        return {"success": True}

    offer(monkeypatch, market_ticker=market_ticker)
    monkeypatch.setenv("MTDATA_CLI_DEBUG", "1")

    ended = run("market_ticker", "EURUSD", "--json")

    assert ended.answer == {"success": True}
    assert "written by a library" in ended.err
    assert "DEBUG mtdata.some.module: a detail" in ended.err


def test_the_debug_log_of_a_batch_stays_with_its_command(monkeypatch, broken_quotes):
    monkeypatch.setenv("MTDATA_CLI_DEBUG", "1")

    batch = run("shell", "--json", stdin="market_ticker XRPUSD\ntrade_get_pending\n")

    first, second = batch.records
    assert "the feed broke" in first["stderr"]
    assert "the feed broke" not in second.get("stderr", "")


@pytest.mark.parametrize("debug", [False, True])
def test_the_log_is_quiet_unless_it_is_asked_for(monkeypatch, capsys, debug):
    if debug:
        monkeypatch.setenv("MTDATA_CLI_DEBUG", "1")
    _configure_cli_logging()

    logging.getLogger("mtdata.any").warning("something odd")

    assert capsys.readouterr().err == ("WARNING mtdata.any: something odd\n" if debug else "")


def test_the_exit_status_and_the_log_agree(monkeypatch, capsys):
    monkeypatch.setenv("MTDATA_CLI_DEBUG", "1")
    _configure_cli_logging()

    answer = {"message": "No action taken", "no_action": True}
    result = _invoke_cli_tool_function(
        lambda **_kwargs: answer, args=argparse.Namespace(), cmd_name="noop_tool", kwargs={},
    )

    assert result == answer
    assert "event=finish operation=noop_tool success=False" in capsys.readouterr().err


@pytest.mark.parametrize("asked_for", [True, False])
def test_progress_arrives_while_the_report_runs(asked_for):
    written, seen = io.StringIO(), []
    line = "report_generate progress operation=context state=started elapsed=0.1s"

    def report(*, request):
        print("incidental stdout")
        print("incidental stderr", file=sys.stderr)
        print(line, file=sys.stderr, flush=True)
        seen.append(written.getvalue())
        return {"success": True}

    with redirect_stderr(written), redirect_stdout(io.StringIO()) as answer:
        _invoke_cli_tool_function(
            report, args=None, cmd_name="report_generate", kwargs={"request": SimpleNamespace(progress=asked_for)},
        )

    assert seen == [f"{line}\n" if asked_for else ""]
    assert (written.getvalue(), answer.getvalue()) == (seen[0], "")


def test_progress_of_a_batch_stands_in_its_record(monkeypatch):
    connect(monkeypatch, _mt5_stub)

    batch = run("shell", "--json", stdin="report_generate XRPUSD --include-sections context --progress true\n")

    lines = batch.records[0]["stderr"].splitlines()
    assert lines and all(line.startswith("report_generate progress ") for line in lines)


def test_warnings_of_libraries_leave_those_of_the_tool_as_they_are() -> None:
    stale = {"code": "stale_position_quotes", "message": "Some quotes are stale.", "stale_tickets": [1, 2]}

    def tool() -> dict:
        for _ in range(2):
            warnings.warn("The fit did not converge.", RuntimeWarning)
        warnings.warn("Use another function.", FutureWarning)
        return {"success": True, "warnings": [stale]}

    result = _invoke_cli_tool_function(tool, args=argparse.Namespace(), cmd_name="fit", kwargs={})

    assert result["warnings"] == [stale, {"code": "library_warning", "message": "The fit did not converge."}]
