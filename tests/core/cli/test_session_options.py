"""Options that stand before the command, or after `shell`: they hold for every command that they fit."""

from __future__ import annotations

import pytest

from mtdata.core.cli import api
from tests.core.cli._program import run


@pytest.fixture
def calls(monkeypatch) -> list[tuple[str, dict]]:
    """What reaches the tools, with the fields of their requests."""
    received: list[tuple[str, dict]] = []

    def record(func, *, args, cmd_name, kwargs):
        request = kwargs.get("request")
        received.append((cmd_name, request.model_dump(exclude_unset=True) if request else kwargs))
        return {"success": True}

    monkeypatch.setattr(api, "_invoke_cli_tool_function", record)
    return received


@pytest.mark.parametrize(
    ("words", "field", "expected"),
    [
        (["data_fetch_candles", "EURUSD"], "timeframe", "H4"),
        (["data_fetch_candles", "EURUSD", "--timeframe", "M5"], "timeframe", "M5"),
        (["patterns_detect", "EURUSD"], "timeframe", "H4"),
        (["volume_profile_levels", "EURUSD"], "timeframe", "H4"),
        (["wait_event", "EURUSD"], "timeframe", "H4"),
        (["confluence_levels", "EURUSD"], "pivot_timeframe", "H4"),
        (["confluence_levels", "EURUSD", "--timeframe", "W1"], "pivot_timeframe", "W1"),
        (["confluence_levels", "EURUSD", "--pivot-timeframe", "W1"], "pivot_timeframe", "W1"),
        (["forecast_optimize_hints", "EURUSD"], "timeframes", ["H4"]),
        (["forecast_optimize_hints", "EURUSD", "--timeframe", "M5"], "timeframes", ["M5"]),
        (["forecast_models_list"], "timeframe", "H4"),
        # A duration or a range of dates takes the place of the time frame.
        (["wait_event", "--max-wait-seconds", "30"], "timeframe", None),
        (["volume_profile_levels", "EURUSD", "--start", "3 hours ago", "--end", "now"], "timeframe", None),
    ],
)
def test_a_time_frame_before_the_command_is_its_default(calls, words, field, expected) -> None:
    ended = run("--timeframe", "H4", *words)

    assert ended.status == 0, ended
    assert calls[0][1].get(field) == expected


def test_the_time_frame_of_a_shell_reaches_the_commands_that_have_one(calls) -> None:
    lines = [
        "data_fetch_candles EURUSD", "market_ticker EURUSD", "wait_event --max-wait-seconds 0", "forecast_models_list",
        "--timeframe M5 data_fetch_candles EURUSD",
    ]

    batch = run("shell", "--timeframe", "H4", "--json", stdin="\n".join(lines))

    assert batch.status == 0, batch
    assert [(name, fields.get("timeframe")) for name, fields in calls] == [
        ("data_fetch_candles", "H4"), ("market_ticker", None), ("wait_event", None), ("forecast_models_list", None),
        ("data_fetch_candles", "M5"),
    ]


@pytest.mark.parametrize("words", [["--timeframe", "XX", "market_ticker", "EURUSD"], ["shell", "--timeframe", "XX"]])
def test_a_wrong_time_frame_is_refused_before_any_tool_is_loaded(monkeypatch, words) -> None:
    monkeypatch.setattr(api, "discover_tools", lambda *_modules: pytest.fail("Tools were loaded."))

    ended = run(*words, "--json")

    assert ended.status == 2
    assert "invalid choice: 'XX'" in ended.answer["error"]


@pytest.mark.parametrize(("written", "meant"), [("1h", "H1"), ("h1", "H1"), ("15M", "M15"), ("mn1", "MN1")])
def test_a_time_frame_can_be_written_as_in_other_programs(calls, written, meant) -> None:
    assert run("--timeframe", written, "data_fetch_candles", "EURUSD").status == 0
    assert calls[0][1]["timeframe"] == meant


def test_a_time_frame_that_can_mean_two_things_is_refused() -> None:
    ended = run("--timeframe", "1M", "data_fetch_candles", "EURUSD", "--json")

    assert ended.status == 2
    assert "Write M1 or MN1" in ended.answer["error"]


def test_a_command_without_a_time_frame_refuses_one() -> None:
    ended = run("--timeframe", "H1", "market_ticker", "EURUSD", "--json")

    assert ended.status == 2
    assert ended.answer["error"] == "--timeframe is not supported by command 'market_ticker'."


def test_two_time_frames_for_the_pivots_contradict_each_other(calls) -> None:
    ended = run("confluence_levels", "EURUSD", "--timeframe", "H1", "--pivot-timeframe", "D1", "--json")

    assert (ended.status, calls) == (2, [])
    assert ended.answer["error"] == "--pivot-timeframe repeats --timeframe. Give it once."
    assert ended.answer["error_code"] == "cli_invalid_arguments"


@pytest.mark.parametrize("command", ["trade_history", "trade_journal_analyze", "trade_execution_quality"])
def test_a_period_can_be_given_in_days_or_in_minutes(calls, command) -> None:
    assert run(command, "--days", "1.5").status == 0
    assert calls[0][1]["minutes_back"] == 2160

    ended = run(command, "--days", "1", "--minutes-back", "1440", "--json")

    assert ended.status == 2
    assert ended.answer["error"] == "--minutes-back repeats --days. Give it once."


@pytest.mark.parametrize("days", ["inf", "nan", "x", "0", "1e9"])
def test_an_odd_number_of_days_is_refused(calls, days) -> None:
    ended = run("trade_history", "--days", days, "--json")

    assert (ended.status, ended.answer["error_code"], calls) == (2, "cli_invalid_arguments", [])


def test_a_shell_starts_without_loading_the_tools(monkeypatch) -> None:
    loaded = []
    monkeypatch.setattr(api, "discover_tools", lambda *modules: loaded.append(modules) or {})

    assert run("shell", "--json", "--timeframe", "H4", stdin="# nothing\nexit\n").status == 0
    assert loaded == []
