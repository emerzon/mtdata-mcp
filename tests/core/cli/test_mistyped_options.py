"""A mistyped or foreign name of an option gets the right one as an answer."""

from __future__ import annotations

import re

import pytest

from mtdata.core.cli import api
from tests.core._terminal import Terminal, connect
from tests.core.cli._program import run

_mt5_stub = Terminal()


@pytest.mark.parametrize(("command", "advice"), [
    ("data_fetch_candles EURUSD --count 50", "--count: use --limit."),
    ("data_fetch_candles EURUSD --bars 50", "--bars: use --limit."),
    ("data_fetch_candles EURUSD --tf H4", "--tf: use --timeframe."),
    ("data_fetch_candles EURUSD --from 2026-12-01", "--from: use --start."),
    ("data_fetch_candles EURUSD --indicator rsi", "--indicator: did you mean --indicators or --explain-indicators?"),
    ("forecast_generate EURUSD --horizn 5", "--horizn: did you mean --horizon?"),
    ("forecast_generate EURUSD --alpha 0.1", "--alpha: did you mean --ci-alpha?"),
    ("trade_history --day 3", "--day: did you mean --days?"),
    ("trade_close --ticket 1 --dryrun", "--dryrun: did you mean --dry-run?"),
    ("trade_place EURUSD --volume 1 --order-type BUY --sl 1 --tp 2", "--sl: use --stop-loss. --tp: use --take-profit."),
    ("trade_place EURUSD --lots 1 --order-type BUY", "--lots: use --volume."),
    (
        "trade_place EURUSD --volume 1 --order-type BUY --require-sl-tp false",
        "--require-sl-tp: is now called --require-stop-loss, and nothing was sent. It is true by default and demands only "
        "a --stop-loss. --require-stop-loss=false places an order without one.",
    ),
    ("trade_get_open --loss_only", "--loss_only: use --pnl-filter=loss."),
    ("forecast_backtest_run EURUSD --target return", "--target: was removed; use --quantity."),
    ("forecast_tune_optuna EURUSD --as-of 2026-12-01", "--as-of: was removed; use --end."),
    ("patterns_detect EURUSD --last-n-bars 5", "--last-n-bars: was removed; use --lookback."),
    (
        "market_scan EURUSD --rsi-above 60 --lookback 120",
        "--lookback is gone. Each scan loads the bars that its settings need, so leave this option out.",
    ),
    ("market_ticker EURUSD --verbose", "Run 'mtdata-cli market_ticker --help' to inspect valid arguments."),
])
def test_an_unknown_option_leads_to_the_one_that_was_meant(command, advice) -> None:
    ended = run(*command.split(), "--json")

    assert (ended.status, ended.answer["remediation"]) == (2, advice)


def test_special_advice_names_options_that_exist() -> None:
    tools = api.discover_tools()
    known = {name: api._command_parser("mtdata-cli", name, tool)[0]._option_string_actions for name, tool in tools.items()}

    for (command, option), advice in api._CLI_NEAR_MISS_REMEDIATIONS.items():
        named_commands = {command, *(name for name in tools if name in advice)}
        assert option not in known[command]
        for other in set(re.findall(r"--[a-z][a-z-]*", advice)) - {option}:
            assert any(other in known[name] for name in named_commands), (command, other)


def test_all_unknown_options_are_named_beside_the_missing_ones() -> None:
    answer = run("trade_place", "EURUSD", "--verbose", "--format", "json", "--volume", "0.01", "--json").answer

    assert answer["details"] == {"missing_arguments": ["order_type"], "unrecognized_arguments": ["--verbose", "--format"]}


@pytest.mark.parametrize(("command", "status", "advice"), [
    ("trade_modify 111 --stop-loss 1.0", 2, "Write --ticket 111."),
    ("trade_close 111", 1, "If 111 is a ticket, write --ticket 111."),
    ("trade_get_open 111", 1, "If 111 is a ticket, write --ticket 111."),
    ("trade_close NOPE", 1, "Use symbols_list to find the broker's exact symbol name and suffix."),
])
def test_a_ticket_needs_its_option(monkeypatch, command, status, advice) -> None:
    terminal = connect(monkeypatch, _mt5_stub)

    ended = run(*command.split(), "--json")

    assert (ended.status, ended.answer["remediation"], terminal.sent) == (status, advice, [])
