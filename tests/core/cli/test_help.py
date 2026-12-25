"""Help in all its spellings: the overview, the page of a command, and the commands that fit some words."""

from __future__ import annotations

import re

import pytest

from mtdata.core.cli import api, main
from mtdata.core.cli.catalog import format_root_help, known_command_names
from tests.core.cli._program import run


def _in_the_shell(line: str) -> str:
    (record,) = run("shell", stdin=line).records
    assert record["status"] == 0
    return record["result"]


def _outside(line: str) -> str:
    ended = run(*line.split())
    assert ended.status == 0
    return ended.out.strip()


def _explained(text: str) -> list[str]:
    return re.findall(r"^(\w+)\n  Summary: ", text, re.MULTILINE)


EVERYWHERE = pytest.mark.parametrize("ask", [_outside, _in_the_shell])


@EVERYWHERE
@pytest.mark.parametrize("words", ["--help", "-h", "help", "?", "--help --foo"])
def test_help_alone_gives_the_short_overview(ask, words) -> None:
    assert ask(words) == format_root_help("mtdata-cli").strip()


@EVERYWHERE
@pytest.mark.parametrize("words", ["pivot_compute_points --help", "pivot_compute_points --help EURUSD", "pivot_compute_points EURUSD -h"])
def test_help_after_a_command_gives_its_page(ask, words) -> None:
    assert ask(words).startswith("usage: mtdata-cli pivot_compute_points (SYMBOL | --symbol SYMBOL) [options]")


@pytest.mark.parametrize("command", known_command_names())
def test_every_page_has_a_short_usage_line_and_one_spelling_of_each_option(command) -> None:
    """trade_close explained `dry_run=false` and `close_all=true`, which are no options."""
    page = _outside(f"{command} --help")

    usage = page.partition("\n\n")[0]
    assert usage.startswith(f"usage: mtdata-cli {command} ") and usage.endswith("[options]")
    assert "\n" not in usage
    assert re.findall(r"--[a-z-]+_[a-z_]+", page) == []
    options = {option.replace("-", "_") for option in re.findall(r"^  --([a-z-]+)", page, re.MULTILINE)}
    assert options.isdisjoint(re.findall(r"(?<![\w,=-])([a-z_]+)=\w", page))


@pytest.mark.parametrize(("command", "usage", "first"), [
    ("forecast_backtest_run", "(SYMBOL | --symbol SYMBOL)", ["symbol", "timeframe", "methods", "horizon", "lookback"]),
    ("market_scan", "[SYMBOL ...]", ["symbols", "group", "timeframe", "preset"]),
    ("trade_place", "(SYMBOL | --symbol SYMBOL) --volume VOLUME --order-type ORDER_TYPE", ["symbol", "volume", "order-type"]),
    ("trade_modify", "--ticket TICKET", ["ticket"]),
])
def test_a_page_starts_with_what_matters_and_ends_with_what_all_commands_have(command, usage, first) -> None:
    page = _outside(f"{command} --help")

    options = re.findall(r"^  --([a-z-]+)", page, re.MULTILINE)
    assert page.startswith(f"usage: mtdata-cli {command} {usage} [options]\n")
    assert options[:len(first)] == first
    assert options[-3:] == ["json", "output-fields", "precision"]


def test_the_shell_has_a_page_like_a_command() -> None:
    assert _outside("help shell") == _outside("shell --help")


@EVERYWHERE
@pytest.mark.parametrize(("words", "best"), [
    ("--help order", "trade_place"),
    ("help cancel order", "trade_close"),
    ("? support", "support_resistance_levels"),
    ("help portfolio-risk", "portfolio_risk_decompose"),
    ("help vola", "forecast_volatility_estimate"),
])
def test_words_lead_to_the_commands_that_fit_best(ask, words, best) -> None:
    assert _explained(ask(words))[0] == best


def test_eight_commands_are_explained_and_the_others_only_named() -> None:
    text = _outside("help price")

    assert len(_explained(text)) == 8
    others = text.splitlines()[-1].removeprefix("These fit less: ").split(", ")
    assert "market_ticker" in others
    assert not set(others) & set(_explained(text))
    assert len(text) < 6_000


@pytest.mark.parametrize(("name", "meant"), [
    ("trade_place", ["trade_place"]), ("trade-place", ["trade_place"]), ("indicatr_list", ["indicators_list"]),
])
def test_a_name_leads_to_one_command_even_if_it_is_mistyped(name, meant) -> None:
    assert _explained(_outside(f"help {name}")) == meant


@pytest.mark.parametrize(("words", "modules"), [
    ("forecast-train", ("mtdata.core.forecast_tasks",)), ("forecast_train_models", None), ("withdraw an order", None),
])
def test_only_the_name_of_a_command_saves_a_look_at_all_tools(monkeypatch, words, modules) -> None:
    loaded, load = [], api.discover_tools
    monkeypatch.setattr(api, "discover_tools", lambda *names: loaded.extend(names) or load(*names))

    _outside(f"help {words}")

    assert loaded == [modules]


def test_the_beginning_of_names_is_no_typing_mistake() -> None:
    assert _explained(_outside("help forecast_tune"))[:2] == ["forecast_tune_genetic", "forecast_tune_optuna"]


@pytest.mark.parametrize(("word", "answer"), [
    ("xyzzy", "No commands match 'xyzzy'.\n\nRun"),
    ("volatilty", "No commands match 'volatilty'.\nDid you mean: volatility_term_structure"),
])
def test_a_word_that_fits_nothing_says_so(word, answer) -> None:
    assert _outside(f"help {word}").startswith(answer)


@pytest.mark.parametrize("name", ["json", "output-fields", "output_fields", "precision", "timeframe"])
def test_options_of_all_commands_are_explained(name) -> None:
    text = _outside(f"help {name}")

    assert text.startswith(f"Global options matching '{name}':\n  --{name.replace('_', '-')}")
    assert _explained(text) == []


def test_help_for_orders_names_what_protects_them() -> None:
    text = _outside("help trade_place")

    assert "dry_run=true" in text
    assert "require_stop_loss=true" in text
    assert "every order needs --stop-loss" in text
    assert "unprotected market fill is always closed defensively" in text
    assert "set --dry-run false explicitly to send an order to MT5" in text


def test_help_for_training_shows_that_single_commands_wait() -> None:
    text = _outside("help forecast_train")

    assert "wait=true" in text
    assert "--wait false is rejected" in text


def test_help_names_the_program_as_it_was_started(monkeypatch, capsys) -> None:
    monkeypatch.setattr("sys.argv", ["C:/python/Lib/site-packages/mtdata/__main__.py"])

    assert main(["help", "market_status"]) == 0

    text = capsys.readouterr().out
    assert "Example: python -m mtdata market_status --symbol EURUSD" in text
    assert "mtdata-cli" not in text
