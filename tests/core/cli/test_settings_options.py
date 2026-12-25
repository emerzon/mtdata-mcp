"""Options that take settings, such as --params or --barrier: what cannot be read is an error, never ignored."""

from __future__ import annotations

import json

import pytest

from mtdata.core.cli import api
from mtdata.core.cli.parsing.discovery import (
    _annotation_is_mapping_type,
    get_function_info,
)
from tests.core.cli._program import run

PAIR = "unit=pct,take_profit=0.5,stop_loss=0.5"
# One command for each of these options.
COMMANDS = {
    "barrier": ("strategy_validate", "EURUSD", "--strategy", "ema_cross"),
    "config": ("patterns_detect", "EURUSD"),
    "denoise": ("data_fetch_candles", "EURUSD"),
    "dimred": ("forecast_backtest_run", "EURUSD"),
    "entry": ("forecast_barrier_prob", "EURUSD", "--barrier", PAIR),
    "features": ("forecast_generate", "EURUSD"),
    "params": ("forecast_volatility_estimate", "EURUSD"),
    "params_per_method": ("forecast_backtest_run", "EURUSD"),
    "proposed_trade": ("portfolio_risk_decompose",),
    "search_space": ("forecast_tune_optuna", "EURUSD"),
    "shocks": ("trade_stress_test",),
    "simplify": ("data_fetch_ticks", "EURUSD"),
    "sizing": ("trade_risk_analyze", "EURUSD"),
    "target_spec": ("forecast_generate", "EURUSD"),
}
NAMED_BY_METHOD = {"denoise", "dimred", "simplify", "sizing"}


@pytest.fixture
def calls(monkeypatch) -> list[dict]:
    """The arguments that reach a tool. None of these tests should run one with other settings than those given."""
    received: list[dict] = []

    def record(func, *, args, cmd_name, kwargs):
        received.append(kwargs)
        return {"success": True}

    monkeypatch.setattr(api, "_invoke_cli_tool_function", record)
    return received


def test_the_table_above_has_every_option_that_takes_settings() -> None:
    names = {
        param["name"]
        for tool in api.discover_tools().values()
        for param in get_function_info(tool["func"])["params"]
        if _annotation_is_mapping_type(param["type"])
    }

    assert names == set(COMMANDS)


@pytest.mark.parametrize("name", sorted(set(COMMANDS) - NAMED_BY_METHOD))
def test_a_text_without_names_is_refused_with_an_example(calls, name) -> None:
    ended = run(*COMMANDS[name], f"--{name.replace('_', '-')}", "48", "--json")

    assert ended.status == 2
    assert name in ended.answer["error"].replace("-", "_")
    advice = ended.answer["error"] + ended.answer["remediation"]
    assert "{" in advice or "=" in advice
    assert calls == []


@pytest.mark.parametrize("name", sorted(set(COMMANDS) - {"simplify"}))
def test_an_option_without_its_value_is_refused(calls, name) -> None:
    ended = run(*COMMANDS[name], f"--{name.replace('_', '-')}", "--json")

    assert ended.status == 2
    assert "expects a value" in ended.answer["error"]
    assert calls == []


def test_simplify_alone_picks_the_method_itself(calls) -> None:
    assert run(*COMMANDS["simplify"], "--simplify").status == 0
    assert calls[0]["request"].simplify == {}


@pytest.mark.parametrize("path", [r"C:\temp\settings.json", "C:/temp/settings.json", "/tmp/settings.json", "settings.json"])
def test_the_path_of_a_file_is_no_mapping(calls, path) -> None:
    ended = run(*COMMANDS["params"], "--params", path, "--json")

    assert (ended.status, calls) == (2, [])
    assert "halflife" in ended.answer["remediation"]


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("halflife=24,halflife=12", "Duplicate mapping key: 'halflife'"),
        ('{"halflife": 24, "halflife": 12}', "Duplicate mapping key: 'halflife'"),
        ("halflife 24 lookback=9", "Malformed mapping fragment: 'halflife 24'"),
        ("{halflife:24}", "params must be valid JSON"),
        ('{{"halflife": 24}}', "params must be valid JSON"),
        ("[1, 2]", "must be an object"),
    ],
)
def test_the_error_names_what_is_wrong_with_the_text(calls, text, problem) -> None:
    ended = run(*COMMANDS["params"], "--params", text, "--json")

    assert (ended.status, calls) == (2, [])
    assert problem in ended.answer["error"]


@pytest.mark.parametrize("text", ["halflife=24", '{"halflife": 24}', "{'halflife': 24}", "halflife: 24"])
def test_settings_can_be_written_in_several_ways(calls, text) -> None:
    assert run(*COMMANDS["params"], "--params", text).status == 0
    assert calls[0]["request"].params == {"halflife": 24}


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        (("--denoise", "ema"), {"method": "ema"}),
        (("--denoise", "--set", "denoise.method=ema"), {"method": "ema"}),
        (
            ("--denoise", "ema", "--denoise-params", "span=5,columns=open"),
            {"method": "ema", "columns": ["open"], "params": {"span": 5}},
        ),
    ],
)
def test_several_options_can_describe_one_filter(calls, given, expected) -> None:
    assert run(*COMMANDS["denoise"], *given).status == 0
    assert calls[0]["request"].denoise == expected


def test_tools_without_a_request_model_refuse_a_wrong_filter_as_well(calls) -> None:
    ended = run("regime_detect", "EURUSD", "--denoise", "nonsense", "--json")

    assert (ended.status, calls) == (2, [])
    assert ended.answer["error"].startswith("denoise.method: Input should be 'none', 'ema'")


def test_settings_of_a_filter_need_its_method(calls) -> None:
    ended = run(*COMMANDS["denoise"], "--denoise-params", "span=5", "--json")

    assert (ended.status, calls) == (2, [])
    assert ended.answer["error"] == "--denoise needs a method as well, such as --denoise ema."


def test_settings_of_a_method_that_are_no_mapping_are_refused(calls) -> None:
    ended = run(*COMMANDS["denoise"], "--denoise", '{"method":"ema","params":5}', "--denoise-params", "span=5", "--json")

    assert (ended.status, calls) == (2, [])
    assert ended.answer["error"] == "params in --denoise must be a mapping."


def test_companion_settings_of_a_reduction_go_to_its_method(calls) -> None:
    ended = run(*COMMANDS["dimred"], "--features", "future_covariates=hour", "--dimred", "pca", "--dimred-params", "n_components=2")

    assert ended.status == 0
    assert calls[0]["request"].dimred.model_dump() == {"method": "pca", "params": {"n_components": 2}}


@pytest.mark.parametrize(
    ("barrier", "advice"),
    [("horizn=48", "barrier.horizn is not a known name"), (f"{PAIR},horizon=48", "Write take_profit as tp_pct and stop_loss as sl_pct")],
)
def test_a_misspelt_setting_of_a_barrier_is_refused(calls, barrier, advice) -> None:
    ended = run(*COMMANDS["barrier"], "--barrier", barrier, "--json")

    assert (ended.status, calls) == (2, [])
    assert advice in ended.answer["error"]


def test_a_proposed_trade_with_a_stop_is_refused_because_the_stop_has_no_effect(calls) -> None:
    trade = json.dumps({"symbol": "EURUSD", "side": "buy", "volume": 0.1, "stop_loss": 1.0})
    ended = run(*COMMANDS["proposed_trade"], "--proposed-trade", trade, "--json")

    assert (ended.status, calls) == (2, [])
    assert "proposed_trade.stop_loss is not a known name" in ended.answer["error"]
