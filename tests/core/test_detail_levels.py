"""The published levels of detail change something, and each tool says what. The others mean compact.

The tools that need the web or a stored model are asked in the tests of their own.
"""

import pytest

from mtdata.core._mcp_instance import mcp
from mtdata.core.detail_levels import DETAIL_LEVELS
from mtdata.core.web_api_tools import invoke_tool_for_webapi
from tests.core._levels import levels_that_count, places
from tests.core._terminal import Terminal, connect, json_answer
from tests.core.cli._program import run
from tests.core.test_answer_forms import CALLS, ONE

_mt5_stub = Terminal()

SEARCH = {**ONE, "methods": "ses", "steps": 4, "horizon": 4}
# One call for each tool, with all rows that it would list.
ASKED = {
    **{call: arguments for call, arguments in CALLS.items() if call in DETAIL_LEVELS},
    "forecast_optimize_hints": {**SEARCH, "timeframes": "H1", "n_trials": 2},
    "forecast_tune_genetic": {**SEARCH, "population": 2, "generations": 1},
    "forecast_tune_optuna": {**SEARCH, "n_trials": 2},
}
ASKED["labels_triple_barrier"] = {key: value for key, value in CALLS["labels_triple_barrier"].items() if key != "limit"}
ASKED_ELSEWHERE = {
    "asset_performance", "calendar", "equity_profile", "forecast_models_list", "forecast_task_list", "forecast_task_status",
    "forecast_task_wait", "news", "options_chain", "options_expirations", "options_heston_calibrate", "screener",
}


@pytest.fixture(autouse=True)
def terminal(monkeypatch):
    return connect(monkeypatch, _mt5_stub)


@pytest.mark.parametrize("tool", sorted(ASKED.keys() - ASKED_ELSEWHERE))
def test_every_published_level_changes_the_answer(tool):
    """standard changed nothing in 36 of 74 calls, and nobody could know."""
    published = DETAIL_LEVELS[tool]
    arguments = {name: value for name, value in ASKED[tool].items() if name != "detail"}
    assert levels_that_count(tool, published, **arguments) == published.keys()


def test_every_tool_publishes_its_levels_with_what_they_do():
    published = {
        tool.name: tool.parameters["properties"]["detail"] for tool in mcp._tool_manager.list_tools()
        if "detail" in tool.parameters["properties"]
    }
    assert published.keys() == DETAIL_LEVELS.keys() == ASKED.keys() | ASKED_ELSEWHERE
    for tool, levels in DETAIL_LEVELS.items():
        assert published[tool]["enum"] == ["compact", *levels] and published[tool]["default"] == "compact"
        assert all(f"{level} {text}." in published[tool]["description"] for level, text in levels.items())


@pytest.mark.parametrize("tool, arguments, level", [
    ("trade_risk_analyze", {}, "summary"), ("trade_var_cvar_calculate", {"lookback": 300}, "summary"),
    ("confluence_levels", ONE, "summary"), ("trade_get_open", {}, "standard"),
])
def test_a_level_without_a_meaning_of_its_own_is_the_short_answer_everywhere(tool, arguments, level):
    """Whoever asked the first two for a summary to save room got four times as much, and the third refused it."""
    options = [text for name, value in arguments.items() for text in (f"--{name}", str(value))]
    over_mcp = json_answer(tool, **arguments, detail=level)
    command_line = run(tool, *options, "--detail", level, "--json").answer
    web = invoke_tool_for_webapi(tool, arguments={**arguments, "detail": level})["result"]
    short = places(json_answer(tool, **arguments))
    assert places(over_mcp) == places(command_line) == places(web) == short
    assert level not in DETAIL_LEVELS[tool]


def test_a_word_that_is_no_level_is_refused():
    answer = json_answer("market_ticker", **ONE, detail="everything")
    assert answer["error_code"] == "invalid_input" and "detail" in answer["error"]


def test_the_help_shows_the_levels_of_the_command():
    help_page = " ".join(run("trade_history", "--help").out.split())
    assert "--detail {compact,summary,full}" in help_page and "summary adds up the period without rows." in help_page
