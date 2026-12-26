"""The same failure has one code in every tool. A period without bars had seven, and a start in the future four."""

import json

import pytest

from mtdata.bootstrap.tools import bootstrap_tools
from mtdata.core._mcp_instance import mcp
from mtdata.services.data_service import candles
from mtdata.shared.error_envelope import is_wrong_request
from tests.core._terminal import Terminal, connect, json_answer
from tests.core.test_answer_forms import CALLS, ONE

_mt5_stub = Terminal()

bootstrap_tools()
PARAMETERS = {tool.name: tool.parameters["properties"].keys() for tool in mcp._tool_manager.list_tools()}
ASKED = {
    **{call: arguments for call, arguments in CALLS.items() if ":" not in call},
    "forecast_optimize_hints": {**ONE, "methods": "ses", "timeframes": "H1"},
    "forecast_train": {**ONE, "method": "mlf_lightgbm"},
    "forecast_tune_genetic": {**ONE, "methods": "ses"},
    "forecast_tune_optuna": {**ONE, "methods": "ses"},
    "market_relative_strength": {"symbols": "XRPUSD,ETHUSD,BTCUSD"},
}
# An empty period is an answer of these.
WITHOUT_BARS = {
    "data_fetch_candles", "data_fetch_ticks", "market_microstructure_analyze", "trade_execution_quality", "trade_history",
    "trade_idea_compose", "trade_journal_analyze",
}
# This says which sections are missing.
WITH_SECTIONS = {"report_generate"}
# The first four do not look for bars outside of the period, so they cannot tell that it is still loading. For the last
# one, the made-up terminal has too few minutes.
NOT_ASKED_WHILE_LOADING = {
    "causal_discover_signals", "cointegration_test", "correlation_matrix", "cross_correlation", "volume_profile_levels",
}


@pytest.fixture(autouse=True)
def terminal(monkeypatch):
    return connect(monkeypatch, _mt5_stub)


def _tools_with(*names):
    return [(tool, name) for tool in sorted(ASKED) for name in names if name in PARAMETERS[tool]]


def _refused(tool, **period):
    """The answer to a request for a period, without the settings that do not go with one."""
    count = {"timeframe", "lookback"} if tool == "volume_profile_levels" else set()
    answer = json_answer(tool, **{key: value for key, value in ASKED[tool].items() if key not in count}, **period)
    assert is_wrong_request(answer["error_code"]), answer
    return answer


@pytest.mark.parametrize("tool, name", [
    pair for pair in _tools_with("end", "as_of") if pair[0] not in WITHOUT_BARS | WITH_SECTIONS
])
def test_a_period_in_which_the_broker_has_no_bars(tool, name):
    answer = json_answer(tool, **{**ASKED[tool], name: "1990-01-01T00:00:00Z"})
    assert answer["error_code"] == "no_data" and answer["error"].count("No data is available for XRPUSD") == 1
    assert answer["remediation"].startswith("Choose a ") and "period" in answer["remediation"]
    assert not is_wrong_request("no_data")


@pytest.mark.parametrize("tool", [
    tool for tool, _start in _tools_with("start")
    if tool not in (WITHOUT_BARS | WITH_SECTIONS | NOT_ASKED_WHILE_LOADING) - {"data_fetch_candles"}
])
def test_a_period_whose_bars_are_still_loading_is_not_empty(terminal, monkeypatch, tool):
    """The error said to try again in a few seconds, but its code and its advice told scripts to skip the period."""
    monkeypatch.setattr(candles, "HISTORY_SYNC_TIMEOUT", 0.0)
    all_bars, three_days_ago = terminal._rates, terminal.opened - 3 * 86_400
    monkeypatch.setattr(terminal, "_rates", lambda *market: (bars := all_bars(*market))[bars["time"] < three_days_ago])
    answer = json_answer(tool, **ASKED[tool], start="3 hours ago")
    assert (answer["error_code"], answer["remediation"]) == ("stale_data", "Try again in a few seconds.")
    assert "bars may still be loading" in answer["error"] and not is_wrong_request("stale_data")


@pytest.mark.parametrize("tool, name", _tools_with("start", "as_of"))
def test_a_period_that_has_not_begun(tool, name):
    more = {"end": "2099-01-02"} if tool in ("market_microstructure_analyze", "report_generate") else {}
    answer = _refused(tool, **{**more, name: "2099-01-01T00:00:00Z"})
    assert answer["error_code"] == "future_date_range" and "in the future" in answer["error"]


@pytest.mark.parametrize("tool", [tool for tool, _start in _tools_with("start")])
def test_a_period_that_ends_before_it_starts(tool):
    answer = _refused(tool, start="2026-12-20", end="2026-12-10")
    assert (answer["error_code"], "start must be " in answer["error"]) == ("invalid_date_range", True)


@pytest.mark.parametrize("tool, name", _tools_with("start", "end", "as_of"))
def test_a_time_that_nobody_can_read(tool, name):
    period = dict.fromkeys(("start", "end") if tool == "market_microstructure_analyze" else (name,), "soon or later")
    answer = _refused(tool, **period)
    assert answer["error_code"] == "invalid_datetime" and "2026-" in json.dumps(answer)  # an example
