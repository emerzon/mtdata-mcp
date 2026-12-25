"""The same failure has one code in every tool. A period without bars had seven, and a start in the future four."""

import pytest

from mtdata.bootstrap.tools import bootstrap_tools
from mtdata.core._mcp_instance import mcp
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
# These say which symbols or sections are missing.
SEVERAL = {"market_relative_strength", "report_generate"}


@pytest.fixture(autouse=True)
def terminal(monkeypatch):
    return connect(monkeypatch, _mt5_stub)


def _tools_with(*names):
    return [(tool, name) for tool in sorted(ASKED) for name in names if name in PARAMETERS[tool]]


@pytest.mark.parametrize("tool, name", [pair for pair in _tools_with("end", "as_of") if pair[0] not in WITHOUT_BARS | SEVERAL])
def test_a_period_in_which_the_broker_has_no_bars(tool, name):
    answer = json_answer(tool, **{**ASKED[tool], name: "1990-01-01T00:00:00Z"})
    assert answer["error_code"] == "no_data" and answer["error"].count("No data is available for XRPUSD") == 1
    assert answer["remediation"].startswith("Choose a ") and "period" in answer["remediation"]
    assert not is_wrong_request("no_data")


@pytest.mark.parametrize("tool, name", _tools_with("start", "as_of"))
def test_a_period_that_has_not_begun(tool, name):
    more = {"end": "2099-01-02"} if tool in ("market_microstructure_analyze", "report_generate") else {}
    arguments = {key: value for key, value in ASKED[tool].items() if (tool, key) != ("volume_profile_levels", "timeframe")}
    arguments.pop("lookback" if tool == "volume_profile_levels" else "", None)
    answer = json_answer(tool, **{**arguments, **more, name: "2099-01-01T00:00:00Z"})
    assert answer["error_code"] == "future_date_range" and "in the future" in answer["error"]
    assert is_wrong_request("future_date_range")
