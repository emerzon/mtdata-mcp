"""What is wrong with the terminal or the clocks stands in the warnings of every answer, and only once."""

import json
from datetime import datetime, timedelta
from inspect import signature, unwrap
from typing import get_type_hints

import numpy as np
import pytest

from mtdata.core import data as data_tools
from mtdata.core import (
    forecast,
    market_depth,
    market_status,
    patterns,
    pivot,
    temporal,
    volume_profile,
)
from mtdata.core.report import report_generate
from mtdata.core.symbols import catalog, scan
from mtdata.core.trading import account, context, positions
from tests._terminal import DAY, HOUR, NEW_YORK, Terminal, utc

NAME = "US500"
TOOLS = [
    (market_depth.market_ticker, {"symbol": NAME, "detail": "full"}),
    (market_status.market_status, {"symbol": NAME}),
    (catalog.symbols_describe, {"symbol": NAME}),
    (scan.symbols_top_markets, {"rank_by": "spread"}),
    (data_tools.data_fetch_candles, {"symbol": NAME, "limit": 3}),
    (data_tools.data_fetch_ticks, {"symbol": NAME, "limit": 5}),
    (pivot.pivot_compute_points, {"symbol": NAME}),
    (pivot.support_resistance_levels, {"symbol": NAME}),
    (pivot.confluence_levels, {"symbol": NAME}),
    (volume_profile.volume_profile_levels, {"symbol": NAME, "timeframe": "H1", "lookback": 5, "source": "m1_bars"}),
    (temporal.temporal_analyze, {"symbol": NAME, "lookback": 200}),
    (patterns.patterns_detect, {"symbol": NAME, "timeframe": "H1"}),
    (forecast.forecast_generate, {"symbol": NAME, "horizon": 3, "method": "naive"}),
    (forecast.forecast_volatility_estimate, {"symbol": NAME, "horizon": 3}),
    (context.trade_session_context, {"symbol": NAME}),
    (positions.trade_get_open, {}),
    (account.trade_history, {"minutes_back": 60}),
    (report_generate, {"symbol": NAME, "template": "minimal"}),
]
SITUATIONS = {
    "no connection to the broker": ("mt5_broker_connection_error", "2026-12-08 14:00:20", {}),
    "The PC clock is 45 s slow": ("pc_clock_wrong", "2026-12-08 14:00:20", {"pc_error": -45.0}),
    "No quote shows at present which clock MT5 keeps": (
        "mt5_clock_assumed", "2026-12-12 12:00:20", {"last_quote": "2026-12-11 20:59:59"},
    ),
}


@pytest.mark.parametrize(("tool", "arguments"), TOOLS, ids=[tool.__name__ for tool, _ in TOOLS])
@pytest.mark.parametrize("problem", SITUATIONS)
def test_every_answer_names_the_problem_once(monkeypatch, tool, arguments, problem):
    code, now, situation = SITUATIONS[problem]
    terminal = Terminal(now, pc_error=situation.get("pc_error", 0.0))
    terminal.add(NAME, path="Indices", price=6000.0, digits=2, point=0.01, last_quote=situation.get("last_quote"))
    traded = [
        hour for hour in np.arange(utc(now) - 60 * DAY, utc(now), HOUR)
        if (local := datetime.fromtimestamp(hour, NEW_YORK) + timedelta(hours=7)).weekday() < 5 and local.hour > 0
    ]
    for timeframe in (terminal.TIMEFRAME_H1, terminal.TIMEFRAME_D1):
        terminal.add_bars(NAME, timeframe, traded)
    terminal.add_bars(NAME, terminal.TIMEFRAME_M1, list(np.arange(traded[-20], traded[-1], 60)))
    terminal.install(monkeypatch, server_tz="America/New_York+7")
    terminal.connected = "no connection" not in problem
    function = unwrap(tool)
    if list(signature(function).parameters) == ["request"]:
        arguments = {"request": get_type_hints(function)["request"](**arguments)}

    answer = function(**arguments)

    assert not answer.get("error"), answer
    named, = [warning for warning in answer["warnings"] if problem in str(warning)]
    assert named["code"] == code
    assert json.dumps(answer, default=str).count(problem) == 1
