"""What the history loader warns about reaches the answers of the level tools."""

import numpy as np
import pytest

from mtdata.core.pivot import confluence_levels, support_resistance_levels

from ._terminal import Terminal


def _late(terminal):
    """The terminal has not loaded the last 14 hourly bars yet, although quotes go on."""
    terminal.delayed["H1"] = (14, 1_000)
    return "Recent bars may still be loading"


def _damaged(terminal):
    bars = terminal.timeframe("H1")
    bars.loc[bars.index[-30], "low"] = bars["high"].iloc[-30] * 1.01
    return "inconsistent OHLC ranges"


@pytest.mark.parametrize("problem", [_late, _damaged])
@pytest.mark.parametrize(("tool", "settings"), [
    (support_resistance_levels, {"timeframe": "H1"}),
    (support_resistance_levels, {"timeframe": "auto"}),
    (confluence_levels, {"sr_timeframe": "H1"}),
])
def test_level_tools_pass_on_what_the_loader_warns_about(mt5_module, monkeypatch, problem, tool, settings):
    monkeypatch.setattr("mtdata.services.data_service.candles.HISTORY_SYNC_TIMEOUT", 0)
    waves = 1_000 + 10 * np.sin(np.arange(9_600) / 60)
    terminal = Terminal(waves, step=900).plug_in(mt5_module, monkeypatch)
    text = problem(terminal)
    result = tool.__wrapped__("BTCUSD", **settings)
    assert result["success"] is True
    (warning,) = [item for item in result["warnings"] if item["code"] == "history_quality"]
    assert warning["timeframe"] == "H1" and text in warning["message"]
