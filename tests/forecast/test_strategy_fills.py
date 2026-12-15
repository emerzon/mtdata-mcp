from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest

from mtdata.analytics.requests import StrategyValidateRequest
from mtdata.analytics.strategy_validate import (
    _position_reversal_returns,
    validate_strategies,
)
from mtdata.forecast.backtest import strategy_backtest


def _history():
    return pd.DataFrame({
        "time": 1704067200 + np.arange(210) * 3600,
        "open": np.linspace(100, 110, 210),
        "close": np.linspace(101, 111, 210),
    })


def _backtest(frame, signal):
    with patch("mtdata.forecast.backtest._fetch_history", return_value=frame), patch(
        "mtdata.forecast.backtest._build_strategy_signal_series", return_value=(signal, {}, 1),
    ):
        return strategy_backtest(
            symbol="TEST", lookback=len(frame), cost_model="fixed", spread_bps=0, detail="full",
        )


@pytest.mark.parametrize("field, bar, value", [
    ("open", 1, np.nan), ("open", 101, 0), ("close", 209, np.inf),
])
def test_both_engines_reject_unpriced_entries_reversals_and_liquidations(field, bar, value):
    frame = _history()
    frame.loc[bar, field] = value
    signal = pd.Series([1.0] * 100 + [-1.0] * 110)
    result = _backtest(frame, signal)
    assert result["error_code"] == "missing_fill_price"
    assert result["details"] == {"bar": bar, "field": field}
    assert "metrics" not in result

    request = StrategyValidateRequest(symbol="TEST", strategy="ema_cross", cost_model="fixed", spread_bps=0)
    with patch("mtdata.analytics.strategy_validate._rates", return_value=frame), patch(
        "mtdata.analytics.strategy_validate._builtin_signal", return_value=signal,
    ):
        candidate = validate_strategies(request, Mock())["rankings"][0]
    assert candidate["evaluation_status"] == "failed"
    assert candidate["error_code"] == "missing_fill_price"
    assert candidate["first_error"]["bar"] == bar


def test_missing_open_while_holding_does_not_change_actual_fills():
    frame = _history()
    frame.loc[99, "open"] = np.nan
    signal = pd.Series([1.0] * 100 + [-1.0] * 110)
    result = _backtest(frame, signal)
    entries, exits, gross = _position_reversal_returns(frame, signal)
    assert entries.tolist() == [0, 100]
    assert exits.tolist() == [101, 209]
    assert result["trades"][-1]["exit_price"] == frame["close"].iloc[-1]
    assert [t["return_gross"] for t in result["trades"]] == pytest.approx(gross)
