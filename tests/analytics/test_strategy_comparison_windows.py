from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from mtdata.analytics.requests import StrategyValidateRequest
from mtdata.analytics.strategy_validate import validate_strategies


def test_flat_candidate_ranks_above_loss_and_below_gain(monkeypatch):
    frame = pd.DataFrame({
        "time": 1_700_000_000 + np.arange(300) * 3600,
        "open": 100, "high": 100.1, "low": 99.9, "close": 100.1,
    })
    monkeypatch.setattr("mtdata.analytics.strategy_validate._rates", lambda *a, **kw: frame)

    def signals(close, candidate):
        if candidate.id == "flat":
            return pd.Series(np.where(close.index % 2, 1, -1))
        return pd.Series(1 if candidate.id == "gain" else -1, index=close.index)

    monkeypatch.setattr("mtdata.analytics.strategy_validate._builtin_signal", signals)
    result = validate_strategies(StrategyValidateRequest(
        symbol="EURUSD", barrier={"horizon": 1}, n_splits=2, embargo_bars=1,
        candidates=[{"id": name, "type": "builtin_strategy", "strategy": "sma_cross_event"}
                    for name in ("loss", "flat", "gain")],
        cost_model="fixed", spread_bps=0, slippage_bps=0, bootstrap_samples=100,
    ), SimpleNamespace(symbol_info=lambda _: SimpleNamespace()))
    assert [row["id"] for row in result["rankings"]] == ["gain", "flat", "loss"]
    assert result["rankings"][1]["net_expectancy"] == 0


@pytest.mark.parametrize("include_failure", [False, True])
def test_mixed_lookbacks_and_builtin_share_oos_calendar(monkeypatch, include_failure):
    close = 100 + np.sin(np.arange(508) / 4)
    frame = pd.DataFrame({"time": 1_700_000_000 + np.arange(508) * 3600, "open": close, "high": close + .5, "low": close - .5, "close": close})
    monkeypatch.setattr("mtdata.analytics.strategy_validate._rates", lambda *a, **kw: frame)
    windows = []

    def forecast(**kwargs):
        history = kwargs["prefetched_df"]
        windows.append((kwargs["lookback"], history.index[0], history.index[-1], len(history)))
        return {"expected_return": .01 if history.index[-1] % 2 else -.01}

    monkeypatch.setattr("mtdata.forecast.forecast.execute_forecast", forecast)
    candidates = [
        {"id": str(lookback), "type": "forecast_threshold", "method": "drift", "params": {"lookback": lookback}, "horizon": 3}
        for lookback in [30, 200]
    ]
    candidates.append({"id": "builtin", "type": "builtin_strategy", "strategy": "sma_cross", "params": {"fast_period": 2, "slow_period": 5}})
    if include_failure:
        candidates.append({"id": "failed", "type": "forecast_threshold", "method": "no_such_model", "params": {"lookback": 400}})
    result = validate_strategies(StrategyValidateRequest(
        symbol="EURUSD", candidates=candidates, barrier={"horizon": 3},
        n_splits=2, cost_model="fixed", spread_bps=1, bootstrap_samples=100, detail="full",
    ), SimpleNamespace(symbol_info=lambda _: SimpleNamespace()))
    calendar = result["validation"]
    assert {lookback for lookback, *_ in windows} == {30, 200}
    assert all(last - first + 1 == length == lookback for lookback, first, last, length in windows)
    assert calendar["common_start_bar"] == 200
    assert calendar["comparison_calendar"] == "shared_after_candidate_warmup"
    expected = [(304, 402), (406, 504)]
    assert [(r["test_window_start_bar"], r["test_window_end_bar"]) for r in calendar["fold_windows"]] == expected
    for row in result["rankings"]:
        if row["id"] == "failed":
            assert row["evaluation_status"] == "failed"
            continue
        assert row["evaluation_status"] == "complete"
        assert [(r["test_window_start_bar"], r["test_window_end_bar"]) for r in row["folds"]] == expected
