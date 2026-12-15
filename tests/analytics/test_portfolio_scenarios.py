import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from mtdata.analytics import portfolio_risk
from mtdata.analytics.requests import PortfolioRiskDecomposeRequest


@pytest.fixture
def portfolio(monkeypatch):
    bars = pd.DataFrame({
        "time": 1700000000 + np.arange(500) * 3600,
        "close": np.exp(np.random.default_rng(13).normal(0, 0.01, 500).cumsum()),
    })
    monkeypatch.setattr(portfolio_risk, "_rates", lambda gateway, symbol, timeframe, count: bars.tail(count))
    return SimpleNamespace(
        positions_get=lambda: [{"symbol": "EURUSD", "type": 0, "volume": 1.0}],
        symbol_info=lambda symbol: SimpleNamespace(volume_min=0.01, volume_step=0.01, volume_max=10),
        symbol_info_tick=Mock(return_value=SimpleNamespace(bid=1.1, ask=1.11, time=int(time.time()))),
        order_calc_profit=Mock(side_effect=lambda side, symbol, volume, start, end: (end - start) * volume),
        order_calc_margin=Mock(return_value=50),
    )


def test_same_symbol_proposal_uses_one_resolved_snapshot(portfolio):
    result = portfolio_risk.decompose_portfolio_risk(
        PortfolioRiskDecomposeRequest(
            lookback=200, proposed_trade={"symbol": "EURUSD", "side": "buy", "volume": 1},
        ), portfolio,
    )
    assert result["success"], result
    portfolio.symbol_info_tick.assert_called_once_with("EURUSD")
    price = result["proposed_trade"]["mark_price"]
    assert price == 1.11
    assert [call.args[3] for call in portfolio.order_calc_profit.call_args_list] == [price] * 4
    assert portfolio.order_calc_margin.call_args.args[3] == price


@pytest.mark.parametrize("responses", [
    [np.nan, np.nan], [0, 0], [True, -1], [-1, 1], [1e-40, -2e-40],
])
def test_bad_pricing_response_cannot_result_in_zero_risk(portfolio, responses):
    portfolio.order_calc_profit.side_effect = responses
    result = portfolio_risk.decompose_portfolio_risk(PortfolioRiskDecomposeRequest(), portfolio)
    assert result["error_code"] == "portfolio_pricing_incomplete"


def test_unobserved_position_size_is_not_one_lot(portfolio):
    portfolio.positions_get = lambda: [{"symbol": "EURUSD", "type": 0, "volume": True}]
    result = portfolio_risk.decompose_portfolio_risk(PortfolioRiskDecomposeRequest(), portfolio)
    assert result["error_code"] == "portfolio_pricing_incomplete"
    portfolio.order_calc_profit.assert_not_called()


def test_large_symmetric_sell_sensitivity_is_finite_and_negative(portfolio):
    portfolio.order_calc_profit.side_effect = [-1e304, 1e304]
    value, error = portfolio_risk._position_sensitivity(
        portfolio, {"symbol": "EURUSD", "type": 1, "volume": 1.0}, {"bid": 1.1},
    )
    assert error is None
    assert value == pytest.approx(-1e308)


@pytest.mark.parametrize("method", ["filtered_historical", "bootstrap_historical"])
def test_adding_shorter_and_longer_horizons_does_not_change_risk(portfolio, method):
    def risk(horizons):
        out = portfolio_risk.decompose_portfolio_risk(
            PortfolioRiskDecomposeRequest(
                method=method, lookback=200, horizon_bars=horizons, simulations=500, seed=12,
            ), portfolio,
        )
        return [row for row in out["risk"] if row["horizon_bars"] == 5]

    alone = risk([5])
    assert len(alone) == 2
    assert alone == risk([1, 5, 50])


def test_constant_prices_do_not_produce_success_with_no_filtered_scenarios(portfolio, monkeypatch):
    bars = pd.DataFrame({"time": np.arange(200), "close": np.ones(200)})
    monkeypatch.setattr(portfolio_risk, "_rates", lambda *args: bars)
    result = portfolio_risk.decompose_portfolio_risk(PortfolioRiskDecomposeRequest(), portfolio)
    assert result["error_code"] == "insufficient_data"


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("failure", ["read", "short", "invalid"])
def test_portfolio_isolates_unusable_return_histories(portfolio, monkeypatch, partial, failure):
    original = portfolio_risk._rates

    def history(gateway, symbol, timeframe, count):
        if symbol == "EURUSD":
            return original(gateway, symbol, timeframe, count)
        if failure == "read":
            raise RuntimeError("broker history unavailable")
        bars = original(gateway, symbol, timeframe, 100 if failure == "short" else 102).copy()
        if failure == "invalid":
            bars.iloc[50, bars.columns.get_loc("close")] = 0.0
        return bars

    monkeypatch.setattr(portfolio_risk, "_rates", history)
    request = PortfolioRiskDecomposeRequest(
        lookback=200, allow_partial=partial, proposed_trade={"symbol": "GBPUSD", "side": "buy", "volume": 1},
    )
    result = portfolio_risk.decompose_portfolio_risk(request, portfolio)
    assert result["success"] is partial
    if partial:
        assert result["partial_failure"] is True
        assert result["data_quality"]["symbols_modeled"] == ["EURUSD"]
        assert result["data_quality"]["aligned_coverage"] == 1.0
        assert result["proposed_trade"]["model_status"] == "unmodeled"
        assert all("incremental_cvar" not in row for row in result["risk"])
        failures = result["data_quality"]["history_failures"]
    else:
        assert result["error_code"] == "portfolio_pricing_incomplete"
        failures = result["failures"]
    assert failures[0]["symbol"] == "GBPUSD"
    assert failures[0]["stage"] == "return_history"
    if failure != "read":
        assert failures[0]["returns_available"] == 99
