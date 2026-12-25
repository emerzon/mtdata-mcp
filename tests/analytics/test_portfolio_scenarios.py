import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from mtdata.analytics import portfolio_risk
from mtdata.analytics.requests import PortfolioRiskDecomposeRequest
from mtdata.utils.time import format_epoch_utc


@pytest.fixture
def portfolio(monkeypatch):
    monkeypatch.setattr("mtdata.utils.market_metadata.closed_session_context", lambda *_, **kw: None)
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
            timeframe="H1",
            lookback=200, proposed_trade={"symbol": "EURUSD", "side": "buy", "volume": 1},
        ), portfolio,
    )
    assert result["success"], result
    portfolio.symbol_info_tick.assert_called_once_with("EURUSD")
    price = result["proposed_trade"]["mark_price"]
    assert price == 1.11
    assert [call.args[3] for call in portfolio.order_calc_profit.call_args_list] == [price] * 4
    assert portfolio.order_calc_margin.call_args.args[3] == price


def test_eight_weeks_of_bars_are_loaded_by_default(portfolio, monkeypatch):
    load, asked = portfolio_risk._rates, []
    monkeypatch.setattr(portfolio_risk, "_rates", lambda *args: asked.append(args[-1]) or load(*args))
    result = portfolio_risk.decompose_portfolio_risk(PortfolioRiskDecomposeRequest(timeframe="M5"), portfolio)
    assert asked == [16_129]
    assert result["model_context"]["lookback"] == 16_128


def test_problems_in_the_history_are_reported_with_their_symbol(portfolio, monkeypatch):
    load = portfolio_risk._rates

    def flawed(*args):
        bars = load(*args)
        bars.attrs["warnings"] = ["Removed 2 duplicate candle timestamp(s).", "EURUSD bars may still be loading."]
        return bars

    monkeypatch.setattr(portfolio_risk, "_rates", flawed)
    result = portfolio_risk.decompose_portfolio_risk(PortfolioRiskDecomposeRequest(timeframe="H1"), portfolio)
    assert result["warnings"][-2:] == [
        "EURUSD: Removed 2 duplicate candle timestamp(s).", "EURUSD bars may still be loading.",
    ]


@pytest.mark.parametrize(("margin", "expected"), [
    (True, None), (-1, None), (np.inf, None), (np.nan, None), (0.0, 0.0), (250.0, 250.0),
])
def test_proposal_margin_requires_finite_nonnegative_evidence(portfolio, margin, expected):
    portfolio.order_calc_margin.return_value = margin
    result = portfolio_risk.decompose_portfolio_risk(PortfolioRiskDecomposeRequest(
        timeframe="H1",
        proposed_trade={"symbol": "EURUSD", "side": "buy", "volume": 1},
    ), portfolio)
    assert result["proposed_trade"]["margin_required"] == expected


def test_omitted_stale_proposal_does_not_publish_margin(portfolio):
    portfolio.symbol_info_tick.side_effect = lambda symbol: SimpleNamespace(
        bid=1.1, ask=1.11, time=int(time.time()) - 3600 * (symbol == "GBPUSD"),
    )
    result = portfolio_risk.decompose_portfolio_risk(PortfolioRiskDecomposeRequest(
        timeframe="H1",
        allow_partial=True, proposed_trade={"symbol": "GBPUSD", "side": "buy", "volume": 1},
    ), portfolio)
    assert result["proposed_trade"]["model_status"] == "unmodeled"
    assert result["proposed_trade"]["margin_required"] is None
    portfolio.order_calc_margin.assert_not_called()


@pytest.mark.parametrize("responses", [
    [np.nan, np.nan], [0, 0], [True, -1], [-1, 1], [1e-40, -2e-40],
])
def test_bad_pricing_response_cannot_result_in_zero_risk(portfolio, responses):
    portfolio.order_calc_profit.side_effect = responses
    result = portfolio_risk.decompose_portfolio_risk(PortfolioRiskDecomposeRequest(timeframe="H1"), portfolio)
    assert result["error_code"] == "portfolio_pricing_incomplete"


def test_unobserved_position_size_is_not_one_lot(portfolio):
    portfolio.positions_get = lambda: [{"symbol": "EURUSD", "type": 0, "volume": True}]
    result = portfolio_risk.decompose_portfolio_risk(PortfolioRiskDecomposeRequest(timeframe="H1"), portfolio)
    assert result["error_code"] == "portfolio_pricing_incomplete"
    portfolio.order_calc_profit.assert_not_called()


def test_large_symmetric_sell_sensitivity_is_finite_and_negative(portfolio):
    portfolio.order_calc_profit.side_effect = [-1e304, 1e304]
    value, error = portfolio_risk._position_sensitivity(
        portfolio, {"symbol": "EURUSD", "type": 1, "volume": 1.0}, {"bid": 1.1},
    )
    assert error is None
    assert value.exposure == pytest.approx(-1e308)
    assert not value.inverse


def test_smallest_positions_are_priced_despite_cent_rounding(portfolio):
    """A 0.01% move of 0.01 lots is worth less than a cent for many cheap symbols."""
    def risk(volume):
        portfolio.positions_get = lambda: [{"symbol": "EURUSD", "type": 0, "volume": volume}]
        portfolio.symbol_info = lambda symbol: SimpleNamespace(trade_contract_size=5_000.0)
        portfolio.order_calc_profit.side_effect = lambda side, symbol, volume, start, end: round(
            (end - start) * volume * 5_000, 2,
        )
        result = portfolio_risk.decompose_portfolio_risk(PortfolioRiskDecomposeRequest(timeframe="H1"), portfolio)
        assert result["success"], result
        return result["risk"][0]["cvar"]

    assert risk(0.01) == pytest.approx(risk(1_000.0) / 100_000, abs=0.005)
    assert risk(0.01) > 1


def test_inverse_symbols_lose_more_from_falls_than_they_gain_from_rises(portfolio):
    portfolio.symbol_info = lambda symbol: SimpleNamespace(trade_contract_size=100_000.0)
    outcomes = {}
    for inverse in (False, True):
        portfolio.order_calc_profit.side_effect = lambda side, symbol, volume, start, end: round(
            (end - start) * volume * 100_000 / (end if inverse else start), 2,
        )
        result = portfolio_risk.decompose_portfolio_risk(
            PortfolioRiskDecomposeRequest(timeframe="H1", method="bootstrap_historical", horizon_bars=[1]), portfolio,
        )
        outcomes[inverse] = -result["risk"][0]["worst_simulated_pnl"] / 100_000
    # Both start with the same notional. A fall of x costs x, or x / (1 - x) when inverse.
    assert outcomes[True] == pytest.approx(outcomes[False] / (1 - outcomes[False]), rel=1e-5)
    assert outcomes[True] > outcomes[False] * 1.02


def test_concentration_depends_on_relative_exposure_when_gross_sum_overflows(portfolio):
    portfolio.positions_get = lambda: [{"symbol": symbol, "type": 0, "volume": 1} for symbol in ("A", "B")]
    portfolio.order_calc_profit.side_effect = [1e304, -1e304, 1e304, -1e304]
    with np.errstate(over="raise"):
        result = portfolio_risk.decompose_portfolio_risk(
            PortfolioRiskDecomposeRequest(timeframe="H1", method="bootstrap_historical", horizon_bars=[1]), portfolio,
        )
    assert result["summary"]["concentration_hhi"] == pytest.approx(0.5)


def test_unrepresentable_stress_is_not_an_infinite_loss_or_a_partial_minimum(portfolio, monkeypatch):
    portfolio.order_calc_profit.side_effect = [1e304, -1e304]
    bars = pd.DataFrame({"time": np.arange(120), "close": np.full(120, 0.01)})
    bars.loc[0, "close"] = 1.0
    monkeypatch.setattr(portfolio_risk, "_rates", lambda *args: bars)
    with np.errstate(over="raise", invalid="raise"):
        result = portfolio_risk.decompose_portfolio_risk(
            PortfolioRiskDecomposeRequest(timeframe="H1", method="bootstrap_historical", horizon_bars=[1, 5]), portfolio,
        )
    assert result["success"]
    assert result["risk"][0]["worst_simulated_pnl"] == pytest.approx(-9.9e307)
    assert result["stresses"]["two_times_worst_simulated_loss"][0]["pnl"] is None
    assert result["stresses"]["two_times_worst_simulated_loss_worst_across_horizons"] is None
    assert any("stress" in warning for warning in result["warnings"])


def test_unrepresentable_scenario_returns_a_structured_pricing_failure(portfolio, monkeypatch):
    bars = pd.DataFrame({"time": np.arange(120), "close": np.tile([1e-300, 1e300], 60)})
    monkeypatch.setattr(portfolio_risk, "_rates", lambda *args: bars)
    with np.errstate(over="raise", invalid="raise"):
        result = portfolio_risk.decompose_portfolio_risk(
            PortfolioRiskDecomposeRequest(timeframe="H1", method="bootstrap_historical"), portfolio,
        )
    assert result["error_code"] == "portfolio_pricing_incomplete"


def test_large_proposal_does_not_erase_original_risk(portfolio):
    portfolio.positions_get = lambda: [{"symbol": "EURUSD", "type": 0, "volume": 100}]
    portfolio.symbol_info = lambda symbol: SimpleNamespace(volume_min=1, volume_step=1, volume_max=1e20)
    request = PortfolioRiskDecomposeRequest(timeframe="H1", horizon_bars=[1], confidence=[.95], simulations=500)
    before = portfolio_risk.decompose_portfolio_risk(request, portfolio)["risk"][0]["cvar"]
    proposal = PortfolioRiskDecomposeRequest(
        timeframe="H1",
        horizon_bars=[1], confidence=[.95], simulations=500,
        proposed_trade={"symbol": "EURUSD", "side": "buy", "volume": 1e20},
    )
    after = portfolio_risk.decompose_portfolio_risk(proposal, portfolio)
    assert before > 1
    assert after["risk"][0]["before_cvar"] == before


def test_the_answer_begins_with_the_risk_in_whole_cents(portfolio):
    portfolio.positions_get = lambda: [{"symbol": symbol, "type": 0, "volume": 500} for symbol in ("A", "B")]
    portfolio.account_info = lambda: SimpleNamespace(equity=1_000.0, currency="USD")
    result = portfolio_risk.decompose_portfolio_risk(PortfolioRiskDecomposeRequest(timeframe="H1"), portfolio)
    assert list(result)[:3] == ["success", "holding_periods", "risk"]
    row, stresses = result["risk"][0], result["stresses"]
    amounts = [row["var"], row["cvar"], row["worst_simulated_pnl"], stresses["worst_historical_bar_pnl"]]
    amounts += [part["value"] for part in row["component_cvar"]]
    assert amounts == [round(amount, 2) for amount in amounts] and min(map(abs, amounts)) > 1
    assert row["var_pct_of_equity"] == pytest.approx(row["var"] / 10, abs=0.001)


def test_small_volatilities_are_not_rounded_to_zero(portfolio, monkeypatch):
    load = portfolio_risk._rates
    monkeypatch.setattr(portfolio_risk, "_rates", lambda *args: load(*args).assign(close=lambda bars: bars["close"] ** 0.01))
    result = portfolio_risk.decompose_portfolio_risk(PortfolioRiskDecomposeRequest(timeframe="H1"), portfolio)
    volatility = result["stresses"]["perfect_positive_correlation_1sigma"][0]["marginal_volatility"]["EURUSD"]
    assert volatility == float(f"{volatility:.4g}") == pytest.approx(0.0001, rel=0.3)


def test_the_data_end_with_the_close_of_the_last_bar(portfolio):
    context = portfolio_risk.decompose_portfolio_risk(PortfolioRiskDecomposeRequest(timeframe="H1"), portfolio)["model_context"]
    first, last = 1700000000 + 3600, 1700000000 + 500 * 3600
    assert (context["data_start"], context["data_end"]) == (format_epoch_utc(first), format_epoch_utc(last))


def test_hedged_position_order_does_not_change_residual_exposure(portfolio):
    request = PortfolioRiskDecomposeRequest(timeframe="H1", horizon_bars=[1], confidence=[.95], simulations=500)

    def risk(prices):
        portfolio.positions_get = lambda: [{"symbol": "EURUSD", "type": int(v < 0), "volume": 1} for v in prices]
        portfolio.order_calc_profit.side_effect = [shock for value in prices for shock in (value, -value)]
        return portfolio_risk.decompose_portfolio_risk(request, portfolio)["risk"][0]["cvar"]

    assert risk([1e16, 1, -1e16]) == pytest.approx(risk([1e16, -1e16, 1]))


def test_profitable_tail_does_not_allocate_negative_cvar(portfolio, monkeypatch):
    bars = pd.DataFrame({"time": np.arange(200), "close": np.arange(1.0, 201.0)})
    monkeypatch.setattr(portfolio_risk, "_rates", lambda *args: bars)
    result = portfolio_risk.decompose_portfolio_risk(
        PortfolioRiskDecomposeRequest(timeframe="H1", method="bootstrap_historical"), portfolio,
    )
    for row in result["risk"]:
        assert row["worst_simulated_pnl"] > 0
        assert row["cvar"] == 0
        assert sum(item["value"] for item in row["component_cvar"]) == 0


@pytest.mark.parametrize("equity", [True, np.nan, np.inf, "unknown", 0, -2, 1e-320])
@pytest.mark.parametrize("empty", [False, True])
def test_equity_and_risk_percentages_require_observed_account_values(portfolio, equity, empty):
    portfolio.account_info = lambda: SimpleNamespace(equity=equity, currency="USD")
    if empty:
        portfolio.positions_get = lambda: []
    result = portfolio_risk.decompose_portfolio_risk(PortfolioRiskDecomposeRequest(timeframe="H1"), portfolio)
    assert result["success"] is True
    assert result["currency"] == "USD"
    if equity in (0, -2, 1e-320):
        assert result["equity"] == equity
    else:
        assert "equity" not in result
    for row in result["risk"]:
        assert row.get("var_pct_of_equity") is None
        assert row.get("cvar_pct_of_equity") is None
        assert row["component_cvar"][0].get("pct_of_equity") is None


@pytest.mark.parametrize("method", ["filtered_historical", "bootstrap_historical"])
def test_adding_shorter_and_longer_horizons_does_not_change_risk(portfolio, method):
    def risk(horizons):
        out = portfolio_risk.decompose_portfolio_risk(
            PortfolioRiskDecomposeRequest(
                timeframe="H1",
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
    result = portfolio_risk.decompose_portfolio_risk(PortfolioRiskDecomposeRequest(timeframe="H1"), portfolio)
    assert result["error_code"] == "insufficient_data"


def test_constant_bootstrap_prices_withhold_undefined_correlations(portfolio, monkeypatch):
    bars = pd.DataFrame({"time": np.arange(200), "close": np.ones(200)})
    monkeypatch.setattr(portfolio_risk, "_rates", lambda *args: bars)
    result = portfolio_risk.decompose_portfolio_risk(
        PortfolioRiskDecomposeRequest(timeframe="H1", method="bootstrap_historical", detail="full"), portfolio,
    )
    assert result["correlation"] == {"EURUSD": {"EURUSD": None}}
    assert all(row["cvar"] == 0 for row in result["risk"])


def test_unresolvable_ewma_decay_cannot_raise_or_substitute_an_unfiltered_model(portfolio):
    result = portfolio_risk.decompose_portfolio_risk(
        PortfolioRiskDecomposeRequest(timeframe="H1", ewma_half_life=1e100), portfolio,
    )
    assert result["error_code"] == "insufficient_data"
    assert "half-life" in result["error"]


def test_raw_bootstrap_is_independent_of_ewma_availability(portfolio, monkeypatch):
    monkeypatch.setattr(portfolio_risk, "filter_history", Mock(side_effect=AssertionError))
    result = portfolio_risk.decompose_portfolio_risk(
        PortfolioRiskDecomposeRequest(timeframe="H1", method="bootstrap_historical"), portfolio,
    )
    assert result["success"] is True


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
        timeframe="H1",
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


@pytest.mark.parametrize("partial", [False, True])
def test_a_symbol_that_trades_no_more_does_not_take_the_others_back_to_its_last_day(portfolio, monkeypatch, partial):
    original = portfolio_risk._rates
    portfolio.positions_get = lambda: [{"symbol": symbol, "type": 0, "volume": 1} for symbol in ("A", "HALTED")]

    def history(gateway, symbol, timeframe, count):
        bars = original(gateway, symbol, timeframe, 500)
        return bars.iloc[:-150] if symbol == "HALTED" else bars

    monkeypatch.setattr(portfolio_risk, "_rates", history)
    result = portfolio_risk.decompose_portfolio_risk(PortfolioRiskDecomposeRequest(timeframe="H1", allow_partial=partial), portfolio)
    assert result["success"] is partial
    failure, = result["data_quality"]["history_failures"] if partial else result["failures"]
    assert failure["symbol"] == "HALTED" and failure["last_bar_closed"].startswith("2023-11-29")
    if partial:
        assert result["data_quality"]["symbols_modeled"] == ["A"]
        assert result["model_context"]["aligned_returns"] == 499


def test_symbols_are_compared_over_the_same_time_when_one_did_not_trade(portfolio, monkeypatch):
    original = portfolio_risk._rates
    portfolio.positions_get = lambda: [{"symbol": symbol, "type": 0, "volume": 1} for symbol in ("A", "B")]

    def history(gateway, symbol, timeframe, count):
        bars = original(gateway, symbol, timeframe, count)
        return bars.drop(bars.index[-50]) if symbol == "B" else bars

    monkeypatch.setattr(portfolio_risk, "_rates", history)
    result = portfolio_risk.decompose_portfolio_risk(
        PortfolioRiskDecomposeRequest(
            timeframe="H1",
            lookback=200, method="bootstrap_historical", horizon_bars=[1, 3], confidence=[0.95],
        ), portfolio,
    )
    # B has 200 of the 201 prices. The two hours around its missing bar are one return for both.
    assert result["model_context"]["aligned_returns"] == 199
    assert [row["horizon_windows_available"] for row in result["risk"]] == [199, 197]


def test_portfolio_requires_contiguous_windows_despite_enough_individual_returns(portfolio, monkeypatch):
    bars = portfolio_risk._rates(portfolio, "EURUSD", "H1", 500)
    bars.attrs["invalid_candle_epochs"] = tuple(bars["time"].iloc[::2] + 1)
    monkeypatch.setattr(portfolio_risk, "_rates", lambda *args: bars)
    result = portfolio_risk.decompose_portfolio_risk(
        PortfolioRiskDecomposeRequest(timeframe="H1", lookback=200, method="bootstrap_historical", horizon_bars=[2]), portfolio,
    )
    assert result["error_code"] == "insufficient_data"
    assert result["horizon_windows_available"] == 0
