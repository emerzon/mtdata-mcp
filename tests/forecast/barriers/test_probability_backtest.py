"""Odds compared with what happened after past closes."""

import inspect
import math

import numpy as np
import pandas as pd
import pytest

from mtdata.forecast import barrier_backtest as engine
from mtdata.forecast.barrier_metrics import probability_scores
from mtdata.forecast.requests import ForecastBarrierBacktestRequest

from ._helpers import walk

COSTS = {"spread_bps": 0, "slippage_bps": 0, "commission_bps_per_side": 0}


def _row(outcome, *odds, result=0.0):
    return {
        "probabilities": dict(zip(("tp", "sl", "timeout"), odds)), "outcome": outcome, "net_return_pct": result,
        "ambiguous": outcome == "tie",
    }


def _experiment(**options):
    options = {
        "lookback": 20, "horizon": 2, "steps": 2, "n_sims": 200, "detail": "full",
        "barrier": {"unit": "pct", "take_profit": 1, "stop_loss": 1}, **COSTS, **options,
    }
    return ForecastBarrierBacktestRequest(symbol="EURUSD", **options)


@pytest.fixture
def replay(monkeypatch):
    """Run the backtest on given bars. ``loads`` holds how many were asked for."""
    loads = []

    def run(frame, **options):
        monkeypatch.setattr(engine, "fetch_history", lambda *args, **period: loads.append(args[2]) or frame)
        return engine.run_barrier_backtest(_experiment(**options))

    monkeypatch.setattr(engine, "resolve_forecast_symbol", lambda symbol: (symbol, None))
    monkeypatch.setattr(engine, "get_tick_size", lambda symbol: 0.01)
    run.loads = loads
    return run


@pytest.fixture
def flat():
    frame = pd.DataFrame(np.full((24, 4), 100.0), columns=["open", "high", "low", "close"])
    frame["time"] = 3600.0 * np.arange(24)
    return frame


def test_brier_log_loss_and_sequential_reference():
    scores = probability_scores([_row("tp", 0.5, 0.5, 0, result=1), _row("sl", 0.5, 0.5, 0, result=-2)])
    assert scores["brier_score"] == 0.5
    assert scores["base_rate_brier_score"] == pytest.approx((2 / 3 + 0.875) / 2)
    assert scores["log_loss"] == pytest.approx(math.log(2))
    assert scores["ece"] == 0
    assert scores["realized_ev_pct"] == -0.5
    assert scores["sample_status"] == "limited"


def test_anchor_never_uses_future_and_labels_follow_the_candles(replay, flat):
    flat.loc[20, "high"] = 102
    flat.loc[22, ["high", "low"]] = [102, 98]
    first, second = replay(flat, same_bar_policy="neutral")["forecasts"]
    assert [first["anchor_time"], second["anchor_time"]] == ["1970-01-01T19:00:00Z", "1970-01-01T21:00:00Z"]
    assert [first["outcome"], second["outcome"]] == ["tp", "tie"]
    flat.loc[20, ["close", "low"]] = [97, 96]
    assert engine.walk_forward(_experiment(), flat)[0]["probabilities"] == first["probabilities"]
    with pytest.raises(ValueError, match="increasing"):
        engine.walk_forward(_experiment(), flat.iloc[::-1])
    with pytest.raises(ValueError, match="spacing"):
        _experiment(spacing=1)


def test_trades_with_an_unknown_order_are_left_out_and_counted(replay, flat):
    """No forecast names a tie, so scoring them as one charged every model with the same error."""
    flat.loc[20, "high"] = 102
    flat.loc[22, ["high", "low"]] = [102, 98]
    neutral = replay(flat, same_bar_policy="neutral")["metrics"]
    assert (neutral["samples"], neutral["left_out_unknown_order"]) == (1, 1)
    assert neutral["frequencies"] == {"tp": 1, "sl": 0, "timeout": 0}
    assert neutral["realized_ev_pct"] == pytest.approx(1)
    careful = replay(flat)["metrics"]
    assert careful["samples"] == 2 and "left_out_unknown_order" not in careful
    flat.loc[20, "low"] = 98
    with pytest.raises(ValueError, match="Every trade reached both levels"):
        replay(flat, same_bar_policy="neutral")


@pytest.mark.parametrize("direction", ["long", "short"])
def test_costs_are_those_of_the_other_backtests(replay, flat, direction):
    result = replay(flat, direction=direction, spread_bps=4, slippage_bps=1, commission_bps_per_side=0.5)
    assert result["trading_costs"]["round_trip_cost_bps"] == pytest.approx(4 + 2 * 1 + 2 * 0.5)
    # Prices stand still, so a trade loses exactly its costs.
    assert result["metrics"]["realized_ev_pct"] == pytest.approx(-0.07, abs=1e-4)
    assert result["metrics"]["predicted_ev_pct"] == pytest.approx(-0.07, abs=1e-4)
    with pytest.raises(ValueError, match="cost_bps was removed; use spread_bps"):
        _experiment(cost_bps=5)


def test_the_real_spread_at_each_entry_is_used_by_default(replay, flat, monkeypatch):
    def quotes(symbol, windows, **settings):
        return {start: (100.0, 100.03 if start < 21 * 3600 else 100.09) for start, _ in windows}

    monkeypatch.setattr("mtdata.analytics.trade_costs.fetch_first_quotes", quotes)
    for direction in ("long", "short"):
        result = replay(flat, spread_bps=None, direction=direction)
        assert [row["spread_bps"] for row in result["forecasts"]] == pytest.approx([3, 9])
        # A long trade is bought at the ask, a short one is bought back there.
        assert result["forecasts"][0]["entry_price"] == pytest.approx(100.03 if direction == "long" else 100)
        assert result["metrics"]["realized_ev_pct"] == pytest.approx(-0.06, abs=1e-3)
        assert result["trading_costs"]["spread_source"] == "real_quotes"


def test_the_history_is_that_of_the_live_tools(replay):
    """The live answer learned from 2,000 bars while the backtest rated one from 250."""
    frame = walk(2100, candles=True)
    result = replay(frame, lookback=None, steps=5, horizon=12)
    assert replay.loads == [2000 + 5 * 12] and result["lookback"] == 2000
    first = result["forecasts"][0]
    known = engine.BarHistory.from_frame(frame.iloc[-2060:-60], "EURUSD", "H1")
    start = float(known.closes[-1])
    live = engine.learn("mc_gbm_bb", {}, known, 12).score(first["tp_price"], first["sl_price"], anchor=start, entry=start)
    assert first["probabilities"]["tp"] == pytest.approx(float(live.prob_tp[0]))


@pytest.mark.parametrize(("timeframe", "bars"), [("M1", 40_320), ("M5", 8_064), ("H1", 2_000), ("D1", 2_000)])
def test_short_bars_need_more_history_as_the_live_tools_do(timeframe, bars):
    assert engine.required_bars(_experiment(timeframe=timeframe, lookback=None, steps=5, horizon=12)) == bars + 5 * 12


def test_exact_odds_are_scored_as_they_are_and_rare_simulated_ones_never_as_impossible(replay):
    frame = walk(400, candles=True)
    barrier = {"unit": "pct", "take_profit": 8, "stop_loss": 8}
    exact = replay(frame, barrier=barrier)["forecasts"][0]["probabilities"]
    assert exact["tp"] < 1e-6 and exact == replay(frame, barrier=barrier, seed=5)["forecasts"][0]["probabilities"]
    simulated = replay(frame, barrier=barrier, method="mc_gbm")["forecasts"][0]["probabilities"]
    assert simulated["tp"] == pytest.approx(0.5 / 201.5)
    assert sum(simulated.values()) == pytest.approx(1)


def test_the_limit_on_paths_only_counts_simulated_ones(replay, flat):
    big = {"horizon": 500, "steps": 100, "n_sims": 3000}
    assert _experiment(**big).horizon == 500
    with pytest.raises(ValueError, match="simulation budget"):
        _experiment(method="mc_gbm", **big)
    # Settings without an effect are not repeated in the answer.
    assert not {"n_sims", "seed"} & replay(flat).keys()
    assert replay(flat, method="mc_gbm")["n_sims"] == 200


def test_percentage_levels_are_snapped_before_observing_high(monkeypatch, flat):
    flat.loc[20, "high"] = 101
    monkeypatch.setattr(engine, "get_tick_size", lambda symbol: 0.25)
    row = engine.walk_forward(_experiment(barrier={"unit": "pct", "take_profit": 1.1, "stop_loss": 1}), flat)[0]
    assert row["tp_price"] == 101 and row["outcome"] == "tp"


def test_short_gap_precedes_both_touches():
    assert engine.observed_exit(
        np.array([[103, 105, 98, 99]]), anchor=100, tp=99, sl=101, policy="tp_first",
    ) == ("sl", 103, False, 1)


def test_backtest_tool_reports_history_error(monkeypatch):
    from mtdata.core import forecast

    monkeypatch.setattr(forecast, "_forecast_connection_error", lambda: None)
    monkeypatch.setattr(forecast, "_should_isolate_forecast_operation", lambda *args: False)
    monkeypatch.setattr(engine, "resolve_forecast_symbol", lambda symbol: (symbol, None))
    monkeypatch.setattr(engine, "fetch_history", lambda *args, **kwargs: pd.DataFrame())
    out = inspect.unwrap(forecast.forecast_barrier_backtest)(_experiment())
    assert out["success"] is False
    assert "24 completed bars" in out["error"]
