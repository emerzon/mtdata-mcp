"""Validation judges fixed rules by their results after real costs."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from mtdata.analytics import strategy_validate as engine
from mtdata.analytics.requests import StrategyValidateRequest
from mtdata.analytics.strategy_signals import StrategyRules
from mtdata.analytics.strategy_validate import validate_strategies
from mtdata.utils.strategy_execution import reversal_trades

from ._broker import MONDAY, Broker, bars_from, random_walk

CROSS = {"id": "cross", "type": "builtin_strategy", "strategy": "sma_cross", "params": {"fast_period": 5, "slow_period": 20}}


def _run(broker, *candidates, **settings):
    settings = {"symbol": "TEST", "n_splits": 3, "commission_bps_per_side": 0.0, **settings}
    return validate_strategies(StrategyValidateRequest(candidates=list(candidates or [CROSS]), **settings), broker)


def _waves(count=3_200):
    """Long, smooth swings that a moving-average cross really can follow."""
    rng = np.random.default_rng(4)
    return bars_from(100 * np.exp(0.05 * np.sin(np.arange(count) / 14) + rng.normal(0, 1e-4, count)))


def test_the_figures_describe_the_trades_of_the_evaluated_bars():
    bars = bars_from(random_walk(900))
    result = _run(Broker(bars), lookback=600, spread_bps=3.0, slippage_bps=0.5, detail="full")
    row, = result["rankings"]

    # The same trades, worked out by hand.
    signal = StrategyRules("sma_cross", 5, 20).positions(bars["close"]).to_numpy()
    trades = reversal_trades(signal, bars["open"].to_numpy(), bars["close"].to_numpy(), start_signal_idx=299)
    returns = np.array([trade.gross_return for trade in trades]) - 4.0 / 1e4
    test = stats.ttest_1samp(returns, 0.0, alternative="greater")
    assert row["trades"] == len(returns)
    assert row["net_expectancy"] == pytest.approx(returns.mean())
    assert row["gross_expectancy"] == pytest.approx(returns.mean() + 4e-4)
    assert row["expectancy_ci_95"] == pytest.approx(stats.ttest_1samp(returns, 0.0).confidence_interval(0.95))
    assert row["mean_return_t_stat"] == pytest.approx(test.statistic)
    assert row["mean_return_p_value"] == pytest.approx(test.pvalue)
    assert row["win_rate"] == pytest.approx((returns > 0).mean())
    assert row["round_trip_cost_bps"] == pytest.approx(4.0)
    assert row["effective_parameters"] == {"fast_period": 5, "slow_period": 20}

    folds = row["folds"]
    assert [fold["trades"] for fold in folds] == np.histogram([trade.entry_idx for trade in trades], [300, 500, 700, 900])[0].tolist()
    assert row["positive_fold_share"] == pytest.approx(np.mean([fold["net_expectancy"] > 0 for fold in folds]))
    sides = row["by_direction"]
    assert sides["long"]["trades"] + sides["short"]["trades"] == row["trades"]
    assert abs(sides["long"]["trades"] - sides["short"]["trades"]) <= 1

    assert result["validation"]["bars_evaluated"] == 600
    assert result["validation"]["evaluation_start"] == folds[0]["start"]
    assert result["validation"]["evaluation_end"] == folds[-1]["end"]
    assert "warnings" not in result


def test_drawdown_is_measured_at_every_close():
    bars = bars_from(random_walk(900))
    row, = _run(Broker(bars), lookback=600, spread_bps=0.0, slippage_bps=0.0)["rankings"]
    signal = StrategyRules("sma_cross", 5, 20).positions(bars["close"]).to_numpy()
    closes, value, account = bars["close"].to_numpy(), 1.0, [1.0]
    for trade in reversal_trades(signal, bars["open"].to_numpy(), closes, start_signal_idx=299):
        account += [value * (1 + trade.direction * (closes[bar] / trade.entry_price - 1)) for bar in range(trade.entry_idx, trade.exit_idx)]
        value *= 1 + trade.gross_return
    account = np.array([*account, value])
    assert row["max_drawdown"] == pytest.approx((1 - account / np.maximum.accumulate(account)).max())


def test_a_rule_with_a_real_edge_is_recognized():
    result = _run(Broker(_waves(), spread_bps=1.0), lookback=3_000, n_splits=5)
    row, = result["rankings"]
    assert row["evidence"]["classification"] == "positive"
    assert all(row["evidence"]["criteria"].values())
    assert row["positive_fold_share"] == 1.0
    assert result["cost_model"]["spread_source"] == "real_quotes"
    assert result["cost_model"]["spread_bps_round_trip"] == pytest.approx(1.0, abs=1e-3)
    assert "folds" not in row


def test_costs_can_turn_a_worthless_rule_into_a_loser():
    broker = Broker(bars_from(random_walk(3_200)))
    free, = _run(broker, lookback=3_000, spread_bps=0.0, slippage_bps=0.0)["rankings"]
    costly, = _run(broker, lookback=3_000, spread_bps=100.0)["rankings"]
    assert free["evidence"]["classification"] == "inconclusive"
    assert costly["evidence"]["classification"] == "negative"


def test_too_few_trades_are_never_positive():
    row, = _run(Broker(_waves(800), spread_bps=1.0), lookback=700, n_splits=2)["rankings"]
    assert 10 <= row["trades"] < 30
    assert row["net_expectancy"] > 0
    assert row["evidence"]["criteria"]["enough_trades"] is False
    assert row["evidence"]["classification"] == "inconclusive"


def test_unknown_overnight_costs_prevent_a_positive_verdict():
    broker = Broker(_waves(), spread_bps=1.0, swap_mode=2, trade_contract_size=None)
    row, = _run(broker, lookback=3_000)["rankings"]
    assert row["evidence"]["criteria"]["cost_model_complete"] is False
    assert row["evidence"]["classification"] == "inconclusive"
    without, = _run(broker, lookback=3_000, include_financing=False)["rankings"]
    assert without["evidence"]["classification"] == "positive"


def test_a_period_without_trades_does_not_count_as_profitable(monkeypatch):
    bars = bars_from(100 * 1.0005 ** np.arange(500))
    # Buy every other bar, but only during the first of the two periods.
    signal = pd.Series(np.where((np.arange(500) < 300) & (np.arange(500) % 2 == 0), 1.0, 0.0))
    monkeypatch.setattr(engine, "_builtin_signal", lambda *_args: signal)
    row, = _run(Broker(bars), {**CROSS, "strategy": "sma_cross_event"}, lookback=400, n_splits=2, barrier={"horizon": 1}, spread_bps=0.0, detail="full")["rankings"]
    assert [fold["trades"] > 0 for fold in row["folds"]] == [True, False]
    assert (row["folds_with_trades"], row["positive_fold_share"]) == (1, 0.5)
    assert row["evidence"]["classification"] == "inconclusive"
    assert row["evidence"]["criteria"]["positive_fold_share_at_least_minimum"] is False


def test_more_candidates_make_a_lucky_result_less_convincing():
    broker = Broker(_waves(), spread_bps=1.0)
    others = [
        {"id": f"sma{slow}", "type": "builtin_strategy", "strategy": "sma_cross", "params": {"fast_period": 5, "slow_period": slow}}
        for slow in (60, 90, 120)
    ]
    alone, = _run(broker, others[0], lookback=2_500)["rankings"]
    together = {row["id"]: row for row in _run(broker, CROSS, *others, lookback=2_500)["rankings"]}
    assert alone["holm_adjusted_p_value"] == alone["mean_return_p_value"]
    raw = sorted(row["mean_return_p_value"] for row in together.values())
    adjusted = sorted(row["holm_adjusted_p_value"] for row in together.values())
    assert adjusted[0] == pytest.approx(min(1.0, 4 * raw[0]))
    assert all(high >= low for high, low in zip(adjusted, raw))
    assert together["sma60"]["deflated_sharpe_probability"] < alone["deflated_sharpe_probability"]


def test_candidates_are_ranked_by_what_they_earned():
    names = {"loss": "short", "flat": "none", "gain": "long"}
    bars = bars_from(100 * 1.0005 ** np.arange(500))

    def signals(close, candidate):
        kind = names[candidate.id]
        if kind == "none":
            return pd.Series(np.where(close.index % 2, 1.0, -1.0))
        return pd.Series(1.0 if kind == "long" else -1.0, index=close.index)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(engine, "_builtin_signal", signals)
        result = _run(
            Broker(bars),
            *({"id": name, "type": "builtin_strategy", "strategy": "sma_cross_event"} for name in names),
            lookback=400, spread_bps=0.0, slippage_bps=0.0, barrier={"horizon": 1},
        )
    assert [row["id"] for row in result["rankings"]] == ["gain", "flat", "loss"]


def test_all_candidates_are_judged_on_the_same_bars(monkeypatch):
    bars = bars_from(random_walk(700))
    histories = []

    def forecast(**settings):
        history = settings["prefetched_df"]
        histories.append((settings["lookback"], len(history), history.index[-1]))
        return {"expected_return": 0.01 if history.index[-1] % 2 else -0.01}

    monkeypatch.setattr("mtdata.forecast.forecast.execute_forecast", forecast)
    candidates = [
        {"id": str(bars_used), "type": "forecast_threshold", "method": "drift", "params": {"lookback": bars_used}, "horizon": 3}
        for bars_used in (30, 200)
    ]
    failed = {"id": "failed", "type": "forecast_threshold", "method": "no_such_model", "params": {"lookback": 400}}
    result = _run(
        Broker(bars), *candidates, CROSS, failed,
        lookback=300, barrier={"horizon": 3}, n_splits=2, spread_bps=1.0, detail="full",
    )
    assert {(bars_used, length) for bars_used, length, _ in histories} == {(30, 30), (200, 200)}
    rows = {row["id"]: row for row in result["rankings"]}
    assert rows["failed"]["evaluation_status"] == "failed"
    assert any("Candidate failed failed" in note for note in result["warnings"])
    windows = {name: [(fold["start"], fold["end"]) for fold in rows[name]["folds"]] for name in ("30", "200", "cross")}
    assert windows["30"] == windows["200"] == windows["cross"]
    assert result["validation"]["bars_evaluated"] == 300


@pytest.mark.parametrize("tp_pct, sl_pct", [(0.5, 0.5), (0.5, None)])
def test_barriers_do_not_apply_to_strategies_that_reverse(tp_pct, sl_pct):
    result = _run(Broker(bars_from(random_walk(400))), lookback=300, barrier={"horizon": 5, "tp_pct": tp_pct, "sl_pct": sl_pct})
    assert result["error_code"] == "incompatible_barrier_for_state_reversal"
    assert result["incompatible_candidates"] == ["cross"]


def test_event_candidates_leave_at_their_barriers():
    candidate = {**CROSS, "strategy": "sma_cross_event"}
    result = _run(Broker(bars_from(random_walk(900)), spread_bps=1.0), candidate, lookback=700, barrier={"horizon": 6, "tp_pct": 0.3, "sl_pct": 0.3})
    row, = result["rankings"]
    assert (row["signal_definition"], row["outcome_model"]) == ("cross_event", "barrier")
    assert result["validation"]["barrier"] == {"horizon": 6, "tp_pct": 0.3, "sl_pct": 0.3, "same_bar_policy": "sl_first"}
    assert row["signal_counts"]["neutral"] > row["signal_counts"]["long"]


@pytest.mark.parametrize("step", [0.0002, 0.01])
def test_barriers_without_a_distance_fit_the_market(step):
    candidate = {**CROSS, "strategy": "sma_cross_event"}
    bars = bars_from(random_walk(3_000, step=step))
    result = _run(Broker(bars), candidate, lookback=2_500, spread_bps=0.0)
    assert result["validation"]["barrier"]["typical_move_pct"] == pytest.approx(100 * step * np.sqrt(12), rel=0.1)

    signal = engine._builtin_signal(bars["close"], StrategyValidateRequest(symbol="TEST", candidates=[candidate]).candidates[0])
    trades = engine._barrier_trades(bars, signal, 12)
    # Quiet or wild, a similar share of the trades reaches a barrier in time.
    assert 0.3 < np.mean([trade.exit_reason == "timeout" for trade in trades]) < 0.7
    fixed = engine._barrier_trades(bars, signal, 12, 0.5, 0.5)
    assert np.mean([trade.exit_reason == "timeout" for trade in fixed]) == pytest.approx(1.0 if step < 0.001 else 0.0, abs=0.05)


def test_the_typical_move_uses_only_the_bars_before_the_trade():
    bars = bars_from(random_walk(300))
    signal = pd.Series(np.where(np.arange(300) == 200, 1.0, 0.0))
    before, = engine._barrier_trades(bars, signal, 5)
    # What happens after the trade does not move its barriers.
    bars.loc[206:, ["open", "high", "low", "close"]] *= 3.0
    after, = engine._barrier_trades(bars, signal, 5)
    assert after == before


def test_a_date_range_decides_which_bars_are_evaluated():
    bars = bars_from(random_walk(900))
    broker = Broker(bars, spread_bps=1.0)
    result = _run(broker, start="2024-01-10", end="2024-01-31", lookback=250)
    assert result["validation"]["evaluation_start"] == "2024-01-10T00:00:00Z"
    assert result["validation"]["evaluation_end"] == "2024-01-31T23:00:00Z"
    assert result["validation"]["bars_evaluated"] == 22 * 24
    assert "warnings" not in result
    # Trades, and so quotes, stay inside the range.
    assert min(broker.quote_requests) >= MONDAY + 9 * 86_400


def test_a_start_without_an_end_runs_to_the_latest_bar():
    broker = Broker(bars_from(random_walk(900)), spread_bps=1.0)
    validation = _run(broker, start="2024-01-10")["validation"]
    assert (validation["bars_evaluated"], validation["evaluation_end"]) == (900 - 9 * 24, "2024-02-07T11:00:00Z")


def test_a_short_history_is_reported():
    result = _run(Broker(bars_from(random_walk(400)), spread_bps=1.0), lookback=1_000)
    assert "Only 380 of the 1000 requested bars were tested" in result["warnings"][0]
    failed = _run(Broker(bars_from(random_walk(150))), lookback=200)
    assert failed["error_code"] == "insufficient_data"


def test_without_a_known_spread_there_is_no_result():
    result = _run(Broker(bars_from(random_walk(400))), lookback=300)
    assert result["success"] is False
    assert result["error_code"] == "cost_model_unavailable"


def test_unknown_symbols_are_reported_before_any_history_is_loaded(monkeypatch):
    monkeypatch.setattr(engine, "_rates_with_warmup", lambda *_args, **_kwargs: pytest.fail("no history is needed"))
    result = _run(Broker(bars_from([1.0])), symbol="NOPE")
    assert result["error_code"] == "symbol_not_found"
    assert result["related_tools"] == ["symbols_list"]


def test_public_symbol_names_are_accepted():
    broker = Broker(bars_from(random_walk(400)), spread_bps=1.0, name="EURUSD")
    assert _run(broker, symbol="EUR/USD", lookback=300)["success"] is True


@pytest.mark.parametrize("bar, field", [(250, "open"), (399, "close")])
def test_a_fill_without_a_price_fails_only_that_candidate(monkeypatch, bar, field):
    bars = bars_from(random_walk(400))
    bars.loc[bar, field] = np.nan
    signal = pd.Series(np.where(np.arange(400) < 249, 1.0, -1.0))
    monkeypatch.setattr(engine, "_rates_with_warmup", lambda *_args, **_kwargs: (bars, 100))
    monkeypatch.setattr(engine, "_builtin_signal", lambda *_args: signal)
    row, = _run(Broker(bars), lookback=300, spread_bps=0.0)["rankings"]
    assert row["evaluation_status"] == "failed"
    assert row["error_code"] == "missing_fill_price"
    assert (row["first_error"]["bar"], row["first_error"]["field"]) == (bar, field)
