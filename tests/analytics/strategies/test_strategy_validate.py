"""Validation judges fixed rules by their results after real costs."""

import numpy as np
import pandas as pd
import pytest

from mtdata.analytics import strategy_validate as engine
from mtdata.analytics.requests import StrategyValidateRequest
from mtdata.analytics.strategy_backtest import strategy_backtest
from mtdata.analytics.strategy_signals import StrategyRules
from mtdata.analytics.strategy_validate import validate_strategies
from mtdata.analytics.trade_performance import judge_trades
from mtdata.forecast import backtest_engine
from mtdata.forecast.backtest import forecast_backtest
from mtdata.forecast.requests import StrategyBacktestRequest
from mtdata.services.data_service import fetch_history_frame
from mtdata.utils.strategy_execution import reversal_trades

from ._broker import MONDAY, Broker, bars_from, random_walk

CROSS = {"id": "cross", "type": "builtin_strategy", "strategy": "sma_cross", "params": {"fast_period": 5, "slow_period": 20}}


def _run(broker, *candidates, **settings):
    settings = {"symbol": "TEST", "n_splits": 3, "commission_bps_per_side": 0.0, **settings}
    return validate_strategies(StrategyValidateRequest(candidates=list(candidates or [CROSS]), **settings), broker)


def _waves(count=3_200, noise=0.01):
    """Long swings that a moving-average cross really can follow, with enough noise that some of its trades lose."""
    rng = np.random.default_rng(4)
    return bars_from(100 * np.exp(0.05 * np.sin(np.arange(count) / 14) + rng.normal(0, noise, count)))


def test_the_figures_describe_the_trades_of_the_evaluated_bars():
    bars = bars_from(random_walk(900))
    result = _run(Broker(bars), lookback=600, spread_bps=3.0, slippage_bps=0.5, detail="full")
    row, = result["rankings"]

    # The same trades, worked out by hand.
    signal = StrategyRules("sma_cross", 5, 20).positions(bars["close"]).to_numpy()
    trades = reversal_trades(signal, bars["open"].to_numpy(), bars["close"].to_numpy(), start_signal_idx=299)
    returns = np.array([trade.gross_return for trade in trades]) - 4.0 / 1e4
    assert row["trades"] == len(returns)
    assert row["avg_return_per_trade_pct"] == pytest.approx(100 * returns.mean())
    assert row["avg_gross_return_per_trade_pct"] == pytest.approx(100 * returns.mean() + 0.04)
    assert row["win_rate_pct"] == pytest.approx(100 * (returns > 0).mean())
    assert row["profit_factor"] == pytest.approx(returns[returns > 0].sum() / -returns[returns < 0].sum())
    assert row["round_trip_cost_bps"] == pytest.approx(4.0)
    evidence, = judge_trades(returns)
    assert row["evidence"] == {name: evidence[name] for name in ("classification", "explanation")}
    assert row["confidence_interval_95_pct"] == pytest.approx(evidence["confidence_interval_95_pct"])
    assert row["effective_parameters"] == {"fast_period": 5, "slow_period": 20}

    folds = row["folds"]
    assert [fold["trades"] for fold in folds] == np.histogram([trade.entry_idx for trade in trades], [300, 500, 700, 900])[0].tolist()
    assert row["positive_fold_share"] == pytest.approx(np.mean([fold["avg_return_per_trade_pct"] > 0 for fold in folds]))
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
    assert row["max_drawdown_pct"] == pytest.approx(100 * (1 - account / np.maximum.accumulate(account)).max(), rel=1e-3)


def test_a_rule_with_a_real_edge_is_recognized():
    result = _run(Broker(_waves(), spread_bps=1.0), lookback=3_000, n_splits=5)
    row, = result["rankings"]
    assert row["evidence"]["classification"] == "positive"
    assert row["positive_fold_share"] == 1.0
    assert row["p_value"] < 0.001
    assert result["cost_quality"] == "observed"
    assert result["cost_model"]["spread_source"] == "real_quotes"
    assert result["cost_model"]["spread_bps_round_trip"] == pytest.approx(1.0, abs=1e-3)


def test_the_answer_begins_with_the_verdict():
    slow = {**CROSS, "id": "slow", "params": {"fast_period": 5, "slow_period": 120}}
    failed = {"id": "failed", "type": "forecast_threshold", "method": "no_such_model"}
    broker = Broker(_waves(), spread_bps=1.0)

    alone = _run(broker, lookback=3_000)
    assert list(alone)[:4] == ["success", "symbol", "timeframe", "verdict"]
    assert alone["verdict"] == alone["rankings"][0]["evidence"]["explanation"]
    both = _run(broker, CROSS, slow, failed, lookback=2_500)
    assert both["verdict"] == "1 of 2 rules earned more than chance explains, after costs: cross. 1 could not be judged."
    assert _run(broker, CROSS, failed, lookback=3_000)["verdict"] == f"cross: {alone['verdict']} 1 could not be judged."
    walk = _run(Broker(bars_from(random_walk(3_200)), spread_bps=1.0), CROSS, slow, lookback=2_500)
    assert walk["verdict"] == "None of 2 rules earned more than chance explains, after costs."


def test_a_short_answer_has_each_figure_once_and_rounded():
    broker = Broker(bars_from(random_walk(3_200)), spread_bps=1.0)
    candidate = {"id": "drift", "type": "forecast_threshold", "method": "drift", "long_above": 0.000123456}
    short, full = (_run(broker, CROSS, candidate, lookback=1_500, detail=detail) for detail in ("compact", "full"))
    row = next(row for row in short["rankings"] if row["id"] == "cross")
    assert list(row)[:4] == ["id", "evidence", "trades", "avg_return_per_trade_pct"]
    for name in ("avg_return_per_trade_pct", "max_drawdown_pct", "profit_factor", "win_rate_pct"):
        assert len(str(abs(row[name])).replace(".", "").strip("0")) <= 4
    detailed = next(row for row in full["rankings"] if row["id"] == "cross")
    assert row.keys() < detailed.keys()
    assert {"folds", "by_direction", "signal_counts", "avg_gross_return_per_trade_pct"} <= detailed.keys() - row.keys()
    assert full["candidate_counts"]["complete"] == 2 and "candidate_counts" not in short
    # Settings are not rounded.
    settings = next(row["effective_parameters"] for row in short["rankings"] if row["id"] == "drift")
    assert settings["long_above"] == 0.000123456


def test_costs_can_turn_a_worthless_rule_into_a_loser():
    broker = Broker(bars_from(random_walk(3_200)))
    free, = _run(broker, lookback=3_000, spread_bps=0.0, slippage_bps=0.0)["rankings"]
    costly, = _run(broker, lookback=3_000, spread_bps=100.0)["rankings"]
    assert free["evidence"]["classification"] == "inconclusive"
    assert costly["evidence"]["classification"] == "negative"


def test_too_few_trades_are_never_positive():
    row, = _run(Broker(_waves(800), spread_bps=1.0), lookback=700, n_splits=2)["rankings"]
    assert 10 <= row["trades"] < 30
    assert row["avg_return_per_trade_pct"] > 0
    assert row["evidence"]["classification"] == "inconclusive"
    assert row["evidence"]["explanation"].startswith(f"Only {row['trades']} trades. At least 30 are needed")


def test_unknown_overnight_costs_prevent_a_positive_verdict():
    broker = Broker(_waves(), spread_bps=1.0, swap_mode=2, trade_contract_size=None)
    result = _run(broker, lookback=3_000)
    row, = result["rankings"]
    assert result["cost_model"]["complete"] is False
    assert row["evidence"]["classification"] == "inconclusive"
    assert "but not every cost is known" in row["evidence"]["explanation"]
    without, = _run(broker, lookback=3_000, include_financing=False)["rankings"]
    assert without["evidence"]["classification"] == "positive"


def test_an_unknown_commission_prevents_a_positive_verdict():
    broker = Broker(_waves(), spread_bps=1.0)
    result = _run(broker, lookback=3_000, commission_bps_per_side=None)
    row, = result["rankings"]
    assert (result["cost_model"]["complete"], result["cost_model"]["commission_source"]) == (False, "none_found")
    assert row["evidence"]["classification"] == "inconclusive"
    assert "not every cost is known. The warnings say what is missing" in row["evidence"]["explanation"]
    assert "commission_bps_per_side" in result["warnings"][0]["message"]
    # A rule that loses even without it is bad for certain.
    costly, = _run(broker, lookback=3_000, commission_bps_per_side=None, spread_bps=900.0)["rankings"]
    assert costly["evidence"]["classification"] == "negative"


def test_a_period_without_trades_does_not_count_as_profitable(monkeypatch):
    bars = bars_from(100 * 1.0005 ** np.arange(500))
    # Buy every other bar, but only during the first of the two periods.
    signal = pd.Series(np.where((np.arange(500) < 300) & (np.arange(500) % 2 == 0), 1.0, 0.0))
    monkeypatch.setattr(engine, "_builtin_signal", lambda *_args: signal)
    row, = _run(Broker(bars), {**CROSS, "strategy": "sma_cross_event"}, lookback=400, n_splits=2, barrier={"horizon": 1}, spread_bps=0.0, detail="full")["rankings"]
    assert [fold["trades"] > 0 for fold in row["folds"]] == [True, False]
    assert (row["folds_with_trades"], row["positive_fold_share"]) == (1, 0.5)


def test_a_gain_that_only_few_periods_share_is_not_positive():
    # After the swings that the rule follows, the price hardly moves, and each trade loses its costs.
    waves, still = _waves(1_600)["close"], np.random.default_rng(5).normal(0, 2e-4, 1_600)
    bars = bars_from(np.concatenate((waves, waves.iloc[-1] * np.exp(np.cumsum(still)))))
    row, = _run(Broker(bars, spread_bps=10.0), lookback=3_000, n_splits=5)["rankings"]
    assert row["p_value"] < 0.025
    assert row["evidence"]["classification"] == "inconclusive"
    assert "but only 3 of 5 periods made money" in row["evidence"]["explanation"]
    enough, = _run(Broker(bars, spread_bps=10.0), lookback=3_000, n_splits=5, min_positive_fold_share=0.6)["rankings"]
    assert enough["evidence"]["classification"] == "positive"


def test_more_candidates_make_a_lucky_result_less_convincing():
    broker = Broker(_waves(noise=0.015), spread_bps=1.0)
    lucky, *others = [
        {"id": f"sma{slow}", "type": "builtin_strategy", "strategy": "sma_cross", "params": {"fast_period": 5, "slow_period": slow}}
        for slow in (50, 60, 90, 120)
    ]
    alone, = _run(broker, lucky, lookback=2_500)["rankings"]
    together = next(row for row in _run(broker, lucky, *others, lookback=2_500)["rankings"] if row["id"] == "sma50")
    # The same trades, but a rule that was picked from four has to be clearer.
    assert together["avg_return_per_trade_pct"] == alone["avg_return_per_trade_pct"]
    assert together["p_value"] == pytest.approx(4 * alone["p_value"], abs=5e-4)
    assert (alone["evidence"]["classification"], together["evidence"]["classification"]) == ("positive", "inconclusive")


def test_the_accepted_chance_of_a_false_alarm_decides():
    broker = Broker(bars_from(random_walk(3_200, seed=11)), spread_bps=0.0)
    verdicts = {}
    for alpha in (0.001, 0.025, 0.05, 0.4):
        row, = _run(broker, lookback=3_000, slippage_bps=0.0, significance_alpha=alpha, min_positive_fold_share=0.0)["rankings"]
        verdicts[alpha] = row["evidence"]["classification"] == "positive"
        assert verdicts[alpha] == (row["p_value"] <= alpha)
    assert sorted(verdicts.values()) == list(verdicts.values()) and len(set(verdicts.values())) == 2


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


@pytest.mark.parametrize("strategy", ["sma_cross", "ema_cross", "rsi_reversion"])
@pytest.mark.parametrize("hold", [None, 7])
def test_a_rule_means_the_same_in_both_tools(strategy, hold):
    """rsi_reversion left at a target or a stop here, so nobody could check the result of a backtest."""
    broker = Broker(bars_from(random_walk(2_200, seed=5)), spread_bps=1.0)
    settings = {"lookback": 2_000, "commission_bps_per_side": 0.0}
    backtest = strategy_backtest(StrategyBacktestRequest(symbol="TEST", strategy=strategy, max_hold_bars=hold, detail="full", **settings), broker)
    rule = {"id": strategy, "type": "builtin_strategy", "strategy": strategy, "params": {} if hold is None else {"max_hold_bars": hold}}
    row, = _run(broker, rule, detail="full", **settings)["rankings"]
    returns = [trade["return_net"] for trade in backtest["trades"]]
    assert row["trades"] == len(returns) > 20
    assert row["avg_return_per_trade_pct"] == pytest.approx(100 * np.mean(returns), abs=1e-6)
    assert row["max_drawdown_pct"] == backtest["metrics"]["max_drawdown_pct"]
    assert row["evidence"]["classification"] == backtest["evidence"]["classification"]


def test_the_rsi_rule_with_a_target_and_a_stop_has_its_own_name():
    broker = Broker(bars_from(random_walk(1_500)), spread_bps=1.0)
    rules = [{"id": name, "type": "builtin_strategy", "strategy": name} for name in ("rsi_reversion", "rsi_reversion_event")]
    rows = {row["id"]: row for row in _run(broker, *rules, lookback=1_200, detail="full")["rankings"]}
    assert (rows["rsi_reversion"]["signal_definition"], rows["rsi_reversion"]["outcome_model"]) == ("state_reversal", "position_reversal")
    event = rows["rsi_reversion_event"]
    assert (event["signal_definition"], event["outcome_model"]) == ("zone_entry_event", "barrier")
    # It enters once when the zone is reached, and not again while the price stays there.
    assert sum(event["signal_counts"][side] for side in ("long", "short")) < sum(
        rows["rsi_reversion"]["signal_counts"][side] for side in ("long", "short")
    )


@pytest.mark.parametrize("barrier, named", [
    ({"tp_pct": 0.5, "sl_pct": 0.5}, "barrier tp_pct, sl_pct"), ({"tp_pct": 0.5}, "barrier tp_pct"),
    ({"horizon": 3}, "barrier horizon"), ({"same_bar_policy": "tp_first"}, "barrier same_bar_policy"),
])
def test_barriers_without_effect_are_refused(barrier, named):
    """A shorter horizon gave the same trades as before, without a word."""
    broker = Broker(bars_from(random_walk(400)), spread_bps=1.0)
    result = _run(broker, lookback=300, barrier=barrier)
    assert result["error_code"] == "incompatible_barrier_for_state_reversal"
    assert result["error"].startswith(f"{named} would have no effect on cross, because")
    assert result["incompatible_candidates"] == ["cross"]
    assert "max_hold_bars" in result["remediation"]
    # Beside a rule that uses it, the horizon is no mistake. A target would still suggest that all rules have one.
    event = {"id": "event", "type": "builtin_strategy", "strategy": "ema_cross_event"}
    mixed = _run(broker, CROSS, event, lookback=300, barrier=barrier)
    assert (mixed.get("error_code") == "incompatible_barrier_for_state_reversal") is ("_pct" in named)


def test_defaults_of_the_barrier_can_be_sent_along():
    defaults = {"horizon": 12, "tp_pct": None, "sl_pct": None, "same_bar_policy": "sl_first"}
    assert _run(Broker(bars_from(random_walk(700)), spread_bps=1.0), lookback=600, barrier=defaults)["success"] is True


def test_event_candidates_leave_at_their_barriers():
    candidate = {**CROSS, "strategy": "sma_cross_event"}
    result = _run(
        Broker(bars_from(random_walk(900)), spread_bps=1.0), candidate, lookback=700,
        barrier={"horizon": 6, "tp_pct": 0.3, "sl_pct": 0.3}, detail="full",
    )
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
    assert (failed["bars_available"], failed["bars_required"]) == (150, 200)
    assert failed["error"].startswith("Only 150 complete bars can be tested")


class _Unanswered(Broker):
    """A terminal that does not answer, as while it downloads old bars."""

    def copy_rates_from(self, *_request):
        return None

    copy_rates_range = copy_rates_from_pos = copy_rates_from


@pytest.mark.parametrize("period", [{}, {"start": "2024-01-10"}])
def test_history_that_cannot_be_loaded_is_reported_like_in_a_backtest(period):
    broker = _Unanswered(bars_from(random_walk(400)))
    validated = _run(broker, **period)
    backtest = strategy_backtest(StrategyBacktestRequest(symbol="TEST", **period), broker)
    assert validated == backtest
    assert validated["error_code"] == "history_unavailable" and "Failed to get candle history" in validated["error"]


def test_a_period_that_begins_before_the_first_bar_is_named(monkeypatch):
    """A test since 2020 on bars since 2024 looked like years of evidence."""
    broker = Broker(bars_from(random_walk(900)), spread_bps=1.0)
    note = "The broker's first bar is from 2024-01-01, so the test does not begin on 2020-05-01."
    monkeypatch.setattr(backtest_engine, "_fetch_history", lambda *request, **bounds: fetch_history_frame(*request, gateway=broker, **bounds))

    def notes(start):
        return [
            _run(broker, start=start).get("warnings", []),
            strategy_backtest(StrategyBacktestRequest(symbol="TEST", commission_bps_per_side=0.0, start=start), broker).get("warnings", []),
            forecast_backtest("TEST", methods=["naive", "drift"], start=start, gateway=broker, commission_bps_per_side=0.0).get("warnings", []),
        ]

    assert [found[0] for found in notes("2020-05-01")] == [note] * 3
    # Markets close for some days around New Year.
    assert not [text for found in notes("2023-12-24") for text in found if "first bar" in text]
    # Without bars before the period, its first ones are needed to begin with, and all rules are tested later.
    ends = "because the broker has no earlier bars."
    assert [found[0] for found in notes("2024-01-01")] == [
        f"The first 20 bars of the period only prepare the signals, {ends}",
        f"The first 50 bars of the period only start the indicators, {ends}",
        f"The first 50 bars of the period are only learned from, {ends}",
    ]
    assert not [text for found in notes("2024-01-10") for text in found if ends in text]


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
