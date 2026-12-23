"""Performance figures of simulated trades."""

import numpy as np
import pandas as pd
import pytest

from mtdata.analytics.trade_performance import (
    PERFORMANCE_UNITS,
    compact_metrics,
    drawdown_periods,
    mean_return_evidence,
    monthly_results,
    performance_metrics,
    reported_units,
    trade_distribution,
    trade_outcome,
)

from ._broker import HOUR, MONDAY


def test_drawdown_counts_losses_of_trades_that_were_still_open():
    returns = [0.1]
    closed_only = performance_metrics(returns, "H1", 1, 0.0)
    assert closed_only["max_drawdown"] == 0.0
    # The trade halved the account before it ended with a profit.
    while_open = performance_metrics(returns, "H1", 1, 0.0, equity=np.array([1.0, 0.5, 0.8, 1.1]))
    assert while_open["max_drawdown"] == pytest.approx(0.5)
    assert while_open["max_drawdown_pct"] == pytest.approx(50.0)
    assert while_open["cumulative_return"] == closed_only["cumulative_return"]


def test_a_loss_on_the_first_bar_is_a_drawdown_from_the_starting_capital():
    metrics = performance_metrics([-0.2], "H1", 1, 0.0, equity=np.array([0.9, 0.8]))
    assert metrics["max_drawdown"] == pytest.approx(0.2)


def test_risk_ratios_measure_the_ups_and_downs_of_every_bar():
    rng = np.random.default_rng(1)
    changes = rng.normal(0.0002, 0.001, 3_000)
    equity = np.cumprod(1.0 + changes)
    trades = np.diff(np.concatenate(([1.0], equity[99::100]))) / np.concatenate(([1.0], equity[99:-1:100]))
    metrics = performance_metrics(trades, "H1", 1, 0.0, symbol="EURUSD", evaluation_bars=3_000, equity=equity)
    yearly = np.sqrt(metrics["bars_per_year"])
    assert metrics["sharpe_ratio"] == pytest.approx(changes.mean() / changes.std(ddof=1) * yearly, rel=1e-6)
    downside = np.sqrt(np.mean(np.minimum(changes, 0.0) ** 2))
    assert metrics["sortino_ratio"] == pytest.approx(changes.mean() / downside * yearly, rel=1e-6)
    assert metrics["annual_return"] == pytest.approx(equity[-1] ** (metrics["bars_per_year"] / 3_000) - 1.0)


def test_yearly_figures_need_thirty_trades_and_a_quarter_of_a_year():
    few = performance_metrics([0.01] * 29, "H1", 1, 0.0, evaluation_bars=3_000)
    assert few["annual_return"] is None
    assert few["sharpe_ratio"] is None
    assert few["metrics_reliability"] == "low"
    short = performance_metrics([0.01, -0.005] * 20, "H1", 1, 0.0, evaluation_bars=500)
    assert short["annual_return"] is None
    enough = performance_metrics([0.01, -0.005] * 20, "H1", 1, 0.0, evaluation_bars=3_000)
    assert enough["annual_return"] > 0
    assert "metrics_reliability" not in enough


def test_a_compact_answer_leaves_out_figures_from_too_few_trades():
    compact = compact_metrics(performance_metrics([0.01, -0.02], "H1", 1, 0.0))
    assert "win_rate" not in compact
    assert "max_drawdown" not in compact
    assert compact["trades_observed"] == 2
    assert compact["metrics_reliability"] == "low"
    assert compact_metrics(None) == {}


def test_the_kelly_fraction_weighs_wins_against_losses():
    metrics = performance_metrics([0.02, -0.01, 0.04, -0.02], "H1", 1, 0.0)
    assert metrics["win_rate"] == 0.5
    assert metrics["avg_win_return"] == pytest.approx(0.03)
    assert metrics["avg_loss_return"] == -metrics["avg_loss_magnitude"] == pytest.approx(-0.015)
    assert metrics["avg_loss_return_pct"] == pytest.approx(-1.5)
    assert metrics["avg_win_loss_ratio"] == pytest.approx(2.0)
    assert metrics["profit_factor"] == pytest.approx(2.0)
    assert metrics["kelly_fraction"] == pytest.approx(0.25)
    assert metrics["half_kelly_fraction"] == pytest.approx(0.125)


def test_breakeven_trades_lower_the_win_rate_but_are_no_losses():
    metrics = performance_metrics([0.02, 0, -0.01, 0], "H1", 1, 0.0)
    assert metrics["breakeven_trades"] == 2
    assert metrics["win_rate"] == 0.25
    assert metrics["kelly_fraction"] == pytest.approx(0.25)


def test_unusable_returns_are_skipped_and_a_total_loss_stays_a_number():
    assert performance_metrics([None, np.inf, np.nan], "H1", 1, 0.0)["metrics_reliability"] == "empty"
    assert performance_metrics([None, np.inf, 0.01], "H1", 1, 0.0)["trades_observed"] == 1
    ruined = performance_metrics([0.01, -1.5, 0.03, -1.0], "H1", 1, 0.0)
    assert ruined["avg_return_per_trade"] == pytest.approx(np.mean([0.01, -0.999, 0.03, -0.999]))
    assert 0.0 <= ruined["max_drawdown"] <= 1.0


def test_without_the_account_value_risk_ratios_use_the_closed_trades():
    returns = np.array([-0.01, -0.02, 0.05, 0.03] * 15)
    metrics = performance_metrics(returns, "H1", 1, 0.0)
    yearly = np.sqrt(metrics["trades_per_year"])
    downside = np.sqrt(np.mean(np.minimum(returns, 0.0) ** 2))
    assert metrics["sortino_ratio"] == pytest.approx(returns.mean() / downside * yearly)
    assert metrics["sharpe_ratio"] == pytest.approx(returns.mean() / returns.std(ddof=1) * yearly)
    # Fewer trades per year make the yearly ratio smaller.
    rarer = performance_metrics(returns, "H1", 1, 0.0, trade_spacing_bars=4)
    assert metrics["sharpe_ratio"] / rarer["sharpe_ratio"] == pytest.approx(2.0)
    assert performance_metrics(returns, "H9", 1, 0.0)["sharpe_ratio"] is None


def test_a_year_has_the_bars_that_the_market_really_trades():
    # A stock that trades for seven hours a day.
    times = [
        (day + pd.Timedelta(hours=14 + hour)).timestamp()
        for day in pd.bdate_range("2025-01-02", periods=40, tz="UTC") for hour in range(7)
    ]
    metrics = performance_metrics([0.001, -0.0005] * 20, "H1", 12, 0.0, symbol="AAPL", observed_times=times)
    assert metrics["bars_per_year"] == 252 * 7
    assert metrics["trades_per_year"] == pytest.approx(252 * 7 / 12)
    assert metrics["annualization_basis"] == "252_trading_days_observed_session"
    whole_period = performance_metrics([0.001] * 40, "H1", 1, 0.0, symbol="EURUSD", evaluation_bars=5_000)
    assert whole_period["annualization_method"] == "evaluation_duration"
    assert whole_period["trades_per_year"] == pytest.approx(40 / (5_000 / 6_240))
    assert whole_period["annual_return"] == pytest.approx(1.001 ** (40 / (5_000 / 6_240)) - 1.0)


@pytest.mark.parametrize("value, outcome", [
    (1e-13, "breakeven"), (-1e-13, "breakeven"), (1e-6, "winning"), (-1e-6, "losing"), (None, "breakeven"),
])
def test_rounding_noise_is_neither_a_win_nor_a_loss(value, outcome):
    assert trade_outcome(value) == outcome


@pytest.mark.parametrize("mean, count, expected", [
    (0.01, 100, "positive"),
    (-0.01, 100, "negative"),
    (0.0, 100, "inconclusive"),
    (0.01, 29, "inconclusive"),  # a clear profit, but from too few trades
    (-0.01, 29, "negative"),
])
def test_evidence_needs_an_average_that_chance_does_not_explain(mean, count, expected):
    returns = mean + np.resize([0.01, -0.01], count)
    evidence = mean_return_evidence(returns)
    assert evidence["classification"] == expected
    low, high = evidence["confidence_interval_95_pct"]
    assert low < evidence["avg_return_per_trade_pct"] < high


def test_one_trade_proves_nothing():
    assert mean_return_evidence(np.array([0.5]))["classification"] == "inconclusive"
    assert "confidence_interval_95_pct" not in mean_return_evidence(np.array([0.5]))


def _hours(count):
    return MONDAY + HOUR * np.arange(count)


def test_drawdown_periods_run_from_a_high_to_the_recovery():
    equity = np.array([1.10, 1.05, 1.00, 1.11, 1.08, 1.05])
    deepest, last = drawdown_periods(_hours(6), equity)
    assert deepest == {
        "start": "2024-01-01T00:00Z",
        "lowest": "2024-01-01T02:00Z",
        "end": "2024-01-01T03:00Z",
        "drawdown_pct": pytest.approx(100 * (1 - 1 / 1.1), abs=1e-6),
        "bars": 2,
        "recovered": True,
    }
    assert (last["start"], last["lowest"], last["end"]) == ("2024-01-01T03:00Z", "2024-01-01T05:00Z", "2024-01-01T05:00Z")
    assert last["recovered"] is False


def test_drawdown_periods_include_a_loss_from_the_start_and_keep_the_deepest():
    assert drawdown_periods(_hours(2), np.array([0.9, 1.2]))[0]["start"] == "2024-01-01T00:00Z"
    assert drawdown_periods(_hours(3), np.array([1.0, 1.1, 1.2])) == []
    waves = np.tile([1.0, 0.99, 0.95, 1.0], 20) * np.repeat(np.linspace(1.0, 1.2, 20), 4)
    periods = drawdown_periods(_hours(80), waves, limit=3)
    assert len(periods) == 3
    assert periods[0]["drawdown_pct"] == max(period["drawdown_pct"] for period in periods)


def test_months_add_up_to_the_whole_result():
    days = MONDAY + 86_400 * np.arange(91)  # January to March 2024
    equity = 1.001 ** np.arange(1, 92)
    months = monthly_results(days, equity, [days[10], days[12], days[70]], np.array([0.02, -0.01, 0.0]))
    assert [row["month"] for row in months] == ["2024-01", "2024-02", "2024-03"]
    assert [(row["trades"], row["winning"], row["losing"]) for row in months] == [(2, 1, 1), (0, 0, 0), (1, 0, 0)]
    assert np.prod([1 + row["return_pct"] / 100 for row in months]) == pytest.approx(equity[-1], abs=1e-6)


def test_the_distribution_groups_trades_by_outcome():
    rows = trade_distribution(np.array([0.02, 0.04, -0.01, 0.0]))
    assert rows["winning"] == {"count": 2, "avg_return": pytest.approx(0.03), "max": 0.04, "min": 0.02}
    assert rows["losing"]["count"] == 1
    assert rows["breakeven"] == {"count": 1}
    assert "losing" not in trade_distribution(np.array([0.1]))


def test_units_are_listed_only_for_fields_in_the_answer():
    units = reported_units({"summary": {"net_return": 0.1}, "trades": [{"cost_bps": 1.0}], "units": {"win_rate": 1}}, PERFORMANCE_UNITS)
    assert units == {"returns": "return_fraction", "net_return": "return_fraction", "cost_bps": "basis_points"}
