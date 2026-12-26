"""Performance figures of simulated trades, and what they prove."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binom

from mtdata.analytics.trade_performance import (
    PERFORMANCE_UNITS,
    compact_metrics,
    drawdown_periods,
    judge_trades,
    monthly_results,
    performance_metrics,
    reported_units,
    trade_distribution,
    trade_outcome,
)

from ._broker import HOUR, MONDAY


def _metrics(returns, equity=None, timeframe="H1", **settings):
    returns = np.asarray(returns, dtype=float)
    return performance_metrics(returns, np.cumprod(1.0 + returns) if equity is None else equity, timeframe, **settings)


def test_drawdown_counts_losses_of_trades_that_were_still_open():
    # The trade halved the account before it ended with a profit.
    metrics = _metrics([0.1], np.array([1.0, 0.5, 0.8, 1.1]))
    assert metrics["max_drawdown_pct"] == pytest.approx(50.0)
    assert metrics["cumulative_return_pct"] == metrics["avg_return_per_trade_pct"] == pytest.approx(10.0)


def test_a_loss_on_the_first_bar_is_a_drawdown_from_the_starting_capital():
    assert _metrics([-0.2], np.array([0.9, 0.8]))["max_drawdown_pct"] == pytest.approx(20.0)


def test_risk_ratios_measure_the_ups_and_downs_of_every_bar():
    rng = np.random.default_rng(1)
    changes = rng.normal(0.0002, 0.001, 3_000)
    equity = np.cumprod(1.0 + changes)
    trades = np.diff(np.concatenate(([1.0], equity[99::100]))) / np.concatenate(([1.0], equity[99:-1:100]))
    metrics = _metrics(trades, equity, symbol="EURUSD")
    yearly = np.sqrt(metrics["bars_per_year"])
    assert metrics["sharpe_ratio"] == pytest.approx(changes.mean() / changes.std(ddof=1) * yearly, rel=1e-6)
    downside = np.sqrt(np.mean(np.minimum(changes, 0.0) ** 2))
    assert metrics["sortino_ratio"] == pytest.approx(changes.mean() / downside * yearly, rel=1e-6)
    assert metrics["annual_return_pct"] == pytest.approx(100 * (equity[-1] ** (metrics["bars_per_year"] / 3_000) - 1.0))
    assert metrics["calmar_ratio"] == pytest.approx(metrics["annual_return_pct"] / metrics["max_drawdown_pct"], rel=1e-5)


@pytest.mark.parametrize("count, bars, timeframe, known", [
    (29, 3_000, "H1", (False, False)),
    (40, 500, "H1", (True, False)),
    (40, 3_000, "H1", (True, True)),
    (40, 3_000, "H9", (False, False)),  # nobody knows how many of them make a year
])
def test_yearly_figures_need_thirty_trades_and_a_quarter_of_a_year(count, bars, timeframe, known):
    returns = np.resize([0.01, -0.005], count)
    equity = np.concatenate((np.ones(bars - count), np.cumprod(1.0 + returns)))
    metrics = _metrics(returns, equity, timeframe)
    assert tuple(metrics[name] is not None for name in ("sharpe_ratio", "annual_return_pct")) == known


def test_a_compact_answer_has_no_figures_from_too_few_trades():
    assert compact_metrics(_metrics([0.01, -0.02])) == {}
    many = compact_metrics(_metrics([0.01, -0.02] * 15))
    assert many["win_rate_pct"] == 50.0
    # The answer around it says how many trades there were, and what they cost.
    assert not {"trades_observed", "cumulative_return_pct", "kelly_fraction"} & set(many)


def test_without_trades_there_are_only_counts():
    metrics = _metrics([], np.ones(100))
    assert (metrics["trades_observed"], metrics["cumulative_return_pct"], metrics["max_drawdown_pct"]) == (0, 0.0, 0.0)
    assert metrics["win_rate_pct"] is metrics["avg_return_per_trade_pct"] is metrics["profit_factor"] is None


def test_the_kelly_fraction_weighs_wins_against_losses():
    metrics = _metrics([0.02, -0.01, 0.04, -0.02])
    assert metrics["win_rate_pct"] == 50.0
    assert metrics["avg_win_return_pct"] == pytest.approx(3.0)
    assert metrics["avg_loss_return_pct"] == pytest.approx(-1.5)
    assert metrics["avg_win_loss_ratio"] == metrics["profit_factor"] == pytest.approx(2.0)
    assert metrics["kelly_fraction"] == pytest.approx(0.25)
    assert metrics["half_kelly_fraction"] == pytest.approx(0.125)


def test_breakeven_trades_lower_the_win_rate_but_are_no_losses():
    metrics = _metrics([0.02, 0, -0.01, 0])
    assert metrics["breakeven_trades"] == 2
    assert metrics["win_rate_pct"] == 25.0
    assert metrics["kelly_fraction"] == pytest.approx(0.25)


def test_a_year_has_the_bars_that_the_market_really_trades():
    # A stock that trades for seven hours a day.
    times = [
        (day + pd.Timedelta(hours=14 + hour)).timestamp()
        for day in pd.bdate_range("2025-01-02", periods=40, tz="UTC") for hour in range(7)
    ]
    metrics = _metrics([0.001, -0.0005] * 20, np.ones(280), symbol="AAPL", observed_times=times)
    assert metrics["bars_per_year"] == 252 * 7
    assert metrics["trades_per_year"] == pytest.approx(252)
    assert metrics["annualization_basis"] == "252_trading_days_observed_session"


@pytest.mark.parametrize("value, outcome", [
    (1e-13, "breakeven"), (-1e-13, "breakeven"), (1e-6, "winning"), (-1e-6, "losing"), (None, "breakeven"),
])
def test_rounding_noise_is_neither_a_win_nor_a_loss(value, outcome):
    assert trade_outcome(value) == outcome


@pytest.mark.parametrize("mean, count, expected", [
    (0.01, 100, "positive"),
    (-0.01, 100, "negative"),
    (0.0, 100, "inconclusive"),
    # Too few trades to judge, whichever way they went.
    (0.01, 29, "inconclusive"),
    (-0.01, 29, "inconclusive"),
])
def test_evidence_needs_an_average_that_chance_does_not_explain(mean, count, expected):
    returns = mean + np.resize([0.02, -0.02], count)
    evidence, = judge_trades(returns)
    assert evidence["classification"] == expected
    assert evidence["avg_return_per_trade_pct"] == pytest.approx(100 * returns.mean())
    if count < 30:
        assert evidence["explanation"].startswith("Only 29 trades. At least 30 are needed")
        assert not {"confidence_interval_95_pct", "p_value"} & set(evidence)
    else:
        low, high = evidence["confidence_interval_95_pct"]
        assert low < evidence["avg_return_per_trade_pct"] < high
        # Its p-value would be close to 1, which looks like no evidence at all.
        assert ("p_value" in evidence) is (expected != "negative")


def test_the_interval_and_the_verdict_never_contradict_each_other():
    rng = np.random.default_rng(1)
    seen = set()
    for _ in range(200):
        # Many small gains and few large losses, with a small edge or none.
        evidence, = judge_trades(rng.choice([0.0, 0.4]) + 1.0 - rng.exponential(1.0, 60))
        low, high = evidence["confidence_interval_95_pct"]
        assert evidence["classification"] == ("positive" if low > 0 else "negative" if high < 0 else "inconclusive")
        seen.add(evidence["classification"])
    assert seen == {"positive", "negative", "inconclusive"}


@pytest.mark.parametrize("target, stop, trades", [(1, 10, 30), (1, 10, 40), (1, 10, 100), (1, 20, 30), (1, 1, 60), (10, 1, 40)])
def test_a_fair_game_is_rarely_called_good_or_bad(target, stop, trades):
    """With Student's t-test, a target of 1 and a stop of 20 were called positive after 30 trades in 23% of cases."""
    share = {"positive": 0.0, "negative": 0.0, "inconclusive": 0.0}
    for lost in range(trades + 1):
        evidence, = judge_trades(np.repeat([0.001 * target, -0.001 * stop], [trades - lost, lost]))
        share[evidence["classification"]] += binom.pmf(lost, trades, target / (target + stop))
    assert max(share["positive"], share["negative"]) < 0.03


def test_wins_without_losses_prove_nothing():
    # Every trade reached its target, and only the costs differ. To any test, that gain looks certain.
    gains = 0.001 - np.random.default_rng(2).uniform(1e-5, 2e-5, 32)
    evidence, = judge_trades(gains)
    assert evidence["classification"] == "inconclusive"
    assert evidence["explanation"].startswith("None of 32 trades lost money. At least 5 are needed")
    # A p-value of 0 beside it would say the opposite.
    assert set(evidence) == {"classification", "explanation", "avg_return_per_trade_pct"}
    few, = judge_trades(np.append(gains, [-0.0002] * 4))
    assert few["classification"] == "inconclusive"
    assert few["explanation"].startswith("Only 4 of 36 trades lost money")
    enough, = judge_trades(np.append(gains, [-0.0002] * 5))
    assert enough["classification"] == "positive"
    # The same holds for losses without a win, and for trades that all ended alike.
    for returns, explanation in ((-gains, "None of 32 trades made money"), (np.full(40, 0.001), "None of 40 trades lost money")):
        evidence, = judge_trades(returns)
        assert evidence["classification"] == "inconclusive"
        assert evidence["explanation"].startswith(explanation)


def test_no_or_one_trade_proves_nothing():
    nothing, one = judge_trades(np.empty(0), np.array([0.5]))
    assert nothing == {"classification": "inconclusive", "explanation": "The rule made no trades in this period."}
    assert one["explanation"].startswith("Only 1 trade. At least 30")


def test_the_more_rules_are_tried_the_clearer_a_result_has_to_be():
    lucky = 0.005 + np.resize([0.02, -0.02], 100)
    others = [np.random.default_rng(seed).normal(0.0, 0.02, 100) for seed in range(3)]
    alone, = judge_trades(lucky)
    first, *_ = judge_trades(lucky, *others)
    assert (alone["classification"], alone["p_value"]) == ("positive", pytest.approx(0.007, abs=0.001))
    assert first["p_value"] == pytest.approx(4 * alone["p_value"], abs=5e-4)
    assert first["classification"] == "inconclusive"
    assert first["explanation"].endswith("chance alone produces in one of 4 rules.")
    assert judge_trades(lucky, *others, alpha=0.05)[0]["classification"] == "positive"
    # Losses are judged the same way.
    assert [judge_trades(*tried)[0]["classification"] for tried in ((-lucky,), (-lucky, *others))] == ["negative", "inconclusive"]


def test_too_few_trades_do_not_count_as_tried_rules():
    lucky = 0.005 + np.resize([0.02, -0.02], 100)
    assert judge_trades(lucky, np.array([0.1, -0.1]))[0] == judge_trades(lucky)[0]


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
    assert rows["winning"] == {"count": 2, "avg_return_pct": 3.0, "max_return_pct": 4.0, "min_return_pct": 2.0}
    assert rows["losing"]["count"] == 1
    assert rows["breakeven"] == {"count": 1}
    assert "losing" not in trade_distribution(np.array([0.1]))


def test_units_are_listed_only_for_fields_whose_name_does_not_say_it():
    units = reported_units({"summary": {"net_return_pct": 0.1}, "trades": [{"cost_bps": 1.0, "return_net": 0.1}]}, PERFORMANCE_UNITS)
    assert units == {"return_net": "return_fraction"}
    assert not [name for name in PERFORMANCE_UNITS if "_pct" in name or "_bps" in name]
