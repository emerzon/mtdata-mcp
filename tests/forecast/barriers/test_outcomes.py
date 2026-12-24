"""Numbers that pairs are ranked by, from the outcomes of their trades."""

import numpy as np
import pytest

from mtdata.forecast.barrier_analytic import score_exactly
from mtdata.forecast.barrier_outcomes import combine_outcomes
from mtdata.forecast.barrier_paths import PathSample

from ._helpers import walk


def _paths(rows, tp=101.0, sl=99.0, **trade):
    """Trades that are first seen beyond a level, or not, at the closes in ``rows``."""
    sample = PathSample(np.asarray(rows, dtype=float) / 100)
    trade = {"anchor": 100.0, "entry": 100.0, **trade}
    return sample.score(tp=np.atleast_1d(float(tp)), sl=np.atleast_1d(float(sl)), **trade)


def _metrics(rows, **trade):
    return {name: float(value[0]) for name, value in _paths(rows, **trade).metrics().items()}


def test_kelly_is_the_average_result_over_the_average_squared_result():
    trades = np.array([0.01, 0.01, -0.01, 0.004])
    result = _metrics([[101.0], [101.0], [99.0], [100.4]])
    assert result["ev"] == pytest.approx(trades.mean())
    assert result["kelly"] == pytest.approx(trades.mean() / (trades**2).mean())
    # Growth of an account is best near this position value per unit of equity.
    sizes = np.linspace(0.2, 2, 200) * result["kelly"]
    growth = [np.log1p(size * trades).mean() for size in sizes]
    assert sizes[np.argmax(growth)] == pytest.approx(result["kelly"], rel=0.05)
    # The one per resolved trade leaves out the trade that reached no level.
    assert result["kelly_cond"] == pytest.approx(trades[:3].mean() / (trades[:3]**2).mean())
    assert result["ev_cond"] == pytest.approx(trades[:3].mean())


def test_kelly_of_the_exact_model_grows_an_account_fastest():
    # Over 80 bars, practically every trade reaches one of these levels.
    exact = score_exactly(
        anchor=100.0, entry=100.0, tp=np.array([100.6]), sl=np.array([99.6]), mu=3e-5, sigma=0.002, shares=np.ones(80),
    )
    kelly = float(exact.metrics()["kelly"][0])
    trades = np.array([exact.win[0], -exact.loss[0]])
    sizes = np.linspace(0.2, 2, 400) * kelly
    growth = np.log1p(sizes[:, None] * trades) @ np.array([exact.prob_tp[0], exact.prob_sl[0]])
    assert kelly > 5 and sizes[np.argmax(growth)] == pytest.approx(kelly, rel=0.05)


def test_the_result_splits_into_levels_and_trades_closed_at_the_horizon():
    result = _metrics([[101.0], [99.0], [100.5], [100.3]], cost=0.001)
    assert result["ev_from_timeouts"] == pytest.approx((0.005 + 0.003 - 2 * 0.001) / 4)
    resolved = result["prob_tp_first"] * 0.009 - result["prob_sl_first"] * 0.011
    assert result["ev"] == pytest.approx(resolved + result["ev_from_timeouts"])
    assert result["prob_resolve"] == 0.5 and result["prob_no_hit"] == 0.5


def test_the_break_even_rate_counts_costs_and_only_resolved_trades():
    free, paid = (_metrics([[101.0], [101.0], [99.0], [100.0], [100.0]], cost=cost) for cost in (0, 0.001))
    assert free["breakeven_win_rate"] == pytest.approx(0.5)
    assert paid["breakeven_win_rate"] == pytest.approx(0.011 / 0.02)
    assert free["edge_vs_breakeven"] == pytest.approx(2 / 3 - 0.5)
    # A target that does not even pay the costs can never break even.
    assert _metrics([[100.05], [99.0]], tp=100.05, cost=0.001)["breakeven_win_rate"] == 1


def test_profit_factor_counts_a_target_below_the_costs_as_a_loss():
    assert _metrics([[101.0], [101.0], [99.0]])["profit_factor"] == pytest.approx(2)
    assert _metrics([[100.05], [99.0]], tp=100.05, cost=0.001)["profit_factor"] == 0
    assert _metrics([[101.0], [100.2]])["profit_factor"] == np.inf


def test_time_in_trade_counts_trades_that_reach_no_level():
    result = _metrics([[101.0] * 4, [100.1] * 4, [100.1] * 4])
    assert result["t_hit_resolve_mean"] == 1 and result["mean_bars_in_trade"] == 3
    assert result["ev_per_bar"] == pytest.approx(result["ev"] / 3)
    assert np.isnan(result["t_hit_sl_median"])


def test_the_median_hit_is_the_bar_by_which_half_of_them_happened():
    rises, falls, rests = [101.0] * 4, [99.0] * 4, [100.1] * 4
    late = [100.1, 100.1, 101.0, 101.0]
    result = _metrics([rises, late, late, falls, rests])
    assert (result["t_hit_tp_median"], result["t_hit_sl_median"], result["t_hit_resolve_median"]) == (3, 1, 1)


def test_an_ensemble_averages_the_same_trade():
    good, bad = _paths([[101.0]] * 3 + [[99.0]]), _paths([[101.0]] + [[99.0]] * 3)
    middle = combine_outcomes([good, bad])
    assert middle.ev[0] == pytest.approx(0) and middle.prob_tp[0] == 0.5
    assert combine_outcomes([good, bad], [3, 1]).prob_tp[0] == pytest.approx(0.625)
    assert combine_outcomes([good, good, bad]).ev[0] == good.ev[0]
    # Independent errors partly cancel.
    assert combine_outcomes([good, bad]).prob_error[0] == pytest.approx(good.prob_error[0] / np.sqrt(2))


def test_the_exact_model_and_paths_offer_the_same_numbers():
    closes = walk(12).close.to_numpy()[None, :]
    exact = score_exactly(
        anchor=100.0, entry=100.0, tp=np.array([101.0]), sl=np.array([99.0]), mu=0, sigma=0.002, shares=np.ones(12),
    )
    assert exact.metrics().keys() == _paths(closes).metrics().keys()
