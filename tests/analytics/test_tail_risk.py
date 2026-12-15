import numpy as np
import pytest

from mtdata.analytics.tail_risk import empirical_loss_tail, tail_average
from mtdata.core.trading.use_cases.risk import _historical_var_cvar_tail


def test_historical_var_at_exact_five_percent_boundary():
    assert _historical_var_cvar_tail([-90, -10] + [1] * 18, 0.95) == (90, 90, -90)


def test_fractional_tail_splits_cutoff_ties_across_components():
    components = np.array([[-12, 0], [-3, 0], [1, -4], [0, 0], [1, 2]])
    # Worst 30% of five scenarios: one whole loss plus half of the tied loss.
    cutoff, es, weights = empirical_loss_tail(components.sum(axis=1), 0.7)
    assert cutoff == -3
    assert es == pytest.approx(9)
    assert -(weights @ components) == pytest.approx([25 / 3, 2 / 3])
    assert _historical_var_cvar_tail(components.sum(axis=1).tolist(), 0.7) == pytest.approx((3, 9, -3))


@pytest.mark.parametrize("loss", [np.finfo(float).max, np.nextafter(0.0, 1.0)])
def test_tail_means_preserve_identical_losses_and_independent_component_scales(loss):
    pnl = np.full(100, -loss)
    with np.errstate(over="raise", invalid="raise"):
        cutoff, expected_shortfall, weights = empirical_loss_tail(pnl, 0.95)
        contributions = tail_average(np.column_stack([pnl, np.ones(100), np.zeros(100)]), weights)
    assert cutoff == -loss
    assert expected_shortfall == loss
    assert contributions.tolist() == [-loss, 1.0, 0.0]
