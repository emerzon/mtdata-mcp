import numpy as np
import pytest

from mtdata.analytics.tail_risk import empirical_loss_tail, tail_average
from mtdata.core.trading.use_cases.risk import (
    _cornish_fisher_var_cvar_tail,
    _gaussian_var_cvar_tail,
    _historical_var_cvar_tail,
)


def test_historical_var_at_exact_five_percent_boundary():
    assert _historical_var_cvar_tail([-90, -10] + [1] * 18, 0.95) == (90, 90, -90)


@pytest.mark.parametrize("weights", [None, np.full(100, 0.01), np.full(100, 7.0)])
def test_equal_weights_are_the_same_as_none(weights):
    """The five worst of a hundred losses end at the 96th, although 1 - 0.95 is a little more than 5%."""
    cutoff, expected_shortfall, tail = empirical_loss_tail(-np.arange(1.0, 101.0), 0.95, weights)
    assert cutoff == -96 and expected_shortfall == pytest.approx(98)
    assert tail[-5:] == pytest.approx(0.2) and tail[:-5].max() == 0


def test_the_tail_holds_exactly_its_share_of_unequal_weights():
    losses, weights = -np.array([1.0, 2.0, 3.0, 4.0]), np.array([4.0, 3.0, 2.0, 1.0])
    cutoff, expected_shortfall, tail = empirical_loss_tail(losses, 0.8, weights)
    assert cutoff == -3
    assert expected_shortfall == pytest.approx((4 * 0.1 + 3 * 0.1) / 0.2)
    assert tail == pytest.approx([0, 0, 0.5, 0.5])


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


def test_cornish_fisher_takes_samples_with_slightly_thin_tails():
    """Half of all samples of normal returns were once refused as "too skewed or fat-tailed"."""
    for returns in np.random.default_rng(1).normal(size=(50, 2_000)):
        warnings = []
        found = _cornish_fisher_var_cvar_tail(returns, 0.95, warnings_out=warnings)
        assert warnings == []
        assert found == pytest.approx(_gaussian_var_cvar_tail(returns, 0.95), rel=0.1)
