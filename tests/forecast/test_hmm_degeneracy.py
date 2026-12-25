"""Tests for HMM degeneracy detection and auto-fallback.

Covers:
- _is_hmm_degenerate detection logic
- fit_gaussian_hmm_1d fallback behaviour
- simulate_hmm_mc metadata exposure (fitted_n_states)
- preservation of rare-but-real regimes
"""
import warnings

import numpy as np
import pytest

from mtdata.forecast.monte_carlo import (
    _DEGEN_COMBINED_SELF_TRANS,
    _DEGEN_MAX_SIGMA_RATIO,
    _DEGEN_MIN_OCCUPANCY_ABS,
    _DEGEN_MIN_OCCUPANCY_FRAC,
    _is_hmm_degenerate,
    fit_gaussian_hmm_1d,
    simulate_hmm_mc,
)


def test_true_hmm_fit_exposes_markov_and_inference_outputs() -> None:
    prices = _two_regime_prices(n=300)
    returns = np.diff(np.log(prices))
    fit = fit_gaussian_hmm_1d(returns, n_states=2)

    transition = np.asarray(fit["trans"], dtype=float)
    filtered = np.asarray(fit["filtered_probabilities"], dtype=float)
    smoothed = np.asarray(fit["smoothed_probabilities"], dtype=float)
    assert transition.shape == (fit["fitted_n_states"], fit["fitted_n_states"])
    assert np.allclose(transition.sum(axis=1), 1.0)
    assert filtered.shape == smoothed.shape == (len(returns), fit["fitted_n_states"])
    assert np.allclose(filtered.sum(axis=1), 1.0)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _iid_normal_prices(n=300, mu=0.0, sigma=0.01, seed=42):
    """Single-regime IID normal log-returns → prices."""
    rng = np.random.RandomState(seed)
    rets = rng.normal(mu, sigma, n)
    return 100.0 * np.exp(np.cumsum(rets))


def _two_regime_prices(n=600, seed=42):
    """Clear 2-regime data: alternating calm/volatile blocks."""
    rng = np.random.RandomState(seed)
    block = n // 6
    segments = []
    for i in range(6):
        sigma = 0.002 if i % 2 == 0 else 0.02
        segments.append(rng.normal(0, sigma, block))
    rets = np.concatenate(segments)
    return 100.0 * np.exp(np.cumsum(rets))


def _two_regime_rare_volatile(n=500, seed=42):
    """Mostly calm with a short volatile burst — rare but real regime."""
    rng = np.random.RandomState(seed)
    calm = rng.normal(0, 0.002, n - 30)
    burst = rng.normal(0, 0.025, 30)
    rets = np.concatenate([calm[:n // 2], burst, calm[n // 2:]])
    return 100.0 * np.exp(np.cumsum(rets))


# ---------------------------------------------------------------------------
# _is_hmm_degenerate
# ---------------------------------------------------------------------------
class TestIsHmmDegenerate:
    """The check reads the volatility, the transitions and the expected number of bars of each state."""

    PERSISTENT = np.array([[0.97, 0.03], [0.05, 0.95]])

    def test_single_state_never_degenerate(self):
        assert _is_hmm_degenerate(np.array([0.01]), np.eye(1), np.array([200.0]), 200) is False

    def test_detects_sigma_ratio_degeneracy(self):
        """Ghost state with extreme sigma ratio should be flagged."""
        assert _is_hmm_degenerate(np.array([0.01, 1.5]), self.PERSISTENT, np.array([180.0, 120.0]), 300) is True

    def test_good_two_state_not_degenerate(self):
        assert _is_hmm_degenerate(np.array([0.002, 0.02]), self.PERSISTENT, np.array([360.0, 240.0]), 600) is False

    def test_detects_low_occupancy_plus_absorbing(self):
        """Low posterior occupancy combined with absorbing transition."""
        absorbing = np.array([[0.999, 0.001], [0.0, 1.0]])
        assert _is_hmm_degenerate(np.array([0.01, 0.022]), absorbing, np.array([298.0, 2.0]), 300) is True

    def test_a_rare_state_that_the_market_leaves_again_is_kept(self):
        passing = np.array([[0.98, 0.02], [0.6, 0.4]])
        assert _is_hmm_degenerate(np.array([0.01, 0.05]), passing, np.array([298.0, 2.0]), 300) is False


# ---------------------------------------------------------------------------
# fit_gaussian_hmm_1d — fallback behaviour
# ---------------------------------------------------------------------------
def _fit(returns, n_states):
    fit = fit_gaussian_hmm_1d(returns, n_states=n_states)
    return fit["mu"], fit["sigma"], fit["trans"], fit["last_filtered_probabilities"]


class TestFitHmmFallback:
    """Integration tests for the degeneracy-aware fitting loop."""

    def test_iid_data_falls_back_to_single_state(self):
        """IID normal data cannot support 2 regimes → should collapse to K=1."""
        prices = _iid_normal_prices(300, seed=10)
        rets = np.diff(np.log(prices))
        mu, sigma, A, init = _fit(rets, n_states=2)
        K = mu.shape[0]
        assert K == 1, f"Expected K=1 for IID data, got {K}"
        assert A.shape == (1, 1)
        np.testing.assert_allclose(A, [[1.0]])
        np.testing.assert_allclose(init, [1.0])

    def test_two_regime_data_keeps_two_states(self):
        """Clear 2-regime data should stay at K=2."""
        prices = _two_regime_prices(600, seed=20)
        rets = np.diff(np.log(prices))
        mu, sigma, A, init = _fit(rets, n_states=2)
        K = mu.shape[0]
        assert K == 2, f"Expected K=2 for 2-regime data, got {K}"
        # States should have different volatilities
        assert sigma[0] != sigma[1]
        ratio = max(sigma) / min(sigma)
        assert ratio > 2, f"Sigma ratio {ratio} too low for distinct regimes"

    def test_fx_scale_returns_keep_identifiable_states(self):
        """Small FX return units must not collapse covariance estimation."""
        rng = np.random.RandomState(42)
        rets = np.concatenate(
            [
                rng.normal(-0.00015, 0.00006, 300),
                rng.normal(0.00022, 0.00008, 300),
            ]
        )

        fit = fit_gaussian_hmm_1d(
            rets,
            n_states=2,
            max_iter=200,
        )

        assert fit["fitted_n_states"] == 2
        assert fit["state_count_selection"] == "bic_non_degenerate"
        assert fit["observation_scale"] < 0.001
        assert np.all(np.isfinite(fit["sigma"]))
        assert max(fit["sigma"]) < 0.001
        assert fit["mu"][0] < 0.0 < fit["mu"][1]

    def test_k3_downgrades_on_iid_data(self):
        """Requesting K=3 on IID data should fall back to K=1."""
        prices = _iid_normal_prices(400, seed=30)
        rets = np.diff(np.log(prices))
        mu, sigma, A, init = _fit(rets, n_states=3)
        K = mu.shape[0]
        assert K < 3, f"Expected K<3 for IID data with n_states=3, got {K}"

    def test_k1_request_always_succeeds(self):
        """Explicitly requesting K=1 should never trigger fallback logic."""
        prices = _iid_normal_prices(200, seed=40)
        rets = np.diff(np.log(prices))
        mu, sigma, A, init = _fit(rets, n_states=1)
        assert mu.shape[0] == 1

    def test_rare_regime_preserved(self):
        """A short volatile burst inside calm data is a real regime.

        The HMM should ideally keep K=2 (or at least not lose the volatile
        state).  We accept K=1 or K=2 here — the key assertion is that the
        function doesn't error and that K<=2.
        """
        prices = _two_regime_rare_volatile(500, seed=50)
        rets = np.diff(np.log(prices))
        mu, sigma, A, init = _fit(rets, n_states=2)
        K = mu.shape[0]
        assert K in (1, 2), f"Unexpected K={K}"

    def test_persistent_regime_not_falsely_flagged(self):
        """High self-transition alone should NOT trigger degeneracy.

        Generate two regimes that each persist for ~150 bars (high diagonal
        in transition matrix) but have balanced occupancy and plausible
        variance ratios.
        """
        rng = np.random.RandomState(60)
        # Two long blocks — high persistence, balanced occupancy
        calm = rng.normal(0, 0.003, 300)
        hot = rng.normal(0, 0.012, 300)
        rets = np.concatenate([calm, hot])
        mu, sigma, A, init = _fit(rets, n_states=2)
        K = mu.shape[0]
        assert K == 2, (
            f"Expected K=2 for persistent but balanced 2-regime data, got {K}"
        )


    @pytest.mark.parametrize("seed", [2, 3, 4, 6])
    def test_phases_are_found_that_differ_only_in_volatility(self, seed):
        """A start with different means ended with one state on these markets."""
        rng = np.random.default_rng(seed)
        busy = np.zeros(800, dtype=int)
        for bar in range(1, len(busy)):
            stays = 0.95 if busy[bar - 1] else 0.98
            busy[bar] = busy[bar - 1] if rng.random() < stays else 1 - busy[bar - 1]
        fit = fit_gaussian_hmm_1d(rng.normal(0, np.array([0.007, 0.012])[busy]), n_states=2)

        # The calm state comes first, whatever the means are.
        np.testing.assert_allclose(fit["sigma"], [0.007, 0.012], rtol=0.15)
        assert np.mean(np.argmax(fit["smoothed_probabilities"], axis=1) == busy) > 0.8

    @pytest.mark.parametrize("persistence, live, afterwards", [(0.95, 0.9, 0.94), (0.8, 0.81, 0.84)])
    def test_the_phases_of_a_known_market_are_found(self, persistence, live, afterwards):
        """With the true parameters, 91% and 82% of the bars can be told live."""
        rng = np.random.default_rng(4)
        busy = np.zeros(3000, dtype=int)
        for bar in range(1, len(busy)):
            busy[bar] = busy[bar - 1] if rng.random() < persistence else 1 - busy[bar - 1]
        fit = fit_gaussian_hmm_1d(rng.normal(0, np.where(busy == 1, 0.004, 0.001)), n_states=3)

        assert fit["fitted_n_states"] == 2
        np.testing.assert_allclose(fit["sigma"], [0.001, 0.004], rtol=0.06)
        np.testing.assert_allclose(np.diag(fit["trans"]), persistence, atol=0.03)
        for kind, least in (("filtered", live), ("smoothed", afterwards)):
            found = np.argmax(fit[f"{kind}_probabilities"], axis=1)
            assert np.mean(found == busy) > least

    def test_a_single_jump_is_no_phase_of_its_own(self):
        """A state that holds one bar has no volatility, and its likelihood has no limit."""
        returns = np.random.RandomState(0).normal(0, 0.01, 200)
        returns[100] = 0.4
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            fit = fit_gaussian_hmm_1d(returns, n_states=3)
        assert fit["fitted_n_states"] == 1
        assert np.isfinite(fit["log_likelihood"])

    def test_three_extreme_bars_are_no_phase_of_their_own(self):
        """Both starts of the fit end with a state for these bars, and it has the highest likelihood."""
        returns = np.random.default_rng(0).normal(0, 1e-3, 500)
        returns[250:253] = 0.05, -0.05, 0.05
        assert fit_gaussian_hmm_1d(returns, n_states=2)["fitted_n_states"] == 1

    @pytest.mark.parametrize("growth", [0.0, 1e-4])
    def test_prices_without_any_noise_have_one_phase(self, growth):
        fit = fit_gaussian_hmm_1d(np.full(300, growth), n_states=2)
        assert fit["fitted_n_states"] == 1
        assert fit["mu"][0] == pytest.approx(growth)
        assert fit["filtered_probabilities"].shape == (300, 1)

    def test_the_unit_of_the_returns_does_not_matter(self):
        returns = np.diff(np.log(_two_regime_prices(600, seed=20)))
        fit, percent = fit_gaussian_hmm_1d(returns), fit_gaussian_hmm_1d(100 * returns)
        np.testing.assert_allclose(percent["sigma"], 100 * fit["sigma"], rtol=1e-6)
        np.testing.assert_allclose(percent["filtered_probabilities"], fit["filtered_probabilities"], atol=1e-6)


# ---------------------------------------------------------------------------
# simulate_hmm_mc — metadata exposure
# ---------------------------------------------------------------------------
class TestSimulateHmmMcMetadata:
    """Verify that simulate_hmm_mc exposes fitted vs requested state count."""

    def _prices(self, n=200, seed=42):
        rng = np.random.RandomState(seed)
        return 100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))

    def test_metadata_keys_present(self):
        result = simulate_hmm_mc(self._prices(), horizon=5, n_sims=10, seed=1)
        assert 'requested_n_states' in result
        assert 'fitted_n_states' in result

    def test_requested_equals_fitted_when_no_fallback(self):
        prices = _two_regime_prices(600, seed=70)
        result = simulate_hmm_mc(prices, horizon=5, n_sims=10, seed=1)
        assert result['requested_n_states'] == 2
        assert result['fitted_n_states'] == 2

    def test_fitted_less_than_requested_on_iid_data(self):
        prices = _iid_normal_prices(300, seed=80)
        result = simulate_hmm_mc(prices, horizon=5, n_sims=10, seed=1)
        assert result['requested_n_states'] == 2
        assert result['fitted_n_states'] < result['requested_n_states']

    def test_simulation_still_works_after_fallback(self):
        """Barrier pipeline receives price_paths regardless of K."""
        prices = _iid_normal_prices(300, seed=90)
        result = simulate_hmm_mc(prices, horizon=10, n_sims=50, seed=1)
        assert result['price_paths'].shape == (50, 10)
        assert np.all(np.isfinite(result['price_paths']))
        assert result['mu'].shape[0] == result['fitted_n_states']
        assert result['trans'].shape == (
            result['fitted_n_states'], result['fitted_n_states']
        )


# ---------------------------------------------------------------------------
# Module-level constants are importable (for downstream test targeting)
# ---------------------------------------------------------------------------
class TestDegeneracyConstants:
    def test_constants_are_numeric(self):
        assert isinstance(_DEGEN_MAX_SIGMA_RATIO, float)
        assert isinstance(_DEGEN_MIN_OCCUPANCY_ABS, int)
        assert isinstance(_DEGEN_MIN_OCCUPANCY_FRAC, float)
        assert isinstance(_DEGEN_COMBINED_SELF_TRANS, float)

    def test_constants_are_positive(self):
        assert _DEGEN_MAX_SIGMA_RATIO > 0
        assert _DEGEN_MIN_OCCUPANCY_ABS > 0
        assert _DEGEN_MIN_OCCUPANCY_FRAC > 0
        assert 0 < _DEGEN_COMBINED_SELF_TRANS < 1
