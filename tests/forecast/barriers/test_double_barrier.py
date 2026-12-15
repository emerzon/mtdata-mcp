import math

import pytest

from mtdata.forecast.barrier_analytic import double_barrier_gbm


def test_symmetric_survival_matches_spectral_solution():
    # Absorbing heat equation on (-1, 1), evaluated at the origin.
    for sigma in (0.15, 0.7, 2.5, 12):
        p = double_barrier_gbm(1, math.e, 1 / math.e, mu=0, sigma=sigma, horizon=1)
        survival = 4 / math.pi * sum(
            (-1)**j / (2*j+1) * math.exp(-((2*j+1) * sigma * math.pi)**2 / 8) for j in range(100)
        )
        assert p["prob_no_hit"] == pytest.approx(survival, abs=1e-12)
        assert p["prob_tp_first"] == pytest.approx(p["prob_sl_first"])


def test_drift_sign_and_extreme_parameters():
    p = double_barrier_gbm(1, math.e, 1 / math.e, mu=0.7, sigma=1, horizon=1)
    assert p["prob_tp_first"] / p["prob_sl_first"] == pytest.approx(math.exp(1.4))
    for sigma in (0, 1e-12, 0.1, 20):
        short = double_barrier_gbm(100, 99, 102, mu=-1e6, sigma=sigma, horizon=12)
        assert short["prob_tp_first"] == pytest.approx(1)
        assert sum(short.values()) == pytest.approx(1)
