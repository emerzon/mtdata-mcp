from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mtdata.utils.denoise import base, denoise_series
from mtdata.utils.denoise.filters.trend import _beta_smooth


@pytest.mark.parametrize("causality", ["causal", "zero_phase"])
def test_long_savgol_fits_reproduce_polynomials_including_window_edges(causality):
    times = np.linspace(-1., 1., 402)
    values = pd.Series(3 + times + times**2 - 0.1 * times**10)
    params = {"window": 201, "polyorder": 10}
    result = denoise_series(values, "savgol", params, causality)
    np.testing.assert_allclose(result, values, rtol=1e-12)
    if causality == "causal":
        changed = values.copy()
        changed.iloc[180:] = 1e8
        prefix = denoise_series(changed, "savgol", params, causality)
        np.testing.assert_array_equal(prefix[:180], result[:180])


@pytest.mark.parametrize("mode", ["mirror", "nearest", "constant", "wrap", "interp"])
def test_centered_savgol_matches_scipy_on_well_conditioned_fits(mode):
    signal = pytest.importorskip("scipy.signal")
    values = pd.Series(np.random.default_rng(57).normal(size=128))
    expected = signal.savgol_filter(values, 11, 3, mode=mode)
    params = {"window": 11, "polyorder": 3, "mode": mode}
    result = denoise_series(values, "savgol", params, "zero_phase")
    np.testing.assert_allclose(result, expected, atol=1e-13)


def _reference_beta(
    values: np.ndarray,
    *,
    window: int,
    beta: float,
    n_iter: int,
    eps: float,
    causality: str,
) -> np.ndarray:
    from mtdata.utils.denoise.filters.trend import _beta_irls_mean

    out = values.copy()
    half = window // 2
    for index in range(len(values)):
        if causality == "causal":
            start, stop = max(0, index - window + 1), index + 1
        else:
            start, stop = max(0, index - half), min(len(values), index + half + 1)
        out[index] = _beta_irls_mean(
            values[start:stop],
            beta=beta,
            n_iter=n_iter,
            eps=eps,
        )
    return out


def test_vectorized_beta_smoother_matches_windowed_irls(monkeypatch) -> None:
    monkeypatch.setattr(base, "_WINDOW_BATCH_CELLS", 85)
    values = np.random.default_rng(15).normal(size=100)
    for causality in ("causal", "zero_phase"):
        actual = _beta_smooth(values, 9, 1.3, 20, 1e-6, causality)
        expected = _reference_beta(
            values,
            window=9,
            beta=1.3,
            n_iter=20,
            eps=1e-6,
            causality=causality,
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
