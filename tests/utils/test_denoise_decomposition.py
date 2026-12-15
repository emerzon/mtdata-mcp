import numpy as np
import pandas as pd
import pytest

from mtdata.utils.denoise.api import denoise_series
from mtdata.utils.denoise.base import DenoiseExecutionError
from mtdata.utils.denoise.filters import decomposition


@pytest.mark.parametrize("method", ["eemd", "ceemdan"])
def test_seeded_ensemble_noise_repeats_and_responds_to_strength_and_seed(method):
    pytest.importorskip("PyEMD")
    t = np.linspace(0, 6 * np.pi, 96)
    signal = pd.Series(np.cos(t) + 0.3 * np.sin(4 * t))

    def run(seed, strength):
        return denoise_series(signal, method, {
            "trials": 4, "max_imfs": 3, "random_state": seed, "noise_strength": strength,
        }, "zero_phase")

    reference = run(0, 0.02)
    pd.testing.assert_series_equal(reference, run(0, 0.02), check_exact=True)
    assert not np.allclose(reference, run(1, 0.02))
    assert not np.allclose(reference, run(0, 0.2))


def test_vmd_odd_input_preserves_the_last_observation_and_its_timestamp():
    pytest.importorskip("vmdpy")
    series = pd.Series(np.sin(np.arange(65) / 4), index=pd.date_range("2024-01-01", periods=65))
    params = {"k": 3, "keep_modes": [0]}
    filtered = denoise_series(series, "vmd", params, "zero_phase")
    assert filtered.index.equals(series.index)
    assert not np.allclose(filtered, series)
    extended = pd.Series(np.append(series.to_numpy(), series.iloc[-1]))
    np.testing.assert_allclose(filtered, denoise_series(extended, "vmd", params, "zero_phase").iloc[:-1])
    series.iloc[-1] += 2
    assert filtered.iloc[-1] != pytest.approx(denoise_series(series, "vmd", params, "zero_phase").iloc[-1])


@pytest.mark.parametrize("modes", [
    None, np.ones((2, 7)), np.ones((1, 8)), np.zeros((2, 8), dtype=complex),
    np.ones((2, 8), dtype=bool), np.full((2, 8), np.inf),
])
def test_malformed_vmd_output_cannot_be_replaced_by_raw_input(monkeypatch, modes):
    monkeypatch.setattr(decomposition, "_VMD", lambda *args: (modes, None, None))
    with pytest.raises(DenoiseExecutionError, match="VMD"):
        decomposition._vmd_denoise(np.arange(8.), 100., 0., 2, 0, 1, 1e-7, None, None, 0.9)


def test_short_emd_output_cannot_broadcast_into_a_full_residual(monkeypatch):
    class ShortEMD:
        def emd(self, values, max_imf):
            return np.ones((2, 1))

    monkeypatch.setattr(decomposition, "_EMD", ShortEMD)
    series = pd.Series(np.arange(8.))
    with pytest.raises(DenoiseExecutionError, match="dimensions"):
        decomposition._denoise_emd_series(series, series.to_numpy(), {}, "zero_phase")
