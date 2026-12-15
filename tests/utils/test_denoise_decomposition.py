import numpy as np
import pandas as pd
import pytest

from mtdata.utils.denoise.api import denoise_series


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
