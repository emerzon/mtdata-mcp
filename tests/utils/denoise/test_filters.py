"""Single filters compared with definitions, libraries and what they are for."""

import numpy as np
import pandas as pd
import pytest
from scipy.signal import butter, filtfilt, freqz

from mtdata.utils.denoise import denoise_series

from .test_properties import smooth, usual_move, walk


def ask(prices, name, mode="causal", **params):
    return denoise_series(pd.Series(prices), name, params, mode).to_numpy()


@pytest.mark.parametrize("mode", ["causal", "zero_phase"])
@pytest.mark.parametrize(("order", "cutoff"), [(8, 0.01), (12, 0.02), (32, 0.1)])
def test_steep_butterworth_filters_stay_within_the_prices(order, cutoff, mode):
    """At order 8 the result was up to 42 usual moves wrong and still looked like a price. At order 32 it was 1e155."""
    prices = walk(3, 1000)
    result = ask(prices, "butterworth", mode, order=order, cutoff=cutoff)
    # A gentler filter with the same cutoff shows about where the slow waves are.
    gentle = ask(prices, "butterworth", mode, order=2, cutoff=cutoff)
    assert np.median(np.abs(result - gentle)) < 10 * usual_move(prices)
    assert prices.min() - 5 * usual_move(prices) < result.min() < result.max() < prices.max() + 5 * usual_move(prices)


def test_butterworth_takes_a_band_and_agrees_with_the_other_form_of_the_filter():
    prices = walk(4)
    for order, cutoff, btype in ((4, 0.1, "low"), (2, [0.05, 0.2], "bandpass"), (3, 0.3, "high")):
        b, a = butter(order, cutoff, btype=btype)
        result = ask(prices, "butterworth", "zero_phase", order=order, cutoff=cutoff, btype=btype)
        np.testing.assert_allclose(result, filtfilt(b, a, prices), atol=1e-9)


def test_supersmoother_passes_what_its_name_says():
    """Ehlers' formula lets half of the power of a wave of ``period`` bars through, and nearly all of long ones."""
    impulse = np.r_[np.zeros(1000), 1.0, np.zeros(1000)]
    response = ask(impulse, "supersmoother", period=20)[1000:]
    for wave, power in ((400, 1.0), (20, 0.5), (4, 0.0)):
        assert abs(freqz(response, worN=[2 * np.pi / wave])[1][0]) ** 2 == pytest.approx(power, abs=0.03)


def test_lowpass_removes_fast_waves_and_few_ripples_travel_far_from_a_jump():
    bars = np.arange(512)
    slow, fast = np.sin(2 * np.pi * bars / 128), 0.5 * np.sin(2 * np.pi * bars / 6)
    np.testing.assert_allclose(ask(slow + fast, "lowpass_fft", "zero_phase")[5:-5], slow[5:-5], atol=0.04)
    jump = np.repeat([0.0, 1.0], 256)
    ripples = ask(jump, "lowpass_fft", "zero_phase") - jump
    assert np.abs(ripples[256 + 40:]).max() < 0.015  # 0.025 if all waves above the cutoff were cut off sharply
