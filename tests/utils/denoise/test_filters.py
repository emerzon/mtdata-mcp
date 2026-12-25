"""Single filters compared with definitions, libraries and what they are for."""

import numpy as np
import pandas as pd
import pytest
from scipy.signal import butter, filtfilt, freqz

from mtdata.utils.denoise import denoise_series
from mtdata.utils.denoise.base import DenoiseExecutionError, DenoiseParameterError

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


@pytest.mark.parametrize("prices", [
    [1.06981, 1.06949, 1.06916, 1.06865, 1.06794], 1.1 + 1e-4 * np.arange(300), np.r_[1.1, 1.1, 1.1, 1.2],
], ids=["falling", "steady", "flat"])
@pytest.mark.parametrize("params", [{}, {"drop_imfs": [-1]}, {"keep_imfs": [0]}])
def test_emd_leaves_prices_without_waves_alone(prices, params):
    """The library's plain answer calls the trend a wave, so the filter dropped the price itself and said 0.0."""
    np.testing.assert_array_equal(ask(prices, "emd", "zero_phase", **params), prices)


def test_emd_drops_and_keeps_waves_but_never_the_trend():
    bars = np.arange(600)
    trend, slow, fast = 100 + 0.02 * bars, 2 * np.sin(2 * np.pi * bars / 150), np.sin(2 * np.pi * bars / 9)
    prices = trend + slow + fast
    for params, expected in (
        ({}, trend + slow), ({"drop_imfs": 0}, trend + slow), ({"keep_imfs": "0"}, trend + fast),
        ({"keep_imfs": [-1], "max_imfs": 2}, trend + slow), ({"drop_imfs": [0, 1], "max_imfs": 2}, trend),
    ):
        result = ask(prices, "emd", "zero_phase", **params)
        np.testing.assert_allclose(result[100:-100], expected[100:-100], atol=0.35, err_msg=str(params))


@pytest.mark.parametrize("keep", [[0, -2], [2], [-3]])
def test_emd_refuses_waves_that_do_not_exist(keep):
    with pytest.raises(DenoiseExecutionError, match="has 2 waves"):
        ask(walk(5), "emd", "zero_phase", max_imfs=2, keep_imfs=keep)


def test_ssa_rebuilds_the_price_from_its_strongest_patterns():
    prices, window = walk(6, 200), 30
    patterns = np.lib.stride_tricks.sliding_window_view(prices, window).T
    left, strength, right = np.linalg.svd(patterns, full_matrices=False)
    for components, kept in ((2, 2), (window, window), (0.999999, None), (1.0, window)):
        kept = kept or int(np.argmax(np.cumsum(strength**2) >= components * np.sum(strength**2))) + 1
        rebuilt = (left[:, :kept] * strength[:kept]) @ right[:kept]
        # Each price is the mean of the diagonal on which it stands.
        expected = [np.diag(rebuilt[::-1], at - window + 1).mean() for at in range(200)]
        np.testing.assert_allclose(ask(prices, "ssa", "zero_phase", window=window, components=components), expected)


def test_ssa_works_with_tiny_and_huge_numbers():
    prices = walk(7, 200)
    with np.errstate(over="raise", invalid="raise"):
        for exponent in (-900, 900):
            for components in (2, 0.9):
                moved = np.ldexp(ask(np.ldexp(prices, exponent), "ssa", "zero_phase", components=components), -exponent)
                np.testing.assert_allclose(moved, ask(prices, "ssa", "zero_phase", components=components))


def test_ssa_refuses_what_would_fill_the_memory(monkeypatch):
    monkeypatch.setattr("mtdata.utils.denoise.filters.decomposition.svds", lambda *_args, **_options: pytest.fail("ran"))
    with pytest.raises(DenoiseParameterError, match="reduce window"):
        ask(walk(8, 8000), "ssa", "zero_phase", window=4000)


def _textbook_kalman(prices, process_var, measurement_var):
    """The filter and the smoother of Rauch, Tung and Striebel for a price that wanders, from an arbitrary start."""
    filtered, variance = [prices[0]], [10 * measurement_var]
    for price in prices[1:]:
        expected = variance[-1] + process_var
        gain = expected / (expected + measurement_var)
        filtered.append(filtered[-1] + gain * (price - filtered[-1]))
        variance.append((1 - gain) * expected)
    smoothed = [filtered[-1]]
    for state, var in zip(filtered[-2::-1], variance[-2::-1]):
        smoothed.append(state + var / (var + process_var) * (smoothed[-1] - state))
    return np.array(filtered), np.array(smoothed[::-1])


@pytest.mark.parametrize(("process_var", "measurement_var"), [(0.01, 1.0), (3e-7, 2e-6), (5.0, 0.1)])
def test_kalman_is_the_settled_textbook_filter(process_var, measurement_var):
    prices = walk(9)
    given = {"process_var": process_var, "measurement_var": measurement_var}
    filtered, smoothed = _textbook_kalman(prices, process_var, measurement_var)
    np.testing.assert_allclose(ask(prices, "kalman", **given)[300:], filtered[300:], rtol=1e-9)
    np.testing.assert_allclose(ask(prices, "kalman", "zero_phase", **given)[300:], smoothed[300:], rtol=1e-9)


def test_kalman_is_an_average_over_20_bars_unless_the_variances_say_otherwise():
    """With "auto" it was, too, but called itself adaptive. process_var=0.01 left EURUSD as it was and froze BTCUSD."""
    prices = walk(10)
    default = ask(prices, "kalman")
    np.testing.assert_allclose(default, ask(prices, "ema", span=20), atol=0.01 * usual_move(prices))
    np.testing.assert_array_equal(default, ask(prices, "kalman", q=0.01, r=1))
    faster = ask(prices, "kalman", process_var=0.1)
    assert np.abs(faster - prices).mean() < 0.6 * np.abs(default - prices).mean()


@pytest.mark.parametrize("mode", ["causal", "zero_phase"])
def test_robust_kalman_doubts_a_lone_spike_and_believes_a_new_level(mode):
    prices = walk(11)
    spike, level = prices.copy(), prices.copy()
    spike[300] += 20 * usual_move(prices)
    level[300:] += 20 * usual_move(prices)
    pushed = {name: np.abs(smooth(spike, name, mode) - smooth(prices, name, mode)).max() for name in ("kalman", "kalman_robust")}
    assert pushed["kalman_robust"] < 0.3 * pushed["kalman"]
    away = np.abs(smooth(level, "kalman_robust", mode) - level) / usual_move(prices)
    assert away[300] > 5 and away[400:500].mean() < 4


def test_hampel_replaces_spikes_and_leaves_most_prices_alone():
    prices, ordinary = walk(12, 3000), {}
    for mode, most in (("causal", 0.05), ("zero_phase", 0.005)):
        ordinary[mode] = np.mean(ask(prices, "hampel", mode) != prices)
        assert ordinary[mode] < most
        spiked, at = prices.copy(), np.arange(200, 3000, 50)
        spiked[at] += 20 * usual_move(prices)
        result = ask(spiked, "hampel", mode)
        assert np.mean(np.abs(result - prices)[at] < 8 * usual_move(prices)) > 0.95


@pytest.mark.parametrize("mode", ["causal", "zero_phase"])
def test_hampel_finds_a_spike_between_equal_prices(mode):
    """The spread of the window was zero there, so nothing was ever a spike."""
    prices = np.ones(60)
    prices[40] = 2.0
    assert ask(prices, "hampel", mode).tolist() == [1.0] * 60


def test_bilateral_smooths_noise_but_not_jumps_in_every_market():
    """Its limit was a difference of 0.5: a plain average for EURUSD, and no filter at all for an index."""
    rng = np.random.default_rng(13)
    noise = np.concatenate([rng.normal(0, 1, 200), rng.normal(12, 1, 200)])
    for price, tick in ((1.1, 1e-4), (45_000, 50)):
        result = (ask(price + tick * noise, "bilateral") - price) / tick
        assert result[200:].std() < 0.75 * noise[200:].std()
        assert np.abs(result[200:] - 12).max() < 4
    weights = np.exp(-0.5 * (np.arange(-6, 1) / 2) ** 2)
    average = np.convolve(noise, weights[::-1] / weights.sum(), "valid")
    np.testing.assert_allclose(ask(noise, "bilateral", sigma_r=1e9)[6:], average)
