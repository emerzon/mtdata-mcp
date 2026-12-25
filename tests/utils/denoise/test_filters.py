"""Single filters compared with definitions, libraries and what they are for."""

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import lsq_linear, minimize_scalar
from scipy.signal import butter, filtfilt, freqz, savgol_filter

from mtdata.utils.denoise import base, denoise_series
from mtdata.utils.denoise.base import DenoiseExecutionError, DenoiseParameterError

from .test_properties import smooth, usual_move, walk


def ask(prices, name, causality="causal", **params):
    return denoise_series(pd.Series(prices), name, params, causality).to_numpy()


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
    with pytest.raises(DenoiseExecutionError, match="has 2 waves, numbered from 0. .* does not exist, or the same one twice"):
        ask(walk(5), "emd", "zero_phase", max_imfs=2, keep_imfs=keep)


def test_ssa_rebuilds_the_price_from_its_strongest_patterns():
    """The level of a price is nearly all of its energy, so every share up to 0.999 used to mean one pattern."""
    prices, window, sizes = walk(6, 200), 30, []
    for components in (0.8, 0.95, 0.99, 0.999, 1.0, 2, window):
        level = prices.mean() if isinstance(components, float) else 0.0
        patterns = np.lib.stride_tricks.sliding_window_view(prices - level, window).T
        left, strength, right = np.linalg.svd(patterns, full_matrices=False)
        explained = np.cumsum(strength**2) / np.sum(strength**2)
        kept = components if isinstance(components, int) else min(int(np.sum(explained < components)) + 1, window)
        sizes.append(kept)
        rebuilt = (left[:, :kept] * strength[:kept]) @ right[:kept]
        # Each price is the mean of the diagonal on which it stands.
        expected = [level + np.diag(rebuilt[::-1], at - window + 1).mean() for at in range(200)]
        np.testing.assert_allclose(ask(prices, "ssa", "zero_phase", window=window, components=components), expected)
    assert sizes[0] < sizes[1] < sizes[2] < sizes[3] < sizes[4]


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


def test_hampel_does_not_take_every_change_of_a_quiet_price_for_a_spike():
    """If most bars change nothing, the usual change is zero, and all others would be spikes."""
    rng = np.random.default_rng(12)
    prices = 1.1 + 1e-5 * (rng.choice([-1, 1], 3000) * (rng.random(3000) < 0.3)).cumsum()
    assert np.mean(ask(prices, "hampel") != prices) < 0.1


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


def test_centred_averages_of_an_even_window_take_one_more_bar():
    """They lay half a bar behind, because an even window has no bar in its middle."""
    prices = walk(14)
    for name in ("sma", "median"):
        np.testing.assert_array_equal(ask(prices, name, "zero_phase", window=10), ask(prices, name, "zero_phase", window=11))
        assert not np.array_equal(ask(prices, name, window=10), ask(prices, name, window=11))


def test_ema_in_both_directions_is_the_mean_of_both():
    prices = pd.Series(walk(15))
    both = [prices[::step].ewm(span=10, adjust=False).mean()[::step].to_numpy() for step in (1, -1)]
    np.testing.assert_allclose(ask(prices, "ema", "zero_phase"), np.mean(both, axis=0))


def test_kama_follows_trends_and_ignores_back_and_forth():
    """Kaufman's weight lies between those of a fast and a slow EMA, by the share of the way that led somewhere."""
    prices = walk(16, 200)
    expected = prices.copy()
    for bar in range(10, 200):
        way = np.abs(np.diff(prices[bar - 10:bar + 1])).sum()
        weight = (abs(prices[bar] - prices[bar - 10]) / way * (2 / 3 - 2 / 31) + 2 / 31) ** 2
        expected[bar] = expected[bar - 1] + weight * (prices[bar] - expected[bar - 1])
    np.testing.assert_allclose(ask(prices, "kama"), expected, rtol=1e-12)
    np.testing.assert_array_equal(ask(prices[:8], "kama"), prices[:8])  # too few bars for the library


@pytest.mark.parametrize("mode", ["mirror", "nearest", "constant", "wrap", "interp"])
def test_savgol_agrees_with_scipy(mode):
    prices = walk(17, 128)
    result = ask(prices, "savgol", "zero_phase", window=11, polyorder=3, mode=mode)
    np.testing.assert_allclose(result, savgol_filter(prices, 11, 3, mode=mode), rtol=1e-12)


@pytest.mark.parametrize("mode", ["causal", "zero_phase"])
def test_savgol_keeps_a_curve_of_its_order(mode):
    """scipy's own weights lose all precision for such windows."""
    bars = np.linspace(-1, 1, 402)
    curve = 3 + bars + bars**2 - 0.1 * bars**10
    np.testing.assert_allclose(ask(curve, "savgol", mode, window=201, polyorder=10), curve, rtol=1e-12)
    assert ask(curve[:100], "savgol", window=201, polyorder=10) == pytest.approx(curve[:100])


def test_filters_that_need_more_bars_say_how_many():
    with pytest.raises(DenoiseExecutionError, match="at least 9 bars for this window, got 5"):
        ask(np.arange(5.0), "savgol", "zero_phase", window=9)
    with pytest.raises(DenoiseExecutionError, match="more bars than its period of 60, got 60"):
        ask(np.arange(60.0), "stl", "zero_phase", period=60)


def test_loess_fits_a_line_to_30_bars_at_any_length():
    """It took a fifth of the window: 4 bars at a limit of 20, and 200 at 1,000."""
    prices = walk(18, 1000)
    long, short = ask(prices, "loess", "zero_phase"), ask(prices[-100:], "loess", "zero_phase")
    np.testing.assert_allclose(short[30:], long[-70:], rtol=1e-12)
    nearest = np.arange(485, 515)
    weights = np.sqrt((1 - (np.abs(nearest - 499.5 + 0.5) / 15) ** 3).clip(0) ** 3)
    line = np.polyfit(nearest, prices[nearest], 1, w=weights)
    assert long[499] == pytest.approx(np.polyval(line, 499), abs=0.1 * usual_move(prices))


def test_stl_takes_a_daily_rhythm_out():
    bars = np.arange(480)
    trend, rhythm = 100 + 0.01 * bars, np.sin(2 * np.pi * bars / 24)
    np.testing.assert_allclose(ask(trend + rhythm, "stl", "zero_phase", period=24), trend, atol=0.05)
    np.testing.assert_allclose(ask(trend + rhythm, "stl", "zero_phase", period=24, component="seasonal"), rhythm, atol=0.05)
    np.testing.assert_allclose(ask(trend + rhythm, "stl", "zero_phase", period=24, component="trend+seasonal"), trend + rhythm)


def test_stl_takes_the_day_out_of_minutes_in_a_moment(monkeypatch):
    """It fitted a line of 2,700 bars at each of 20,000, which took 20 seconds. The values are the same in between."""
    from statsmodels.tsa import seasonal

    steps, stl = [], seasonal.STL
    monkeypatch.setattr(seasonal, "STL", lambda x, **settings: steps.append(settings) or stl(x, **settings))
    prices = walk(20, 2016)
    result = ask(prices, "stl", "zero_phase", period=288)
    assert steps[0]["trend_jump"] == steps[0]["low_pass_jump"] == 28
    np.testing.assert_allclose(result, stl(prices, period=288).fit().trend, atol=0.5 * usual_move(prices))


@pytest.mark.parametrize(("name", "params", "order"), [
    ("hp", {"lamb": 1600.0}, 2), ("hp", {}, 2), ("whittaker", {}, 2), ("whittaker", {"lamb": 50.0, "order": 1}, 1),
    ("whittaker", {"order": 3}, 3),
])
def test_whittaker_weighs_closeness_against_bends(name, params, order):
    prices = walk(19, 120)
    strength = params.get("lamb", {"hp": 100.0, "whittaker": 1000.0}[name])
    bends = np.diff(np.eye(120), order, axis=0)
    expected = np.linalg.solve(np.eye(120) + strength * bends.T @ bends, prices)
    np.testing.assert_allclose(ask(prices, name, "zero_phase", **params), expected, rtol=1e-9)


def test_a_nearly_straight_curve_is_the_line_through_the_price():
    """The level of the price took digits away from the curve, so it lay 0.02 usual moves beside the line."""
    prices = walk(24, 60)
    bars = np.arange(60)
    line = np.polyval(np.polyfit(bars, prices, 1), bars)
    np.testing.assert_allclose(ask(prices, "hp", "zero_phase", lamb=6e11), line, atol=0.001 * usual_move(prices))


def _bends(curve):
    return np.abs(np.diff(curve, 2))


def test_l1_trend_consists_of_straight_lines():
    """It stopped after 50 steps, far from the solution, with a bend at nearly every bar."""
    prices = walk(21, 400)
    unit = usual_move(prices)
    result = ask(prices, "l1_trend", "zero_phase")
    # The exact solution, from its dual problem.
    second = np.diff(np.eye(400), 2, axis=0)
    dual = lsq_linear(second.T, prices / unit, bounds=(-100, 100), tol=1e-12).x
    exact = prices - unit * second.T @ dual
    np.testing.assert_allclose(result, exact, atol=0.15 * unit)
    assert np.sum(_bends(exact) > 0.01 * unit) < 40
    assert np.mean(_bends(result) < 0.03 * unit) > 0.8
    assert result[-1] == pytest.approx(exact[-1], abs=0.01 * unit)
    np.testing.assert_array_equal(ask(prices, "l1_trend", "zero_phase", lamb=0), prices)  # a division by zero


def test_tv_joins_neighbouring_prices_to_steps():
    rng = np.random.default_rng(22)
    levels = np.repeat([1.1, 1.104, 1.101], 100)
    result = ask(levels + rng.normal(0, 2e-4, 300), "tv", "zero_phase")
    assert np.abs(result - levels).mean() < 1e-4
    assert np.abs(result - levels)[[99, 100, 199, 200]].max() < 3e-4


def test_beta_lies_between_mean_and_median(monkeypatch):
    monkeypatch.setattr(base, "_WINDOW_BATCH_CELLS", 85)  # Longer series are calculated in parts.
    prices = walk(23, 100)
    for mode, first, last in (("causal", -8, 1), ("zero_phase", -4, 5)):
        result = ask(prices, "beta", mode)
        for bar in range(100):
            window = prices[max(0, bar + first):bar + last]
            best = minimize_scalar(
                lambda price, window=window: np.sum((np.abs(window - price) / usual_move(prices)) ** 1.3),
                bounds=(window.min(), window.max()), method="bounded", options={"xatol": 1e-12},
            )
            assert result[bar] == pytest.approx(best.x, abs=0.01 * usual_move(prices))
    np.testing.assert_allclose(ask(prices, "beta", beta=2)[8:], ask(prices, "sma", window=9)[8:])


def test_wavelets_do_not_mix_the_newest_prices_with_the_oldest():
    trend = np.linspace(1.0, 1.1, 512)
    prices = trend + np.random.default_rng(7).normal(0.0, 4e-4, 512)
    for name in ("wavelet", "wavelet_packet"):
        assert np.abs(ask(prices, name, "zero_phase", level=3)[-8:] - trend[-8:]).mean() < 1e-3


@pytest.mark.parametrize("name", ["wavelet", "wavelet_packet"])
@pytest.mark.parametrize("mode", ["soft", "garrote"])
@pytest.mark.parametrize("threshold", [0, "auto"])
def test_wavelets_without_noise_change_nothing(name, mode, threshold):
    prices = np.r_[np.zeros(63), 4.0, 4.0]
    with np.errstate(invalid="raise"):
        result = ask(prices, name, "zero_phase", wavelet="haar", mode=mode, threshold=threshold)
    np.testing.assert_array_equal(result, prices)


def test_wavelet_packets_keep_the_level_of_the_price():
    for prices in (np.full(128, 100.0), 100 + np.tile([-1.0, 1.0], 64)):
        result = ask(prices, "wavelet_packet", "zero_phase", wavelet="haar", level=2, threshold=10)
        np.testing.assert_allclose(result, 100.0)


@pytest.mark.parametrize("name", ["wavelet", "wavelet_packet"])
def test_a_wavelet_level_needs_enough_bars(name):
    bars = np.arange(56.0)  # db4 is 8 bars long, so level 3 needs (8 - 1) * 2**3 of them.
    assert len(ask(bars, name, "zero_phase", level=3)) == 56
    assert len(ask(bars[:55], name, "zero_phase")) == 55
    with pytest.raises(DenoiseParameterError, match="level <= 2"):
        ask(bars[:55], name, "zero_phase", level=3)
