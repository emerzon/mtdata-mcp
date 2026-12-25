import numpy as np
import pandas as pd
import pytest

from mtdata.utils.indicators import _apply_ta_indicators
from mtdata.utils.ohlcv import select_bar_volume, select_ohlcv_volume
from mtdata.utils.volume_profile import bar_observations


def _bars(volume):
    prices = [10, 20, 30]
    return pd.DataFrame(
        {"high": prices, "low": prices, "close": prices, "real_volume": volume, "tick_volume": [1, 2, 1]},
        index=pd.date_range("2024-01-02 12:00", periods=3, freq="min", tz="UTC"),
    )


@pytest.mark.parametrize("invalid", [np.inf, -5])
def test_invalid_sizes_cannot_select_or_distort_indicator_weights(invalid):
    fallback = _bars([0, invalid, 0])
    _apply_ta_indicators(fallback, "vwap")
    assert fallback.attrs["indicator_volume_source"] == "tick_volume"
    assert fallback["VWAP_D"].iloc[-1] == pytest.approx(20)

    # One bad size among many good ones does not make the traded volume unknown.
    traded = pd.concat([_bars([1, 1, 1])] * 9 + [_bars([1, invalid, 3])], ignore_index=True)
    traded.index = pd.date_range("2024-01-02 12:00", periods=len(traded), freq="min", tz="UTC")
    _apply_ta_indicators(traded, "vwap")
    assert traded.attrs["indicator_volume_source"] == "real_volume"
    assert traded["VWAP_D"].iloc[-1] == pytest.approx((9 * 60 + 10 + 90) / 31)


@pytest.mark.parametrize(("bars_with_real_volume", "chosen"), [
    (0, "tick_volume"), (1, "tick_volume"), (15, "tick_volume"), (94, "tick_volume"), (95, "real_volume"), (100, "real_volume"),
])
def test_real_volume_counts_only_if_nearly_all_bars_have_it(bars_with_real_volume, chosen):
    """Brokers can leave it on some old bars, and 0 stands for "unknown" on the others."""
    number = np.arange(100)
    bars = pd.DataFrame({
        "low": 1.0, "close": 2.0, "high": 3.0,
        "real_volume": np.where(number < bars_with_real_volume, 1000, 0), "tick_volume": 7,
    }, index=number)
    assert select_ohlcv_volume(bars)[0] == chosen
    assert select_bar_volume(bars, ("real_volume", "tick_volume"), allow_flat_ticks=True)[0] == chosen
    assert bar_observations(bars, "auto")[2] == chosen
    # Whoever asks for one of them gets it.
    assert bar_observations(bars, "tick_volume")[2] == "tick_volume"
    assert len(bar_observations(bars, "real_volume")[0]) == 3 * bars_with_real_volume


@pytest.mark.parametrize(("newest_without", "chosen"), [(9, "real_volume"), (10, "tick_volume"), (20, "tick_volume")])
def test_real_volume_that_has_ended_is_not_used(newest_without, chosen):
    """obv stood still on the newest bars, because 96% of all bars had a traded volume."""
    bars = pd.DataFrame({"real_volume": np.r_[np.full(500, 1000), np.zeros(newest_without)], "tick_volume": 7})
    assert select_ohlcv_volume(bars)[0] == chosen


def test_a_bar_without_quotes_does_not_make_the_traded_volume_unknown():
    bars = pd.DataFrame({"real_volume": [5] * 10 + [0] * 5, "tick_volume": [7] * 10 + [0] * 5})
    assert select_ohlcv_volume(bars)[0] == "real_volume"
    assert select_ohlcv_volume(bars[["real_volume"]])[0] == "real_volume"


@pytest.mark.parametrize("bad_price", [np.nan, np.inf, -np.inf])
def test_unpriced_bar_does_not_dilute_later_session_vwap(bad_price):
    frame = _bars([1, 100, 3])
    frame["high"] = [10, bad_price, 30]
    _apply_ta_indicators(frame, "vwap")
    assert pd.isna(frame["VWAP_D"].iloc[1])
    assert frame["VWAP_D"].iloc[2] == pytest.approx(25)


@pytest.mark.parametrize("prices,weight", [
    ([1., 3., 2.], 2**63), ([1., 3., 2.], 1e308),
    ([1e-300, 3e-300, 2e-300], 1e-300), ([9e307, 1.1e308, 1e308], 1.),
])
def test_session_vwap_preserves_finite_prefixes_across_extreme_units(prices, weight):
    frame = _bars([weight, weight, weight])
    for name in ("high", "low", "close"):
        frame[name] = prices
    _apply_ta_indicators(frame, "vwap")
    np.testing.assert_allclose(frame["VWAP_D"], [prices[0], prices[2], prices[2]], rtol=1e-14, atol=0)


@pytest.mark.parametrize("invalid", [False, 10 + 2j])
def test_session_vwap_never_converts_flags_or_complex_prices_to_trades(invalid):
    frame = _bars([1, 100, 3])
    frame["high"] = pd.Series([10, invalid, 30], index=frame.index, dtype=object)
    _apply_ta_indicators(frame, "vwap")
    np.testing.assert_allclose(frame["VWAP_D"], [10., np.nan, 25.])
