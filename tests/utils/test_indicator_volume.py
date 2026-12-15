import numpy as np
import pandas as pd
import pytest

from mtdata.utils.indicators import _apply_ta_indicators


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

    traded = _bars([1, invalid, 3])
    _apply_ta_indicators(traded, "vwap")
    assert traded.attrs["indicator_volume_source"] == "real_volume"
    assert traded["VWAP_D"].iloc[-1] == pytest.approx(25)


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
