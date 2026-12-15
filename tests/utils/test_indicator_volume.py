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
