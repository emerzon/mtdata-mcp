import numpy as np
import pandas as pd
import pytest

from mtdata.patterns.common import _coerce_pattern_time_epoch
from mtdata.utils.patterns import _coerce_time_epoch


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_detection_and_search_preserve_the_same_observation_times(unit):
    dates = pd.date_range("2024-01-01", periods=2, freq="h", tz="UTC").as_unit(unit)
    for values in (dates, dates.asi8, dates.astype(str)):
        expected = [1704067200, 1704070800]
        np.testing.assert_array_equal(_coerce_time_epoch(values), expected)
        np.testing.assert_array_equal(_coerce_pattern_time_epoch(values, 2), expected)


def test_mixed_numeric_and_offset_dates_preserve_order_and_missing_slots():
    values = ["1704067200123456", "2024-01-01T02:00:00+01:00", "bad"]
    seconds = _coerce_pattern_time_epoch(values, 3)
    np.testing.assert_allclose(seconds, [1704067200.123456, 1704070800, np.nan], rtol=0, atol=1e-6)
    with pytest.raises(ValueError, match="numeric or datetime-convertible"):
        _coerce_time_epoch(values)
