import warnings

import numpy as np
import pandas as pd
import pytest

from mtdata.utils import indicators

from .test_indicator_formulas import bars


def _frame():
    close = 100 + np.sin(np.arange(150))
    return pd.DataFrame({"open": close - .1, "close": close, "high": close + 1, "low": close - 1})


@pytest.mark.parametrize("spec", [
    "rsi(offset=-1)", "sma(offset=0.5)", "ichimoku(include_chikou=true)", "dpo(centered=true)",
    "tos_stdevall", "mavp", "cdl_z(full=true)",
])
def test_future_dependent_or_fractional_alignment_is_rejected(spec):
    with pytest.raises(ValueError, match="future"):
        indicators._apply_ta_indicators(_frame(), spec)


@pytest.mark.parametrize("spec", [
    "dpo", "ichimoku(include_chikou=false)", "rsi(offset=1)", "rsi(offset=0)",
    "cdl_z", "sma(20)", "linreg(20)",
])
def test_features_do_not_change_when_future_candles_arrive(spec):
    full = _frame()
    prefix = full.iloc[:100].copy()
    columns = indicators._apply_ta_indicators(full, spec)
    assert indicators._apply_ta_indicators(prefix, spec) == columns
    for column in columns:
        np.testing.assert_allclose(prefix[column], full[column].iloc[:100], equal_nan=True)


def test_no_indicator_knows_later_bars():
    """The first 500 values are the same if the bars after them are cut off, or others follow."""
    frame = bars(600).assign(__epoch=1_600_000_000.0 + 86_400 * np.arange(600))
    other = frame.copy()
    other.loc[500:, ["open", "high", "low", "close"]] *= np.linspace(1.0, 1.4, 100)[:, None]
    other.loc[500:, "tick_volume"] *= 7
    looking_ahead = set()
    for row in indicators.list_ta_indicators():
        if indicators.candle_indicator_limitation(row["name"]):
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            whole, changed, cut = frame.copy(), other.copy(), frame[:500].copy()
            columns = [indicators._apply_ta_indicators(part, row["name"]) for part in (whole, changed, cut)]
        assert columns[0] == columns[1] == columns[2]
        for column in columns[0]:
            known = pd.to_numeric(whole[column][:500], errors="coerce")
            for later in (changed, cut):
                values = pd.to_numeric(later[column][:500], errors="coerce")
                if not np.allclose(known, values, equal_nan=True, rtol=1e-9, atol=1e-12):
                    looking_ahead.add(column)
    assert looking_ahead == set()
