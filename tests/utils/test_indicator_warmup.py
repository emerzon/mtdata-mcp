"""A short answer shows the same indicator values as a long one."""

import warnings

import numpy as np
import pandas as pd
import pytest

from mtdata.utils import indicators
from mtdata.utils.indicators import (
    _apply_ta_indicators,
    _estimate_warmup_bars,
    candle_indicator_limitation,
    list_ta_indicators,
)

# They add up all bars since the first one that was loaded, so only their changes mean something.
RUNNING_TOTALS = {"ad", "aobv", "drawdown", "nvi", "obv", "pvi", "pvt", "wad"}
CATALOG = {
    item["name"]: {
        parameter["name"]: parameter["default"] for parameter in item["params"]
        if parameter["name"] in indicators._TA_PERIOD_PARAMETER_NAMES - {"drift"}
        and type(parameter.get("default")) in (int, float) and parameter["default"] >= 1  # the q of quantile is no period
    }
    for item in list_ta_indicators(detailed=True) if not candle_indicator_limitation(item["name"])
}


@pytest.fixture(scope="module")
def bars():
    rng = np.random.default_rng(11)
    close = 100 * np.exp(rng.normal(0, 2e-3, 6000).cumsum())
    frame = pd.DataFrame({"__epoch": 1_300_000_000.0 + 86_400 * np.arange(6000), "close": close})
    frame["open"] = frame["close"].shift(fill_value=100.0)
    frame["high"] = frame[["open", "close"]].max(axis=1) + rng.uniform(0, 0.2, 6000)
    frame["low"] = frame[["open", "close"]].min(axis=1) - rng.uniform(0, 0.2, 6000)
    frame["tick_volume"] = rng.integers(50, 500, 6000)
    return frame


@pytest.mark.parametrize("longer", [1, 3])
def test_the_newest_value_does_not_depend_on_the_number_of_bars(bars, longer):
    differences = {}
    for name, periods in CATALOG.items():
        settings = ",".join(f"{key}={int(value * longer)}" for key, value in periods.items())
        if longer > 1 and not settings:
            continue
        spec = f"{name}({settings})" if longer > 1 else name
        loaded = _estimate_warmup_bars(spec) + 1
        few, many = (bars.tail(count).reset_index(drop=True) for count in (loaded, loaded + 700))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            columns = _apply_ta_indicators(many, spec)
            _apply_ta_indicators(few, spec)
        for column in columns:
            newest, wanted = few[column].iloc[-1], many[column].iloc[-1]
            usual = float(many[column].tail(700).std()) or 1.0
            if pd.isna(newest) != pd.isna(wanted) or abs(newest - wanted) > 0.02 * usual:
                differences[name] = (spec, column, newest, wanted)
    assert {name: found for name, found in differences.items() if name not in RUNNING_TOTALS} == {}
