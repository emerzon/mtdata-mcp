"""Settings of indicators: defaults that are what they are said to be, and numbers that are used or refused."""

import inspect
import warnings
from typing import get_args

import numpy as np
import pandas as pd
import pytest

from mtdata.utils.indicators import (
    _apply_ta_indicators,
    candle_indicator_limitation,
    list_ta_indicators,
    pta,
)

from .test_indicator_formulas import bars

DAILY = bars(700).assign(__epoch=1_600_000_000.0 + 86_400 * np.arange(700))
USABLE = [row for row in list_ta_indicators() if not candle_indicator_limitation(row["name"]) and row["name"] != "vwap"]


def calculate(spec, frame=DAILY):
    frame = frame.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        columns = _apply_ta_indicators(frame, spec)
    return frame[columns].apply(pd.to_numeric, errors="coerce")


def _same(left, right):
    return list(left) == list(right) and np.allclose(left, right, equal_nan=True, rtol=1e-9)


def test_every_described_default_is_the_one_in_use():
    """adx called "ADX" the default of lensig, and quantile refused its own q of 0.5."""
    wrong = []
    for row in USABLE:
        expected = calculate(row["name"])
        for parameter in row["params"]:
            if "default" in parameter:
                value = str(parameter["default"]).lower()
                if not _same(calculate(f"{row['name']}({parameter['name']}={value})"), expected):
                    wrong.append((row["name"], parameter["name"], value))
    assert wrong == []


def _numbers(row):
    signature = inspect.signature(getattr(pta, row["name"])).parameters
    for parameter in row["params"]:
        kind = signature[parameter["name"]]
        default = parameter.get("default")
        if type(default) in (int, float) and not {bool, str} & {kind.annotation, *get_args(kind.annotation)}:
            yield parameter["name"], default


def test_no_number_is_replaced_without_a_word():
    """158 of 861 numbers used to be answered with the default: ebsw(20) was calculated with 40 bars."""
    ignored = []
    for row in USABLE:
        expected = calculate(row["name"])
        for name, default in _numbers(row):
            for value in (-3, 0, 1.5):
                if value == default or name in {"offset", "drift"}:
                    continue
                try:
                    result = calculate(f"{row['name']}({name}={value})")
                except ValueError as refused:
                    assert row["name"] in str(refused)
                    continue
                if _same(result, expected):
                    ignored.append((row["name"], name, value))
    assert ignored == []


def test_one_number_sets_both_lines_of_donchian():
    """donchian(50) mixed the low of 50 bars with the high of 20."""
    for spec in ("donchian(50)", "donchian(length=50)", "donchian(period=50)", "donchian(upper_length=50)"):
        result = calculate(spec)
        assert list(result) == ["DCL_50_50", "DCM_50_50", "DCU_50_50"]
        np.testing.assert_allclose(result["DCU_50_50"][50:], DAILY["high"].rolling(50).max()[50:])
        np.testing.assert_allclose(result["DCL_50_50"][50:], DAILY["low"].rolling(50).min()[50:])
    assert list(calculate("donchian(20,55)")) == ["DCL_20_55", "DCM_20_55", "DCU_20_55"]


def test_bollinger_bands_have_20_bars_by_default():
    assert _same(calculate("bbands"), calculate("bbands(20,2)"))


def test_natr_is_the_atr_in_percent():
    result = calculate("atr(14),natr(14)")
    np.testing.assert_allclose(result["NATR_14"][50:], (100 * result.iloc[:, 0] / DAILY["close"])[50:])


def test_quantile_takes_a_share():
    assert list(calculate("quantile(30,0.25)")) == ["QTL_30_0.25"]
    np.testing.assert_allclose(
        calculate("quantile(30,0.25)")["QTL_30_0.25"][30:], DAILY["close"].rolling(30).quantile(0.25)[30:],
    )
    with pytest.raises(ValueError, match="q must be a number > 0 and < 1, got 25"):
        calculate("quantile(30,25)")


def test_central_pivot_range_is_refused_with_the_right_tool():
    """On H1 it showed the pivot of the hour before, and weekly pivots of two weeks ago."""
    with pytest.raises(ValueError, match="cpr.*Use pivot_compute_points"):
        calculate("cpr")


@pytest.mark.parametrize(("bars_a_week", "per_year"), [(5, 252), (6, 252), (7, 365)])
def test_hvol_knows_how_many_daily_bars_a_year_has(bars_a_week, per_year):
    """With a candle for Sunday evening, forex changed between both numbers from one holiday to the next."""
    days = np.arange(700)
    frame = DAILY.assign(__epoch=1_600_041_600.0 + 86_400 * (days // bars_a_week * 7 + days % bars_a_week))
    returns = np.log(frame["close"]).diff().rolling(20).std() * 100
    np.testing.assert_allclose(calculate("hvol(20)", frame)["HVOL_20"][20:], (returns * per_year**0.5)[20:])


def test_hvol_asks_for_the_bars_per_year_of_other_timeframes():
    """It took 252 for H1 bars, too, so the volatility was five to six times too low."""
    with pytest.raises(ValueError, match=r"needs annualization.*hvol\(20,6240\) for H1 bars of forex"):
        calculate("hvol(20)", bars())
    ratio = calculate("hvol(20,8760)", bars()) / calculate("hvol(20,6240)", bars())
    np.testing.assert_allclose(ratio[30:], (8760 / 6240) ** 0.5)


@pytest.mark.parametrize(("spec", "columns"), [
    ("rsi(14),rsi(14)", ["RSI_14"]), ("ema(20),EMA20,sma(5)", ["EMA_20", "SMA_5"]),
    ("obv,aobv", ["OBV", "OBV_min_2", "OBV_max_2", "OBVe_4", "OBVe_12", "AOBV_LR_2", "AOBV_SR_2"]),
    ("trix(18),trixh(18)", ["TRIX_18_9", "TRIXs_18_9", "TRIXh_18_9"]), ("vwap,vwap", ["VWAP_D"]),
    ("adx(14),dm(14)", ["ADX_14", "DMP_14", "DMN_14", "PLUS_DM_14", "MINUS_DM_14"]),
])
def test_indicators_may_share_a_column_with_the_same_values(spec, columns):
    assert list(calculate(spec)) == columns


@pytest.mark.parametrize("spec", ["sma(5),sma(length=5,offset=1)", "sma(length=5,offset=1),sma(5)", "adx(14),adx(14,mamode=ema)"])
def test_other_values_under_the_same_name_are_refused(spec):
    with pytest.raises(ValueError, match="other values in the column"):
        calculate(spec)
