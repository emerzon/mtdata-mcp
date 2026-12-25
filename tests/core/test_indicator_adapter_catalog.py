import inspect

import numpy as np
import pandas as pd
import pytest

from mtdata.core import indicators
from mtdata.utils.indicators import (
    RUNNING_TOTALS,
    _apply_ta_indicators,
    candle_indicator_limitation,
    list_ta_indicators,
    shown_column,
)

describe = inspect.unwrap(indicators.indicators_describe)
search = inspect.unwrap(indicators.indicators_list)
USABLE = [row["name"] for row in list_ta_indicators() if not candle_indicator_limitation(row["name"])]


def test_catalog_describes_effective_adapter():
    catalog = {item["name"]: item for item in list_ta_indicators()}
    assert catalog["vwap"]["params"] == []
    assert "open_" not in {p["name"] for p in catalog["bop"]["params"]}
    assert "broker-server calendar day" in catalog["vwap"]["description"]
    chikou = next(p for p in catalog["ichimoku"]["params"] if p["name"] == "include_chikou")
    assert chikou["default"] is False


@pytest.mark.parametrize("detail", ["compact", "full"])
def test_describe_preserves_adapter_overrides(detail):
    vwap = describe("vwap", detail=detail)["indicator"]
    assert vwap["params"] == []
    assert vwap["usage"]["compact_spec"] == "vwap"
    chikou = next(p for p in describe("ichimoku", detail=detail)["indicator"]["params"] if p["name"] == "include_chikou")
    assert chikou["default"] is False


@pytest.mark.parametrize("name", [
    "beta", "correl", "long_run", "short_run", "ma", "tsignals", "xsignals", "vp", "mavp", "tos_stdevall",
])
def test_catalog_does_not_offer_unusable_single_frame_specs(name):
    page = search(search_term=name, limit=1)
    usage = describe(name)["indicator"]["usage"]
    assert page["candle_feature_limitations"] == {name: usage["note"]}
    assert usage["compact_spec"] is None and usage["cli_supported"] is False
    frame = pd.DataFrame({"close": range(100)})
    with pytest.raises(ValueError, match="unavailable for candle features") as error:
        _apply_ta_indicators(frame, f"sma(5),{name}")
    assert usage["note"] in str(error.value)
    assert list(frame.columns) == ["close"]


@pytest.mark.parametrize(("name", "first", "period"), [
    ("decay", "kind", "length"), ("kst", "roc1", "signal"),
    ("massi", "fast", "slow"), ("stc", "tclength", "fast"),
])
def test_inferred_period_example_binds_to_its_own_parameter(name, first, period):
    params = [{"name": first}, {"name": period, "default": 9}]
    spec = indicators._indicator_preferred_spec(name, params, {})
    assert spec == f"{name}({period}=9)"


def test_named_columns_are_those_of_the_candles():
    """91 of 182 examples named a column that does not exist, such as bbands_20_2 for bbl_20_2 and four others."""
    usual = 1_600_000_000.0 + 86_400 * np.arange(1500)
    close = 100 * np.exp(np.random.default_rng(3).normal(0, 0.01, 1500).cumsum())
    bars = pd.DataFrame({
        "__epoch": usual, "open": close, "high": close * 1.01, "low": close * 0.99, "close": close, "tick_volume": 50.0,
    })
    for name in USABLE:
        usage = describe(name)["indicator"]["usage"]
        if name != "cdl_pattern":
            columns = [shown_column(column) for column in _apply_ta_indicators(bars.copy(), usage["compact_spec"])]
            assert usage["columns"] == columns, name
        assert ("counted from the first bar" in usage.get("note", "")) == (name in RUNNING_TOTALS)


def test_the_example_of_hvol_says_that_it_is_for_daily_bars():
    """Whoever copied it for hours got an error."""
    usage = describe("hvol")["indicator"]["usage"]
    assert usage["compact_spec"] == "hvol(20)"
    assert "For daily bars. Others need the bars per year as well, such as hvol(20,6240)" in usage["note"]


def test_full_answers_have_the_text_of_the_library_once():
    """adx was described by a piece of Pine Script, and the interpretation was a copy of the description."""
    adx = describe("adx", detail="full")["indicator"]
    assert adx["description"].startswith("Average Directional Movement (ADX)\n") and "=>" not in adx["description"]
    assert "interpretation" not in adx and "interpretation" not in adx["documentation"]
    macd = describe("macd", detail="full")["indicator"]["documentation"]
    assert "MACD = EMA(close, fast) - EMA(close, slow)" in macd["calculation"]
    assert macd["sources"][0].startswith("https://")
    bands = describe("bbands", detail="full")["indicator"]
    assert "length=20" in bands["documentation"]["calculation"]
    length, std = bands["params"][:2]
    assert length == {"name": "length", "default": 20, "description": "Rolling period in bars. Default: 20."}
    assert std["default"] == 2


def test_compact_answers_say_in_one_sentence_what_an_indicator_is():
    rsi = describe("rsi")["indicator"]
    assert rsi["description"].startswith("Relative Strength Index (RSI): The Relative Strength Index is")
    assert "\n" not in rsi["description"]
    assert all("description" not in parameter for parameter in rsi["params"])
    assert all(parameter["description"] for parameter in describe("rsi", detail="standard")["indicator"]["params"])


@pytest.mark.parametrize(("text", "name"), [
    ("bollinger", "bbands"), ("moving average", "ema"), ("stochastic", "stochrsi"), ("volatility", "atr"),
])
def test_indicators_are_found_by_their_title(text, name):
    assert name in [row["name"] for row in search(search_term=text, limit=100)["data"]]
