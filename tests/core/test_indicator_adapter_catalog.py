import inspect

import pandas as pd
import pytest

from mtdata.core import indicators
from mtdata.utils.indicators import _apply_ta_indicators, list_ta_indicators


@pytest.mark.parametrize("detailed", [False, True])
def test_catalog_describes_effective_adapter(detailed):
    catalog = {item["name"]: item for item in list_ta_indicators(detailed=detailed)}
    assert catalog["vwap"]["params"] == []
    assert "open_" not in {p["name"] for p in catalog["bop"]["params"]}
    assert "broker-server calendar day" in catalog["vwap"]["description"]
    chikou = next(p for p in catalog["ichimoku"]["params"] if p["name"] == "include_chikou")
    assert chikou["default"] is False


@pytest.mark.parametrize("detail", ["compact", "full"])
def test_describe_preserves_adapter_overrides(detail):
    describe = inspect.unwrap(indicators.indicators_describe)
    vwap = describe("vwap", detail=detail)["indicator"]
    assert vwap["params"] == []
    assert vwap["usage"]["compact_spec"] == "vwap"
    chikou = next(p for p in describe("ichimoku", detail=detail)["indicator"]["params"] if p["name"] == "include_chikou")
    assert chikou["default"] is False


@pytest.mark.parametrize("name", [
    "beta", "correl", "long_run", "short_run", "ma", "tsignals", "xsignals", "vp", "mavp", "tos_stdevall",
])
def test_catalog_does_not_offer_unusable_single_frame_specs(name):
    page = inspect.unwrap(indicators.indicators_list)(search_term=name, limit=1)
    usage = inspect.unwrap(indicators.indicators_describe)(name)["indicator"]["usage"]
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
