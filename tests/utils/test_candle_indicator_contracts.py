import inspect

import numpy as np
import pandas as pd
import pytest

from mtdata.core.data.requests import _normalize_indicator_specs
from mtdata.core.data.use_cases import (
    _attach_indicator_explanations,
    _indicator_reading,
)
from mtdata.core.indicators import indicators_describe
from mtdata.services.data_service import candles
from mtdata.utils import indicators
from mtdata.utils.denoise import denoise_series


def _frame(n=500):
    close = 100 + np.random.default_rng(42).normal(size=n).cumsum()
    return pd.DataFrame({
        "open": close - .1, "high": close + 1, "low": close - 1, "close": close,
        "tick_volume": np.arange(n) + 1, "__epoch": 1704067200 + np.arange(n) * 3600,
    })


def _features(spec):
    df = _frame()
    cols = indicators._apply_ta_indicators(df, spec)
    return df[cols]


@pytest.mark.parametrize("name", sorted(indicators._CANDLE_DEFAULT_LENGTHS))
def test_advertised_period_reproduces_omitted_backend_default(name):
    describe = inspect.unwrap(indicators_describe)
    params = describe(name, detail="full")["indicator"]["params"]
    period = next(item["default"] for item in params if item["name"] == "length")
    pd.testing.assert_frame_equal(_features(name), _features(f"{name}(length={period})"))


def test_advertised_compact_examples_execute_on_ohlcv_history():
    describe = inspect.unwrap(indicators_describe)
    for entry in indicators.list_ta_indicators():
        name = entry["name"]
        usage = describe(name)["indicator"]["usage"]
        spec = usage.get("compact_spec")
        if indicators.candle_indicator_limitation(name) or name == "cdl_pattern":
            assert usage["cli_supported"] is False and not spec and usage["note"]
        else:
            assert spec, name
            out = _features(spec)
            assert len(out) == 500 and out.tail(80).notna().any().any(), spec


@pytest.mark.parametrize("spec, field", [
    ("atr(mamode=bogus)", "mamode"), ("atr(length=2.5)", "length"),
    ("atr(length=inf)", "finite"), ("bbands(20,-5)", "std"),
    ("bbands(1,2)", "length"), ("bbands(length=20,ddof=25)", "ddof"),
    ("bbands(length=20,ddof=0.5)", "ddof"), ("supertrend(multiplier=0)", "multiplier"),
    ("rsi(scalar=0)", "scalar"), ("rsi(talib=true,drift=2)", "drift"),
])
def test_invalid_parameters_fail_before_mixed_feature_generation(spec, field):
    frame = _frame()
    with pytest.raises(ValueError, match=field):
        indicators._apply_ta_indicators(frame, "sma(10)," + spec)
    assert "SMA_10" not in frame


def test_typed_and_compact_moving_average_modes_and_fractional_widths():
    normalized = [
        candles._normalize_indicator_spec(_normalize_indicator_specs(text))
        for text in ["atr(length=14,mamode=ema)", '[{"name":"atr","params":{"length":14,"mamode":"ema"}}]']
    ]
    pd.testing.assert_frame_equal(*[_features(spec) for spec in normalized])
    pd.testing.assert_frame_equal(_features("atr"), _features("atr(mamode=rma)"))
    assert not np.allclose(_features(normalized[0]).tail(20), _features("atr").tail(20))
    bands = _features("bbands(length=20,std=1.5,mamode=sma)")
    prices = _frame().close.tail(20)
    assert bands.iloc[-1, 2] == pytest.approx(prices.mean() + 1.5 * prices.std(ddof=0))


@pytest.mark.parametrize("talib", [True, False])
def test_both_indicator_backends_respect_units_in_mixed_calls(monkeypatch, talib):
    if talib:
        pytest.importorskip("talib")
    monkeypatch.setitem(indicators.pta.Imports, "talib", talib)
    if not talib:
        with pytest.raises(ValueError, match="TA-Lib is unavailable"):
            _features("rsi(scalar=1,talib=true),roc(scalar=1,talib=true)")
    scaled = _features(f"rsi(scalar=1,talib={talib}),roc(scalar=1,talib={talib})")
    conventional = _features(f"rsi(scalar=100,talib={talib}),roc(scalar=100,talib={talib})")
    np.testing.assert_allclose(scaled * 100, conventional, equal_nan=True)
    prices = _frame().close
    assert scaled.ROC_10.iloc[-1] == pytest.approx(prices.iloc[-1] / prices.iloc[-11] - 1)
    assert 0 <= scaled.RSI_14.iloc[-1] <= 1


@pytest.mark.parametrize("scale", [1, 100, 1000])
@pytest.mark.parametrize("fraction, label", [
    (.1642, "oversold"), (.30, "oversold"), (.301, "neutral"), (.699, "neutral"),
    (.70, "overbought"), (.95, "overbought"),
])
def test_rsi_explanations_follow_output_scale(scale, fraction, label):
    reading = _indicator_reading("rsi_14", fraction * scale, scalar=scale, latest_close=None)
    assert label in reading
    assert f"{.3 * scale:g}/{.7 * scale:g}" in reading


@pytest.mark.parametrize("direction", ["l", "s"])
@pytest.mark.parametrize("reversal", [True, False])
def test_supertrend_explanations_only_describe_current_stop(direction, reversal):
    active = f"supert{direction}_7_3"
    inactive = "superts_7_3" if direction == "l" else "supertl_7_3"
    result = {
        "meta": {"diagnostics": {"indicators": {"added_columns": [active, inactive]}}},
        "data": [{inactive: 101 if reversal else None}, {active: 99, inactive: None}],
    }
    _attach_indicator_explanations(result)
    assert [x["column"] for x in result["indicator_explanations"]] == [active]
    assert result["data"][-1][inactive] is None


@pytest.mark.parametrize("spec", ["psar", "td_seq", "qqe", "hilo", "supertrend"])
def test_directional_outputs_keep_timestamps_and_do_not_mask_real_gaps(spec):
    df = _frame()
    columns = candles._apply_indicator_stage(df, [], f"{spec},rsi(14)", None)
    tail = df.tail(160).copy()
    assert tail[columns].isna().any().any()
    assert tail[columns[:-1]].notna().any(axis=1).all()
    retained, dropped, _ = candles._drop_incomplete_indicator_rows(tail, columns)
    assert dropped == 0
    np.testing.assert_allclose(retained.rsi_14, _features("rsi(14)").RSI_14.tail(160))
    tail.loc[tail.index[0], "rsi_14"] = np.nan
    _, dropped, missing = candles._drop_incomplete_indicator_rows(tail, columns)
    assert dropped == 1 and missing == ["rsi_14"]


def test_both_psar_bands_missing_and_td_warmup_are_incomplete():
    frame = _frame()
    columns = candles._apply_indicator_stage(frame, [], "psar,td_seq", None)
    _, removed, _ = candles._drop_incomplete_indicator_rows(frame.head(4), columns)
    assert removed == 4
    frame.loc[frame.index[-1], [col for col in columns if col.startswith(("psarl_", "psars_"))]] = np.nan
    assert candles._drop_incomplete_indicator_rows(frame.tail(1), columns)[1] == 1


@pytest.mark.parametrize("method, params", [
    ("kalman", {}), ("kalman_robust", {}), ("kalman_robust", {"initial_cov": .3}),
    ("kalman_robust", {"measurement_var": .2}),
])
def test_appending_shocks_after_session_gap_does_not_rewrite_kalman(method, params):
    series = pd.Series([100, 102, 100, 103, 98, 99, 9000, 10, 22000], dtype=float,
                       index=pd.bdate_range("2025-01-03", periods=9))
    prefix = denoise_series(series.iloc[:6], method=method, params=params)
    full = denoise_series(series, method=method, params=params)
    pd.testing.assert_series_equal(full.iloc[:6], prefix)
