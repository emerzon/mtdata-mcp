import numpy as np
import pandas as pd
import pytest

from mtdata.utils import indicators


def _frame():
    close = 100 + np.arange(160) / 10 + np.sin(np.arange(160))
    return pd.DataFrame({"time": np.arange(160) * 3600, "close": close, "high": close + 1, "low": close - 1})


def test_ichimoku_returns_observed_components_without_future_rows():
    frame = _frame()
    original = frame.copy()
    added = indicators._apply_ta_indicators(frame, "ichimoku,rsi(14)")
    expected = indicators.pta.ichimoku(original.high, original.low, original.close, include_chikou=False)
    if isinstance(expected, tuple):  # before version 0.9, with the rows of the future in a second table
        expected = expected[0]
    assert set(expected.columns).issubset(added)
    assert "RSI_14" in added
    assert len(frame) == len(original)
    assert not any(name.startswith("ICS_") for name in added)
    for name in expected:
        np.testing.assert_allclose(frame[name], expected[name], equal_nan=True)


@pytest.mark.parametrize("spec", ["sma(5),sma(length=5,offset=1)", "sma(length=5,offset=1),sma(5)", "sma(5),sma(5)", "vwap,vwap"])
def test_colliding_indicator_specs_fail_explicitly(spec):
    frame = _frame()
    frame["tick_volume"] = 100
    with pytest.raises(ValueError, match="output column collision"):
        indicators._apply_ta_indicators(frame, spec)


def test_independent_indicator_order_does_not_change_values():
    first, second = _frame(), _frame()
    indicators._apply_ta_indicators(first, "sma(5),sma(10)")
    indicators._apply_ta_indicators(second, "sma(10),sma(5)")
    pd.testing.assert_frame_equal(first.sort_index(axis=1), second.sort_index(axis=1))


def test_unexpected_backend_output_is_not_silently_ignored(monkeypatch):
    monkeypatch.setattr(indicators.pta, "sma", lambda close, length=None: object())
    with pytest.raises(ValueError, match="no usable output"):
        indicators._apply_ta_indicators(_frame(), "sma(5)")


def test_td_sequential_keeps_positional_counts_on_timestamped_candles():
    frame = _frame()
    reference = indicators.pta.td_seq(frame.close)
    added = indicators._apply_ta_indicators(frame, "td_seq")
    assert frame[added].notna().any().any()
    pd.testing.assert_frame_equal(frame[added], reference)


@pytest.mark.parametrize("kind", ["shifted", "short", "duplicate", "positional"])
def test_unverified_backend_clock_cannot_be_assigned_to_candles(monkeypatch, kind):
    def broken(close, length=None):
        result = close.rename("SMA")
        if kind == "positional":
            return result.reset_index(drop=True)
        if kind == "short":
            return result.iloc[:-1]
        if kind == "duplicate":
            return pd.concat([result.iloc[:1], result.iloc[:1]])
        return result.shift(freq="h")

    monkeypatch.setattr(indicators.pta, "sma", broken)
    with pytest.raises(ValueError, match="align"):
        indicators._apply_ta_indicators(_frame(), "sma(5)")


def test_backend_can_omit_leading_warmup(monkeypatch):
    frame = _frame()
    monkeypatch.setattr(indicators.pta, "sma", lambda close: close.iloc[4:].rename("SMA"))
    indicators._apply_ta_indicators(frame, "sma")
    assert frame.SMA.iloc[:4].isna().all()
    np.testing.assert_equal(frame.SMA.iloc[4:].values, frame.close.iloc[4:].values)
