"""Smoothed candles: the same at every limit, and which prices or indicators a filter smooths."""

import numpy as np
import pandas as pd
import pytest

from mtdata.utils.denoise import get_denoise_methods_data
from mtdata.utils.denoise.history import WINDOW_BARS

from ._market import codes, texts, times

LATER_BARS = {"causality": "zero_phase"}
FILTERS = [
    {"method": "ema", "params": {"span": 100}}, {"method": "sma", "params": {"window": 30}}, {"method": "median"},
    {"method": "savgol"}, {"method": "hampel"}, {"method": "beta"}, {"method": "bilateral"},
    {"method": "supersmoother"}, {"method": "supersmoother", "params": {"period": 80}},
    {"method": "butterworth"}, {"method": "butterworth", "params": {"cutoff": 0.01, "order": 2}},
    {"method": "butterworth", "params": {"cutoff": [0.05, 0.2], "btype": "bandpass"}},
    {"method": "kama"}, {"method": "kama", "params": {"slow": 200}}, {"method": "kalman"}, {"method": "kalman_robust"},
    {"method": "kalman_robust", "params": {"process_var": 1.0}},
    {"method": "hp", **LATER_BARS}, {"method": "whittaker", "params": {"lamb": 1e5, "order": 3}, **LATER_BARS},
    {"method": "gaussian", **LATER_BARS}, {"method": "loess", **LATER_BARS}, {"method": "loess", "params": {"it": 2}, **LATER_BARS},
    {"method": "stl", "params": {"period": 24}, **LATER_BARS}, {"method": "stl", "params": {"period": 24, "robust": True}, **LATER_BARS},
    {"method": "l1_trend", **LATER_BARS}, {"method": "tv", **LATER_BARS}, {"method": "lowpass_fft", **LATER_BARS},
    {"method": "wavelet", "params": {"level": 3}, **LATER_BARS}, {"method": "wavelet_packet", **LATER_BARS},
    {"method": "ssa", **LATER_BARS}, {"method": "emd", **LATER_BARS}, {"method": "ema", **LATER_BARS},
]


def test_every_filter_is_tested():
    assert {spec["method"] for spec in FILTERS} == {row["method"] for row in get_denoise_methods_data()["methods"]} - {"none"}


@pytest.mark.parametrize("filter_", FILTERS, ids=str)
def test_the_same_candle_has_the_same_smoothed_price_at_every_limit(market, filter_):
    """With the default limit, kalman and butterworth were off by several bar ranges, and the web chart jumped. Filters
    that judge the whole window, such as wavelets, differed by up to two ranges at any limit."""
    market = market()
    market.load("BTCUSD", "H1", 330)
    many = market.ask("BTCUSD", limit=1900, denoise=filter_)["data"][-20:]
    bar_range = np.mean([row["high"] - row["low"] for row in many])

    few = market.ask("BTCUSD", limit=20, denoise=filter_)
    dated = market.ask("BTCUSD", start=few["data"][0]["time"], limit=500, denoise=filter_)

    for answer in (few, dated):
        assert times(answer) == [row["time"] for row in many]
        for row, other in zip(answer["data"], many):
            assert row["close_dn"] == pytest.approx(other["close_dn"], abs=0.01 * bar_range)
        assert not any(code.startswith("denoise") for code in codes(answer))


def test_a_short_answer_finds_the_same_spikes(market):
    """What is usual comes from 100 bars, not only from the few that the median needs."""
    market = market()
    bars = market.load("EURUSD", "H1", 60)
    for field in ("close", "high"):
        bars[field][-41] += 0.02  # among the first of the newest 20
    few, many = (market.ask(limit=limit, denoise="hampel")["data"][-20:] for limit in (20, 300))
    assert few == many
    spike = next(row for row in many if row["close"] > row["open"] + 0.015)
    assert spike["close_dn"] < spike["close"] - 0.015


def test_filters_of_whole_windows_see_the_bars_that_the_answer_shows(market):
    market = market()
    market.load("BTCUSD", "H1", 330)
    tv = {"method": "tv", **LATER_BARS}
    for limit, window in ((5, WINDOW_BARS), (WINDOW_BARS + 500, WINDOW_BARS + 500)):
        full = market.ask("BTCUSD", limit=limit, denoise=tv, detail="full")
        assert full["denoise"]["history_context"]["window_bars"] == WINDOW_BARS
        closes = pd.Series([row["close"] for row in market.ask("BTCUSD", limit=window)["data"]])
        expected = _smooth(closes, "tv").iloc[-1]
        assert full["data"][-1]["close_dn"] == pytest.approx(expected, abs=0.01)


def _smooth(closes, name):
    from mtdata.utils.denoise import denoise_series

    return denoise_series(closes, name, causality="zero_phase")


def test_the_first_values_of_a_short_history_are_named_as_unsettled(market):
    market = market()
    bars = market.load("EURUSD", "H1", 60)

    answer = market.ask(limit=len(bars) - 200, denoise={"method": "kalman"})

    assert "denoise_warmup_insufficient" in codes(answer)
    before = len(times(market.ask(limit=5000))) - len(answer["data"])
    assert f"kalman needs 185 bars before the first candle to settle, and MT5 has {before}." in texts(answer)


def test_an_atr_of_smoothed_prices_uses_no_raw_highs_and_lows(market):
    """From raw highs and lows around the smoothed close, which trails behind, it was 40% too large."""
    market = market()
    market.load("EURUSD", "H1", 90)
    raw = market.ask(limit=300, indicators="atr(14),rsi(14)")
    smoothed = market.ask(limit=300, indicators="atr(14),rsi(14)", denoise="ema")
    assert smoothed["denoise_columns"] == ["open", "high", "low", "close"]
    assert {"close_dn", "atr_14_dn", "rsi_14_dn"} == set(smoothed["data"][-1]) - set(raw["data"][-1])
    assert codes(smoothed) == []
    share = np.mean([row["atr_14_dn"] for row in smoothed["data"]]) / np.mean([row["atr_14"] for row in raw["data"]])
    assert share < 1.1
    # rsi alone reads nothing but the close.
    assert market.ask(indicators="rsi(14)", denoise="ema")["denoise_columns"] == ["close"]


@pytest.mark.parametrize("detail", ["compact", "standard"])
def test_answers_name_the_settings_that_were_used(market, detail):
    """Only the full answer had them, so nobody saw how long the average was."""
    market = market()
    market.load("EURUSD", "H1", 90)
    answer = market.ask(denoise={"method": "ema", "suffix": "_slow"}, detail=detail)
    assert "close_slow" in answer["data"][0]
    assert (answer["denoise_method"], answer["denoise_params"], answer["denoise_columns"]) == ("ema", {"span": 10}, ["close"])
    answer = market.ask(denoise={"method": "kalman", "params": {"process_var": 0.1}, "keep_original": False}, detail=detail)
    assert answer["denoise_params"] == {"process_var": 0.1, "measurement_var": 1.0}
    assert "close" in answer["denoise_overwrote_columns"] and answer["price_is_synthetic"]


def test_mixed_prices_are_named(market):
    market = market()
    market.load("EURUSD", "H1", 90)
    answer = market.ask(indicators="atr(14),rsi(14),hl2", denoise={"method": "ema", "columns": "close"})
    assert codes(answer) == ["indicator_of_mixed_prices"]
    assert texts(answer).startswith("atr_14_dn: calculated from smoothed and raw prices of the same bar")
    # The highs and lows that had to move to the smoothed close passed for smoothed ones.
    answer = market.ask(indicators="atr(14)", denoise={"method": "ema", "columns": "close", "keep_original": False})
    assert codes(answer) == ["indicator_of_mixed_prices"]
    whole = {"method": "ema", "columns": "ohlc"}
    for denoise in (whole, {**whole, "keep_original": False}, {"method": "ema", "keep_original": False}):
        assert codes(market.ask(indicators="atr(14)", denoise=denoise)) == []


def test_moved_highs_and_lows_are_named_where_they_are_shown(market):
    """An answer with 20 candles and an ATR spoke of repairs on 345 rows, of which it showed none."""
    market = market()
    market.load("EURUSD", "H1", 90)
    kama = {"method": "kama"}
    said = "the smoothed open or close lay above the high or below the low"
    assert said not in texts(market.ask(indicators="atr(14)", denoise=kama))
    assert said in texts(market.ask(indicators="atr(14)", denoise={**kama, "columns": "ohlc"}))
    assert said in texts(market.ask(denoise={**kama, "keep_original": False}))


@pytest.mark.parametrize("denoise", [
    {"method": "ema", "when": "post_ti"}, {"method": "ema", "columns": ["rsi_14", "macd_12_26_9", "macd_h_12_26_9", "macd_s_12_26_9"]},
])
def test_a_filter_after_the_indicators_smooths_them(market, denoise):
    """It smoothed the close and left the indicators as they were, or said that there was no column rsi_14."""
    market = market()
    market.load("EURUSD", "H1", 90)
    names = ["rsi_14", "macd_12_26_9", "macd_h_12_26_9", "macd_s_12_26_9"]
    answer = market.ask(limit=300, indicators="rsi(14),macd(12,26,9)", denoise=denoise)
    assert answer["denoise_columns"] == names and codes(answer) == []
    assert "close_dn" not in answer["data"][0]
    table = pd.DataFrame(answer["data"])
    for name in names:
        expected = table[name].ewm(span=10, adjust=False).mean()
        np.testing.assert_allclose(table[f"{name}_dn"][100:], expected[100:], rtol=1e-3, atol=1e-6)


def test_lines_that_are_there_only_at_times_are_not_smoothed(market):
    market = market()
    market.load("EURUSD", "H1", 90)
    answer = market.ask(indicators="supertrend", denoise={"method": "ema", "when": "post_ti"})
    assert answer["denoise_columns"] == ["supert_7_3", "supertd_7_3"] and codes(answer) == []
    answer = market.ask(indicators="td_seq", denoise={"method": "ema", "when": "post_ti"})
    assert answer["error_code"] == "invalid_denoise_parameter"
    assert "td_seq_upa, td_seq_dna cannot be smoothed, because some bars have no value" in answer["error"]


def test_there_has_to_be_an_indicator_to_smooth(market):
    market = market()
    answer = market.ask(denoise={"method": "ema", "when": "post_ti"})
    assert answer["error_code"] == "invalid_denoise_parameter"
    assert "smooths indicators, and none is requested" in answer["error"]
    market.load("EURUSD", "H1", 90)
    for wrong, when in (("rsi_15", None), ("rsi_14", "pre_ti")):
        denoise = {"method": "ema", "columns": [wrong], **({"when": when} if when else {})}
        answer = market.ask(indicators="rsi(14)", denoise=denoise)
        assert answer["error_code"] == "denoise_column_not_found"
        assert answer["error"].startswith(f"Denoise column(s) not found: {wrong}. Available: open, high, low, close")
        assert "when=post_ti" in answer["remediation"] and "__" not in answer["error"]


@pytest.mark.parametrize("limit", [3, 5, 20])
def test_a_short_answer_has_smoothed_prices_near_the_real_ones(market, limit):
    """emd answered 0.0 for five candles, and lowpass_fft prices that the symbol had weeks ago."""
    market = market()
    market.load("EURUSD", "H1", 330)
    for name in ("emd", "lowpass_fft", "wavelet", "l1_trend"):
        for row in market.ask(limit=limit, denoise={"method": name, **LATER_BARS})["data"]:
            assert row["close_dn"] == pytest.approx(row["close"], abs=0.01)
