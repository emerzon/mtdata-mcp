"""Values come with as many digits as they are worth: prices with those of the symbol, others with six."""

import numpy as np
import pandas as pd
import pytest

from mtdata.services.data_service.candles import (
    _display_indicator_column_name,
    _split_added_columns,
)
from mtdata.utils.indicators import (
    _apply_ta_indicators,
    candle_indicator_limitation,
    list_ta_indicators,
)

from ._market import CODES


def _columns(name, shift):
    rng = np.random.default_rng(4)
    close = 1000 + shift + rng.normal(0, 1, 400).cumsum()
    opened = np.r_[1000 + shift, close[:-1]]
    volume = rng.integers(50, 500, 400)
    bars = pd.DataFrame({
        "open": opened, "close": close, "high": np.maximum(opened, close) + abs(rng.normal(0, 0.5, 400)),
        "low": np.minimum(opened, close) - abs(rng.normal(0, 0.5, 400)), "tick_volume": volume, "volume": volume,
    }, index=pd.date_range("2026-01-05", periods=400, freq="h", tz="UTC"))
    columns = _apply_ta_indicators(bars, name)
    return bars[columns].apply(pd.to_numeric, errors="coerce").iloc[200:]


@pytest.mark.filterwarnings("ignore")
def test_all_indicators_that_move_with_the_price_count_as_prices():
    """A new version of the library can bring new ones."""
    names = [row["name"] for row in list_ta_indicators() if candle_indicator_limitation(row["name"]) is None]
    assert len(names) > 150
    wrong = {}
    for name in names:
        moved = (_columns(name, 100.0) - _columns(name, 0.0)).median()
        for column, by in moved.items():
            prices, _measures = _split_added_columns([_display_indicator_column_name(column)], "_dn")
            if np.isfinite(by) and bool(prices) != (abs(by - 100) < 0.5):
                wrong[column] = by
    assert wrong == {}


def test_indicators_have_no_more_digits_than_they_are_worth(market):
    market = market()
    market.load("EURUSD", "H1", 40)
    rows = market.ask(indicators="ema(20),rsi(14),macd(12,26,9),atr(14),supertrend(7,3)")["data"]
    for row in rows:
        for name in ("ema_20", "supert_7_3"):
            assert row[name] == round(row[name], 5)
        for name in ("rsi_14", "macd_12_26_9", "macd_h_12_26_9", "atr_14"):
            assert row[name] == float(f"{row[name]:.6g}")


def test_expensive_symbols_keep_all_digits_of_a_price(market):
    """With six significant digits for all, BTCUSD would lose its cents and obv single ticks."""
    market = market()
    market.load("BTCUSD", "H1", 90)
    rows = market.ask("BTCUSD", limit=200, indicators="supertrend(7,3),donchian,kc,obv,ad", denoise={"method": "sma"})["data"]
    for name in ("supert_7_3_dn", "dcm_20_20_dn", "kcbe_20_2_dn", "close_dn"):
        values = [row[name] for row in rows]
        assert all(value == round(value, 2) for value in values)
        assert any(value != round(value, 1) for value in values)
    assert max(abs(row["obv_dn"]) for row in rows) > 1000
    assert all(row["obv_dn"] == int(row["obv_dn"]) for row in rows)
    assert any(row["ad_dn"] != float(f"{row['ad_dn']:.6g}") for row in rows)


def test_the_statistics_of_a_cheap_coin_keep_their_digits(market):
    """With six decimals, a coin at 0.0000071 had no range and no change."""
    market = market()
    bars = market.load("BTCUSD", "H1", 20).copy()
    for name in ("open", "high", "low", "close"):
        bars[name] = np.round(bars[name] * 7.1e-6 / 45_000, 10)
    market.add("TINYUSD", path="Crypto", price=7.1e-6, digits=10, point=1e-10)
    market.bars["TINYUSD", CODES["H1"]] = bars

    rows = market.ask("TINYUSD", limit=50)["data"]
    summary = market.ask("TINYUSD", limit=50, detail="summary")["summary_statistics"]

    closes, ranges = [row["close"] for row in rows], [row["high"] - row["low"] for row in rows]
    assert (summary["close"]["min"], summary["close"]["max"]) == (min(closes), max(closes))
    assert summary["close"]["mean"] == pytest.approx(np.mean(closes), abs=1e-11)
    assert summary["close"]["change"] == round(closes[-1] - closes[0], 10) != 0
    assert summary["close"]["change_pct"] == pytest.approx((closes[-1] / closes[0] - 1) * 100, rel=1e-5)
    assert summary["range"]["max"] == round(max(ranges), 10) > 0


def test_explanations_name_the_parts_of_the_macd(market):
    """All three said "MACD", one above and one below zero."""
    market = market()
    market.load("BTCUSD", "H1", 20)

    answer = market.ask("BTCUSD", limit=1, indicators="macd(12,26,9),rsi(14),adx(14)", explain_indicators=True)

    said = {row["column"]: row["reading"] for row in answer["indicator_explanations"]}
    last = answer["data"][-1]
    assert list(said) == ["macd_12_26_9", "macd_h_12_26_9", "macd_s_12_26_9", "rsi_14"]  # and nothing about adx
    assert said["macd_12_26_9"].startswith("MACD line ")
    side = "above" if last["macd_12_26_9"] > last["macd_s_12_26_9"] else "below"
    assert said["macd_h_12_26_9"].endswith(f"the MACD line is {side} its signal line.")
    assert said["macd_s_12_26_9"].startswith("MACD signal line ")
    assert all(row["latest"] == last[row["column"]] for row in answer["indicator_explanations"])
