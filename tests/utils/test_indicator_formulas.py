"""Indicators have the values that their names promise: those of the textbooks and of other charting programs."""

import numpy as np
import pandas as pd
import pytest

from mtdata.utils.indicators import _apply_ta_indicators


def bars(count: int = 1500, seed: int = 11) -> pd.DataFrame:
    """Prices that wander, with an open that is not always the last close, and some quiet minutes."""
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(rng.standard_t(4, count).cumsum() * 1e-3)
    opened = np.r_[100.0, close[:-1]] * np.exp(rng.normal(0, 2e-4, count))
    reach = rng.exponential(0.05, (2, count))
    return pd.DataFrame({
        "__epoch": 1_700_000_000.0 + 3600 * np.arange(count), "open": opened, "close": close,
        "high": np.maximum(opened, close) + reach[0], "low": np.minimum(opened, close) - reach[1],
        "tick_volume": rng.integers(50, 500, count),
    })


def calculate(spec: str, frame: pd.DataFrame | None = None) -> pd.DataFrame:
    frame = bars() if frame is None else frame.copy()
    return frame[_apply_ta_indicators(frame, spec)]


def test_accumulation_asks_where_the_close_lies_between_low_and_high():
    """With close minus open instead, 21% of the bars of Chaikin's money flow had the opposite sign."""
    frame = bars()
    low, high, close, volume = (frame[name] for name in ("low", "high", "close", "tick_volume"))
    flow = ((close - low) - (high - close)) / (high - low) * volume
    result = calculate("ad,adosc(3,10),cmf(20)", frame)
    assert list(result) == ["AD", "ADOSC_3_10", "CMF_20"]
    np.testing.assert_allclose(result["AD"], flow.cumsum())
    np.testing.assert_allclose(result["CMF_20"][20:], (flow.rolling(20).sum() / volume.rolling(20).sum())[20:])
    fast, slow = (flow.cumsum().ewm(span=span, adjust=False).mean() for span in (3, 10))
    np.testing.assert_allclose(result["ADOSC_3_10"][300:], (fast - slow)[300:], atol=1e-6)


def test_psychological_line_counts_the_closes_above_the_last_one():
    frame = bars()
    rising = (frame["close"].diff() > 0).astype(float)
    np.testing.assert_allclose(calculate("psl(12)", frame)["PSL_12"][20:], 100 * rising.rolling(12).mean()[20:])


_TALIB = {
    "rsi(14)": lambda t, b: [t.RSI(b.close, 14)], "atr(14)": lambda t, b: [t.ATR(b.high, b.low, b.close, 14)],
    "adx(14)": lambda t, b: [t.ADX(b.high, b.low, b.close, 14)], "obv": lambda t, b: [t.OBV(b.close, b.tick_volume)],
    "macd(12,26,9)": lambda t, b: [part for part in (lambda m: (m[0], m[2], m[1]))(t.MACD(b.close, 12, 26, 9))],
    "stoch(14,3,3)": lambda t, b: list(t.STOCH(b.high, b.low, b.close, 14, 3, 0, 3, 0)),
    "cci(20)": lambda t, b: [t.CCI(b.high, b.low, b.close, 20)], "willr(14)": lambda t, b: [t.WILLR(b.high, b.low, b.close, 14)],
    "mfi(14)": lambda t, b: [t.MFI(b.high, b.low, b.close, b.tick_volume, 14)],
    "bbands(20,2)": lambda t, b: list(t.BBANDS(b.close, 20, 2, 2, 0))[::-1], "kama(10)": lambda t, b: [t.KAMA(b.close, 10)],
    "ema(20)": lambda t, b: [t.EMA(b.close, 20)], "wma(20)": lambda t, b: [t.WMA(b.close, 20)],
    "dema(20)": lambda t, b: [t.DEMA(b.close, 20)], "tema(20)": lambda t, b: [t.TEMA(b.close, 20)],
    "roc(10)": lambda t, b: [t.ROC(b.close, 10)], "aroon(14)": lambda t, b: [*t.AROON(b.high, b.low, 14), t.AROONOSC(b.high, b.low, 14)],
    "uo(7,14,28)": lambda t, b: [t.ULTOSC(b.high, b.low, b.close, 7, 14, 28)], "ad": lambda t, b: [t.AD(b.high, b.low, b.close, b.tick_volume)],
    "adosc(3,10)": lambda t, b: [t.ADOSC(b.high, b.low, b.close, b.tick_volume, 3, 10)], "ppo": lambda t, b: [t.PPO(b.close)],
    "trix(18)": lambda t, b: [t.TRIX(b.close, 18)], "bop": lambda t, b: [t.BOP(b.open, b.high, b.low, b.close)],
}


@pytest.mark.parametrize("spec", _TALIB)
def test_common_indicators_agree_with_talib(spec):
    talib = pytest.importorskip("talib")
    frame = bars().astype(float)
    result = calculate(spec, frame)
    for column, expected in zip(result, _TALIB[spec](talib, frame)):
        ours, theirs = result[column].to_numpy()[500:], np.asarray(expected)[500:]
        if spec in {"obv", "ad"}:  # Running totals begin at any level.
            ours, theirs = np.diff(ours), np.diff(theirs)
        np.testing.assert_allclose(ours, theirs, atol=1e-6 * np.std(theirs), rtol=1e-6, err_msg=column)
