"""The smoothed price of a candle must not depend on how many candles somebody asks for."""

import numpy as np
import pytest

from mtdata.utils.denoise import denoise_list_methods

from ._market import codes, texts, times

CAUSAL = [
    {"method": "ema", "params": {"span": 100}}, {"method": "sma", "params": {"window": 30}}, {"method": "median"},
    {"method": "savgol"}, {"method": "hampel"}, {"method": "beta"}, {"method": "bilateral"},
    {"method": "supersmoother"}, {"method": "supersmoother", "params": {"period": 80}},
    {"method": "butterworth"}, {"method": "butterworth", "params": {"cutoff": 0.01, "order": 2}},
    {"method": "butterworth", "params": {"cutoff": [0.05, 0.2], "btype": "bandpass"}},
    {"method": "kama"}, {"method": "kama", "params": {"window": 30}}, {"method": "lms"},
    {"method": "rls"}, {"method": "rls", "params": {"lambda_": 0.95}}, {"method": "kalman"}, {"method": "kalman_robust"},
]


def test_every_causal_filter_is_tested():
    causal = {row["method"] for row in denoise_list_methods()["methods"] if row["supports_causal"]}
    assert causal - {spec["method"] for spec in CAUSAL} <= {"preaverage", "none"}


@pytest.mark.parametrize("filter_", CAUSAL, ids=str)
def test_the_same_candle_has_the_same_smoothed_price_at_every_limit(market, filter_):
    """With the default limit, kalman and butterworth were off by several bar ranges, and the web chart jumped."""
    market = market()
    market.load("BTCUSD", "H1", 330)
    many = market.ask("BTCUSD", limit=3000, denoise=filter_)["data"][-20:]
    bar_range = np.mean([row["high"] - row["low"] for row in many])

    few = market.ask("BTCUSD", limit=20, denoise=filter_)

    for row, other in zip(few["data"], many, strict=True):
        assert row["close_dn"] == pytest.approx(other["close_dn"], abs=0.05 * bar_range)
    assert not any(code.startswith("denoise") for code in codes(few))


def test_the_first_values_of_a_short_history_are_named_as_unsettled(market):
    market = market()
    bars = market.load("EURUSD", "H1", 60)

    answer = market.ask(limit=len(bars) - 200, denoise={"method": "kalman"})

    assert "denoise_warmup_insufficient" in codes(answer)
    before = len(times(market.ask(limit=5000))) - len(answer["data"])
    assert f"kalman needs 800 bars before the first candle to settle, and MT5 has {before}." in texts(answer)


def test_preaverage_says_that_its_level_means_nothing(market):
    market = market()
    market.load("EURUSD", "H1", 60)
    answers = [market.ask(limit=limit, denoise={"method": "preaverage"}) for limit in (20, 500)]
    assert all(codes(answer) == ["denoise_level_shifted"] for answer in answers)
    few, many = (np.array([row["close_dn"] for row in answer["data"][-20:]]) for answer in answers)
    assert np.ptp(few - many) < 2e-5 < abs(few - many).min()
