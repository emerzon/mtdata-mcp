from datetime import timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from mtdata.services.data_service import candles

from ._helpers import _make_rates, _mock_symbol_guard


@pytest.fixture(autouse=True)
def _fake_market(monkeypatch):
    monkeypatch.setattr(candles, "_symbol_ready_guard", _mock_symbol_guard)
    monkeypatch.setattr(candles, "get_symbol_info_cached", lambda *a: SimpleNamespace(digits=5))
    monkeypatch.setattr(candles, "resolve_broker_symbol_name", lambda name: name)
    monkeypatch.setattr("mtdata.utils.time._broker_calendar_timezone", lambda *a: timezone.utc)


@pytest.mark.parametrize("start", [None, "2024-01-01T14:00Z"])
@pytest.mark.parametrize("end", ["2024-01-01T17:00Z", "2024-01-01T17:30Z"])
def test_candle_cutoff_precedes_initial_and_retry_transforms(monkeypatch, start, end):
    last = pd.Timestamp("2024-01-01T17:00Z").timestamp()
    observed = []

    def fetch(*args, **kwargs):
        rates = _make_rates(80, step=3600, base_ts=last)
        rates[-1]["close"] = rates[-1]["high"] = 10000
        return rates, None

    def smooth(df, *args, **kwargs):
        observed.append(("denoise", df["__epoch"].max(), df.close.max()))
        return []

    def compute(df, *args, **kwargs):
        observed.append(("indicator", df["__epoch"].max(), df.close.max()))
        df["SMA_2"] = np.nan if len(observed) <= 2 else df.close.rolling(2).mean()
        return ["SMA_2"]

    monkeypatch.setattr(candles, "_fetch_rates_with_warmup", fetch)
    monkeypatch.setattr(candles, "_apply_ta_indicators", compute)
    monkeypatch.setattr(candles, "apply_denoise_util", smooth)
    result = candles.fetch_candles(
        "EURUSD", timeframe="H1", start=start, end=end, limit=3, force_utc=True,
        indicators="sma(2)", denoise={"method": "kalman", "when": "pre_ti"},
    )
    assert result.get("success"), result.get("error")
    assert [item[0] for item in observed] == ["denoise", "indicator"] * 2
    assert all(epoch == last - 3600 and price < 2 for _, epoch, price in observed)


def test_day_label_still_selects_the_final_intraday_open():
    bounded, *_ = candles._prepare_candle_window(
        _make_rates(2, base_ts=1704153600, step=3600), use_client_tz=False,
        headers=[], include_spread=False, price_point=None, timeframe="H1",
        completion_epoch=1704153600, start=None, end="2024-01-01", limit=2, range_selection=None,
    )
    assert bounded["__epoch"].tolist() == [1704150000]


@pytest.mark.parametrize("minutes", [1, 5])
def test_vwap_pages_include_session_start_and_reset_after_a_break(monkeypatch, minutes):
    step = minutes * 60
    midnight = pd.Timestamp("2024-01-02T00:00Z").timestamp()
    end = midnight + 22 * 3600
    rates = _make_rates(3 * 86400 // step, base_ts=end, step=step)
    rates = [row for row in rates if not midnight + 3600 <= row["time"] < midnight + 7200]
    for i, row in enumerate(rates):
        row["tick_volume"] = i + 1

    def fetch(symbol, tf, timeframe, count, warmup, start, cutoff, **kwargs):
        eligible = [row for row in rates if row["time"] <= pd.Timestamp(cutoff).timestamp()]
        return eligible[-(count + warmup + 1):], None

    monkeypatch.setattr(candles, "_fetch_rates_with_warmup", fetch)
    for cutoff in (end, midnight + step, midnight):
        stamp = pd.Timestamp(cutoff, unit="s", tz="UTC").isoformat()
        ref = [r for r in rates if (cutoff - step) // 86400 == r["time"] // 86400 and r["time"] < cutoff]
        expected = np.average(
            [(r["high"] + r["low"] + r["close"]) / 3 for r in ref],
            weights=[r["tick_volume"] for r in ref],
        )
        for limit, spec in [(1, "vwap"), (20, "vwap,rsi(14)"), (1500, "vwap")]:
            result = candles.fetch_candles(
                "EURUSD", timeframe=f"M{minutes}", end=stamp, limit=limit, indicators=spec, force_utc=True,
            )
            assert result.get("success"), result.get("error")
            assert result["data"][-1]["vwap_d"] == pytest.approx(expected, abs=1e-5)


def test_partial_initial_vwap_session_is_never_published_as_daily(monkeypatch):
    rates = _make_rates(50, base_ts=pd.Timestamp("2024-01-02T13:00Z").timestamp(), step=60)
    monkeypatch.setattr(candles, "_fetch_rates_with_warmup", lambda *a, **kw: (rates, None))
    result = candles.fetch_candles(
        "EURUSD", timeframe="M1", end="2024-01-02T13:00Z", limit=5, indicators="vwap", force_utc=True,
    )
    assert result["error_code"] == "data_fetch_candles_incomplete_indicators"
    assert "broker session start" in str(result["warnings"])
