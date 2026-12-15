import pandas as pd

from mtdata.core.causal import common


def test_revised_bars_cannot_leak_forming_prices_into_a_historical_fit(monkeypatch):
    base = 1_704_067_200
    rows = [
        {"time": str(base + 7200), "close": 500},
        {"time": str(base), "close": 1},
        {"time": base + 3600, "close": 2},
        {"time": base + 7200, "close": 600},
        {"time": base + 3600, "close": 3},
        {"time": float("-inf"), "close": -1},
    ]
    monkeypatch.setattr(common, "_ensure_symbol_ready", lambda _: None)
    monkeypatch.setattr(common, "_mt5_copy_rates_from", lambda *_: rows)
    series, error = common._fetch_series(
        "TEST", 1, 2, end="2024-01-01T02:30:00Z", timeframe_key="H1",
    )
    assert error is None
    assert series.tolist() == [1, 3]
    assert series.index[-1] == pd.Timestamp("2024-01-01T01:00")
    assert series.attrs["forming_candle_skipped"] is True
