"""The analog method: which past stretches it finds, and what it makes of what followed."""

import numpy as np
import pandas as pd
import pytest

from mtdata.forecast import forecast_engine as engine
from mtdata.forecast.lookback import default_training_bars
from mtdata.forecast.methods.analog import AnalogMethod

SHAPE = np.array([3.0, -1.0, 2.0, -4.0, 1.0, 5.0, -2.0, -1.0]) / 1000


def _moves(seed: int = 0, bars: int = 600) -> np.ndarray:
    return np.random.default_rng(seed).normal(0, 0.001, bars)


def _prices(moves: np.ndarray, start: float = 100.0) -> pd.Series:
    return pd.Series(start * np.exp(np.concatenate([[0.0], np.cumsum(moves)])), name="close")


def _repeated(after: list[float], size: float = 1.0) -> np.ndarray:
    """Noise with ten copies of the latest shape, each followed by its own move."""
    moves = _moves()
    for number, move in enumerate(after):
        start = 20 + 50 * number
        moves[start:start + 8] = size * SHAPE
        moves[start + 8] = move
    moves[-8:] = SHAPE
    return moves


def _forecast(series: pd.Series, horizon: int = 1, **settings):
    params = {"window_size": 8, "top_k": 10, **settings.pop("params", {})}
    return AnalogMethod().forecast(series, horizon, 1, params, **settings)


def test_the_forecast_is_the_median_of_what_followed_the_most_similar_stretches():
    after = [0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.007, 0.008, 0.009, 0.010]
    series = _prices(_repeated(after))
    result = _forecast(series)
    assert result.forecast[0] == pytest.approx(series.iloc[-1] * np.exp(np.median(after)), rel=1e-6)
    assert result.metadata["matches"] == 10
    assert result.metadata["median_similarity"] == 1.0


@pytest.mark.parametrize("size", [0.25, 4.0])
def test_past_moves_are_scaled_to_the_size_of_the_latest_ones(size):
    # The past stretches had the same shape, but were four times calmer or wilder.
    series = _prices(_repeated([size * 0.004] * 10, size))
    assert _forecast(series).forecast[0] == pytest.approx(series.iloc[-1] * np.exp(0.004), rel=1e-6)


def test_the_price_level_does_not_matter():
    moves = _repeated([0.004] * 10)
    low, high = (_forecast(_prices(moves, start)).forecast[0] / start for start in (0.0001, 90_000.0))
    assert low == pytest.approx(high, rel=1e-9)


def test_returns_are_forecast_as_returns():
    moves = _repeated([0.004] * 10)
    result = _forecast(pd.Series(moves), quantity="return")
    assert result.forecast[0] == pytest.approx(0.004, rel=1e-6)


def test_matches_are_distinct_stretches_that_ended_before_what_followed():
    series = _prices(_moves(3, 2_000))
    times = pd.Series(1_704_067_200 + 3600.0 * np.arange(len(series)))
    result = _forecast(series, 12, params={"window_size": 32, "top_k": 40}, opened=times.to_numpy())
    shown = result.metadata["best_matches"]
    starts = [pd.Timestamp(match["first_bar"]) for match in shown]
    assert len(shown) == 5
    assert min(abs(a - b) for i, a in enumerate(starts) for b in starts[:i]) >= pd.Timedelta(hours=8)
    assert [match["similarity"] for match in shown] == sorted((m["similarity"] for m in shown), reverse=True)
    latest = pd.Timestamp(times.iloc[-1], unit="s", tz="UTC")
    for match in shown:
        first, last = pd.Timestamp(match["first_bar"]), pd.Timestamp(match["last_bar"])
        assert last - first == pd.Timedelta(hours=32)
        assert last + pd.Timedelta(hours=12) <= latest
        opened = int((first - pd.Timestamp(times.iloc[0], unit="s", tz="UTC")) / pd.Timedelta(hours=1))
        change = series.iloc[opened + 32 + 12] / series.iloc[opened + 32] - 1
        assert match["change_after_pct"] == pytest.approx(100 * change, abs=1e-3)


def test_later_prices_do_not_change_an_earlier_forecast():
    moves = _moves(5, 900)
    changed = moves.copy()
    changed[700:] *= 50
    early, same = (_forecast(_prices(values).iloc[:701], 5) for values in (moves, changed))
    np.testing.assert_array_equal(early.forecast, same.forecast)


def test_a_range_holds_the_middle_of_the_paths_and_the_forecast():
    series = _prices(_moves(1, 3_000))
    wide, narrow = (_forecast(series, 6, params={"top_k": 200}, ci_alpha=alpha) for alpha in (0.1, 0.5))
    np.testing.assert_array_equal(wide.forecast, narrow.forecast)
    for (low, high), result in ((wide.ci_values, wide), (narrow.ci_values, narrow)):
        assert (low < result.forecast).all() and (result.forecast < high).all()
    assert (wide.ci_values[0] < narrow.ci_values[0]).all() and (narrow.ci_values[1] < wide.ci_values[1]).all()
    assert _forecast(series, 6).ci_values is None


def test_a_range_needs_enough_matches():
    result = _forecast(_prices(_repeated([0.004] * 10)), ci_alpha=0.1)
    assert result.ci_values is None
    assert result.metadata["ci_unavailable_reason"] == "A 90% range needs at least 20 paths; there are 10."


@pytest.mark.parametrize("bars", [10, 30])
def test_too_little_history_is_explained(bars):
    with pytest.raises(ValueError, match=f"in {bars} bars of history; at least 10 are needed. Use a longer history"):
        _forecast(_prices(_moves(bars=bars - 1)))


def test_a_market_that_stands_still_has_nothing_to_compare():
    moves = _moves()
    moves[-8:] = 0
    with pytest.raises(ValueError, match="latest 8 bars did not move"):
        _forecast(_prices(moves))
    moves[100:200] = 0
    moves[-8:] = SHAPE
    assert np.isfinite(_forecast(_prices(moves)).forecast).all()


@pytest.mark.parametrize("params, message", [
    ({"window_size": 4}, "window_size"), ({"window_size": 8.5}, "window_size"),
    ({"top_k": 9}, "top_k"), ({"top_k": True}, "top_k"),
])
def test_unusable_settings_are_refused(params, message):
    with pytest.raises(ValueError, match=message):
        _forecast(_prices(_moves()), params=params)


def test_values_without_percentage_changes_are_refused():
    with pytest.raises(ValueError, match="must be above 0"):
        _forecast(pd.Series(_moves()))


def _bars(count: int) -> pd.DataFrame:
    close = _prices(_moves(2, count - 1)).to_numpy()
    return pd.DataFrame({"time": 1_704_067_200.0 + 3600.0 * np.arange(count), "close": close})


def test_the_engine_names_the_dates_of_the_best_matches():
    answer = engine.forecast_engine("EURUSD", "H1", "analog", 6, prefetched_df=_bars(1_500), ci_alpha=0.1)
    assert answer["matches"] > 100
    assert answer["best_matches"][0]["first_bar"].startswith("2024-")
    assert all(low < price < high for low, price, high in zip(
        answer["lower_price"], answer["forecast_price"], answer["upper_price"], strict=True,
    ))
    assert answer["params_used"]["window_size"] == 32


def test_the_engine_explains_settings_and_history_that_do_not_fit():
    refused = engine.forecast_engine("EURUSD", "H1", "analog", 6, prefetched_df=_bars(400), params={"window_size": "wide"})
    assert refused["error_code"] == "invalid_forecast_window"
    assert "window_size" in refused["error"]
    short = engine.forecast_engine("EURUSD", "H1", "analog", 6, prefetched_df=_bars(80), lookback=80)
    assert "at least 10 are needed" in short["error"]


@pytest.mark.parametrize("timeframe, params, bars", [
    ("H1", {}, 5_000), ("D1", {}, 3_652), ("W1", {}, 521), ("MN1", {}, 300), ("MN1", {"window_size": 64}, 588),
])
def test_the_history_is_long_but_not_decades_of_bars(timeframe, params, bars):
    assert default_training_bars("analog", 12, timeframe, params) == bars
