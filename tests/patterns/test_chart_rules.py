"""What holds for every chart pattern, whatever the market: units, directions, ends, limits and settings."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from mtdata.core.patterns_use_cases import _apply_classic_age_limit
from mtdata.patterns.classic import ClassicDetectorConfig, detect_classic_patterns
from mtdata.patterns.common import median_atr_share, ohlc_arrays
from tests.patterns._bars import bars, bars_through, random_bars
from tests.patterns.test_chart_shapes import DOUBLE_TOP, FLAG, HEAD, TRIANGLE

PRICES = ["open", "high", "low", "close"]
OPPOSITE = {
    "Double Top": "Double Bottom", "Triple Top": "Triple Bottom", "Head and Shoulders": "Inverse Head and Shoulders",
    "Cup and Handle": "Inverted Cup and Handle", "Rounding Top": "Rounding Bottom", "Bull Flag": "Bear Flag",
    "Bull Pennant": "Bear Pennant", "Rising Wedge": "Falling Wedge", "Ascending Channel": "Descending Channel",
    "Ascending Triangle": "Descending Triangle", "Ascending Support Line": "Descending Resistance Line",
    "Ascending Resistance Line": "Descending Support Line", "Horizontal Support Line": "Horizontal Resistance Line",
}
OPPOSITE.update({low: high for high, low in OPPOSITE.items()})


def detect(frame, **settings):
    return detect_classic_patterns(frame, ClassicDetectorConfig(**settings))


def places(patterns):
    return sorted((pattern.name, pattern.status, pattern.start_index, pattern.end_index) for pattern in patterns)


def random_charts(count=40):
    for seed in range(count):
        frame = random_bars(300, seed)
        yield frame, detect(frame)


# ── Prices, volatility and direction do not change the search ────────────


@pytest.mark.parametrize("factor", [0.01, 1000.0])
def test_prices_in_another_unit_give_the_same_patterns(factor):
    """Up to every fifth answer once changed, because some limits were absolute prices."""
    for frame, patterns in random_charts():
        scaled = frame.copy()
        scaled[PRICES] *= factor
        assert places(detect(scaled)) == places(patterns)


def test_a_chart_upside_down_gives_the_opposite_patterns():
    """Half of the mirrored charts once gave something else, because equal highs were grouped from the lowest up."""
    for frame, _ in random_charts():
        frame[PRICES] += 99_900.0  # so far up that points and percent are the same
        mirrored = frame.copy()
        mirrored[PRICES] = 200_000.0 - frame[["open", "low", "high", "close"]].to_numpy()
        found = [replace(pattern, name=OPPOSITE.get(pattern.name, pattern.name)) for pattern in detect(mirrored)]
        assert places(found) == places(detect(frame))


@pytest.mark.parametrize("points", [DOUBLE_TOP, HEAD, TRIANGLE, FLAG])
@pytest.mark.parametrize("volatility", [0.05, 3.0])
def test_a_calm_and_a_wild_market_draw_the_same_shapes(points, volatility):
    """With limits in percent, a five-minute chart was one single level and a daily one had none."""
    resized = [(bar, 1000.0 + volatility * (price - 100.0)) for bar, price in points]

    assert places(detect(bars_through(resized))) == places(detect(bars_through(points)))


def test_most_random_charts_have_no_more_than_one_pattern():
    """Four patterns per chart once made sure that every answer had something bullish and something bearish."""
    counts = [len(detect(random_bars(150, seed))) for seed in range(100)]

    assert np.mean(counts) < 1.5 and np.median(counts) <= 1


# ── Direction and end ────────────────────────────────────────────────────


def test_no_close_crosses_a_line_between_its_touches():
    """Lines were once averages of the swings, and closes had crossed two of three of them by more than an ATR."""
    lines = 0
    for frame, patterns in random_charts():
        _, high, low, close = ohlc_arrays(frame)
        half_atr = 0.5 * median_atr_share(high, low, close)
        for pattern in (pattern for pattern in patterns if pattern.name.endswith("Line")):
            first, last = pattern.points[0][1], pattern.points[-1][1]
            at = len(frame) - 1 if pattern.breakout_index is None else pattern.breakout_index
            price = pattern.support if pattern.resistance is None else pattern.resistance
            line = first.price + (price - first.price) / (at - first.index) * (np.arange(at) - first.index)
            side = 1 if pattern.resistance is not None else -1
            span = slice(first.index, at)
            assert (side * np.log(close[span] / line[span]) <= half_atr).all()
            assert len(pattern.points) >= 3 and last.index < at
            lines += 1
    assert lines > 20


def test_a_pattern_is_known_only_after_its_turning_points_are():
    for _, patterns in random_charts():
        for pattern in patterns:
            known = [swing.confirmed_at for name, swing in pattern.points if name not in ("neckline", "pole start")]
            assert all(bar is None or bar <= pattern.confirmed_at_index for bar in known)


def test_the_direction_of_a_broken_pattern_is_that_of_its_break():
    breaks = 0
    for frame, patterns in random_charts():
        close = frame["close"].to_numpy()
        for pattern in patterns:
            if pattern.breakout_index is None:
                continue
            up = pattern.direction == "bullish"
            level = next(
                price for price in (pattern.trigger_price, pattern.resistance, pattern.support) if price is not None
            )
            assert up == (close[pattern.breakout_index] > level)
            breaks += 1
    assert breaks > 20


def test_no_pattern_stays_open_beyond_its_own_end():
    """Tops that the price had left behind were once forming or completed for weeks."""
    checked = 0
    for frame, patterns in random_charts():
        close, high, low = (frame[key].to_numpy() for key in ("close", "high", "low"))
        for pattern in patterns:
            if pattern.invalidation_price is None or pattern.status not in ("forming", "completed"):
                continue
            up = 1 if pattern.direction == "bullish" else -1
            assert up * (close[-1] - pattern.invalidation_price) > 0
            if pattern.status == "completed" and pattern.target_price is not None:
                best = (high if up > 0 else low)[pattern.breakout_index + 1 :]
                assert not (up * (best - pattern.target_price) >= 0).any()
            checked += 1
    assert checked > 20


@pytest.mark.parametrize("price, status", [(97.0, "completed"), (94.0, "target_reached"), (106.0, "invalidated")])
def test_a_break_lasts_until_the_price_meets_target_or_stop(price, status):
    frame = bars_through([*DOUBLE_TOP[:-1], (105, 98.0), (125, price), (140, 99.0)])
    pattern, = [pattern for pattern in detect(frame) if pattern.name == "Double Top"]

    assert (pattern.status, pattern.breakout_index) == (status, 99)


# ── Patterns of the past ─────────────────────────────────────────────────


def scanned(count=6):
    for seed in range(count):
        frame = random_bars(500, seed)
        yield frame, detect(frame, scan_historical=True)


def test_only_what_the_newest_bar_shows_can_be_forming():
    """Most forming rows of a scan were once last seen 200 bars before."""
    expired = 0
    for frame, history in scanned():
        assert places(pattern for pattern in history if pattern.status == "forming") == places(
            pattern for pattern in detect(frame) if pattern.status == "forming"
        )
        expired += sum(pattern.status == "expired" for pattern in history)
        assert all((pattern.breakout_index is None) == (pattern.status in ("forming", "expired")) for pattern in history)
    assert expired > 20


def test_a_scan_dates_every_pattern_at_the_bar_that_first_showed_it():
    """Later versions of a pattern once replaced the first date, which spoils every test of entries."""
    for frame, history in scanned(3):
        for pattern in history:
            seen = detect(frame.iloc[: pattern.confirmed_at_index + 1])
            assert pattern.name in [other.name for other in seen]
            assert pattern.points[-1][1].index <= max(pattern.confirmed_at_index, pattern.end_index)


def test_a_scan_follows_a_shape_that_the_newest_bar_does_not_show_any_more():
    points = [*TRIANGLE, (106, 108.0), (130, 121.0), (150, 112.0)]
    pattern, = [
        pattern
        for pattern in detect(bars_through(points), scan_historical=True)
        if pattern.name == "Ascending Triangle" and pattern.breakout_index is not None
    ]

    assert (pattern.status, pattern.breakout_index) == ("target_reached", 104)
    assert "Ascending Triangle" not in [pattern.name for pattern in detect(bars_through(points))]


# ── Limits and settings ──────────────────────────────────────────────────


def test_a_pattern_may_neither_be_too_long_nor_too_old():
    broken = [*DOUBLE_TOP[:-1], (105, 98.0), (160, 97.0)]

    assert [pattern.name for pattern in detect(bars_through(broken))] == ["Double Top"]
    assert detect(bars_through(broken), max_pattern_span_bars=39) == []
    assert detect(bars_through(broken), max_pattern_age_bars=30) == []


@pytest.mark.parametrize(
    "timeframe, bars_back", [("M5", 400), ("H1", 400), ("D1", 180), ("W1", 30), ("MN1", 30)]
)
def test_the_last_event_of_a_pattern_may_be_half_a_year_old(timeframe, bars_back):
    limits = SimpleNamespace(max_pattern_age_bars=None)
    _apply_classic_age_limit(limits, {}, timeframe)
    assert limits.max_pattern_age_bars == bars_back

    chosen = SimpleNamespace(max_pattern_age_bars=7)
    _apply_classic_age_limit(chosen, {"max_pattern_age_bars": 7}, timeframe)
    assert chosen.max_pattern_age_bars == 7


@pytest.mark.parametrize(
    "settings, problem",
    [
        ({"swing_atr": 0.0}, "swing_atr must be a number above 0, got 0.0"),
        ({"swing_atr": float("nan")}, "swing_atr must be a number above 0, got nan"),
        ({"tolerance_atr": -1.0}, "tolerance_atr must be a number above 0, got -1.0"),
        ({"tolerance_atr": 1.5}, "tolerance_atr must be less than half of swing_atr (3.0), got 1.5"),
        ({"min_height_atr": -6.0}, "min_height_atr must be a number above 0, got -6.0"),
        ({"max_consolidation_bars": -5}, "max_consolidation_bars must be at least 1, got -5"),
        ({"max_pattern_span_bars": 0}, "max_pattern_span_bars must be at least 1, got 0"),
        ({"max_bars": 99}, "max_bars must be at least 100, got 99"),
    ],
)
def test_senseless_settings_are_refused(settings, problem):
    """They once went to the log and switched a detector off without a word."""
    with pytest.raises(ValueError) as refused:
        detect(random_bars(150, 0), **settings)

    assert str(refused.value) == problem


def test_a_short_history_is_an_error_and_not_an_empty_result():
    with pytest.raises(ValueError, match="Chart patterns need at least 100 bars, got 99."):
        detect(random_bars(99, 0))


def test_prices_that_never_move_have_no_patterns():
    flat = np.full(150, 100.0)

    assert detect(bars(flat, flat)) == []
