"""What holds for every chart pattern, whatever the market: units, directions, ends, limits and settings."""

from __future__ import annotations

from dataclasses import replace
from functools import cache

import numpy as np
import pytest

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


def last_confirmation(pattern):
    return max(swing.confirmed_at for _, swing in pattern.points if swing.confirmed_at is not None)


def test_a_pattern_is_known_only_after_its_turning_points_are():
    for _, patterns in random_charts():
        assert all(last_confirmation(pattern) <= pattern.confirmed_at_index for pattern in patterns)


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


@pytest.mark.parametrize(
    "points", [[*DOUBLE_TOP, (101, 94.0)], [*TRIANGLE, (101, 121.0)]], ids=["double top", "triangle"]
)
def test_a_bar_that_closes_beyond_the_target_breaks_out_and_reaches_it(points):
    """The state once changed if the caller also named the last close as the newest price, as a scan of all modes does."""
    frame = bars_through(points)

    for price in (None, points[-1][1]):
        pattern, = detect_classic_patterns(frame, price=price)
        assert (pattern.status, pattern.breakout_index) == ("target_reached", len(frame) - 1)


# ── Patterns of the past ─────────────────────────────────────────────────


@cache
def scanned():
    frames = [random_bars(400, seed) for seed in (0, 1, 2, 3, 4, 16)]  # in the last one a line breaks more than once
    return [(frame, detect(frame, scan_historical=True)) for frame in frames]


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
    def turns(pattern):
        return {(pattern.name, swing.index) for _, swing in pattern.points}

    for frame, history in scanned()[:3]:
        for pattern in history:
            seen, before = (
                [turns(other) for other in detect(frame.iloc[: pattern.confirmed_at_index + more])] for more in (1, 0)
            )
            assert max(len(turns(pattern) & shown) for shown in seen) >= 2
            assert turns(pattern) not in before


def test_all_points_were_known_when_a_pattern_of_the_past_broke():
    """Whoever tests what follows a break must not see points that only later bars confirmed."""
    broken = [pattern for _, history in scanned() for pattern in history if pattern.breakout_index is not None]

    assert len(broken) > 20
    assert all(last_confirmation(pattern) <= pattern.breakout_index for pattern in broken)


@pytest.mark.parametrize("seed", [23, 39])
def test_a_request_at_the_date_of_a_break_shows_it(seed):
    """The average bar changes a little with every new one, so that later requests date some breaks back or draw the
    line anew. Every fifteenth break of a scan once had a date at which nobody could see it."""
    frame, breaks = random_bars(400, seed), 0
    for pattern in detect(frame, scan_historical=True):
        if pattern.breakout_index is None:
            continue
        points = {swing.index for _, swing in pattern.points}
        seen = detect(frame.iloc[: max(pattern.breakout_index, pattern.confirmed_at_index) + 1])
        assert [
            other for other in seen
            if other.name == pattern.name and other.breakout_index is not None
            and len(points & {swing.index for _, swing in other.points}) >= 2
        ]
        breaks += 1
    assert breaks > 2


def test_a_scan_keeps_the_first_date_of_a_pattern_that_breaks_late():
    """Such a pattern was once listed twice: as one that never broke, and as one first seen at its break."""
    frame = bars_through([*DOUBLE_TOP[:-1], (100, 102.0), (125, 101.0), (131, 98.0), (140, 97.5)])
    pattern, = [pattern for pattern in detect(frame, scan_historical=True) if pattern.name == "Double Top"]

    assert (pattern.status, pattern.confirmed_at_index, pattern.breakout_index) == ("completed", 86, 128)
    for _, history in scanned():
        rows = [(pattern.name, [(swing.index, swing.kind) for _, swing in pattern.points]) for pattern in history]
        assert all(rows.count(row) == 1 for row in rows)


@pytest.mark.parametrize(
    "after_the_break, status",
    [([(130, 121.0), (150, 112.0)], "target_reached"), ([(126, 109.0), (134, 102.0)], "invalidated")],
)
def test_a_scan_follows_a_shape_that_the_newest_bar_does_not_show_any_more(after_the_break, status):
    frame = bars_through([*TRIANGLE, (106, 108.0), *after_the_break])
    pattern, = [
        pattern
        for pattern in detect(frame, scan_historical=True)
        if pattern.name == "Ascending Triangle" and pattern.breakout_index is not None
    ]

    assert (pattern.status, pattern.breakout_index) == (status, 104)
    assert "Ascending Triangle" not in [pattern.name for pattern in detect(frame)]


def test_a_scan_of_a_young_market_keeps_the_patterns_of_today():
    """The scan begins at bar 100, and patterns whose last point came earlier were lost, although they still form."""
    frame = bars_through(DOUBLE_TOP)
    scanned_today, = detect(frame, scan_historical=True)

    assert len(frame) == 101 and scanned_today.end_index == 80
    assert detect(frame) == [scanned_today]


# ── Limits and settings ──────────────────────────────────────────────────


def test_a_pattern_may_neither_be_too_long_nor_too_old():
    broken = [*DOUBLE_TOP[:-1], (105, 98.0), (160, 97.0)]

    pattern, = detect(bars_through(broken))
    assert (pattern.name, pattern.breakout_index) == ("Double Top", 99)
    assert detect(bars_through(broken), max_pattern_span_bars=39) == []
    assert detect_classic_patterns(bars_through(broken), first=99) == [pattern]
    assert detect_classic_patterns(bars_through(broken), first=100) == []


def test_a_search_of_the_past_takes_a_limited_number_of_bars():
    """It looks at every bar anew, and without a limit it would run for minutes."""
    with pytest.raises(ValueError, match=r"can search 1,500 bars at once, not 1,501\. Use a shorter lookback or period\."):
        detect_classic_patterns(random_bars(1_801, 0), ClassicDetectorConfig(scan_historical=True), first=300)


@pytest.mark.parametrize(
    "settings, problem",
    [
        ({"swing_atr": 0.0}, "swing_atr must be a number above 0, got 0.0"),
        ({"swing_atr": float("nan")}, "swing_atr must be a number above 0, got nan"),
        ({"tolerance_atr": -1.0}, "tolerance_atr must be a number above 0, got -1.0"),
        ({"tolerance_atr": 1.5}, "tolerance_atr must be less than half of swing_atr (3), got 1.5"),
        ({"swing_atr": 3.0 * 0.3}, "tolerance_atr must be less than half of swing_atr (0.9), got 0.5"),
        ({"min_height_atr": -6.0}, "min_height_atr must be a number above 0, got -6.0"),
        ({"max_consolidation_bars": -5}, "max_consolidation_bars must be between 1 and 1,500, got -5"),
        ({"max_pattern_span_bars": 0}, "max_pattern_span_bars must be between 1 and 1,500, got 0"),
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
