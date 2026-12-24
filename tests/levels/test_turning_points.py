"""How turning points become levels, and what the levels say."""

import numpy as np
import pandas as pd
import pytest

from mtdata.utils.support_resistance import find_levels, group_prices

from ._terminal import HOUR, bars_from, legs


def _find(bars, price=None, timeframe="H1", **settings):
    price = float(bars["close"].iloc[-1]) if price is None else price
    return find_levels({timeframe: bars}, price=price, **settings)


def _rows(result):
    return [row for name in ("supports", "resistances", "ranges") for row in result[name]]


def _level_at(result, price, within=0.6):
    (row,) = [row for row in _rows(result) if abs(row["value"] - price) < within]
    return row


def _coarser(bars, step):
    opened = bars["time"] // step * step
    return bars.assign(time=opened).groupby("time", as_index=False).agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"},
    )


def test_textbook_range_shows_both_edges_on_a_short_chart():
    """0.15% was wider than this whole range, so the upper edge used to vanish."""
    closes = legs([1.0800, 1.0812] * 5 + [1.0806], bars=20)
    noise = np.random.default_rng(3).normal(0, 0.00001, len(closes))
    bars = bars_from(closes + noise, step=300, wick=0.00003)
    result = _find(bars, price=1.0806, timeframe="M5")
    assert result["supports"][0]["value"] == pytest.approx(1.0800, abs=0.0001)
    assert result["resistances"][0]["value"] == pytest.approx(1.0812, abs=0.0001)
    assert min(result["supports"][0]["touches"], result["resistances"][0]["touches"]) >= 4
    assert result["warnings"] == []


@pytest.mark.parametrize("seed", range(6))
def test_levels_have_enough_touches_and_contain_their_price(seed):
    """Short FX bars: small moves around 1.12."""
    steps = np.random.default_rng(seed).normal(0, 0.00004, 600).cumsum()
    bars = bars_from(1.12 + steps, step=60, wick=0.00002)
    result = _find(bars, timeframe="M1", max_levels=None)
    replaced = {warning["side"] for warning in result["warnings"]}
    for row in _rows(result):
        assert row["zone_low"] <= row["value"] <= row["zone_high"]
        assert row["zone_high"] - row["zone_low"] <= result["tolerance"]["price"] * 1.01
        assert row["touches"] >= 2 or row["type"] in replaced


@pytest.mark.parametrize(("turns", "expected"), [
    ([95, 100, 96, 106, 100, 105, 93], ("resistance", "role_reversal", 2, "below")),  # a top, later a bottom, then lost
    ([95, 100, 96, 106, 100, 105], ("support", "role_reversal", 1, "above")),
    ([105, 100, 104, 100, 104], ("support", "intact", 0, "above")),
    ([105, 100, 104, 100, 104, 92], ("resistance", "broken", 1, "below")),
    ([105, 100, 104, 95, 104], ("support", "broken", 2, "above")),
    ([90, 104, 100, 104], ("support", "intact", 0, "above")),  # price came through 100 before the first touch
])
def test_status_follows_the_closes_in_both_directions(turns, expected):
    row = _level_at(_find(bars_from(legs(turns), wick=0.02), min_touches=1, max_levels=None), 100)
    assert (row["type"], row["status"], row["crossings"], row["side"]) == expected
    assert ("last_crossing" in row) is (row["crossings"] > 0)


def test_market_that_turns_only_at_certain_prices_has_exactly_these_levels():
    """Price wanders between eight prices at uneven distances and may pass any of them."""
    rng = np.random.default_rng(7)
    turning = 1_000 + np.cumsum(rng.uniform(6, 14, 8))
    at, step, path = 4, 1, []
    for turns in rng.random(300) < 0.5:
        path.append(turning[at])
        step = -step if turns or not 0 <= at + step < 8 else step
        at += step
    bars = bars_from(legs(path, bars=12), wick=0.1)
    everything = _find(bars, max_levels=None)
    assert sorted(row["value"] for row in _rows(everything)) == pytest.approx(turning, abs=0.2)
    for count in range(500, len(bars), 97):
        found = [row["value"] for row in _rows(_find(bars.iloc[count - 500:count]))]
        assert all(np.abs(turning - value).min() < 0.2 for value in found)


def test_extreme_counts_only_after_price_moved_away():
    rising = legs([100, 110, 104, 116])
    result = _find(bars_from(rising, wick=0.05), min_touches=1, max_levels=None)
    assert max(row["value"] for row in _rows(result)) == pytest.approx(110, abs=0.2)
    assert result["fibonacci"]["swing"]["end"]["value"] == pytest.approx(104, abs=0.2)
    turned = _find(bars_from(np.append(rising, [114, 112]), wick=0.05), min_touches=1, max_levels=None)
    assert max(row["value"] for row in _rows(turned)) == pytest.approx(116, abs=0.2)


@pytest.mark.parametrize("seed", [7, 8, 10, 14])
def test_confirmed_turning_points_stay_whatever_follows(seed):
    """If ATR rose before price turned again, the earlier of two highs used to vanish from the list."""
    closes = 1_000 + np.random.default_rng(seed).normal(0, 3, 700).cumsum()
    bars = bars_from(closes, wick=1.0)
    seen = {}
    for count in range(500, 700, 7):
        result = _find(bars.iloc[:count], price=1_000.0, min_touches=1, max_levels=None, tolerance_pct=0)
        now = {row["first_touch"]: row["value"] for row in _rows(result)}
        assert seen.items() <= now.items()
        seen = now


def test_touches_less_than_six_bars_apart_count_once():
    quick = _find(bars_from([106, 104, 102, 100, 102, 104, 102, 100, 102, 104, 106, 108]), min_touches=1)
    assert _level_at(quick, 100)["touches"] == 1
    apart = _find(bars_from(legs([106, 100, 104, 100, 108])), min_touches=1)
    assert _level_at(apart, 100)["touches"] == 2


def test_nearest_levels_come_first_and_none_is_ranked():
    turns = [price for low in (100, 104, 108, 112) for price in (low, low + 8, low, low + 9)]
    result = _find(bars_from(legs([*turns, 118]), wick=0.05), price=118.0, max_levels=2)
    values = [row["value"] for row in result["supports"]]
    assert len(values) == 2 and values == sorted(values, reverse=True)
    every = _find(bars_from(legs([*turns, 118]), wick=0.05), price=118.0, max_levels=None)["supports"]
    assert every[:2] == result["supports"] and len(every) > 2
    assert not {key for row in every for key in row if "score" in key or "strength" in key or "rank" in key}


def test_side_without_enough_touches_shows_the_nearest_turning_point():
    result = _find(bars_from(legs([100, 110, 96, 112, 104])), price=104.0)
    (row,) = result["supports"]
    assert row["touches"] == 1 and row["value"] == pytest.approx(96, abs=0.5)
    (warning,) = [item for item in result["warnings"] if item["side"] == "support"]
    assert warning["code"] == "fewer_touches" and warning["message"].startswith("No support has 2 touches")


def test_level_beyond_the_distance_limit_is_not_denied():
    bars = bars_from(legs([110, 90, 105, 90, 110, 99, 105]))
    assert [round(row["value"]) for row in _find(bars, price=104.0)["supports"]] == [90]
    result = _find(bars, price=104.0, max_distance_pct=6)
    (row,), (warning,) = result["supports"], [item for item in result["warnings"] if item["side"] == "support"]
    assert round(row["value"]) == 99 and row["touches"] == 1
    assert warning["message"].startswith("No support within max_distance_pct=6 has 2 touches")


def test_price_beyond_all_turning_points_says_so():
    result = _find(bars_from(legs([100, 110, 104, 110, 104, 120])))
    assert result["resistances"] == []
    (warning,) = result["warnings"]
    assert warning["code"] == "no_resistance_levels"
    assert result["scan_window"]["start"] in warning["message"] and "longer lookback" in warning["message"]


def test_distance_limit_names_the_nearest_level_beyond_it():
    bars = bars_from(legs([100, 110, 100, 110, 100, 105]))
    limited = _find(bars, price=105.0, max_distance_pct=2)
    assert limited["supports"] == limited["resistances"] == []
    assert {item["code"] for item in limited["warnings"]} == {"no_support_levels", "no_resistance_levels"}
    assert all("max_distance_pct=2" in item["message"] for item in limited["warnings"])
    edge = abs(_find(bars, price=105.0)["supports"][0]["value"] / 105 - 1) * 100
    assert _find(bars, price=105.0, max_distance_pct=edge * (1 + 1e-12))["supports"]
    assert not _find(bars, price=105.0, max_distance_pct=edge * 0.9999)["supports"]


@pytest.mark.parametrize(("count", "tolerance_pct", "basis"), [
    (60, None, "0.5 x ATR(14) of H1"), (10, None, "0.5 x the median H1 bar range"),
    (60, 0.2, "0.2% of the price"), (60, 0, "equal prices only"),
])
def test_answer_names_the_tolerance(count, tolerance_pct, basis):
    closes = 100 + np.sin(np.arange(count) / 2)
    result = _find(bars_from(closes, wick=0.5), tolerance_pct=tolerance_pct)
    assert result["tolerance"]["basis"] == basis
    assert (result["atr"] is None) is (count < 14)
    if tolerance_pct is not None:
        assert result["tolerance"]["price"] == pytest.approx(closes[-1] * tolerance_pct / 100, rel=0.01)


def test_tolerance_of_zero_joins_equal_prices_only():
    closes = legs([105, 100, 104, 100, 104, 100.01, 104])
    result = _find(bars_from(closes), tolerance_pct=0, min_touches=1, max_levels=None)
    assert sorted(row["touches"] for row in result["supports"]) == [1, 2]


def test_history_without_turning_points_has_no_levels():
    result = _find(bars_from(np.linspace(100, 110, 60)))
    assert _rows(result) == [] and result["fibonacci"] is None
    assert {item["code"] for item in result["warnings"]} == {"no_support_levels", "no_resistance_levels"}


class TestSeveralTimeframes:
    """The same market on H1 and H4: every hourly turn also shows on four hours."""

    @pytest.fixture
    def history(self):
        hours = bars_from(legs([105, 100, 110, 100, 110, 100, 105], bars=40), start=400_000 * HOUR, wick=0.1)
        return {"H1": hours, "H4": _coarser(hours, 4 * HOUR)}

    def test_turn_that_several_timeframes_show_counts_once(self, history):
        merged = find_levels(history, price=105.0)
        alone = find_levels({"H1": history["H1"]}, price=105.0)
        for side in ("supports", "resistances"):
            assert merged[side][0]["touches"] == alone[side][0]["touches"]
            assert merged[side][0]["source_timeframes"] == ["H1", "H4"]

    def test_older_touches_of_a_longer_timeframe_are_added(self, history):
        recent = {"H1": history["H1"].iloc[-100:], "H4": history["H4"]}
        (support,) = find_levels(recent, price=105.0)["supports"]
        assert support["touches"] == 3
        assert find_levels({"H1": recent["H1"]}, price=105.0, min_touches=1)["supports"][0]["touches"] == 1

    def test_level_is_intact_only_if_every_timeframe_says_so(self, history):
        hours = history["H1"]
        # The last days alone never closed beyond the level, the longer history did.
        dip = bars_from(legs([105, 100, 105, 92, 105], bars=40), start=400_000 * HOUR - 160 * HOUR, wick=0.1).iloc[:-1]
        longer = pd.concat([dip, hours], ignore_index=True)
        merged = find_levels({"H1": hours, "H4": _coarser(longer, 4 * HOUR)}, price=105.0)
        assert _level_at(find_levels({"H1": hours}, price=105.0), 100)["status"] == "intact"
        support = _level_at(merged, 100)
        assert support["status"] != "intact" and support["crossings"] > 0

    def test_distances_use_the_atr_of_one_named_timeframe(self, history):
        merged = find_levels(history, price=105.0)
        assert merged["atr_timeframe"] == "H1"
        assert merged["atr"] == find_levels({"H1": history["H1"]}, price=105.0)["atr"]
        assert merged["tolerance"]["basis"] == "0.5 x ATR(14) of H1"
        assert [row["timeframe"] for row in merged["per_timeframe"]] == ["H1", "H4"]
        row = merged["supports"][0]
        assert row["distance_atr"] == pytest.approx((row["value"] - 105) / merged["atr"], rel=0.01)


class TestFibonacci:
    def test_grid_uses_the_latest_swing_that_contains_the_price(self):
        grid = _find(bars_from(legs([100, 110, 90, 108, 101, 104])), price=103.0)["fibonacci"]
        swing = grid["swing"]
        assert (swing["direction"], swing["contains_current_price"]) == ("down", True)
        assert (swing["start"]["value"], swing["end"]["value"]) == pytest.approx((108, 101), abs=0.6)
        labels = {level["label"]: level for level in grid["levels"]}
        half = (swing["start"]["value"] + swing["end"]["value"]) / 2
        assert labels["50%"]["value"] == pytest.approx(half) and labels["50%"]["type"] == "resistance"
        assert [level["value"] for level in grid["levels"]] == sorted(level["value"] for level in grid["levels"])

    def test_price_beyond_the_swing_gets_targets_on_its_side(self):
        grid = _find(bars_from(legs([110, 100, 106, 98, 104])), price=120.0)["fibonacci"]
        assert grid["swing"]["contains_current_price"] is False
        assert any(level["kind"] == "extension" and level["value"] > 106 for level in grid["levels"])

    def test_one_bar_is_no_swing(self):
        """Nobody knows whether the high or the low of a bar came first."""
        bars = bars_from(np.full(40, 100.0), wick=0.1)
        bars.loc[20, ["high", "low"]] = [110.0, 90.0]
        assert _find(bars)["fibonacci"] is None

    def test_answer_stays_short_with_a_long_history(self):
        closes = 1_000 + np.random.default_rng(2).normal(0, 3, 4_000).cumsum()
        grid = _find(bars_from(closes, wick=1.0))["fibonacci"]
        assert len(grid["selection_candidates"]) == 5
        assert set(grid) == {"timeframe", "selection_rule", "swing", "levels", "selection_candidates"}


@pytest.mark.parametrize(("prices", "tolerance", "groups"), [
    ([], 1, []),
    ([5.0], 1, [[0]]),
    ([100.00, 100.14, 100.16], 0.15, [[0], [1, 2]]),  # close neighbours stay together
    ([1.0853, 1.0848, 1.2], 0.0005, [[0, 1], [2]]),  # the limit itself is inside
    ([1e-13, 2e-13], 0, [[0], [1]]),
    ([1e308, 1e308], 0, [[0, 1]]),
])
def test_no_group_is_wider_than_the_tolerance(prices, tolerance, groups):
    assert [sorted(group.tolist()) for group in group_prices(prices, tolerance)] == groups
