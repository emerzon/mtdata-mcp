"""How prices and volumes become buckets, a point of control and a value area."""

from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from mtdata.utils.volume_profile import (
    annotate_level_confluence,
    bar_observations,
    compute_volume_profile,
    profile_level_rows,
    tick_observations,
    usable_ticks,
)


def _profile(prices, volumes=None, **settings):
    prices = np.asarray(prices, dtype=float)
    volumes = np.ones(len(prices)) if volumes is None else np.asarray(volumes, dtype=float)
    return compute_volume_profile(prices, volumes, **settings)


def _held(profile):
    """Volume by the lower edge of its bucket."""
    return {row["price_low"]: row["volume"] for row in profile["buckets"]}


def test_value_area_grows_around_the_fullest_price():
    result = _profile([10, 11, 12, 13, 14], [1, 4, 10, 3, 2], bucket_size=1)
    assert (result["poc"], result["val"], result["vah"]) == (12.5, 11, 13)
    assert (result["poc_volume_share"], result["value_area_volume_share"]) == (0.5, 0.7)
    assert _held(result) == {10: 1, 11: 4, 12: 10, 13: 3, 14: 2}


def test_equal_neighbours_are_added_together():
    result = _profile([10, 11, 12, 13, 14], [1, 4, 10, 4, 1], bucket_size=1)
    assert (result["val"], result["vah"], result["value_area_volume_share"]) == (11, 14, 0.9)


def test_value_area_crosses_prices_without_volume():
    result = _profile([10, 12], [10, 5], bucket_size=1, value_area_fraction=0.9)
    assert (result["val"], result["vah"], result["value_area_volume_share"]) == (10, 13, 1)


def test_of_equally_full_buckets_the_one_nearest_to_the_average_counts():
    assert _profile([100, 101, 104], [2, 3, 3], bucket_size=1)["poc"] == 101.5
    thirds = _profile([10.95] * 3 + [11.95], [0.1, 0.1, 0.1, 0.3], bucket_size=1)
    assert thirds["poc_volume_share"] == 0.5


@pytest.mark.parametrize("width_points", [0.5, 1, 1.5, 3, 7])
def test_prices_on_an_edge_are_in_the_upper_bucket(width_points):
    """0.3 // 0.1 is 2 with binary fractions. Points and half points are counted, so edges are exact."""
    point = 0.0001
    half_points = np.random.default_rng(6).integers(20_000, 21_000, 3_000)
    width = Decimal(str(width_points)) * Decimal(str(point))
    wanted = {}
    for number in half_points.tolist():
        low = float(Decimal(number) * Decimal(str(point)) / 2 // width * width)
        wanted[low] = wanted.get(low, 0) + 1
    result = _profile(half_points * point / 2, point=point, bucket_points=width_points, max_buckets=2_000)
    assert _held(result) == wanted


def test_odd_widths_are_exact_too():
    prices = [0.11, 0.21, 0.3, 0.6, 0.7]
    assert _held(_profile(prices, bucket_size=0.1)) == {0.1: 1, 0.2: 1, 0.3: 1, 0.6: 1, 0.7: 1}
    result = _profile([1.0, 1.00001, 1.00007], point=0.00001, bucket_size=0.000033)
    assert [row["volume"] for row in result["buckets"]] == [2, 1]
    assert _held(_profile([10, 10.9999999999, 11], bucket_size=1)) == {10: 2, 11: 1}


def test_automatic_width_is_a_whole_number_of_points():
    result = _profile([1.0, 1.3], point=0.01, bucket_count=10)
    assert result["bucket_size"] == 0.03
    assert 50 < len(_profile(np.arange(100.0))["buckets"]) <= 101
    assert _profile([1.07, 1.07], point=0.00001)["bucket_size"] == 0.00001
    assert _profile([1e-12])["val"] <= 1e-12 < _profile([1e-12])["vah"]


def test_buckets_are_widened_until_they_fit():
    result = _profile(np.arange(100.0), bucket_size=0.01, max_buckets=10)
    assert result["wanted_bucket_size"] == 0.01 < result["bucket_size"]
    assert len(result["buckets"]) <= 10 and result["total_volume"] == 100
    assert len(_profile([1.0, 100.0], bucket_size=0.01, max_buckets=10)["buckets"]) == 2
    assert len(_profile(np.arange(100.0), bucket_count=500, max_buckets=20)["buckets"]) <= 20


def test_bucket_wider_than_all_prices_holds_them_all():
    (bucket,) = _profile([1.0, 2.0], point=0.01, bucket_size=1e300)["buckets"]
    assert (bucket["price_low"], bucket["price_high"], bucket["volume"]) == (0, 1e300, 2)


def test_bucket_that_no_price_can_show_is_refused():
    with pytest.raises(ValueError, match="too narrow"):
        _profile([1.0, 2.0], bucket_size=5e-324)


def _ticks(**columns):
    size = len(next(iter(columns.values())))
    empty = {name: np.zeros(size) for name in ("bid", "ask", "last", "mid", "volume", "volume_real")}
    return pd.DataFrame({**empty, "flags": np.full(size, 6), **columns})


def test_ticks_count_once_unless_they_report_trades():
    prices, volumes, kind = tick_observations(_ticks(mid=[1.0, 1.1], volume=[5, 5]), "mid", "auto")
    assert (prices.tolist(), volumes.tolist(), kind) == ([1.0, 1.1], [1, 1], "tick_count")
    traded = _ticks(last=[1.0, 1.1, 1.2], volume=[5, 5, 5], flags=[24, 6, 6])
    prices, volumes, kind = tick_observations(traded, "last", "auto")
    assert (prices.tolist(), volumes.tolist(), kind) == ([1.0], [5], "volume")
    assert tick_observations(traded, "last", "tick_count")[1].tolist() == [1, 1, 1]
    assert len(tick_observations(traded, "last", "volume_real")[0]) == 0


def test_ticks_without_the_price_are_left_out():
    ticks = _ticks(bid=[0.0, 1.0, 1.25, 1.5], ask=[1.0, 1.25, 1.25, 1.25], last=[0.0, 0.0, 0.0, 1.2])
    # Without a bid or with a crossed quote there is no middle. Without a spread there is one.
    assert usable_ticks(ticks, "mid")["mid"].tolist() == [1.125, 1.25]
    assert usable_ticks(ticks, "last")["last"].tolist() == [1.2]


@pytest.mark.parametrize(("wanted", "kind", "total"), [
    ("auto", "real_volume", 360), ("real_volume", "real_volume", 360), ("tick_volume", "tick_volume", 99),
])
def test_bars_spread_their_volume_over_three_prices(wanted, kind, total):
    bars = pd.DataFrame({
        "low": [100.0, 103.0], "close": [101.0, 104.0], "high": [102.0, 105.0], "tick_volume": [90, 9],
        "real_volume": [60, 300],
    })
    prices, volumes, counted = bar_observations(bars, wanted)
    assert prices.tolist() == [100, 101, 102, 103, 104, 105] and counted == kind
    assert volumes.sum() == pytest.approx(total) and volumes[0] == volumes[2]
    assert bar_observations(bars.assign(real_volume=0), "auto")[2] == "tick_volume"
    assert len(bar_observations(bars, "tick_count")[0]) == 0


def test_nearest_profile_level_within_the_tolerance():
    levels = profile_level_rows({"poc": 1.0855, "vah": 1.0900, "val": 1.0800})
    assert [row["level"] for row in levels] == ["POC", "VAH", "VAL"]
    (row,) = annotate_level_confluence([{"level_price": 1.0850}], levels, tolerance_points=6, price_point=0.0001)
    found = row["volume_profile_confluence"]
    assert (found["level"], found["distance_points"], found["within_tolerance"]) == ("POC", 5, True)


@pytest.mark.parametrize(("points", "level", "within"), [
    (0, 1.1, True), (0, 1.11, False), (1, 1.11, True), (1, 1.110001, False),
])
def test_tolerance_in_points_includes_its_limit(points, level, within):
    rows = annotate_level_confluence(
        [{"level_price": 1.1}], [{"price": level}], tolerance_points=points, price_point=0.01,
    )
    assert rows[0]["volume_profile_confluence"]["within_tolerance"] is within
