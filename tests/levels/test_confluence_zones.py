"""How levels of different kinds are joined to zones."""

import numpy as np
import pytest

from mtdata.utils.level_confluence import (
    choose_zones,
    collect_levels,
    find_zones,
    zone_tolerance,
)


def _levels(pivots=(), turns=(), fibonacci=(), profile=None, price=100.0):
    """``pivots`` maps methods to their levels, the others hold prices."""
    return collect_levels(
        pivot_methods=[{"method": method, "levels": levels} for method, levels in dict(pivots).items()],
        turning_points=[{"type": "support", "value": value, "touches": 3} for value in turns],
        fibonacci={"levels": [{"label": "50%", "kind": "retracement", "value": value} for value in fibonacci]},
        volume_profile=profile,
        price=price,
    )


def _zones(levels, tolerance=0.5, price=100.0, min_source_families=2, **filters):
    zones = find_zones(levels, price=price, tolerance=tolerance, min_source_families=min_source_families)
    return choose_zones(zones, max_levels=1_000, **filters)[0]


def test_zone_needs_levels_of_two_kinds():
    levels = _levels({"classic": {"S1": 98.0, "R1": 103.0, "R2": 103.1}}, turns=[98.2, 95.0], fibonacci=[97.9])
    (zone,) = _zones(levels)
    assert zone["source_families"] == ["pivot_formula", "swing_fibonacci", "touch_derived"]
    assert (zone["price"], zone["role"], zone["record_count"]) == (98.0, "below", 3)
    assert (zone["range"]["low"], zone["range"]["high"]) == (97.9, 98.2)
    assert zone["range"]["width"] == pytest.approx(0.3)
    assert [source["label"] for source in zone["sources"]] == ["Fibonacci 50% retracement", "Classic S1", "Support"]
    assert len(_zones(levels, min_source_families=1)) == 3


def test_nearest_zones_come_first_however_many_levels_agree():
    pivots = {"classic": {"R1": 101.0, "S1": 97.0}, "woodie": {"S1": 97.1}}
    levels = _levels(pivots, turns=[101.1, 97.0], fibonacci=[97.05])
    near, far = _zones(levels)
    assert (near["price"], far["price"]) == (pytest.approx(101.05), pytest.approx(97.025))
    assert (near["distance_pct"], far["distance_pct"]) == (1.05, -2.975)
    assert not {key for zone in (near, far) for key in zone if "score" in key or "rank" in key}


def test_zone_around_the_price_is_inside():
    levels = _levels({"classic": {"PP": 99.9}}, turns=[100.2])
    (zone,) = _zones(levels)
    assert zone["role"] == "inside"
    assert _zones(levels, side="above") == _zones(levels, side="support") == []


@pytest.mark.parametrize(("side", "prices"), [
    ("both", [99.0, 101.5]), ("above", [101.5]), ("resistance", [101.5]), ("below", [99.0]), ("support", [99.0]),
])
def test_side_keeps_the_zones_of_one_side(side, prices):
    levels = _levels({"classic": {"R1": 101.5, "S1": 99.0}}, turns=[101.5, 99.0])
    assert [zone["price"] for zone in _zones(levels, side=side)] == prices


def test_close_neighbours_stay_together_and_no_zone_is_too_wide():
    levels = _levels({"classic": {"R1": 100.0, "R2": 100.14, "R3": 100.16}})
    zones = _zones(levels, tolerance=0.15, price=90.0, min_source_families=1)
    assert [zone["record_count"] for zone in zones] == [1, 2]
    prices = 100 + np.random.default_rng(3).normal(0, 1, 200)
    for zone in _zones(_levels(turns=prices), tolerance=0.3, min_source_families=1):
        assert zone["range"]["width"] <= 0.3 + 1e-9


def test_distance_limit_leaves_out_whole_zones():
    """The limit used to cut single levels, which changed the zones at its edge."""
    levels = _levels({"classic": {"R1": 101.9}}, turns=[102.2])
    (zone,) = _zones(levels)
    assert _zones(levels, max_distance_pct=2.05) == [zone]
    assert _zones(levels, max_distance_pct=2.0) == []
    exact = _levels({"classic": {"PP": 100.01}}, turns=[100.01])
    assert _zones(exact, max_distance_pct=0.01)


def test_same_formula_price_counts_once():
    """Several pivot methods share their middle level."""
    levels = _levels({"classic": {"PP": 101.0}, "fibonacci": {"PP": 101.0, "R1": 101.2}})
    assert [level["label"] for level in levels] == ["Classic PP", "Fibonacci R1"]


def test_last_close_is_no_pivot_of_itself():
    pivots = {"camarilla": {"PP": 100.0, "R1": 100.5}}
    assert [level["label"] for level in _levels(pivots, price=100.0)] == ["Camarilla R1"]
    assert len(_levels(pivots, price=100.2)) == 2


def test_volume_profile_is_a_kind_of_its_own():
    profile = {"poc": 100.4, "vah": 102.0, "val": 97.0}
    (zone,) = _zones(_levels({"classic": {"PP": 100.5}}, profile=profile))
    assert zone["source_families"] == ["pivot_formula", "volume_profile"]
    assert zone["sources"][0] == {"family": "volume_profile", "label": "Volume profile POC", "price": 100.4}


@pytest.mark.parametrize(("percent", "points", "point", "width", "basis"), [
    (0.15, None, 0.01, 0.15, "0.15% of the price"), (None, None, None, 0.15, "0.15% of the price"),
    (0, None, 0.01, 0, "equal prices only"), (0.15, 25, 0.01, 0.25, "25 points"), (0.15, 0, None, 0, "0 points"),
])
def test_tolerance_names_its_basis(percent, points, point, width, basis):
    tolerance = zone_tolerance(100.0, percent, points, point)
    assert tolerance == {"price": pytest.approx(width), "basis": basis}


def test_ten_points_join_prices_that_are_ten_points_apart():
    levels = _levels({"classic": {"R1": 1.10010}}, turns=[1.10000], price=1.09)
    width = zone_tolerance(1.09, None, 10, 0.00001)["price"]
    assert len(_zones(levels, tolerance=width, price=1.09)) == 1
    assert _zones(levels, tolerance=width * 0.99, price=1.09) == []


INSIDE, ABOVE = {"role": "inside", "distance_pct": 0.1}, {"role": "above", "distance_pct": 1}
BELOW = {"role": "below", "distance_pct": -3}


@pytest.mark.parametrize(("zones", "filters", "count", "note"), [
    ([], {}, 0, "No levels of enough kinds lie together. A wider tolerance or min_source_families=1 shows more."),
    ([ABOVE, BELOW], {}, 2, None),
    ([ABOVE], {}, 1, "No zone below the price."),
    ([ABOVE], {"side": "resistance"}, 1, None),
    ([ABOVE], {"side": "below"}, 0, "No zone below the price."),
    ([INSIDE], {}, 1, "No zone above or below the price."),
    ([ABOVE, BELOW], {"max_levels": 1}, 1, "A larger max_levels also shows zones below the price."),
    (
        [ABOVE, BELOW], {"max_distance_pct": 2}, 1,
        "The nearest zone below the price is 3% away, beyond max_distance_pct=2.",
    ),
])
def test_note_explains_an_empty_side(zones, filters, count, note):
    """Zones that a filter had hidden used to be denied: "No zone below the price"."""
    assert choose_zones(zones, **{"max_levels": 9, **filters}) == (zones[:count], note)
