"""Touches of a level between two simulated closes."""

import math

import numpy as np
import pytest

from mtdata.forecast.barrier_bridge import joint_hits, level_hits, uses_joint

EVEN = (np.arange(1000)[:, None] + 0.5) / 1000


@pytest.mark.parametrize("above", [True, False])
def test_a_level_is_touched_as_often_as_a_brownian_path_would(above):
    side = 1 if above else -1
    # Both closes are half a volatility away from the level.
    hits = level_hits(np.zeros((1000, 2)), side * 0.005, np.array([0.01]), EVEN, above=above)
    assert hits.mean() == pytest.approx(math.exp(-2 * 0.5 * 0.5), abs=0.002)


@pytest.mark.parametrize("above", [True, False])
def test_a_close_beyond_the_level_is_always_a_touch(above):
    side = 1 if above else -1
    logs = side * np.array([[0.0, 0.06, 0.07, 0.01]])
    hits = level_hits(logs, side * 0.05, np.full(3, 0.001), np.ones((1, 3)), above=above)
    assert hits.tolist() == [[True, True, False]]


def test_each_bar_uses_its_own_volatility():
    hits = level_hits(np.zeros((1000, 3)), 0.005, np.array([0.001, 0.01]), np.tile(EVEN, 2), above=True)
    calm, busy = hits.mean(axis=0)
    assert calm == 0 and busy == pytest.approx(math.exp(-0.5), abs=0.002)


def test_joint_bridge_orders_opposite_crossing_before_an_outside_close():
    logs = np.tile([0, 0.35], (1000, 1))
    up, down = joint_hits(logs, 0.3, -0.3, np.ones(1), np.arange(1000)[:, None] / 1000)
    assert (up ^ down).all()
    assert 0.35 < down.mean() < 0.5


def test_the_joint_law_is_used_where_one_bar_can_reach_both_levels():
    assert uses_joint(100.2, 99.8, 0.002)
    assert not uses_joint(102, 98, 0.001)
