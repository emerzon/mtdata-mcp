"""How much price usually moves at each hour, and on weekends."""

import numpy as np
import pytest

from mtdata.utils.time_of_day import bar_slots, hour_slots, slot_profile, slots_ahead

HOUR = 3600
MONDAY = 1_700_438_400  # 2023-11-20, midnight UTC


def _hours(days, start=MONDAY):
    return start + HOUR * np.arange(24 * days, dtype=float)


def _forex_hours(weeks):
    """Sunday 22:00 to Friday 22:00."""
    times = _hours(7 * weeks)
    since_monday = (times - MONDAY) // HOUR % 168
    return times[(since_monday < 118) | (since_monday >= 166)]


def test_a_market_that_rests_on_saturday_has_no_weekend():
    times = _forex_hours(3)
    assert hour_slots(times, HOUR).tolist() == ((times // HOUR) % 24).astype(int).tolist()
    # The first bar after the weekend still has a slot of its own.
    slots = bar_slots(times[:-1], times[1:], HOUR)
    assert (slots >= 24).sum() == 3 and slots.max() < 48


@pytest.mark.parametrize("coming_day", ["Saturday", "Monday"])
def test_a_market_that_never_closes_expects_a_calm_weekend(coming_day):
    """Forecasts on a Friday evening once expected the weekend to move like the week."""
    times = _hours(5 * 7 + (5 if coming_day == "Saturday" else 0))
    weekend = ((times - MONDAY) // (24 * HOUR)) % 7 >= 5
    busy = (times // HOUR) % 24 >= 12
    sizes = np.where(weekend, 0.5, 1.0) * np.where(busy, 2.0, 1.0)
    slots = hour_slots(times, HOUR)
    expected = slot_profile(sizes, slots)[slots_ahead(slots, times, 24)] * sizes.mean()
    calm = 0.5 if coming_day == "Saturday" else 1.0
    np.testing.assert_allclose(expected[:12], calm, rtol=0.12)
    np.testing.assert_allclose(expected[12:], 2 * calm, rtol=0.12)


def test_the_average_bar_has_the_average_size():
    times = _hours(28)
    sizes = np.abs(np.random.default_rng(1).normal(size=len(times)))
    slots = hour_slots(times, HOUR)
    assert slot_profile(sizes, slots)[slots].mean() == pytest.approx(1, abs=0.02)


def test_prices_that_never_moved_have_no_profile():
    slots = hour_slots(_hours(14), HOUR)
    assert (slot_profile(np.zeros(len(slots)), slots)[slots] == 1).all()
