"""Fractal levels compared with a volume profile, which a caller has to ask for."""

import pytest

from mtdata.core import patterns_use_cases
from mtdata.core import volume_profile as vp
from mtdata.core.patterns import patterns_detect
from mtdata.core.patterns_requests import PatternsDetectRequest
from tests.levels._terminal import Terminal

LEVEL = {
    "name": "resistance", "status": "active", "end_date": "2026-12-22T10:00Z", "age_bars": 3, "level_price": 1.08505,
    "distance_bar_ranges": 0.4, "event_time": 0.0, "finished": False, "hidden": False,
}
BROKEN = {**LEVEL, "name": "support", "status": "broke down 9 bars ago", "level_price": 1.0800, "hidden": True}


@pytest.fixture
def ask(mt5_module, monkeypatch):
    """Fractal answer for these rows and this profile, or a function that computes one."""
    Terminal([1.085] * 600, step=60, spread=0.0001, point=0.0001, digits=4).plug_in(mt5_module, monkeypatch)
    monkeypatch.setattr("mtdata.core.patterns.ensure_mt5_connection_or_raise", lambda: None)

    def _ask(levels, profile, *, config=None, detail="full", **request):
        monkeypatch.setattr(patterns_use_cases, "fractal_rows", lambda *_: [dict(level) for level in levels])
        monkeypatch.setattr(
            patterns_use_cases, "compute_volume_profile_payload", profile if callable(profile) else lambda **_: profile
        )
        request = PatternsDetectRequest(**{
            "symbol": "BTCUSD", "timeframe": "M1", "mode": "fractal", "detail": detail,
            "config": {"volume_profile": True, **(config or {})}, **request,
        })
        return patterns_detect(request=request, __cli_raw=True)

    return _ask


def test_levels_are_compared_with_the_unrounded_real_profile(ask):
    """The middle of the quotes 1.0850 and 1.0851 is 1.08505. Rounded to the four digits of the symbol, it would be
    half a point away from a level at this price."""
    answer = ask([LEVEL], vp.compute_volume_profile_payload, config={"volume_profile_tolerance_points": 0.1})

    assert "buckets" not in answer["volume_profile"]
    assert answer["patterns"][0]["volume_profile_confluence"]["level"] == "POC"
    assert answer["n_volume_profile_compared"] == answer["n_volume_profile_confluences"] == 1


@pytest.mark.parametrize("tolerance, level", [(6, "POC"), (1, None)])
def test_short_rows_name_the_volume_level_next_to_them(ask, tolerance, level):
    profile = {"success": True, "price_point": 0.0001, "poc": 1.0855, "vah": 1.09, "val": 1.08}
    answer = ask([LEVEL], profile, config={"volume_profile_tolerance_points": tolerance}, detail="compact")
    row, = answer["patterns"]

    assert (row["level_price"], row["volume_profile_level"]) == (1.08505, level)
    assert "volume_profile_confluence" not in row
    assert answer["n_volume_profile_confluences"] == (level is not None)


def test_a_hidden_break_or_a_wide_bucket_does_not_count_as_confluence(ask):
    profile = {"success": True, "price_point": 0.01, "bucket_size": 1.0, "poc": 1.08}
    hidden = ask([BROKEN, {**LEVEL, "level_price": 0.5}], profile)
    shown = ask([BROKEN, {**LEVEL, "level_price": 0.5}], profile, include_completed=True)

    assert (hidden["n_volume_profile_compared"], hidden["n_volume_profile_confluences"]) == (1, 0)
    assert (shown["n_volume_profile_compared"], shown["n_volume_profile_confluences"]) == (2, 1)


def test_without_a_point_size_nothing_is_called_confluence(ask):
    answer = ask([LEVEL], {"success": True, "price_point": None, "bucket_size": 1.0, "poc": 1.0855})

    assert answer["n_volume_profile_compared"] == answer["n_volume_profile_confluences"] == 0
    assert answer["patterns"][0]["volume_profile_level"] is None
    assert "within_tolerance" not in answer["patterns"][0]["volume_profile_confluence"]


def test_a_profile_that_fails_leaves_the_levels(ask):
    answer = ask([LEVEL], {"success": False, "error": "The terminal has no ticks."})

    assert answer["n_patterns"] == 1 and answer["volume_profile"]["error"] == "The terminal has no ticks."
    assert "n_volume_profile_compared" not in answer


def test_the_profile_gets_the_settings_of_the_request(ask):
    asked = []
    settings = {
        "volume_profile": "yes", "volume_profile_source": "ticks", "volume_profile_max_tick_window_days": "3",
        "volume_profile_max_ticks": 4_000,
    }
    for config in ({}, settings):
        ask([LEVEL], lambda **given: asked.append(given) or {"success": False}, config=config, lookback=100)

    names = ("source", "max_tick_window_days", "max_ticks", "max_m1_bars")
    assert [tuple(given[name] for name in names) for given in asked] == [
        ("auto", 1, 50_000, 50_000), ("ticks", "3", 4_000, 50_000),
    ]
