"""Fractal levels compared with a volume profile, which a caller has to ask for."""

from dataclasses import replace
from unittest.mock import Mock

import pytest

from mtdata.core import volume_profile as vp
from mtdata.core.patterns import _patterns_detect_deps
from mtdata.core.patterns_requests import PatternsDetectRequest
from mtdata.core.patterns_use_cases import run_patterns_detect
from tests.levels._terminal import Terminal
from tests.patterns._bars import bars_through

SUPPORT = {"name": "support", "status": "active", "level_price": 1.08505}
BROKEN = {"name": "resistance", "status": "broken", "level_price": 1.0800}


def ask(levels, profile, *, config=None, detail="full", **request):
    """Fractal answer for these rows and this profile, or a function that computes one."""
    bars = bars_through([(0, 1.08), (149, 1.09)])
    bars.attrs["warmup_bars"] = 0
    deps = replace(
        _patterns_detect_deps(),
        load_bars=lambda *_, **__: (bars, None),
        format_fractal_patterns=lambda *_: [dict(level) for level in levels],
        compute_volume_profile_payload=profile if callable(profile) else lambda **_: profile,
    )
    return run_patterns_detect(
        PatternsDetectRequest(**{
            "symbol": "EURUSD", "timeframe": "H1", "mode": "fractal", "detail": detail,
            "config": {"volume_profile": True, **(config or {})}, **request,
        }),
        deps,
    )


def test_levels_are_compared_with_the_unrounded_real_profile(mt5_module, monkeypatch):
    """The middle of the quotes 1.0850 and 1.0851 is 1.08505. Rounded to the four digits of the symbol, it would be
    half a point away from a level at this price."""
    Terminal([1.085] * 600, step=60, spread=0.0001, point=0.0001, digits=4).plug_in(mt5_module, monkeypatch)
    answer = ask(
        [SUPPORT], vp.compute_volume_profile_payload, symbol="BTCUSD", config={"volume_profile_tolerance_points": 0.1},
    )

    assert "buckets" not in answer["volume_profile"]
    assert answer["patterns"][0]["volume_profile_confluence"]["level"] == "POC"
    assert answer["n_volume_profile_compared"] == answer["n_volume_profile_confluences"] == 1


@pytest.mark.parametrize("tolerance, level", [(6, "POC"), (1, None)])
def test_short_rows_name_the_volume_level_next_to_them(tolerance, level):
    profile = {"success": True, "price_point": 0.0001, "poc": 1.0855, "vah": 1.09, "val": 1.08}
    answer = ask([SUPPORT], profile, config={"volume_profile_tolerance_points": tolerance}, detail="compact")

    assert answer["top_patterns"] == [{**SUPPORT, "volume_profile_level": level}]
    assert answer["n_volume_profile_confluences"] == (level is not None)


def test_a_hidden_break_or_a_wide_bucket_does_not_count_as_confluence():
    profile = {"success": True, "price_point": 0.01, "bucket_size": 1.0, "poc": 1.08}
    hidden = ask([BROKEN, {**SUPPORT, "level_price": 0.5}], profile)
    shown = ask([BROKEN, {**SUPPORT, "level_price": 0.5}], profile, include_completed=True)

    assert (hidden["n_volume_profile_compared"], hidden["n_volume_profile_confluences"]) == (1, 0)
    assert (shown["n_volume_profile_compared"], shown["n_volume_profile_confluences"]) == (2, 1)


def test_without_a_point_size_nothing_is_called_confluence():
    answer = ask([SUPPORT], {"success": True, "price_point": None, "bucket_size": 1.0, "poc": 1.0855})

    assert answer["n_volume_profile_compared"] == 0 and "n_volume_profile_confluences" not in answer
    assert "within_tolerance" not in answer["patterns"][0]["volume_profile_confluence"]


def test_profile_settings_use_safe_shared_coercion():
    profile = Mock(return_value={"success": False})
    ask([SUPPORT], profile, config={
        "volume_profile": "yes",
        "volume_profile_max_tick_window_days": -4,
        "volume_profile_max_ticks": "invalid",
        "volume_profile_tolerance_points": "nan",
    })

    assert profile.call_args.kwargs["max_tick_window_days"] == 0
    assert profile.call_args.kwargs["max_ticks"] == 50_000
    profile = Mock(return_value={"success": False})
    ask([SUPPORT], profile)
    assert profile.call_args.kwargs["max_tick_window_days"] == 1
