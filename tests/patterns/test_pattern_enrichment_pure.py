import numpy as np

from mtdata.patterns.enrichment import (
    _config_bool,
    _config_float,
    _config_int,
    _round_value,
)


def test_config_bool_reuses_canonical_spellings_and_defaults() -> None:
    assert _config_bool({"enabled": "on"}, "enabled", False) is True
    assert _config_bool({"enabled": "off"}, "enabled", True) is False
    assert _config_bool({"enabled": "invalid"}, "enabled", True) is True
    assert _config_bool({"enabled": None}, "enabled", False) is False


def test_numbers_of_a_config_replace_the_defaults() -> None:
    config = {"volume_profile_max_ticks": "4000", "volume_profile_tolerance_points": 1.35}

    assert _config_int(config, "volume_profile_max_ticks", 50_000) == 4000
    assert _config_float(config, "volume_profile_tolerance_points", 25.0) == 1.35
    assert _config_int({}, "volume_profile_max_ticks", 50_000) == 50_000


def test_rounding_keeps_types_and_leaves_texts_alone() -> None:
    """A wave label "1" or the year "2026" once became a number."""
    rounded = _round_value({"flag": True, "count": np.int64(3), "score": 0.123456789, "label": "1", "years": ["2026"]})

    assert rounded == {"flag": True, "count": 3, "score": 0.12345679, "label": "1", "years": ["2026"]}
    assert rounded["flag"] is True and type(rounded["count"]) is int and type(rounded["label"]) is str
