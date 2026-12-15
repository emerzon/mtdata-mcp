import json
from typing import get_args

from mtdata.utils.volume_profile import (
    VolumeProfileConfig,
    VolumeProfilePriceSourceLiteral,
    VolumeProfileVolumeSourceLiteral,
    _bucket_prices,
    annotate_level_confluence,
    compute_volume_profile,
)


def test_volume_profile_source_literals_define_validation_options() -> None:
    assert set(get_args(VolumeProfilePriceSourceLiteral)) == {
        "mid",
        "last",
        "bid",
        "ask",
    }
    assert set(get_args(VolumeProfileVolumeSourceLiteral)) == {
        "auto",
        "real_volume",
        "tick_volume",
        "volume_real",
        "volume",
        "tick_count",
    }


def test_bucket_edges_use_same_decimal_grid_as_bucket_index() -> None:
    buckets = _bucket_prices([0.11, 0.21], [1.0, 1.0], 0.01)

    assert buckets[10]["low"] == 0.21
    assert buckets[10]["high"] == 0.22


def test_bucket_membership_never_moves_an_observation_up_across_an_edge():
    result = compute_volume_profile(
        [{"last": 10}, {"last": 10.9999999999}, {"last": 11}],
        VolumeProfileConfig(price_source="last", bucket_size=1),
    )
    assert [bucket["tick_count"] for bucket in result["buckets"]] == [2, 1]


def test_point_multiple_is_rounded_up_on_the_decimal_grid():
    result = compute_volume_profile(
        [{"last": 1.0}, {"last": 1.3}],
        VolumeProfileConfig(price_source="last", price_point=0.01, bucket_count=10),
    )
    assert result["bucket_size"] == 0.03


def test_smallest_width_is_capped_before_building_the_grid():
    for options in ({"bucket_size": 5e-324}, {"price_point": 5e-324}):
        result = compute_volume_profile(
            [{"last": 1}, {"last": 2}],
            VolumeProfileConfig(price_source="last", max_buckets=12, **options),
        )
        assert result["diagnostics"]["bucket_count"] <= 12
        assert sum(bucket["tick_count"] for bucket in result["buckets"]) == 2
        json.dumps(result, allow_nan=False)


def test_unrepresentable_edges_do_not_escape_as_infinite_or_zero_width_buckets():
    for price, width in ((1e308, 1e308), (1, 1e-50)):
        result = compute_volume_profile([{"mid": price}], VolumeProfileConfig(bucket_size=width))
        assert result["code"] == "volume_profile_invalid_bucket_size"


def test_flat_microprice_has_a_local_default_bucket_width():
    result = compute_volume_profile([{"mid": 1e-12}])
    assert result["val"]["price"] <= 1e-12 < result["vah"]["price"]
    assert result["bucket_size"] < 1e-15


def test_compute_volume_profile_uses_mid_and_tick_count_fallback():
    rows = [
        {"bid": 1.09995, "ask": 1.10005, "real_volume": 0, "tick_volume": 0},
        {"bid": 1.10005, "ask": 1.10015, "real_volume": 0, "tick_volume": 0},
        {"bid": 1.10005, "ask": 1.10015, "real_volume": 0, "tick_volume": 0},
        {"bid": 1.10095, "ask": 1.10105, "real_volume": 0, "tick_volume": 0},
    ]

    result = compute_volume_profile(
        rows,
        VolumeProfileConfig(
            price_source="mid",
            bucket_size=0.0001,
            value_area_fraction=0.70,
            price_digits=5,
        ),
    )

    assert result["success"] is True
    assert result["volume_kind"] == "tick_count"
    assert result["poc"]["price"] == 1.10015
    assert result["poc"]["volume"] == 2.0
    assert (
        result["poc"]["volume_share"]
        == result["poc"]["volume"] / result["total_volume"]
    )
    assert (
        result["vah"]["volume_share"]
        == result["vah"]["volume"] / result["total_volume"]
    )
    assert (
        result["val"]["volume_share"]
        == result["val"]["volume"] / result["total_volume"]
    )
    assert result["val"]["price"] <= result["poc"]["price"] <= result["vah"]["price"]


def test_compute_volume_profile_expands_value_area_ties_deterministically():
    rows = [
        {"last": 10.0, "real_volume": 1},
        {"last": 11.0, "real_volume": 4},
        {"last": 12.0, "real_volume": 10},
        {"last": 13.0, "real_volume": 4},
        {"last": 14.0, "real_volume": 1},
    ]

    result = compute_volume_profile(
        rows,
        VolumeProfileConfig(
            price_source="last",
            bucket_size=1.0,
            value_area_fraction=0.70,
            price_digits=0,
            reference_price=12.0,
        ),
    )

    assert result["volume_kind"] == "real_volume"
    assert result["poc"]["price"] == 12.0
    assert result["value_area"]["bucket_indexes"] == [1, 2, 3]
    assert result["value_area"]["volume"] == 18.0
    assert result["value_area"]["volume_share"] == 0.9
    level_shares = {row["level"]: row["volume_share"] for row in result["levels"]}
    assert level_shares == {"POC": 0.5, "VAH": 0.2, "VAL": 0.2}


def test_poc_tie_break_uses_the_unrounded_bucket_center():
    profile = compute_volume_profile(
        [{"last": 101}, {"last": 102}],
        VolumeProfileConfig(
            price_source="last", bucket_size=1, price_digits=0,
            reference_price=102.4, value_area_fraction=0.5,
        ),
    )
    assert profile["poc"]["bucket_index"] == 1
    assert profile["value_area"]["bucket_indexes"] == [1]
    assert profile["val"]["price"] == 102
    assert profile["vah"]["price"] == 103


def test_poc_ties_use_decimal_weights_and_a_finite_weighted_price():
    for weights in [(0.1, 0.2, 0.3), (1e307, 2e307, 3e307)]:
        result = compute_volume_profile(
            [{"last": p, "real_volume": w} for p, w in zip((10.95, 10.95, 11.95), weights)],
            VolumeProfileConfig(price_source="last", bucket_size=1, value_area_fraction=0.5),
        )
        assert result["poc"]["price"] == 11.5
        assert result["poc"]["volume_share"] == 0.5
        assert result["value_area"]["bucket_indexes"] == [1]
        json.dumps(result, allow_nan=False)


def test_full_value_area_includes_small_positive_buckets_below_total_precision():
    result = compute_volume_profile(
        [{"last": 10, "real_volume": 1e300}, {"last": 12, "real_volume": 1e-300}],
        VolumeProfileConfig(price_source="last", bucket_size=1, value_area_fraction=1),
    )
    assert result["value_area"]["populated_bucket_indexes"] == [0, 2]
    assert result["vah"]["volume"] == 1e-300
    assert result["value_area"]["volume_share"] == 1.0


def test_volume_overflow_is_not_published_as_a_zero_share_profile():
    result = compute_volume_profile(
        [{"last": 10, "real_volume": 1e308}, {"last": 11, "real_volume": 1e308}],
        VolumeProfileConfig(price_source="last", bucket_size=1),
    )
    assert result["code"] == "volume_profile_overflow"
    assert "poc" not in result
    json.dumps(result, allow_nan=False)


def test_compute_volume_profile_expands_across_empty_price_buckets():
    rows = [
        {"last": 10.0, "real_volume": 10},
        {"last": 12.0, "real_volume": 5},
    ]

    result = compute_volume_profile(
        rows,
        VolumeProfileConfig(
            price_source="last",
            bucket_size=1.0,
            value_area_fraction=0.90,
            price_digits=0,
            reference_price=10.0,
        ),
    )

    assert result["value_area"]["bucket_indexes"] == [0, 1, 2]
    assert result["value_area"]["populated_bucket_indexes"] == [0, 2]
    assert result["value_area"]["volume_share"] == 1.0
    assert result["val"]["price"] == 10.0
    assert result["vah"]["price"] == 13.0


def test_compute_volume_profile_drops_missing_last_prices():
    rows = [
        {"bid": 1.0, "ask": 1.2, "last": 0, "tick_volume": 10},
        {"bid": 1.1, "ask": 1.3, "last": None, "tick_volume": 10},
    ]

    result = compute_volume_profile(
        rows,
        VolumeProfileConfig(price_source="last", bucket_size=0.1),
    )

    assert result["code"] == "volume_profile_no_valid_prices"
    assert result["diagnostics"]["dropped_price_rows"] == 2


def test_compute_volume_profile_rejects_invalid_bucket_size():
    result = compute_volume_profile(
        [{"last": 1.0, "tick_volume": 1}],
        VolumeProfileConfig(price_source="last", bucket_size=0),
    )

    assert result["code"] == "volume_profile_invalid_config"
    assert "bucket_size" in result["error"]


def test_compute_volume_profile_rejects_conflicting_bucket_controls():
    result = compute_volume_profile(
        [{"last": 1.0, "tick_volume": 1}],
        VolumeProfileConfig(
            price_source="last",
            bucket_size=0.1,
            bucket_points=10,
            bucket_count=20,
        ),
    )

    assert result["code"] == "volume_profile_invalid_config"
    assert "mutually exclusive" in result["error"]


def test_compute_volume_profile_respects_explicit_volume_source():
    rows = [
        {"last": 1.0, "real_volume": 0, "tick_volume": 5},
        {"last": 2.0, "real_volume": 0, "tick_volume": 5},
    ]

    result = compute_volume_profile(
        rows,
        VolumeProfileConfig(price_source="last", volume_source="real_volume"),
    )

    assert result["code"] == "volume_profile_no_positive_volume"
    assert result["diagnostics"]["dropped_volume_rows"] == 2


def test_compute_volume_profile_counts_snapshot_volume_only_on_trade_events():
    rows = [
        {"last": 1.0, "volume": 5.0, "volume_real": 0.0, "flags": 24},
        {"last": 1.1, "volume": 5.0, "volume_real": 0.0, "flags": 6},
        {"last": 1.2, "volume": 5.0, "volume_real": 0.0, "flags": 6},
    ]

    result = compute_volume_profile(
        rows,
        VolumeProfileConfig(price_source="last", volume_source="auto"),
    )

    assert result["success"] is True
    assert result["value_area_pct"] == 70.0
    assert result["volume_kind"] == "volume"
    assert result["total_volume"] == 5.0


def test_zero_weight_quotes_cannot_widen_or_shift_the_traded_profile():
    trades = [{"last": price, "flags": 24, "volume": 3} for price in [100, 101, 102]]
    quotes = [{"last": price, "flags": 6, "volume": 3} for price in [1, 3000]]
    cfg = VolumeProfileConfig(price_source="last", bucket_count=10)
    expected = compute_volume_profile(trades, cfg)
    result = compute_volume_profile(trades + quotes, cfg)
    assert result["diagnostics"]["valid_price_rows"] == 5
    assert result["diagnostics"]["dropped_volume_rows"] == 2
    assert result["bucket_size"] == expected["bucket_size"]
    assert result["buckets"] == expected["buckets"]
    assert result["levels"] == expected["levels"]


def test_compute_volume_profile_caps_tiny_explicit_buckets():
    rows = [{"last": float(price), "tick_volume": 1} for price in range(100)]

    result = compute_volume_profile(
        rows,
        VolumeProfileConfig(
            price_source="last",
            bucket_size=0.01,
            max_buckets=10,
        ),
    )

    assert result["success"] is True
    assert result["diagnostics"]["bucket_count"] <= 10
    assert result["diagnostics"]["max_buckets_reached"] is True
    assert result["requested_bucket_size"] == 0.01
    assert result["effective_bucket_size"] == result["bucket_size"]
    assert result["effective_bucket_size"] > result["requested_bucket_size"]
    assert any("requested_bucket_size" in warning for warning in result["warnings"])


def test_compute_volume_profile_caps_sparse_price_grid():
    result = compute_volume_profile(
        [
            {"last": 1.0, "tick_volume": 1},
            {"last": 100.0, "tick_volume": 1},
        ],
        VolumeProfileConfig(
            price_source="last",
            bucket_size=0.01,
            max_buckets=10,
        ),
    )

    assert result["success"] is True
    assert result["diagnostics"]["populated_bucket_count"] == 2
    assert result["diagnostics"]["bucket_count"] <= 10
    assert result["diagnostics"]["max_buckets_reached"] is True
    assert len(result["value_area"]["bucket_indexes"]) <= 10


def test_compute_volume_profile_discloses_explicit_bucket_count_cap():
    rows = [{"last": float(price), "tick_volume": 1} for price in range(100)]

    result = compute_volume_profile(
        rows,
        VolumeProfileConfig(
            price_source="last",
            bucket_count=500,
            max_buckets=20,
        ),
    )

    assert result["success"] is True
    assert result["diagnostics"]["bucket_count_requested"] == 500
    assert result["diagnostics"]["max_buckets_reached"] is True
    assert "was capped" in result["warning"]


def test_compute_volume_profile_defaults_to_one_hundred_buckets_when_possible():
    rows = [{"last": float(price), "tick_volume": 1} for price in range(100)]

    result = compute_volume_profile(
        rows,
        VolumeProfileConfig(price_source="last", max_buckets=120),
    )

    assert result["success"] is True
    assert result["bucket_size"] < 1.0
    assert result["diagnostics"]["bucket_count"] > 80


def test_profile_comparisons_include_exact_zero_and_decimal_tolerance_boundaries():
    for points, level, matches in [(0, 1.1, True), (0, 1.11, False), (1, 1.11, True), (1, 1.110001, False)]:
        rows = annotate_level_confluence(
            [{"level_price": 1.1}], [{"price": level}], tolerance_points=points, price_point=0.01,
        )
        assert rows[0]["volume_profile_confluence"]["within_tolerance"] is matches


def test_annotate_level_confluence_uses_symbol_points_tolerance():
    rows = [{"level_price": 1.0850}]
    levels = [{"level": "POC", "type": "volume_poc", "price": 1.0855}]

    enriched = annotate_level_confluence(
        rows,
        levels,
        tolerance_points=6,
        price_point=0.0001,
    )

    confluence = enriched[0]["volume_profile_confluence"]
    assert confluence["level"] == "POC"
    assert confluence["distance_points"] == 5
    assert confluence["within_tolerance"] is True
