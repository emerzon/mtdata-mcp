from mtdata.utils.level_confluence import build_level_confluence_payload


def _rank(*prices_and_scores, **options):
    levels = [
        {"value": price, "score": score, "touches": 3}
        for price, score in prices_and_scores
    ]
    return build_level_confluence_payload(
        symbol="TEST", pivot_timeframe="D1", sr_timeframe="H1",
        pivot_methods=[], support_resistance_payload={"levels": levels},
        reference_price=100, min_source_families=1, tolerance_pct=0,
        max_levels=1, **options,
    )


def test_display_score_tie_does_not_hide_the_stronger_cluster():
    result = _rank((99, 4), (102, 4.001))
    assert result["levels"][0]["price"] == 102
    assert result["levels"][0]["score"] == _rank((99, 4))["levels"][0]["score"]


def test_exact_score_tie_uses_unrounded_distance():
    result = _rank((98.99999, 4), (101, 4))
    assert result["levels"][0]["price"] == 101
    assert result["levels"][0]["distance_pct"] == 1


def test_coverage_distinguishes_capped_results_from_missing_levels():
    levels = [(99, 4), (101, 3)]
    result = _rank(*levels)
    assert result["level_coverage"]["above"] == 0
    assert "max_levels" in result["coverage_note"]
    assert "coverage_note" not in _rank(*levels, side="support")
    assert "No confluence levels above" in _rank(levels[0])["coverage_note"]


def test_decimal_point_and_distance_boundaries_are_inclusive():
    def scan(value):
        return build_level_confluence_payload(
            symbol="TEST", pivot_timeframe="D1", sr_timeframe="H1",
            pivot_methods=[{"method": "classic", "levels": {"PP": 100}}],
            support_resistance_payload={"levels": [{"value": value}]},
            reference_price=100, max_distance_pct=0.01,
            tolerance_points=1, price_increment=0.01,
        )

    assert scan(100.01)["levels"][0]["range"]["width"] == 0.01
    assert scan(100.010001)["levels"] == []


def test_subcent_prices_keep_distinct_candidates_distances_and_tightness():
    result = build_level_confluence_payload(
        symbol="TEST", pivot_timeframe="D1", sr_timeframe="H1", reference_price=1e-13,
        pivot_methods=[{"method": "classic", "levels": {"PP": 1e-13, "R1": 1.01e-13, "R2": 2e-13}}],
        support_resistance_payload={"levels": [{"value": 1e-13}, {"value": 1.01e-13}]},
        tolerance_pct=1, max_distance_pct=1, detail="full",
    )
    assert result["reference_price"] == 1e-13
    assert [row["price"] for row in result["candidates"]] == [1e-13, 1e-13, 1.01e-13, 1.01e-13]
    cluster = result["levels"][0]
    assert cluster["range"] == {"low": 1e-13, "high": 1.01e-13, "width": 1e-15}
    assert cluster["score_components"]["independent_pivot_prices"] == 2
    assert cluster["score_components"]["tightness_bonus"] == 0
    assert cluster["centroid_distance_pct"] == 0.5


def test_equal_extreme_observations_have_a_finite_centroid_at_the_reference():
    result = build_level_confluence_payload(
        symbol="TEST", pivot_timeframe="D1", sr_timeframe="H1", reference_price=1e308,
        pivot_methods=[{"method": "classic", "levels": {"PP": 1e308}}],
        support_resistance_payload={"levels": [{"value": 1e308}]},
    )
    assert result["levels"][0]["price"] == 1e308
    assert result["levels"][0]["centroid_role"] == "at"
