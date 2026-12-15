import pandas as pd
import pytest

from mtdata.utils import support_resistance as sr


def _scan(monkeypatch, values, *, current=100.0, **kwargs):
    frame = pd.DataFrame({"low": [80] * 5, "high": [120] * 5, "close": [current] * 5})
    clusters = [
        dict(value=value, touches=3, score=score, retest_score=score, bounce_score=0, adx_score=0)
        for value, score in values
    ]
    monkeypatch.setattr(sr, "_cluster_tests", lambda *a, **kw: clusters)
    monkeypatch.setattr(sr, "_apply_episode_metrics", lambda *a, **kw: None)
    monkeypatch.setattr(sr, "_analyze_cluster_state", lambda *a, **kw: None)
    return sr.compute_support_resistance_levels(frame, timeframe="H1", **kwargs)


@pytest.mark.parametrize("merged", [False, True])
def test_level_selection_uses_unrounded_strength(monkeypatch, merged):
    scan = _scan(monkeypatch, [(96, 1.00002), (98, 1.00001)], max_levels=2 if merged else 1)
    if merged:
        scan = sr.merge_support_resistance_results([scan], max_levels=1)
    support, = scan["supports"]
    assert support["value"] == 96
    assert support["strength_rank"] == 1


def test_proximity_order_does_not_break_display_score_ties(monkeypatch):
    scan = _scan(monkeypatch, [(96, 1.00002), (98, 1.00001)])
    close, far = sr.standard_support_resistance_payload(scan)["supports"]
    assert close["score"] == far["score"]
    assert close["proximity_rank"] == far["strength_rank"] == 1
    assert close["strength_rank"] == far["proximity_rank"] == 2
    assert close["strength_score_normalized"] == 0


@pytest.mark.parametrize("merged", [False, True])
def test_max_distance_uses_unrounded_gap_and_includes_exact_boundary(monkeypatch, merged):
    scan = _scan(monkeypatch, [(101.0000001, 3), (99, 2)], max_distance_pct=None if merged else 1)
    if merged:
        scan = sr.merge_support_resistance_results([scan], max_distance_pct=1)
    assert scan["resistances"] == []
    assert scan["coverage_gaps"]["resistance"]["beyond_max_distance_filter"]
    assert scan["supports"][0]["value"] == 99


def test_merge_and_proximity_keep_prices_that_share_display_precision_distinct(monkeypatch):
    scan = _scan(monkeypatch, [(98.0000001, 3), (98.0000002, 1)], tolerance_fraction=0)
    merged = sr.merge_support_resistance_results([scan], tolerance_fraction=0)
    close, far = sr.standard_support_resistance_payload(merged)["supports"]
    assert close["value"] == far["value"] == 98
    assert close["proximity_rank"] == far["strength_rank"] == 1
    assert close["strength_rank"] == far["proximity_rank"] == 2


def test_full_diagnostics_retain_each_level_despite_identical_display_labels(monkeypatch):
    scan = _scan(monkeypatch, [(98.0000001, 3), (98.0000002, 1)], tolerance_fraction=0)
    details = sr.full_support_resistance_payload(scan)["diagnostics"]["supports"]
    assert {entry["value"] for entry in details.values()} == {98.0000001, 98.0000002}


def test_missing_terminal_close_does_not_advance_the_reference_price_clock():
    frame = pd.DataFrame({
        "time": pd.date_range("2024-01-01", periods=5, freq="h", tz="UTC"),
        "low": [90] * 5, "high": [110] * 5, "close": [99, 100, 101, None, None],
    })
    scan = sr.compute_support_resistance_levels(frame, timeframe="H1")
    for result in (scan, sr.merge_support_resistance_results([scan])):
        assert result["current_price"] == 101
        assert pd.Timestamp(result["current_price_as_of"]) == pd.Timestamp("2024-01-01T03:00Z")
        assert pd.Timestamp(result["structure_as_of"]) == pd.Timestamp("2024-01-01T05:00Z")
