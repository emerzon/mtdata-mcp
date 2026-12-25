import pytest

from mtdata.core.data.wait_events import market, ticks


@pytest.mark.parametrize("bad", [None, -1, float("inf"), True, "bad"])
def test_volume_spike_uses_one_complete_source_for_current_and_baseline(bad):
    rows = [{"volume_real": 1, "volume": 1, "flags": 24} for _ in range(6)]
    rows[-1].update(volume=10, volume_real=200)
    spec = dict(type="volume_spike", symbol="T", window={"kind": "ticks", "value": 2},
                baseline_window={"kind": "ticks", "value": 3}, threshold_mode="ratio_to_baseline",
                threshold_value=3, source="auto")
    rows[0]["volume_real"] = bad  # outside the requested baseline
    assert market._evaluate_volume_spike(spec, {"ticks": rows})["observed"]["volume_source"] == "volume_real"
    rows[1]["volume_real"] = bad
    result = market._evaluate_volume_spike(spec, {"ticks": rows})
    assert result["observed"]["volume_source"] == "volume"
    assert result["observed"]["ratio"] == 5.5
    spec["source"] = "volume_real"
    assert market._evaluate_volume_spike(spec, {"ticks": rows}) is None
    assert ticks._volume_metric_for_ticks(rows, source="volume_real") is None


def test_volume_bins_partition_boundary_ticks_and_ignore_partial_oldest_bin():
    spec = {"window": {"kind": "minutes", "value": 1},
            "baseline_window": {"kind": "minutes", "value": 2.5}}
    rows = [{"epoch": instant, "volume": value, "flags": 24}
            for instant, value in [(30, 500), (60, 500), (90, 1), (120, 2), (120, 4),
                                   (180, 8), (181, 16), (240, 32)]]
    assert ticks._volume_baseline_samples(spec, rows, source="volume") == [7, 8]
    assert ticks._current_volume_metric(spec, rows, source="volume") == 48
    assert ticks._volume_baseline_samples(spec, rows, source="tick_count") == [3, 1]
    assert ticks._current_volume_metric(spec, rows, source="tick_count") == 2





def test_drought_can_start_without_another_tick_but_needs_history_coverage():
    spec = dict(type="tick_count_drought", symbol="T", window={"kind": "minutes", "value": 1},
                baseline_window={"kind": "minutes", "value": 2}, threshold_mode="ratio_to_baseline",
                threshold_value=0.25)
    state = {"ticks": [{"epoch": t} for t in (90, 120, 150, 180)], "observed_epoch": 180}
    assert market._evaluate_tick_count_drought(spec, state) is None
    state["observed_epoch"] = 240
    match = market._evaluate_tick_count_drought(spec, state)
    assert match["observed"]["current_window_volume"] == 0
    assert match["observed"]["baseline_median_window_volume"] == 2
    state["history_start_epoch"] = 120
    assert market._evaluate_tick_count_drought(spec, state) is None


def test_sparse_tick_baselines_do_not_discard_measured_silence():
    spec = dict(type="tick_count_drought", symbol="T", window={"kind": "minutes", "value": 1},
                baseline_window={"kind": "minutes", "value": 3}, threshold_mode="ratio_to_baseline",
                threshold_value=0.5)
    state = {"ticks": [{"epoch": t} for t in (90, 120)], "observed_epoch": 300, "history_start_epoch": 0}
    assert market._evaluate_tick_count_drought(spec, state) is None


def test_price_comparisons_never_reach_beyond_the_requested_baseline():
    spec = {"window": {"kind": "ticks", "value": 2}, "baseline_window": {"kind": "ticks", "value": 4}}
    points = [(i, value) for i, value in enumerate([1, 1, 100, 100, 100, 100, 100, 105, 110])]
    assert ticks._price_change_baseline_samples(spec, points) == [0, 0, 0]
    spec = {"window": {"kind": "minutes", "value": 0.005},
            "baseline_window": {"kind": "minutes", "value": 0.012}}
    points = [(10.0, 100), (10.3, 110), (10.6, 121), (10.9, 125)]
    assert ticks._price_change_baseline_samples(spec, points) == pytest.approx([10, 10])
