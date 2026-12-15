from mtdata.forecast.barrier_robustness import boundary_check


def test_boundary_corner_probes_only_outward_and_skips_fixed_axes():
    flags, probes = boundary_check({"tp": 2, "sl": 1}, [(1, 1), (2, 1), (2, 2)], 0.25)
    assert flags["tp_at_upper_bound"] and flags["sl_at_lower_bound"]
    assert probes == [(2, 0.75), (2.5, 1), (2.5, 0.75)]
    assert not boundary_check({"tp": 1, "sl": 2}, [(1, 2)], 0.2)[0]["at_boundary"]
