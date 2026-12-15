import math

import pytest

from mtdata.forecast.barrier_metrics import probability_scores


def test_brier_log_loss_and_sequential_reference():
    rows = [{"probabilities": {"tp": 0.5, "sl": 0.5, "timeout": 0}, "outcome": actual,
             "net_return_pct": pnl, "ambiguous": False} for actual, pnl in [("tp", 1), ("sl", -2)]]
    scores = probability_scores(rows)
    assert scores["brier_score"] == 0.5
    assert scores["base_rate_brier_score"] == pytest.approx((2 / 3 + 0.875) / 2)
    assert scores["log_loss"] == pytest.approx(math.log(2))
    assert scores["ece"] == 0
    assert scores["realized_ev_pct"] == -0.5
    assert scores["sample_status"] == "limited"
