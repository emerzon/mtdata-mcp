"""What forecast_train passes on, and what it answers."""

import pytest


@pytest.mark.parametrize("window", [
    {"mode": "latest"},
    {"mode": "latest", "lookback": 100},
    {"mode": "as_of", "as_of": "2024-01-10T00:00:00Z", "lookback": 100},
    {"mode": "range", "start": "2024-01-02T00:00:00Z", "end": "2024-01-10T00:00:00Z"},
])
def test_training_uses_the_requested_part_of_the_history(tools, market, monkeypatch, manager, window):
    sent = []
    monkeypatch.setattr(manager, "_run_heavy_task", lambda task_id, spec, timeout: sent.append(spec))
    asked = {key: value for key, value in window.items() if key != "mode"}
    answer = tools.train(method="made_up", **asked)
    manager.shutdown(wait=True)
    assert answer["training_window"] == sent[0].window == window
    expected = market("TEST", "H1", asked.pop("lookback", 1000), **asked)
    assert sent[0].series.tolist() == expected["close"].tolist()
