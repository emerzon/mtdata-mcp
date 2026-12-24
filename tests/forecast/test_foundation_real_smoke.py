"""Real forecasts with the smallest model of each family, if its package is installed. Downloads 50 MB once."""

import json
import os
import subprocess
import sys
import textwrap

import pytest

from mtdata.forecast.forecast_validation import (
    find_forecast_method_row,
    unavailable_reason_from_row,
)

pytest.importorskip("chronos", reason="needs a working chronos-forecasting")

# In a process of its own, because PyTorch stays loaded and other tests replace it.
_SCRIPT = textwrap.dedent(
    """
    import json, sys
    import numpy as np
    import pandas as pd
    from mtdata.forecast.forecast_registry import ForecastRegistry

    method, model = sys.argv[1:]
    # Busy and quiet hours that come back every day, with some noise.
    hours = np.arange(24 * 21)
    busy = 1000 + 800 * np.sin(2 * np.pi * hours / 24) + np.random.default_rng(0).normal(0, 50, len(hours))
    past, future = busy[:-24], busy[-24:]
    result = ForecastRegistry.get(method).forecast(
        pd.Series(past), 24, 24, {"model_name": model, "device": "cpu"}, ci_alpha=0.1,
        exog_used=(hours[:-24] % 24.0)[:, None], exog_future=(hours[-24:] % 24.0)[:, None],
    )
    lower, upper = result.ci_values
    print(json.dumps({
        "error": float(np.abs(result.forecast - future).mean()),
        "error_of_last_value": float(np.abs(past[-1] - future).mean()),
        "inside": float(np.mean((lower <= future) & (future <= upper))),
        "ordered": bool(np.all((lower <= result.forecast) & (result.forecast <= upper))),
        "features": result.metadata["diagnostics"]["feature_consumption"]["n_features"],
        "params_used": result.params_used,
    }))
    """
)


@pytest.mark.parametrize("method, model", [
    ("chronos3", "amazon/chronos-3-tiny"),
])
def test_smallest_model_recognizes_a_daily_pattern(method, model):
    row = find_forecast_method_row(method)
    if not row["available"]:
        pytest.skip(unavailable_reason_from_row(row))

    completed = subprocess.run(
        [sys.executable, "-c", _SCRIPT, method, model],
        capture_output=True, text=True, timeout=300,
        env={**os.environ, "HF_HUB_DISABLE_PROGRESS_BARS": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false"},
    )

    assert completed.returncode == 0, completed.stderr
    answer = json.loads(completed.stdout.strip().splitlines()[-1])
    assert answer["error"] < 0.3 * answer["error_of_last_value"]
    assert answer["ordered"] and answer["inside"] > 0.7
    assert answer["features"] == 1
    assert answer["params_used"] == {"model_name": model, "device": "cpu", "context_length": 480}
