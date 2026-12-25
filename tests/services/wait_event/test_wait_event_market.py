from __future__ import annotations

import pytest
from pydantic import ValidationError

from mtdata.core.data.requests import WaitEventRequest


@pytest.mark.parametrize(
    "event_type",
    [
        "price_change",
        "volume_spike",
        "tick_count_spike",
        "spread_spike",
        "range_expansion",
    ],
)
def test_market_stat_event_specs_require_threshold_value(event_type: str) -> None:
    with pytest.raises(ValidationError, match="threshold_value"):
        WaitEventRequest(
            max_wait_seconds=5,
            watch_for=[{"type": event_type, "symbol": "EURUSD"}],
        )

    request = WaitEventRequest(
        max_wait_seconds=5,
        watch_for=[
            {
                "type": event_type,
                "symbol": "EURUSD",
                "threshold_value": 2.0,
            }
        ],
    )
    spec = request.watch_for[0]
    assert spec.window.kind == "minutes"
    assert spec.baseline_window.kind == "minutes"
    assert spec.baseline_window.value == 60.0
    assert spec.threshold_mode == "ratio_to_baseline"
    assert spec.threshold_value == 2.0

    with pytest.raises(ValidationError, match="Input should be greater than 0"):
        WaitEventRequest(
            max_wait_seconds=5,
            watch_for=[
                {
                    "type": event_type,
                    "symbol": "EURUSD",
                    "threshold_value": 0,
                }
            ]
        )


def test_tick_count_drought_keeps_documented_threshold_default() -> None:
    request = WaitEventRequest(
        max_wait_seconds=5,
        watch_for=[{"type": "tick_count_drought", "symbol": "EURUSD"}],
    )

    spec = request.watch_for[0]
    assert spec.threshold_mode == "ratio_to_baseline"
    assert spec.threshold_value == 0.5

    with pytest.raises(ValidationError, match="Input should be greater than 0"):
        WaitEventRequest(
            max_wait_seconds=5,
            watch_for=[
                {
                    "type": "tick_count_drought",
                    "symbol": "EURUSD",
                    "threshold_value": 0,
                }
            ]
        )


def test_only_price_change_accepts_fixed_pct_threshold_mode() -> None:
    request = WaitEventRequest(
        max_wait_seconds=5,
        watch_for=[
            {
                "type": "price_change",
                "symbol": "EURUSD",
                "threshold_mode": "fixed_pct",
                "threshold_value": 0.1,
            }
        ]
    )
    assert request.watch_for[0].threshold_mode == "fixed_pct"

    with pytest.raises(ValidationError):
        WaitEventRequest(
            max_wait_seconds=5,
            watch_for=[
                {
                    "type": "volume_spike",
                    "symbol": "EURUSD",
                    "threshold_mode": "fixed_pct",
                }
            ]
        )


def test_snapshot_quote_updates_do_not_repeat_trade_volume() -> None:
    from mtdata.core.data.wait_events.ticks import _volume_metric_for_ticks

    ticks = [
        {"volume": 8.0, "volume_real": 8.0, "flags": 8},
        {"volume": 8.0, "volume_real": 8.0, "flags": 6},
        {"volume": 8.0, "volume_real": 8.0, "flags": 6},
    ]

    assert _volume_metric_for_ticks(ticks, source="volume") == 8.0
    assert _volume_metric_for_ticks(ticks, source="volume_real") == 8.0
    assert _volume_metric_for_ticks(ticks, source="tick_count") == 3.0
