from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from mtdata.core.data.requests import WaitEventRequest
from mtdata.core.data.wait_events import market as wait_event_market
from mtdata.core.data.wait_events import ticks as wait_event_ticks
from tests._terminal import MT5Constants


class FakeClock:
    def __init__(self, start: datetime) -> None:
        self.current = start
        self.monotonic_value = 0.0

    def now_utc(self) -> datetime:
        return self.current

    def monotonic(self) -> float:
        return self.monotonic_value

    def sleep(self, seconds: float) -> None:
        self.monotonic_value += float(seconds)
        self.current = self.current + timedelta(seconds=float(seconds))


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


def test_price_touch_scans_transient_crossing_inside_poll_batch() -> None:
    spec = {
        "type": "price_touch_level",
        "symbol": "EURUSD",
        "level": 100.0,
        "tolerance": 0.0,
        "direction": "up",
        "price_source": "bid",
    }
    market_data = {
        "ticks": [
            {"epoch": 9.0, "bid": 99.0},
            {"epoch": 10.0, "bid": 99.5},
            {"epoch": 11.0, "bid": 100.5},
            {"epoch": 12.0, "bid": 99.5},
        ],
    }

    match = wait_event_market._evaluate_price_touch_level(spec, market_data)

    assert match is not None
    assert match["observed"]["previous_price"] == 99.5
    assert match["observed"]["current_price"] == 100.5


class SequenceGateway(MT5Constants):
    def __init__(
        self,
        *,
        orders_seq=None,
        positions_seq=None,
        history_orders_seq=None,
        history_deals_seq=None,
        ticks_by_symbol=None,
        rates_by_symbol=None,
        rates_by_symbol_timeframe=None,
    ) -> None:
        self.orders_seq = list(orders_seq or [[]])
        self.positions_seq = list(positions_seq or [[]])
        self.history_orders_seq = list(history_orders_seq or [[]])
        self.history_deals_seq = list(history_deals_seq or [[]])
        self.ticks_by_symbol = dict(ticks_by_symbol or {})
        self.rates_by_symbol = dict(rates_by_symbol or {})
        self.rates_by_symbol_timeframe = dict(rates_by_symbol_timeframe or {})
        self._orders_calls = 0
        self._positions_calls = 0
        self._history_orders_calls = 0
        self._history_deals_calls = 0

    def ensure_connection(self) -> None:
        return None

    def symbol_select(self, symbol: str, visible: bool = True) -> bool:
        return True

    def orders_get(self, **kwargs):
        return self._next("orders")

    def positions_get(self, **kwargs):
        return self._next("positions")

    def history_orders_get(self, dt_from, dt_to, **kwargs):
        return self._next("history_orders")

    def history_deals_get(self, dt_from, dt_to, **kwargs):
        return self._next("history_deals")

    def copy_ticks_range(self, symbol, dt_from, dt_to, flags):
        rows = list(self.ticks_by_symbol.get(str(symbol).upper(), []))
        out = []
        from_epoch = float(dt_from.timestamp())
        to_epoch = float(dt_to.timestamp())
        for row in rows:
            epoch = float(row["time"])
            if from_epoch <= epoch <= to_epoch:
                out.append(row)
        return out

    def copy_rates_from(self, symbol, timeframe, dt_from, count):
        rows = list(
            self.rates_by_symbol_timeframe.get(
                (str(symbol).upper(), timeframe),
                self.rates_by_symbol.get(str(symbol).upper(), []),
            )
        )
        if not rows:
            return []
        if getattr(dt_from, "tzinfo", None) is None:
            dt_from = dt_from.replace(tzinfo=timezone.utc)
        to_epoch = float(dt_from.timestamp())
        filtered = [
            row for row in rows if float(row.get("time", 0.0)) <= to_epoch + 1e-6
        ]
        return filtered[-int(count):]

    def symbol_info_tick(self, symbol):
        rows = list(self.ticks_by_symbol.get(str(symbol).upper(), []))
        if not rows:
            return None
        row = rows[-1]
        return SimpleNamespace(
            time=row.get("time"),
            time_msc=row.get("time_msc"),
            bid=row.get("bid"),
            ask=row.get("ask"),
            last=row.get("last"),
            volume=row.get("volume"),
            volume_real=row.get("volume_real"),
            flags=row.get("flags"),
        )

    def _next(self, kind: str):
        seq = getattr(self, f"{kind}_seq")
        counter_name = f"_{kind}_calls"
        idx = getattr(self, counter_name)
        setattr(self, counter_name, idx + 1)
        if idx >= len(seq):
            return seq[-1]
        return seq[idx]


@pytest.mark.parametrize(
    ("history_mid", "live_mid", "spread", "point", "tick_size"),
    [
        (1.10000, 1.10035, 0.00010, 0.00001, 0.00001),
        (109500.00, 109571.64, 5.00, 0.01, 0.01),
        (180.00, 180.55, 0.02, 0.01, 0.01),
    ],
)
def test_quote_agreement_tolerance_scales_with_market(
    history_mid: float,
    live_mid: float,
    spread: float,
    point: float,
    tick_size: float,
) -> None:
    half_spread = spread / 2.0
    history_row = {"bid": history_mid - half_spread, "ask": history_mid + half_spread}
    live_row = {"bid": live_mid - half_spread, "ask": live_mid + half_spread}
    symbol_info = SimpleNamespace(point=point, trade_tick_size=tick_size)

    tolerance = wait_event_ticks._quote_agreement_tolerance(
        history_row=history_row,
        live_row=live_row,
        symbol_info=symbol_info,
    )

    assert tolerance >= tick_size
    assert tolerance >= point
    assert tolerance >= spread * 0.25
    assert tolerance >= max(abs(history_mid), abs(live_mid)) * 5e-5
    assert abs(live_mid - history_mid) > tolerance


def test_wait_event_does_not_splice_when_history_matches_live_quote() -> None:
    clock = FakeClock(datetime(2026, 3, 15, 12, 0, 0, tzinfo=timezone.utc))
    now_epoch = int(clock.now_utc().timestamp())
    ticks = [
        {
            "time": now_epoch - 2 + idx,
            "time_msc": (now_epoch - 2 + idx) * 1000,
            "bid": 1.10000,
            "ask": 1.10010,
            "last": 1.10005,
            "volume": 1.0,
        }
        for idx in range(3)
    ]
    market_state = {
        "EURUSD": {
            "ticks": wait_event_ticks._normalize_tick_rows(ticks),
            "last_epoch": float(ticks[-1]["time"]),
        }
    }
    tick_count_before = len(market_state["EURUSD"]["ticks"])
    gateway = SequenceGateway(ticks_by_symbol={"EURUSD": ticks})

    wait_event_ticks._reconcile_market_state_quotes(
        gateway=gateway,
        market_state=market_state,
        market_specs=[{"symbol": "EURUSD", "type": "price_change"}],
        observed_at_utc=clock.now_utc(),
    )

    assert len(market_state["EURUSD"]["ticks"]) == tick_count_before


def test_wait_event_keeps_history_when_live_quote_is_inverted() -> None:
    clock = FakeClock(datetime(2026, 3, 15, 12, 0, 0, tzinfo=timezone.utc))
    now_epoch = int(clock.now_utc().timestamp())
    ticks = [
        {
            "time": now_epoch - 1,
            "time_msc": (now_epoch - 1) * 1000,
            "bid": 109500.0,
            "ask": 109505.0,
            "last": 109502.5,
            "volume": 1.0,
        }
    ]
    market_state = {
        "BTCUSD": {
            "ticks": wait_event_ticks._normalize_tick_rows(ticks),
            "last_epoch": float(ticks[-1]["time"]),
        }
    }

    class InvertedGateway(SequenceGateway):
        def symbol_info_tick(self, symbol):
            return SimpleNamespace(time=now_epoch, bid=109580.0, ask=109500.0)

        def symbol_info(self, symbol):
            return SimpleNamespace(point=0.01, trade_tick_size=0.01)

    wait_event_ticks._reconcile_market_state_quotes(
        gateway=InvertedGateway(ticks_by_symbol={"BTCUSD": ticks}),
        market_state=market_state,
        market_specs=[{"symbol": "BTCUSD", "type": "price_touch_level"}],
        observed_at_utc=clock.now_utc(),
    )

    last_tick = market_state["BTCUSD"]["ticks"][-1]
    assert last_tick["bid"] == pytest.approx(109500.0)
    assert last_tick["ask"] == pytest.approx(109505.0)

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



def test_normalize_tick_rows_keeps_epoch_and_time_msc_on_same_utc_basis() -> None:
    rows = [
        {
            "time": 7201.0,
            "time_msc": 7201500,
            "bid": 1.1,
            "ask": 1.2,
            "last": 1.15,
            "volume": 0.0,
            "volume_real": 0.0,
            "flags": 0,
        }
    ]

    normalized = wait_event_ticks._normalize_tick_rows(rows)

    assert normalized == [
        {
            "epoch": 7201.0,
            "time_msc": 7201500,
            "bid": 1.1,
            "ask": 1.2,
            "last": 1.15,
            "volume": 0.0,
            "volume_real": 0.0,
            "flags": 0,
            "key": (7201500, 1.1, 1.2, 1.15, 0.0, 0.0, 0),
        }
    ]


def test_merge_market_ticks_dedupes_rows_with_missing_volume_fields() -> None:
    existing = wait_event_ticks._normalize_tick_rows(
        [
            {
                "time": 100.0,
                "time_msc": 100000,
                "bid": 1.1,
                "ask": 1.2,
                "last": 1.15,
            }
        ]
    )
    incoming = wait_event_ticks._normalize_tick_rows(
        [
            {
                "time": 100.0,
                "time_msc": 100000,
                "bid": 1.1,
                "ask": 1.2,
                "last": 1.15,
            }
        ]
    )

    merged = wait_event_ticks._merge_market_ticks(existing, incoming)

    assert len(merged) == 1

def test_merge_market_ticks_keeps_older_existing_keys_in_seen_set(monkeypatch) -> None:
    monkeypatch.setattr(wait_event_ticks, "_MARKET_BUFFER_EXTRA_TICKS", 1)

    existing = wait_event_ticks._normalize_tick_rows(
        [
            {
                "time": 100.0,
                "time_msc": 100000,
                "bid": 1.1,
                "ask": 1.2,
                "last": 1.15,
            },
            {
                "time": 101.0,
                "time_msc": 101000,
                "bid": 1.11,
                "ask": 1.21,
                "last": 1.16,
            },
            {
                "time": 102.0,
                "time_msc": 102000,
                "bid": 1.12,
                "ask": 1.22,
                "last": 1.17,
            },
        ]
    )
    incoming = wait_event_ticks._normalize_tick_rows(
        [
            {
                "time": 100.0,
                "time_msc": 100000,
                "bid": 1.1,
                "ask": 1.2,
                "last": 1.15,
            },
            {
                "time": 103.0,
                "time_msc": 103000,
                "bid": 1.13,
                "ask": 1.23,
                "last": 1.18,
            },
        ]
    )

    merged = wait_event_ticks._merge_market_ticks(existing, incoming)

    assert [tick["time_msc"] for tick in merged] == [100000, 101000, 102000, 103000]

def test_trim_market_ticks_keeps_rows_at_or_after_time_cutoff(monkeypatch) -> None:
    monkeypatch.setattr(wait_event_ticks, "_MARKET_BUFFER_EXTRA_TICKS", 0)
    monkeypatch.setattr(wait_event_ticks, "_MARKET_ESTIMATED_SECONDS_PER_TICK", 2.0)

    observed_at = datetime(2026, 3, 15, 12, 0, 10, tzinfo=timezone.utc)
    base_epoch = int(observed_at.timestamp()) - 9
    ticks = [{"epoch": float(base_epoch + idx)} for idx in range(10)]

    trimmed = wait_event_ticks._trim_market_ticks(
        ticks=ticks,
        specs=[{"required_history_seconds": 3.0, "required_tick_count": 0}],
        observed_at_utc=observed_at,
    )

    assert [tick["epoch"] for tick in trimmed] == [float(base_epoch + idx) for idx in range(4, 10)]

def test_trim_market_ticks_still_honors_keep_tick_floor(monkeypatch) -> None:
    monkeypatch.setattr(wait_event_ticks, "_MARKET_BUFFER_EXTRA_TICKS", 1)
    monkeypatch.setattr(wait_event_ticks, "_MARKET_ESTIMATED_SECONDS_PER_TICK", 2.0)

    observed_at = datetime(2026, 3, 15, 12, 0, 10, tzinfo=timezone.utc)
    base_epoch = int(observed_at.timestamp()) - 9
    ticks = [{"epoch": float(base_epoch + idx)} for idx in range(10)]

    trimmed = wait_event_ticks._trim_market_ticks(
        ticks=ticks,
        specs=[{"required_history_seconds": 1.0, "required_tick_count": 4}],
        observed_at_utc=observed_at,
    )

    assert [tick["epoch"] for tick in trimmed] == [float(base_epoch + idx) for idx in range(5, 10)]

def test_market_tick_retention_error_reports_clear_cap_failure(monkeypatch) -> None:
    monkeypatch.setattr(wait_event_ticks, "_MARKET_TICK_RETENTION_MAX_TICKS", 4)

    error = wait_event_ticks._market_tick_retention_error(
        symbol="EURUSD",
        ticks=[{"epoch": float(idx)} for idx in range(5)],
        specs=[{"required_history_seconds": 60.0, "required_tick_count": 1}],
    )

    assert error is not None
    assert "memory cap" in error["error"]
    assert "EURUSD" in error["error"]
    assert "5 retained ticks > 4" in error["error"]
    assert error["error_code"] == "wait_event_tick_retention_cap"
    assert error["diagnostics"]["retention_guardrail"] == {
        "symbol": "EURUSD",
        "retained_tick_count": 5,
        "retention_cap_ticks": 4,
        "required_history_seconds": 60.0,
        "required_tick_count": 1,
        "retained_tick_floor": 1 + wait_event_ticks._MARKET_BUFFER_EXTRA_TICKS,
        "buffer_extra_ticks": wait_event_ticks._MARKET_BUFFER_EXTRA_TICKS,
        "first_retained_epoch": 0.0,
        "last_retained_epoch": 4.0,
    }
