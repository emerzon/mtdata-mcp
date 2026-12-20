from types import SimpleNamespace

import pytest

from mtdata.utils.quote import (
    compute_spread_metrics,
    enforce_quote_execution_readiness,
    parse_book_level,
    quote_spread_bps,
    resolve_quote_tick,
)


@pytest.mark.parametrize("bid", [True, 0, -1, float("inf"), 10**500])
def test_spread_and_readiness_require_observed_positive_prices(bid):
    result = enforce_quote_execution_readiness({"usable_for_live_trading": True}, bid=bid, ask=2)
    assert not result["usable_for_live_trading"]
    assert quote_spread_bps(bid, 2) is None
    assert compute_spread_metrics(bid, 2)["mid"] is None


@pytest.mark.parametrize("field", ["type", "price", "volume", "volume_dbl"])
def test_book_flags_cannot_supply_missing_depth_evidence(field):
    row = {"type": 1, "price": 1.1, "volume": 0, "volume_dbl": 0.25}
    assert parse_book_level(row) == (1, 1.1, 0, 0.25)
    assert parse_book_level({**row, field: True}) is None


@pytest.mark.parametrize("delta", [-1, 1])
def test_adjacent_quote_milliseconds_are_ordered_without_a_source_conflict(delta):
    now = 1_700_000_100
    cached = {"time_msc": (now - 1) * 1000, "bid": 100, "ask": 101}
    stream = {"time_msc": cached["time_msc"] + delta, "bid": 102, "ask": 103}
    gateway = SimpleNamespace(COPY_TICKS_ALL=0, copy_ticks_range=lambda *_: [stream])
    selected, metadata = resolve_quote_tick(gateway, "BTCUSD", cached, now_epoch=now)
    assert selected is (stream if delta > 0 else cached)
    assert "quote_source_conflict" not in metadata


def test_stream_selection_ignores_rows_beyond_the_requested_clock_window():
    now = 1_700_000_100
    cached = {"time": now - 1, "bid": 100, "ask": 101}
    current = {"time": now, "bid": 102, "ask": 103}
    future = {"time": now + 60, "bid": 120, "ask": 121}
    gateway = SimpleNamespace(COPY_TICKS_ALL=0, copy_ticks_range=lambda *_: [future, current])
    selected, _ = resolve_quote_tick(gateway, "BTCUSD", cached, now_epoch=now)
    assert selected is current


@pytest.mark.parametrize("flags", [2, 4])
@pytest.mark.parametrize("point", [0.00001, None])
def test_one_sided_flag_does_not_hide_disagreement_on_both_sides(flags, point):
    now = 1_700_000_100.0
    cached = SimpleNamespace(bid=1.16134, ask=1.16148, time_msc=(now - 1) * 1000)
    stream = dict(bid=1.16138, ask=1.16144, flags=flags, time_msc=cached.time_msc)
    gateway = SimpleNamespace(
        COPY_TICKS_ALL=0,
        symbol_info=lambda _symbol: SimpleNamespace(point=point),
        copy_ticks_range=lambda *_args: [stream],
    )

    selected, metadata = resolve_quote_tick(gateway, "EURUSD", cached, now_epoch=now)

    assert selected is stream
    assert metadata["quote_source_state"] == "reconciled_equal_timestamp_conflict"
    conflict = metadata["quote_source_conflict"]
    assert conflict["symbol_info_tick"] == {"bid": cached.bid, "ask": cached.ask}
    assert conflict["stream_tick"] == {"bid": stream["bid"], "ask": stream["ask"]}
    readiness = enforce_quote_execution_readiness(
        {"usable_for_live_trading": True},
        bid=stream["bid"], ask=stream["ask"], quote_source_conflict=conflict, point=point,
    )
    assert "disagree" in readiness["warning"]


@pytest.mark.parametrize("flags, unchanged", [(2, "ask"), (4, "bid")])
@pytest.mark.parametrize("noise", [0, 0.000001])
def test_one_sided_update_reconciles_when_unchanged_side_agrees(flags, unchanged, noise):
    now = 1_700_000_100.0
    cached = SimpleNamespace(bid=1.16134, ask=1.16148, time_msc=(now - 1) * 1000)
    stream = dict(bid=1.16138, ask=1.16144, flags=flags, time_msc=cached.time_msc)
    stream[unchanged] = getattr(cached, unchanged) + noise
    gateway = SimpleNamespace(
        COPY_TICKS_ALL=0,
        symbol_info=lambda _symbol: SimpleNamespace(point=0.00001),
        copy_ticks_range=lambda *_args: [stream],
    )

    selected, metadata = resolve_quote_tick(gateway, "EURUSD", cached, now_epoch=now)

    assert selected is cached
    assert metadata["quote_source_state"] == "reconciled_one_sided_update"
    assert "quote_source_conflict" not in metadata


def test_weekend_reconciliation_bounds_stream_and_identifies_skew():
    from datetime import datetime, timezone

    from mtdata.utils.quote import resolve_quote_tick

    now = datetime(2026, 12, 20, 12, tzinfo=timezone.utc).timestamp()
    calls = []

    def ticks(symbol, start, end, flags):
        calls.append((end - start).total_seconds())
        return [{"time": now, "bid": 100, "ask": 101}]

    gateway = SimpleNamespace(COPY_TICKS_ALL=0, copy_ticks_range=ticks)
    for lead in (5, 39, 120):
        _, meta = resolve_quote_tick(gateway, "BTCUSD", {"time": now + lead, "bid": 102, "ask": 103},
                                     now_epoch=now)
        assert meta["quote_source_state"] != "refreshed_from_tick_stream"
    assert calls == [905] * 3
