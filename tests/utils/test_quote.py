from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from mtdata.utils.mt5 import account_currency_from_gateway
from mtdata.utils.quote import (
    _source_conflict,
    canonical_quote_midpoint,
    compute_spread_metrics,
    enforce_quote_execution_readiness,
    quote_age_warning,
    quote_spread_bps,
    resolve_quote_tick,
    tick_age_error,
    tick_epoch,
    tick_value,
)


def test_an_old_quote_stops_an_order_but_only_warns_before_a_close() -> None:
    assert tick_age_error(60.0, symbol="EURUSD") is None
    assert "61.0s old, threshold 60s" in tick_age_error(61.0, symbol="EURUSD")["error"]
    assert quote_age_warning(10.0, symbol="EURUSD") is None
    assert "EURUSD is 14 s old" in quote_age_warning(14.0, symbol="EURUSD")
    assert "unknown" in quote_age_warning(None, symbol="EURUSD")


def test_quote_spread_bps_rejects_locked_and_invalid_quotes() -> None:
    assert quote_spread_bps(1.1, 1.1002) == pytest.approx(1.818, abs=1e-4)
    assert quote_spread_bps(1.1, 1.1) is None
    assert quote_spread_bps(0.0, 1.1) is None
    assert quote_spread_bps(1.2, 1.1) is None


def test_quote_execution_readiness_requires_positive_two_sided_spread() -> None:
    live = {
        "usable_for_live_trading": True,
        "usable_for_live_trading_basis": "quote_age_and_market_session",
    }

    result = enforce_quote_execution_readiness(live, bid=1.1, ask=1.1)

    assert result["spread_quality"] == "locked"
    assert result["spread_valid"] is False
    assert result["usable_for_live_trading"] is False
    assert result["usable_for_live_trading_basis"] == (
        "quote_age_market_session_and_positive_spread"
    )
    assert "Locked quote" in result["warning"]


def test_quote_execution_readiness_preserves_fresh_two_sided_quote() -> None:
    live = {"usable_for_live_trading": True}

    result = enforce_quote_execution_readiness(live, bid=1.1, ask=1.1002)

    assert result["spread_quality"] == "two_sided"
    assert result["spread_valid"] is True
    assert result["usable_for_live_trading"] is True


@pytest.mark.parametrize(("cached", "stream", "point", "material"), [
    ((1.10000, 1.10002), (1.10002, 1.10004), 0.00001, False),  # EURUSD, spread and difference 0.2 pip
    ((90_000.0, 90_010.0), (90_001.0, 90_011.0), 0.01, False),  # BTCUSD, a tenth of the spread
    ((90_000.0, 90_010.0), (90_006.0, 90_016.0), 0.01, True),
    ((1.15665, 1.15674), (1.15666, 1.15675), 0.00001, False),
    ((1.15600, 1.15610), (1.15607, 1.15617), 0.00001, True),
    ((1.15600, 1.15610), (1.15600, None), 0.00001, True),
    ((90_000.0, 90_010.0), (90_001.0, 90_011.0), None, False),  # the size of a point is unknown
])
def test_a_conflict_matters_if_it_is_large_in_points_and_in_spreads(cached, stream, point, material) -> None:
    ticks = [SimpleNamespace(bid=bid, ask=ask) for bid, ask in (cached, stream)]
    conflict = _source_conflict(*ticks, 100.0, "mt5.symbol_info_tick", point)

    result = enforce_quote_execution_readiness(
        {"usable_for_live_trading": True}, bid=cached[0], ask=cached[1], quote_source_conflict=conflict,
    )

    assert conflict["material"] is material
    assert result["usable_for_live_trading"] is not material
    assert "disagree" in result["warning"]


class _IndexedTick:
    def __getitem__(self, field: str):
        return {"time": 100.0, "time_msc": 100_250, "bid": 1.25}[field]


@pytest.mark.parametrize(
    ("tick", "expected"),
    [
        ({"time": 100.0, "time_msc": 100_250}, 100.25),
        (SimpleNamespace(time=100.0, time_msc=0), 100.0),
        (_IndexedTick(), 100.25),
        (MagicMock(time=100.0), 100.0),
        ({"time": float("nan"), "time_msc": None}, None),
        ({"time": 253_402_300_800}, None),
        ({"time": 100, "time_msc": 1e30}, 100.0),
    ],
)
def test_tick_epoch_normalizes_supported_tick_shapes(tick, expected) -> None:
    assert tick_epoch(tick) == expected


def test_tick_value_normalizes_supported_tick_shapes() -> None:
    assert tick_value({"bid": 1.1}, "bid") == 1.1
    assert tick_value(SimpleNamespace(bid=1.2), "bid") == 1.2
    assert tick_value(_IndexedTick(), "bid") == 1.25


def test_compute_spread_metrics_returns_raw_measurements() -> None:
    result = compute_spread_metrics(
        1.1,
        1.1002,
        point=0.00001,
        points_per_pip=10,
        tick_size=0.00001,
        tick_value_money=1.0,
        account_currency="USD",
    )

    assert result["spread_quality"] == "two_sided"
    assert result["spread_valid"] is True
    assert result["mid"] == pytest.approx(1.1001)
    assert result["spread"] == pytest.approx(0.0002)
    assert result["spread_points"] == pytest.approx(20.0)
    assert result["spread_pips"] == pytest.approx(2.0)
    assert result["spread_cost_per_lot"] == pytest.approx(20.0)
    assert result["pricing_basis"] == "per_1_lot_estimate"


@pytest.mark.parametrize(
    ("bid", "ask", "expected"),
    [
        (1.15267, 1.15276, 1.152715),
        (4404.21, 4404.32, 4404.265),
    ],
)
def test_canonical_quote_midpoint_preserves_half_tick_without_float_artifacts(
    bid, ask, expected
) -> None:
    assert canonical_quote_midpoint(bid, ask) == expected
    assert compute_spread_metrics(bid, ask)["mid"] == expected


@pytest.mark.parametrize(
    ("bid", "ask", "quality", "spread", "valid"),
    [
        (1.1, None, "one_sided", None, False),
        (1.2, 1.1, "inverted", None, False),
        (1.1, 1.1, "locked", 0.0, False),
    ],
)
def test_compute_spread_metrics_classifies_quote_boundaries(
    bid, ask, quality, spread, valid
) -> None:
    result = compute_spread_metrics(bid, ask, point=0.0001)

    assert result["spread_quality"] == quality
    assert result["spread"] == spread
    assert result["spread_valid"] is valid


@pytest.mark.parametrize(
    ("currency", "expected"),
    [
        (" USD ", "USD"),
        ("", None),
        ("<MagicMock name='currency'>", None),
        ("X" * 17, None),
        (object(), None),
    ],
)
def test_account_currency_from_gateway_rejects_non_currency_values(
    currency, expected
) -> None:
    gateway = SimpleNamespace(
        account_info=lambda: SimpleNamespace(currency=currency)
    )

    assert account_currency_from_gateway(gateway) == expected


def test_account_currency_from_gateway_handles_unavailable_account() -> None:
    def unavailable():
        raise RuntimeError("terminal disconnected")

    assert account_currency_from_gateway(SimpleNamespace(account_info=unavailable)) is None


def test_resolve_quote_tick_ignores_sub_point_equal_timestamp_noise() -> None:
    now = 1_700_000_100.0
    cached = SimpleNamespace(
        bid=3981.46,
        ask=3981.57,
        time_msc=(now - 1.0) * 1000,
    )
    streamed = {
        "bid": 3981.465,
        "ask": 3981.575,
        "time_msc": (now - 1.0) * 1000,
    }
    gateway = SimpleNamespace(
        COPY_TICKS_ALL=0,
        symbol_info=lambda _symbol: SimpleNamespace(point=0.01),
        copy_ticks_range=lambda *_args: [streamed],
    )

    selected, metadata = resolve_quote_tick(
        gateway,
        "XAUUSD",
        cached,
        now_epoch=now,
    )

    assert selected is cached
    assert metadata["quote_source_state"] == "reconciled_within_point"
    assert "quote_source_conflict" not in metadata


def test_resolve_quote_tick_keeps_two_sided_cache_over_newer_bid_only_lock() -> None:
    now = 1_700_000_100.0
    cached = SimpleNamespace(
        bid=1.15304,
        ask=1.15310,
        time_msc=(now - 1.0) * 1000,
    )
    streamed = {
        "bid": 1.15310,
        "ask": 1.15310,
        "flags": 2,
        "time_msc": (now - 0.5) * 1000,
    }
    gateway = SimpleNamespace(
        COPY_TICKS_ALL=0,
        TICK_FLAG_BID=2,
        TICK_FLAG_ASK=4,
        symbol_info=lambda _symbol: SimpleNamespace(point=0.00001),
        copy_ticks_range=lambda *_args: [streamed],
    )

    selected, metadata = resolve_quote_tick(
        gateway,
        "EURUSD",
        cached,
        now_epoch=now,
    )

    assert selected is cached
    assert metadata["quote_source_state"] == "reconciled_lower_quality_stream_update"
    assert "quote_source_conflict" not in metadata


def test_resolve_quote_tick_keeps_two_sided_cache_over_unflagged_locked_tick() -> None:
    now = 1_700_000_100.0
    cached = SimpleNamespace(
        bid=1.15304,
        ask=1.15310,
        time_msc=(now - 1.0) * 1000,
    )
    streamed = {
        "bid": 1.15310,
        "ask": 1.15310,
        "flags": 0,
        "time_msc": (now - 0.5) * 1000,
    }
    gateway = SimpleNamespace(
        COPY_TICKS_ALL=0,
        TICK_FLAG_BID=2,
        TICK_FLAG_ASK=4,
        symbol_info=lambda _symbol: SimpleNamespace(point=0.00001),
        copy_ticks_range=lambda *_args: [streamed],
    )

    selected, metadata = resolve_quote_tick(
        gateway,
        "EURUSD",
        cached,
        now_epoch=now,
    )

    assert selected is cached
    assert metadata["quote_source_state"] == "reconciled_lower_quality_stream_update"


def test_resolve_quote_tick_walks_back_from_newer_bid_only_lock() -> None:
    now = 1_700_000_100.0
    locked = {
        "bid": 1.15310,
        "ask": 1.15310,
        "flags": 2,
        "time_msc": (now - 0.2) * 1000,
    }
    coherent = {
        "bid": 1.15304,
        "ask": 1.15310,
        "flags": 6,
        "time_msc": (now - 0.5) * 1000,
    }
    gateway = SimpleNamespace(
        COPY_TICKS_ALL=0,
        TICK_FLAG_BID=2,
        TICK_FLAG_ASK=4,
        symbol_info=lambda _symbol: SimpleNamespace(point=0.00001),
        copy_ticks_range=lambda *_args: [coherent, locked],
    )

    selected, metadata = resolve_quote_tick(
        gateway,
        "EURUSD",
        SimpleNamespace(**locked),
        now_epoch=now,
    )

    assert selected is coherent
    assert compute_spread_metrics(selected["bid"], selected["ask"])[
        "spread_quality"
    ] == "two_sided"
    assert metadata["quote_source_state"] == "reconciled_recent_two_sided_stream"
    assert metadata["raw_last_stream_event"] == {
        "time_epoch": now - 0.2,
        "bid": 1.15310,
        "ask": 1.15310,
        "spread_quality": "locked",
        "one_sided_update": True,
    }


def test_resolve_quote_tick_tolerates_small_future_skew_without_downgrade() -> None:
    now = 1_700_000_100.0
    cached = SimpleNamespace(
        bid=1.15304,
        ask=1.15310,
        time_msc=(now + 2.0) * 1000,
    )
    streamed = {
        "bid": 1.15310,
        "ask": 1.15310,
        "flags": 0,
        "time_msc": (now - 0.5) * 1000,
    }
    gateway = SimpleNamespace(
        COPY_TICKS_ALL=0,
        TICK_FLAG_BID=2,
        TICK_FLAG_ASK=4,
        symbol_info=lambda _symbol: SimpleNamespace(point=0.00001),
        copy_ticks_range=lambda *_args: [streamed],
    )

    selected, metadata = resolve_quote_tick(
        gateway,
        "EURUSD",
        cached,
        now_epoch=now,
    )

    assert selected is cached
    assert metadata["quote_source"] == "mt5.symbol_info_tick"
