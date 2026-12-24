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
        bid=stream["bid"], ask=stream["ask"], quote_source_conflict=conflict,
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
    # Older ticks cannot be better than the cached quote, so only the time from there on is asked for.
    assert calls == [5] * 3


@pytest.mark.parametrize(("now", "last_quote", "asked"), [
    ("2026-12-08 13:20", None, 1),  # one tick per second, and the cached quote is the newest one
    ("2026-12-08 13:20", "2026-12-08 13:10:00", 1),
    ("2026-12-12 12:00", "2026-12-11 21:59:59", 1),  # a Saturday
])
def test_one_quote_check_reads_few_ticks(monkeypatch, now, last_quote, asked):
    from mtdata.utils import mt5
    from tests._terminal import Terminal

    terminal = Terminal(now).add("EURUSD", last_quote=last_quote).add("BTCUSD", path="Crypto")
    terminal.install(monkeypatch, server_tz="America/New_York+7")
    reads = []
    read = terminal.copy_ticks_range
    monkeypatch.setattr(terminal, "copy_ticks_range", lambda *args: reads.append(ticks := read(*args)) or ticks)

    quote, metadata = resolve_quote_tick(mt5.MT5Adapter(), "EURUSD", now_epoch=terminal.now)

    assert sum(map(len, reads)) == asked
    assert quote.bid == pytest.approx(1.1) and metadata["quote_source"] == "mt5.symbol_info_tick"


def test_a_missing_side_is_looked_for_in_the_last_15_minutes(monkeypatch):
    from mtdata.utils import mt5
    from tests._terminal import Terminal

    terminal = Terminal("2026-12-08 13:20").add("EURUSD", every=10).install(monkeypatch, server_tz="America/New_York+7")
    cached = terminal.symbol_info_tick
    monkeypatch.setattr(terminal, "symbol_info_tick", lambda name: cached(name)._replace(ask=0.0))

    quote, metadata = resolve_quote_tick(mt5.MT5Adapter(), "EURUSD", now_epoch=terminal.now)

    assert quote["ask"] == pytest.approx(1.1001)
    assert metadata["quote_source"] == "mt5.copy_ticks_range"


@pytest.mark.parametrize(("shift", "usable"), [(0.02, True), (0.2, False)])
def test_all_tools_judge_the_same_two_quotes_alike(monkeypatch, shift, usable):
    """The spread is 0.10 and a point 0.01. The cached quote and the last tick have the same time."""
    from inspect import unwrap

    import mtdata.core.trading as trading
    from mtdata.core.market_depth import market_ticker
    from mtdata.core.market_status import market_status
    from mtdata.core.trading.requests import TradePlaceRequest
    from tests._terminal import Terminal

    terminal = Terminal("2026-12-08 13:20").add("BTCUSD", path="Crypto", price=90_000.0, point=0.01, digits=2)
    terminal.install(monkeypatch, server_tz="America/New_York+7")
    cached = terminal.symbol_info_tick
    monkeypatch.setattr(
        terminal, "symbol_info_tick",
        lambda name: (tick := cached(name))._replace(bid=tick.bid + shift, ask=tick.ask + shift),
    )

    ticker = unwrap(market_ticker)(symbol="BTCUSD", detail="full")
    status = unwrap(market_status)(symbol="BTCUSD", detail="full")
    preview = unwrap(trading.trade_place)(TradePlaceRequest(
        symbol="BTCUSD", volume=0.1, order_type="BUY", stop_loss=89_000.0, take_profit=91_000.0, detail="full",
    ))

    assert ticker["quote_source_conflict"]["material"] is not usable
    assert ticker["usable_for_live_trading"] is usable
    assert status["can_open_new_positions"] is usable
    assert preview["quote_context"]["usable_for_live_trading"] is usable
