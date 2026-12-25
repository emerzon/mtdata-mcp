from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, call
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from mtdata.services.data_service import candles


def _rate(timestamp, close):
    return {
        "time": float(timestamp),
        "open": float(close),
        "high": float(close) + 0.5,
        "low": float(close) - 0.5,
        "close": float(close),
    }


def _install_ready_provider(monkeypatch, rates):
    captured = {}
    info = SimpleNamespace(visible=True)

    monkeypatch.setattr(candles, "resolve_broker_symbol_name", lambda symbol: symbol)
    monkeypatch.setattr(candles, "get_symbol_info_cached", lambda _symbol: info)

    @contextmanager
    def ready(symbol, *, info_before):
        captured["ready"] = (symbol, info_before)
        yield None, info

    def fetch(*args, **kwargs):
        captured["fetch_args"] = args
        captured["fetch_kwargs"] = kwargs
        return rates, None

    monkeypatch.setattr(candles, "_symbol_ready_guard", ready)
    monkeypatch.setattr(candles, "_fetch_rates_with_warmup", fetch)
    return captured


def test_fetch_history_frame_uses_canonical_fetch_and_closed_bar_policy(monkeypatch):
    rates = [_rate(index * 3600, 1.0 + index) for index in range(4)]
    captured = _install_ready_provider(monkeypatch, rates)
    monkeypatch.setattr(
        candles,
        "_drop_incomplete_tail_df",
        lambda frame, _timeframe, **_: (frame.iloc[:-1], True),
    )

    frame = candles.fetch_history_frame("EURUSD", "H1", 3, retry=False)

    assert frame["time"].tolist() == [0.0, 3600.0, 7200.0]
    assert frame["volume"].isna().all() if "volume" in frame else True
    assert captured["ready"][0] == "EURUSD"
    assert captured["fetch_args"][3:5] == (3, 0)
    fetch_kwargs = captured["fetch_kwargs"]
    assert [fetch_kwargs[name] for name in ("include_incomplete", "retry", "sanity_check")] == [False] * 3


def test_a_bar_that_opens_later_than_now_is_not_the_running_one(monkeypatch):
    """The clock must be wrong then, so nobody can tell how much of the bar is left."""
    _install_ready_provider(monkeypatch, [_rate(index * 3600, 1.0 + index) for index in range(5)])
    monkeypatch.setattr(candles, "broker_now_epoch", lambda: 4 * 3600 - 60.0)
    assert candles.fetch_history_frame("EURUSD", "H1", 3).attrs["running_bar"] is None


def test_fetch_history_frame_preserves_incomplete_tail_when_requested(monkeypatch):
    rates = [_rate(index * 3600, 1.0 + index) for index in range(3)]
    captured = _install_ready_provider(monkeypatch, rates)

    frame = candles.fetch_history_frame(
        "EURUSD", "H1", 3, include_incomplete=True
    )

    assert frame["time"].tolist() == [0.0, 3600.0, 7200.0]
    assert captured["fetch_kwargs"]["include_incomplete"] is True


def test_fetch_history_frame_preserves_full_explicit_range(monkeypatch):
    start = "2026-08-01T00:00:00Z"
    end = "2026-08-01T05:00:00Z"
    base = pd.Timestamp(start).timestamp()
    rates = [_rate(base + index * 3600, 1.0 + index) for index in range(5)]
    captured = _install_ready_provider(monkeypatch, rates)

    frame = candles.fetch_history_frame(
        "EURUSD",
        "H1",
        2,
        start=start,
        end=end,
    )

    assert len(frame) == 5
    assert captured["fetch_args"][3] >= 7
    assert captured["fetch_args"][5:7] == (start, end)


@pytest.mark.parametrize("field", ["as_of", "end"])
@pytest.mark.parametrize("incomplete", [False, True])
def test_history_date_includes_final_close_without_next_open(monkeypatch, field, incomplete):
    boundary = pd.Timestamp("2025-02-01T00:00:00Z").timestamp()
    rates = [_rate(boundary - i * 3600, 100 + i) for i in (2, 1, 0)]
    _install_ready_provider(monkeypatch, rates)
    history = candles.fetch_history_frame(
        "EURUSD", "H1", 3, include_incomplete=incomplete, **{field: "2025-01-31"},
    )
    assert history["time"].tolist() == [boundary - 7200, boundary - 3600]
    exact = candles.fetch_history_frame(
        "EURUSD", "H1", 3, **{field: "2025-01-31T23:59:59.999999Z"},
    )
    assert exact["time"].tolist() == [boundary - 7200]


@pytest.mark.parametrize("selected", [True, False])
def test_history_requires_selection_but_not_a_live_quote(monkeypatch, selected):
    gateway = Mock()
    gateway.symbols_get.return_value = [SimpleNamespace(name="TEST")]
    gateway.symbol_info.return_value = SimpleNamespace(visible=False)
    gateway.symbol_select.return_value = selected
    gateway.symbol_info_tick.side_effect = RuntimeError("no live feed")
    fetch = Mock(return_value=([_rate(1704067200, 100)], None))
    monkeypatch.setattr(candles, "_fetch_rates_with_warmup", fetch)
    if selected:
        frame = candles.fetch_history_frame("TEST", "H1", 1, end="2024-01-01T01:00Z", gateway=gateway)
        assert frame["close"].tolist() == [100]
        assert gateway.symbol_select.call_args_list == [call("TEST", True), call("TEST", False)]
    else:
        with pytest.raises(RuntimeError, match="could not be selected"):
            candles.fetch_history_frame("TEST", "H1", 1, gateway=gateway)
        fetch.assert_not_called()
    gateway.symbol_info_tick.assert_not_called()


def test_fetch_history_frame_rejects_coarser_provider_cadence(monkeypatch):
    rates = [_rate(index * 86400, 1.0 + index) for index in range(8)]
    _install_ready_provider(monkeypatch, rates)

    with pytest.raises(RuntimeError, match="observed_median_bar_seconds=86400.0"):
        candles.fetch_history_frame(
            "EURUSD", "H1", 8, include_incomplete=True
        )


@pytest.mark.parametrize("timeframe", ["H8", "H12"])
def test_a_stock_with_one_bar_a_day_is_no_coarser_history(monkeypatch, timeframe):
    """A US share trades for six and a half hours, and every analysis of its H8 and H12 bars was refused."""
    monkeypatch.setattr("mtdata.bootstrap.settings.mt5_config.get_server_tz", lambda: ZoneInfo("Europe/Nicosia"))
    monkeypatch.setattr("mtdata.bootstrap.settings.mt5_config.time_offset_minutes", 0)
    midnight = pd.Timestamp("2026-07-01", tz="Europe/Nicosia").timestamp()
    afternoon = midnight + {"H8": 16, "H12": 12}[timeframe] * 3600
    _install_ready_provider(monkeypatch, [_rate(afternoon + day * 86400, 1.0 + day) for day in range(8)])

    assert len(candles.fetch_history_frame("TSLA", timeframe, 8, include_incomplete=True)) == 8

    _install_ready_provider(monkeypatch, [_rate(midnight + day * 86400, 1.0 + day) for day in range(8)])
    with pytest.raises(RuntimeError, match="coarser history"):  # These are daily bars.
        candles.fetch_history_frame("TSLA", timeframe, 8, include_incomplete=True)


def test_fetch_history_frame_deduplicates_before_count_trim_and_keeps_latest_row(
    monkeypatch,
):
    dst_epoch = pd.Timestamp("2021-03-28T00:00:00Z").timestamp()
    rates = [
        _rate(dst_epoch - 2 * 3600, 98.0),
        _rate(dst_epoch - 3600, 99.0),
        _rate(dst_epoch, 100.0),
        _rate(dst_epoch, 101.0),
        _rate(dst_epoch + 3600, 102.0),
        _rate(dst_epoch + 2 * 3600, 103.0),
    ]
    _install_ready_provider(monkeypatch, rates)

    frame = candles.fetch_history_frame(
        "BTCUSD",
        "H1",
        3,
        include_incomplete=True,
    )

    assert frame["time"].tolist() == [
        dst_epoch,
        dst_epoch + 3600,
        dst_epoch + 2 * 3600,
    ]
    assert frame.loc[frame["time"] == dst_epoch, "close"].item() == 101.0
    assert frame["time"].is_monotonic_increasing
    assert frame["time"].is_unique
    diagnostics = frame.attrs["history_quality"]
    assert diagnostics == {
        "raw_bars_fetched": 6,
        "bars_after_quality": 5,
        "quality_rows_removed": 1,
        "returned_bars": 3,
        "warnings": ["Removed 1 duplicate candle timestamp(s)."],
    }
    assert frame.attrs["warnings"] == diagnostics["warnings"]


@pytest.mark.parametrize("bad_close", [float("nan"), 999.0])
def test_bad_last_revision_cannot_restore_superseded_history(monkeypatch, bad_close):
    base = pd.Timestamp("2024-01-01T00:00:00Z").timestamp()
    rates = [_rate(base + i * 3600, 100 + i) for i in range(10)]
    rates.append({**rates[4], "close": bad_close})
    _install_ready_provider(monkeypatch, rates)
    frame = candles.fetch_history_frame("BTCUSD", "H1", 10, include_incomplete=True)
    assert base + 4 * 3600 not in frame["time"].tolist()
    assert frame.attrs["invalid_candle_epochs"] == (base + 4 * 3600,)
    assert frame.attrs["history_quality"]["quality_rows_removed"] == 2
    assert len(frame) == 9


def test_history_excludes_rejected_candles_outside_completed_window(monkeypatch):
    base = pd.Timestamp("2024-01-01T00:00:00Z").timestamp()
    rates = [_rate(base + i * 3600, 100 + i) for i in range(15)]
    for index in (0, 9, 12, 13):
        rates[index]["high"] = float("nan")
    _install_ready_provider(monkeypatch, rates)
    frame = candles.fetch_history_frame("BTCUSD", "H1", 8, as_of="2024-01-01T13:30:00Z")
    assert frame.attrs["invalid_candle_epochs"] == (base + 9 * 3600, base + 12 * 3600)


def test_fetch_history_frame_cleans_malformed_and_out_of_order_rows(monkeypatch):
    base = pd.Timestamp("2024-01-01T00:00:00Z").timestamp()
    rates = [_rate(base + index * 3600, 100.0 + index) for index in range(9)]
    rates[1]["close"] = "malformed"
    rates[2]["low"] = rates[2]["high"] + 1.0
    rates[6], rates[7] = rates[7], rates[6]
    _install_ready_provider(monkeypatch, rates)

    frame = candles.fetch_history_frame(
        "BTCUSD",
        "H1",
        9,
        include_incomplete=True,
    )

    assert frame["time"].is_monotonic_increasing
    assert frame["time"].is_unique
    assert frame["time"].tolist() == [
        base,
        base + 3 * 3600,
        base + 4 * 3600,
        base + 5 * 3600,
        base + 6 * 3600,
        base + 7 * 3600,
        base + 8 * 3600,
    ]
    warnings = frame.attrs["warnings"]
    assert any("non-finite time/OHLC values" in warning for warning in warnings)
    assert any("inconsistent OHLC ranges" in warning for warning in warnings)
    assert any("Sorted candle rows by timestamp" in warning for warning in warnings)
    diagnostics = frame.attrs["history_quality"]
    assert diagnostics["quality_rows_removed"] == 2
    assert diagnostics["warnings"] == warnings


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"as_of": "bad"}, "Invalid as_of time"),
        (
            {"as_of": "2026-08-01", "start": "2026-07-01"},
            "as_of cannot be combined",
        ),
    ],
)
def test_fetch_history_frame_validates_time_bounds(kwargs, message):
    with pytest.raises(RuntimeError, match=message):
        candles.fetch_history_frame("EURUSD", "H1", 5, **kwargs)


def test_fetch_history_frame_reports_readiness_and_empty_data(monkeypatch):
    monkeypatch.setattr(candles, "resolve_broker_symbol_name", lambda symbol: symbol)
    monkeypatch.setattr(candles, "get_symbol_info_cached", lambda _symbol: None)

    @contextmanager
    def unavailable(*_args, **_kwargs):
        yield "symbol unavailable", None

    monkeypatch.setattr(candles, "_symbol_ready_guard", unavailable)
    with pytest.raises(RuntimeError, match="symbol unavailable"):
        candles.fetch_history_frame("EURUSD", "H1", 5)

    @contextmanager
    def ready(*_args, **_kwargs):
        yield None, SimpleNamespace(visible=True)

    monkeypatch.setattr(candles, "_symbol_ready_guard", ready)
    monkeypatch.setattr(
        candles, "_fetch_rates_with_warmup", lambda *_args, **_kwargs: ([], None)
    )
    with pytest.raises(ValueError, match="No data is available"):
        candles.fetch_history_frame("EURUSD", "H1", 5)


_HOUR = 3600


def _terminal(monkeypatch, *, last_bars, quote_bar=16, chart_mode=0):
    """A terminal whose answers end at the given hours, one per request, then at the last one."""
    today = pd.Timestamp("2026-12-23T00:00:00Z").timestamp()
    answers, waits = iter(last_bars), []
    clock = SimpleNamespace(
        time=lambda: today + 16.5 * _HOUR, monotonic=lambda: sum(waits), sleep=waits.append,
    )
    monkeypatch.setattr(candles, "time", clock)
    gateway = Mock()
    gateway.symbols_get.return_value = [SimpleNamespace(name="GBPUSD")]
    gateway.symbol_info.return_value = SimpleNamespace(visible=True, chart_mode=chart_mode)
    gateway.symbol_info_tick.return_value = SimpleNamespace(time=today + quote_bar * _HOUR + 60, bid=1.0, ask=1.0)

    def copy_rates_from(symbol, timeframe, to_date, count):
        last = next(answers, last_bars[-1])
        return [_rate(today + (last - age) * _HOUR, 100 + last - age) for age in range(count - 1, -1, -1)]

    gateway.copy_rates_from.side_effect = copy_rates_from
    return gateway, today, waits


def test_history_waits_until_the_terminal_has_loaded_recent_bars(monkeypatch):
    gateway, today, waits = _terminal(monkeypatch, last_bars=[7, 7, 16])
    frame = candles.fetch_history_frame("GBPUSD", "H1", 5, include_incomplete=True, gateway=gateway)
    # The terminal first repeats its local history, which ends nine hours ago.
    assert frame["time"].iloc[-1] == today + 16 * _HOUR
    assert len(frame) == 5
    assert waits == [candles.HISTORY_SYNC_POLL] * 2
    assert frame.attrs["warnings"] == []


@pytest.mark.parametrize(("last_bar", "quote_bar", "chart_mode"), [
    (16, 16, 0),  # up to date
    (7, 7, 0),  # closed since 08:00, so the last quote belongs to the last bar
    (7, 16, 1),  # bars from trades can pause while quotes go on
])
def test_complete_history_is_returned_without_waiting(monkeypatch, last_bar, quote_bar, chart_mode):
    gateway, today, waits = _terminal(
        monkeypatch, last_bars=[last_bar], quote_bar=quote_bar, chart_mode=chart_mode,
    )
    frame = candles.fetch_history_frame("GBPUSD", "H1", 5, include_incomplete=True, gateway=gateway)
    assert frame["time"].iloc[-1] == today + last_bar * _HOUR
    assert waits == []
    assert frame.attrs["warnings"] == []


def test_history_that_stays_behind_the_quotes_is_reported(monkeypatch):
    gateway, today, waits = _terminal(monkeypatch, last_bars=[7])
    frame = candles.fetch_history_frame("GBPUSD", "H1", 5, gateway=gateway)
    assert frame["time"].iloc[-1] == today + 7 * _HOUR
    assert sum(waits) == pytest.approx(candles.HISTORY_SYNC_TIMEOUT, abs=candles.HISTORY_SYNC_POLL)
    (warning,) = frame.attrs["warnings"]
    assert "2026-12-23T16:01" in warning and "2026-12-23T07:00" in warning
    assert frame.attrs["history_quality"]["warnings"] == [warning]


@pytest.mark.parametrize(("newest", "reported"), [
    (0, False),  # today's bar is forming
    (-1, False),  # today has no bar yet, but yesterday is complete
    (-2, True),  # yesterday is missing
])
def test_missing_day_is_reported_while_quotes_go_on(monkeypatch, newest, reported):
    gateway, today, _waits = _terminal(monkeypatch, last_bars=[0])
    gateway.copy_rates_from.side_effect = lambda _symbol, _timeframe, _until, count: [
        _rate(today + (newest - age) * 24 * _HOUR, 100 + newest - age) for age in range(count - 1, -1, -1)
    ]
    frame = candles.fetch_history_frame("GBPUSD", "D1", 3, gateway=gateway)
    assert any("latest D1 bar" in text for text in frame.attrs["warnings"]) is reported


def test_history_before_a_past_date_does_not_ask_for_quotes(monkeypatch):
    gateway, today, waits = _terminal(monkeypatch, last_bars=[7])
    candles.fetch_history_frame("GBPUSD", "H1", 3, as_of="2026-12-23T08:00Z", gateway=gateway)
    gateway.symbol_info_tick.assert_not_called()
    assert waits == []


@pytest.mark.parametrize(("since", "last_bar", "waits_for_more"), [
    (-48, 16, False),  # the page is full two days before the newest bar
    (4, 7, True),  # the page is not full, so newer bars may still arrive
])
def test_only_a_page_that_reaches_the_newest_bar_waits_for_it(monkeypatch, since, last_bar, waits_for_more):
    gateway, today, waits = _terminal(monkeypatch, last_bars=[last_bar])
    gateway.copy_rates_range.side_effect = lambda _symbol, _timeframe, first, last: [
        _rate(today + hour * _HOUR, 100 + hour) for hour in range(-60, last_bar + 1)
        if first.timestamp() <= today + hour * _HOUR <= last.timestamp()
    ]
    start = pd.Timestamp(today + since * _HOUR, unit="s", tz="UTC").isoformat()
    frame = candles.fetch_history_frame("GBPUSD", "H1", 5, start=start, gateway=gateway)
    assert frame["time"].iloc[0] == today + since * _HOUR
    assert bool(waits) is waits_for_more
    assert bool(frame.attrs["warnings"]) is waits_for_more
