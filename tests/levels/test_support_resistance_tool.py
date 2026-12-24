"""support_resistance_levels from the call to the public answer."""

import inspect
import re

import pytest

from mtdata.core.pivot import (
    confluence_levels,
    pivot_compute_points,
    support_resistance_levels,
)
from mtdata.utils.mt5 import MT5ConnectionError
from mtdata.utils.time import format_epoch_utc

from ._terminal import Terminal, legs


@pytest.fixture
def waves(mt5_module, monkeypatch):
    """A price that swings between 1000 and 1100 for months, in the middle of a rise."""
    turns = [1_000, 1_100] * 20 + [1_050]
    return Terminal(legs(turns, bars=60), step=900).plug_in(mt5_module, monkeypatch)


def _levels(symbol="BTCUSD", **settings):
    return support_resistance_levels.__wrapped__(symbol, **settings)


def _rows(result):
    return [row for name in ("supports", "resistances", "ranges") for row in result[name]]


def test_levels_are_compared_with_the_bid(mt5_module, monkeypatch):
    """Bars are bid prices. The middle of a wide spread put a level on the wrong side."""
    closes = legs([102, 100.02, 102, 100.02, 102, 99.90], bars=20)
    terminal = Terminal(closes, spread=0.40).plug_in(mt5_module, monkeypatch)
    result = _levels()
    assert result["current_price"] == 99.90
    assert (result["current_price_source"], result["price_basis"]) == ("live_tick_bid", "bid")
    assert result["spread"] == 0.40  # and not 0.3999999999999915
    (level,) = [row for row in _rows(result) if abs(row["value"] - 100.02) < 0.01]
    assert level["type"] == "resistance" and level["distance_pct"] > 0
    assert terminal.ask > level["value"]


@pytest.mark.parametrize("tool", [support_resistance_levels, confluence_levels, pivot_compute_points])
def test_live_quote_needs_no_ticks(waves, tool):
    """Every call used to load 15 minutes of ticks, 35,000 for BTCUSD, to check a quote that was seconds old."""
    result = tool.__wrapped__("BTCUSD")
    assert "live_tick_bid" in (result.get("current_price_source"), result.get("reference_price_source"))
    assert {kind for kind, *_ in waves.requests} == {"bars"}


def test_unusable_quote_falls_back_to_the_last_close(waves):
    waves.quoted = False
    result = _levels()
    last = waves.timeframe("H1").iloc[-5]
    assert result["current_price_source"] == "last_completed_bar_close" and "spread" not in result
    assert result["warnings"][0]["code"] == "reference_price_fallback_last_close"
    assert result["scan_window"]["end"] >= str(format_epoch_utc(last["time"]))[:16]


def test_quote_of_a_hidden_symbol_is_read_after_it_was_selected(waves, mt5_module):
    waves.info.visible = False
    selected = []
    mt5_module.symbol_select.side_effect = lambda _name, on=True: selected.append(bool(on)) or True
    mt5_module.symbol_info_tick.side_effect = (
        lambda name: waves.symbol_info_tick(name) if selected[-1:] == [True] else None
    )
    assert _levels()["current_price_source"] == "live_tick_bid"


@pytest.mark.parametrize("timeframe", ["H1", "auto"])
def test_answer_lists_facts_about_each_level(waves, timeframe):
    result = _levels(timeframe=timeframe, detail="standard")
    support, resistance = result["supports"][0], result["resistances"][0]
    assert support["value"] == pytest.approx(1_000, abs=5) and resistance["value"] == pytest.approx(1_100, abs=5)
    facts = {
        "type", "value", "zone_low", "zone_high", "distance_pct", "distance_atr", "touches", "first_touch",
        "last_touch", "status", "crossings", "side",
    }
    optional = {"last_crossing"} | ({"source_timeframes"} if timeframe == "auto" else set())
    for row in _rows(result):
        assert facts <= set(row) | {"side"} and set(row) <= facts | optional
        assert row["first_touch"] <= row["last_touch"]
    assert result["lookback_bars"] == 500
    assert ("per_timeframe" in result) is (timeframe == "auto")
    assert "as often as at any other price" in result["note"]


def test_detail_levels_build_on_each_other(waves):
    compact, standard, full = (_levels(detail=detail) for detail in ("compact", "standard", "full"))
    assert "first_touch" not in compact["supports"][0] and "first_touch" in standard["supports"][0]
    assert "fibonacci" not in compact and "fibonacci" not in standard and "fibonacci" in full
    assert "note" not in compact
    assert [row["value"] for row in compact["supports"]] == [row["value"] for row in full["supports"]]


def test_prices_have_the_digits_of_the_symbol(waves):
    waves.info.digits = 1
    result = _levels(detail="full")
    for row in _rows(result):
        for key in ("value", "zone_low", "zone_high"):
            assert row[key] == round(row[key], 1)
    assert result["price_precision"] == 1


def test_text_shows_the_edges_of_each_zone(waves):
    rows = _levels()["supports"]
    text = support_resistance_levels("BTCUSD")
    header = re.search(r"supports\[\d+\]\{(.*?)\}", text).group(1).split(",")
    assert {"zone_low", "zone_high", "touches", "status", "crossings"} <= set(header)
    first = text.split("supports[")[1].splitlines()[1].strip().split(",")
    assert float(first[header.index("zone_low")]) == rows[0]["zone_low"]


def test_public_answer_repeats_nothing(waves):
    answer = support_resistance_levels("BTCUSD", json=True)
    for name in (
        "limit", "level_counts", "mode", "method", "score_basis", "units", "role_note", "structure_as_of",
        "current_price_time_basis", "reference_quote_as_of", "level_scan_note", "detail",
    ):
        assert name not in answer
    for name in ("current_price", "price_basis", "supports", "resistances", "ranges", "tolerance", "scan_window"):
        assert name in answer


@pytest.mark.parametrize("timeframe", ["H1", "auto"])
def test_empty_side_is_explained_even_without_a_quote(waves, timeframe):
    waves.quoted = False
    answer = support_resistance_levels("BTCUSD", timeframe=timeframe, max_distance_pct=0.5, json=True)
    assert answer["supports"] == answer["resistances"] == []
    codes = [item["code"] for item in answer["warnings"]]
    assert {"no_support_levels", "no_resistance_levels", "reference_price_fallback_last_close"} <= set(codes)


def _failing(monkeypatch, failures):
    from mtdata.core import level_inputs

    load = level_inputs._fetch_history

    def fetch(symbol, timeframe, *args, **kwargs):
        if timeframe in failures:
            raise failures[timeframe]
        return load(symbol, timeframe, *args, **kwargs)

    monkeypatch.setattr(level_inputs, "_fetch_history", fetch)


def test_auto_goes_on_without_a_timeframe_that_failed(waves, monkeypatch):
    _failing(monkeypatch, {"H1": RuntimeError("history unavailable")})
    result = _levels(timeframe="auto")
    assert result["success"] is True
    (warning,) = [item for item in result["warnings"] if item["code"] == "timeframe_failed"]
    assert warning["timeframe"] == "H1" and "history unavailable" in warning["message"]
    assert result["atr_timeframe"] == "M15"


@pytest.mark.parametrize(("failure", "code"), [
    (RuntimeError("boom"), "history_unavailable"), (MT5ConnectionError("No IPC connection"), "mt5_connection_error"),
])
@pytest.mark.parametrize("timeframe", ["H1", "auto"])
def test_failed_history_says_what_to_do(waves, monkeypatch, timeframe, failure, code):
    _failing(monkeypatch, dict.fromkeys(("M15", "H1", "H4", "D1"), failure))
    result = _levels(timeframe=timeframe)
    assert result["error_code"] == code and str(failure) in result["error"]
    assert "Retry the request" not in result["remediation"]


def test_period_without_bars_is_no_data(waves):
    result = _levels(start="1990-01-01", end="1990-02-01")
    assert result["error_code"] == "no_data" and "period" in result["remediation"]


def test_symbol_can_be_written_differently(waves):
    waves.info.name = "BTC/USD.x"
    result = _levels("btc/usd.x")
    assert result["symbol"] == "BTC/USD.x" and result["symbol_input"] == "btc/usd.x"


def test_whole_numbers_may_be_written_as_text(waves):
    assert _levels(lookback="50.0", min_touches="2e0")["lookback_bars"] == 50


def test_default_lookback_and_tolerance_follow_the_measurements():
    parameters = inspect.signature(support_resistance_levels.__wrapped__).parameters
    defaults = {name: item.default for name, item in parameters.items()}
    assert defaults["lookback"] == 500
    assert defaults["tolerance_pct"] is None and defaults["max_distance_pct"] is None
    assert not {"reaction_bars", "adx_period", "decay_half_life_bars", "volume_weighting"} & set(defaults)


def test_command_line_explains_removed_options(monkeypatch, capsys):
    from mtdata.core.cli import api

    arguments = ["support_resistance_levels", "BTCUSD", "--adx-period", "14", "--json"]
    monkeypatch.setattr("sys.argv", ["mtdata-cli", *arguments])
    with pytest.raises(SystemExit):
        api.main()
    assert "leave this option out" in capsys.readouterr().out


def test_description_says_that_levels_are_no_signal():
    """Agents read it before they use the tool."""
    text = " ".join(support_resistance_levels.__wrapped__.__doc__.split())
    assert "not a signal" in text and "47.5%" in text
