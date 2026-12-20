from inspect import unwrap
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from mtdata.core.symbols import catalog, scan
from mtdata.utils import mt5


def test_metadata_fallback_keeps_normalized_quote_time_on_server_clock(monkeypatch):
    monkeypatch.setattr(mt5, "_valid_cached_timestamp_mode", lambda *_: "server_clock")
    monkeypatch.setattr(mt5, "_server_epoch_to_utc", lambda t: t - 7200)
    info = SimpleNamespace(name="EURUSD", digits=5, time=1_704_110_400)
    with (
        patch.object(catalog, "create_mt5_gateway") as create,
        patch("mtdata.utils.mt5._ensure_symbol_ready"),
        patch.object(catalog, "resolve_broker_symbol_name", return_value="EURUSD"),
        patch.object(catalog, "resolve_quote_tick", return_value=(None, {})),
    ):
        create.return_value.symbol_info.return_value = info
        result = unwrap(catalog.symbols_describe)("EURUSD", detail="full")
    assert result["details"]["time_epoch"] == 1_704_110_400


@pytest.mark.parametrize("detail", ["compact", "standard", "summary", "full"])
def test_symbol_changes_use_observed_prices_and_keep_the_submission_blocker(detail):
    info = SimpleNamespace(name="EURUSD", digits=2, session_close=1.102, session_open=1.103)
    quote = {"time": 1_704_110_400, "bid": 1.104, "ask": 1.115}
    source = {"send_path_tick_fresh": False, "send_path_freshness_error": "Stale submission tick"}
    with (
        patch.object(catalog, "create_mt5_gateway") as create,
        patch("mtdata.utils.mt5._ensure_symbol_ready"),
        patch.object(catalog, "resolve_broker_symbol_name", return_value="EURUSD"),
        patch.object(catalog, "resolve_quote_tick", return_value=(quote, source)),
    ):
        create.return_value.symbol_info.return_value = info
        details = unwrap(catalog.symbols_describe)("EURUSD", detail=detail)["details"]
    assert details["price_change_pct"] == pytest.approx(100 * (1.104 - 1.102) / 1.102, abs=1e-6)
    assert details["price_change_current_price"] == 1.104
    assert details["price_change_reference_price"] == 1.102
    assert details["send_path_tick_fresh"] is False
    assert details["usable_for_live_trading"] is False


def _symbol(name, *, path="Forex\\Majors", visible=True, **metadata):
    return SimpleNamespace(name=name, path=path, description=name, visible=visible, **metadata)


def _list(symbols, **options):
    with patch.object(catalog, "create_mt5_gateway") as create:
        create.return_value.symbols_get.return_value = symbols
        create.return_value.account_info.return_value = None
        return unwrap(catalog.symbols_list)(**options)


@pytest.mark.parametrize("detail", ["summary", "compact", "standard", "full"])
def test_symbol_suggestions_respect_the_entire_search_universe(detail):
    result = _list([
        _symbol("EURUSD.a", visible=False, currency_profit="USD"),
        _symbol("EURUSD.b", path="Forex\\Other", currency_profit="USD"),
        _symbol("EURUSD.c", currency_profit="EUR"),
        _symbol("EURUSD.d", currency_profit="USD"),
    ], search_term="EUR/USD", search_mode="exact", universe="visible", group="Majors", currency="USD", detail=detail)
    assert result["universe_size"] == 1 and result["pagination"]["total"] == 0
    assert [item["symbol"] for item in result["suggestions"]] == ["EURUSD.d"]


@pytest.mark.parametrize("detail", ["summary", "compact", "standard", "full"])
@pytest.mark.parametrize("offset", [0, 2, 99])
def test_symbol_ambiguity_is_scoped_to_top_rank_not_current_page(detail, offset):
    result = _list(
        [_symbol("EURUSD.a"), _symbol("EURUSD.b"), _symbol("EURCHF")],
        search_term="EUR", limit=1, offset=offset, detail=detail,
    )
    assert result["ambiguous_match"] and "top_match" not in result
    assert result["match_candidates"] == ["EURUSD.a", "EURUSD.b"]
    assert result["pagination"]["total"] == 3


def test_case_insensitive_exact_match_preserves_distinct_broker_spellings():
    result = _list([_symbol("ABC"), _symbol("abc")], search_term="Abc", search_mode="exact")
    assert "top_match" not in result and result["match_candidates"] == ["ABC", "abc"]


def test_market_watch_requires_confirmed_visibility_across_catalog_groups_and_scans():
    symbols = [
        _symbol("EURUSD", visible=1, trade_mode=4), _symbol("GBPUSD", visible="false", trade_mode=4),
        _symbol("USDJPY", visible=2, trade_mode=4), _symbol("USDCHF", visible=None, trade_mode=4),
    ]
    assert _list(symbols)["count"] == 1
    groups = _list(symbols, list_mode="groups", universe="all")
    assert groups["data"][0]["visible_count"] == 1 and groups["data"][0]["symbol_count"] == 4
    all_rows = _list(symbols, universe="all", detail="full")["data"]
    assert next(r for r in all_rows if r["symbol"] == "GBPUSD").get("in_marketwatch") is None
    for group in (None, "Majors"):
        selected, _, error = scan._select_market_scan_symbols(symbols, group=group, universe="visible")
        assert not error and selected == symbols[:1]


@pytest.mark.parametrize("group", ["Stock\\Tech", "Stock/Tech"])
def test_group_paths_and_descriptions_are_not_collapsed_as_currency_pairs(group):
    symbol = _symbol("Example", path=f"{group}\\Example")
    symbol.description = "Oil/Gas"
    groups = _list([symbol], list_mode="groups", search_term="stock/tech", search_mode="exact")
    assert groups["data"][0]["group"] == "Stock\\Tech"
    matches = _list([symbol], search_term="stock/tech", search_mode="group")
    assert matches["data"][0]["symbol"] == "Example"
    assert _list([symbol], search_term="Oil/Gas", search_mode="description")["count"] == 1


def _describe(info, *, tick=None, detail="full"):
    with (
        patch.object(catalog, "create_mt5_gateway") as create,
        patch("mtdata.utils.mt5._ensure_symbol_ready"),
        patch.object(catalog, "resolve_broker_symbol_name", return_value=info.name),
        patch.object(catalog, "resolve_quote_tick", return_value=(tick, {})),
    ):
        create.return_value.symbol_info.return_value = info
        return unwrap(catalog.symbols_describe)(info.name, detail=detail)["details"]


@pytest.mark.parametrize("flag,expected", [(0, False), (1, True), (2, None), ("false", None), (float("nan"), None)])
def test_catalog_and_description_require_binary_spread_flags(flag, expected):
    info = _symbol("GBPUSD", spread_float=flag)
    for row in (_list([info], detail="full")["data"][0], _describe(info)):
        assert row.get("spread_is_floating") is expected


@pytest.mark.parametrize("mode", [True, -1, 1.5, "invalid", 2**32 + 1, float("inf")])
def test_invalid_filling_mask_does_not_claim_capabilities_or_hide_specs(mode):
    details = _describe(_symbol("GBPUSD", filling_mode=mode, trade_contract_size=100000), detail="standard")
    assert details["trade_contract_size"] == 100000
    assert "filling_mode_labels" not in details


@pytest.mark.parametrize("digits", [None, True, -1, 2.5, float("nan"), 99999, "bad"])
def test_unknown_price_precision_cannot_round_quotes_or_candles_to_integers(digits):
    info = _symbol("GBPUSD", digits=digits, point=.00001)
    quote = {"time": 1700000000, "bid": 1.23214, "ask": 1.23217}
    details = _describe(info, tick=quote)
    assert details.get("digits") is None and details["bid"] == quote["bid"]
    assert details["mid"] == 1.232155 and details["spread_pips"] == .3
    assert _list([info], detail="full")["data"][0].get("digits") is None
    assert mt5.symbol_price_digits(info, _symbol("other", digits=5)) == 5
    bar = {"time": 1700000000, "open": 1.21, "close": 1.22222}
    row, error = scan._project_market_scan_completed_bars(info, "H1", bar, {"close": 1.23})
    assert not error and scan._display_scan_row(row)["close"] == bar["close"]


@pytest.mark.parametrize("invalid", [None, True, "invalid", 1e30, float("nan"), 0])
def test_invalid_metadata_clock_never_supplies_quote_or_change(invalid):
    info = _symbol("GBPUSD", time=invalid, price_change=1.5, price_change_pct=2.5, session_close=1.0)
    details = _describe(info)
    assert details["quote_status"] == "unavailable" and details["usable_for_live_trading"] is False
    assert not {"time_epoch", "time", "price_change_pct"}.intersection(details)
    recovered = _describe(info, tick={"time": 1700000000, "bid": 1.02, "ask": 1.03})
    assert recovered["time_epoch"] == 1700000000 and recovered["price_change_pct"] == 2


@pytest.mark.parametrize("reported", [None, False, float("inf")])
def test_previous_close_is_not_reused_as_a_current_session_price(reported):
    info = _symbol("GBPUSD", session_close=1.2, session_open=1.3, price_change_pct=reported)
    details = _describe(info)
    assert details["session_open"] == 1.3 and details["session_close"] == 1.2
    assert "price_change_pct" not in details and "price_change_basis" not in details


def test_broker_percentage_is_independent_of_a_later_quote_without_a_baseline():
    info = _symbol("GBPUSD", time=1700000000, price_change_pct=0.)
    details = _describe(info, tick={"time": 1700000030, "bid": 1.3, "ask": 1.31})
    assert details["price_change_pct"] == 0 and details["bid"] == 1.3
    assert details["price_change_basis"] == "broker_reported_price_change"
    assert "price_change_current_price" not in details


@pytest.mark.parametrize("detail", ["compact", "summary", "standard", "full"])
def test_fresh_symbol_metadata_does_not_establish_a_tradable_quote(detail):
    info = _symbol("GBPUSD", time=catalog.time.time())
    details = _describe(info, detail=detail)
    assert details["time"] and details["quote_source"] == "mt5.symbol_info"
    assert details["quote_status"] == "unavailable" and details["usable_for_live_trading"] is False


def test_scan_recovers_stream_quote_when_cached_tick_read_raises(monkeypatch):
    now = 1700000000.
    monkeypatch.setattr(scan.time, "time", lambda: now)

    def fail(_):
        raise RuntimeError("cached tick unavailable")

    gateway = SimpleNamespace(
        COPY_TICKS_ALL=-1,
        symbol_info_tick=fail,
        copy_ticks_range=lambda *_: [{"time": now - 1, "bid": 1.1, "ask": 1.2}],
    )
    row, error = scan._build_market_scan_spread_row(_symbol("EURUSD"), gateway)
    assert error is None and row["bid"] == 1.1
    assert row["quote_source"] == "mt5.copy_ticks_range"
    assert row["send_path_tick_fresh"] is row["usable_for_live_trading"] is False
    scan._namespace_market_scan_quote_freshness(row)
    assert scan._market_scan_quote_exclusion_reason(row) == "submission_tick_not_fresh"


def test_scan_quote_alignment_keeps_subsecond_order_and_requires_every_clock(monkeypatch):
    monkeypatch.setattr(scan.time, "time", lambda: 1700000001.)
    rows = []
    for ms, name in [(1, "A"), (0, "B")]:
        quote = {"time_msc": 1700000000000 + ms, "bid": 1.2, "ask": 1.21}
        gateway = SimpleNamespace(symbol_info_tick=lambda _, tick=quote: tick)
        row, error = scan._build_market_scan_spread_row(_symbol(name), gateway)
        assert not error
        rows.append(row)
    summary = scan._market_scan_freshness_summary(scan._top_market_rows_with_data_context(
        "spread", rows, timeframe="H1",
    ))
    assert summary["quote_rank_comparable"] is False
    assert summary["data_as_of"] == summary["quote_as_of"] == "2023-11-14T22:13:20.001Z"
    assert summary["quote_as_of_range"]["oldest"] == "2023-11-14T22:13:20Z"
    rows[0].pop("quote_as_of")
    summary = scan._market_scan_freshness_summary(rows)
    assert summary["quote_time_alignment"]["status"] == "incomplete"
    assert summary["quote_rank_comparable"] is False


def test_describe_restores_originally_hidden_symbol():
    with (
        patch.object(catalog, "create_mt5_gateway") as create,
        patch.object(catalog, "resolve_broker_symbol_name", return_value="EURUSD"),
        patch.object(catalog, "resolve_quote_tick", return_value=(None, {})),
    ):
        gateway = create.return_value
        gateway.symbol_info.return_value = _symbol("EURUSD", visible=False)
        unwrap(catalog.symbols_describe)("EURUSD")
        gateway.symbol_select.assert_called_with("EURUSD", False)
