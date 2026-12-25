import pytest

from mtdata.core.symbols import scan
from tests.utils.test_symbols_market_scan_coverage import (
    _get_market_scan,
    _get_symbols_top_markets,
    _make_bars,
    _make_symbol,
)


@pytest.mark.parametrize("refresh", [False, True])
def test_scan_resolves_revisions_before_choosing_latest_completed_bars(monkeypatch, refresh):
    monkeypatch.setattr(scan.time, "time", lambda: 20000)
    monkeypatch.setattr(scan, "_ensure_symbol_ready", lambda *_: None)
    monkeypatch.setattr(scan, "closed_session_context", lambda *a, **kw: None)
    bars = [
        {"time": 16400, "close": 11}, {"time": 20000, "close": 90},
        {"time": 16400, "close": 12}, {"time": float("nan"), "close": 80},
        {"time": 12800, "close": 10},
    ]
    initial = [{"time": 2000, "close": 1}] if refresh else bars
    monkeypatch.setattr(scan, "_mt5_copy_rates_from_pos", lambda *_: initial)
    monkeypatch.setattr(scan, "_mt5_copy_rates_from", lambda *_: bars)
    result = scan._market_scan_completed_rates("EURUSD", timeframe="H1", mt5_timeframe=1, count=2)
    assert [bar["close"] for bar in result] == [10, 12]


@pytest.mark.parametrize("tail, expected", [([104, 105], None), ([103, 104, 105], 103.25)])
def test_scan_indicators_restart_after_missing_close(monkeypatch, tail, expected):
    bars = _make_bars([107, 98, 99, 99, float("nan"), 101, *tail])
    monkeypatch.setattr(scan, "_market_scan_completed_rates", lambda *a, **kw: bars)
    row, error = scan._build_market_scan_signal_row(
        _make_symbol("EURUSD", digits=2), timeframe="H1", mt5_timeframe=1, lookback=10, rsi_length=3,
        sma_period=4, include_rsi=True, include_sma=True,
    )
    assert error is None
    assert row["rsi"] == (None if expected is None else 100)
    assert row["sma_value"] == expected


@pytest.fixture
def scan_prices(monkeypatch):
    prices = {"AAA": [100, 101.0000001], "BBB": [100, 101.0000002]}
    monkeypatch.setattr(scan.mt5, "symbols_get", lambda *_a, **_k: [_make_symbol(name, digits=7) for name in prices])
    monkeypatch.setattr(scan.mt5, "SYMBOL_TRADE_MODE_DISABLED", 0, raising=False)
    monkeypatch.setattr(scan, "_extract_group_path_util", lambda symbol: symbol.path)
    monkeypatch.setattr(scan, "_market_scan_completed_rates", lambda name, **kw: _make_bars(prices[name]))
    monkeypatch.setattr(scan, "_build_market_scan_spread_row", lambda symbol, *a, **kw: (
        {"symbol": symbol.name, "mid": 101}, None,
    ))
    return prices


def test_scan_and_leaderboard_choose_winner_before_rounding(scan_prices):
    leaders = _get_symbols_top_markets()(rank_by="price_change", limit=1, universe="visible")
    results = _get_market_scan()(symbols="AAA,BBB", rank_by="price_change", limit=1, detail="full")
    for row in (leaders["data"][0], results["data"][0]):
        assert row["symbol"] == "BBB"
        assert row["price_change_pct"] == 1
        assert "_price_digits" not in row
    excluded = _get_market_scan()(symbols="AAA,BBB", max_price_change_pct=1)
    assert excluded["status"] == "no_matches"


@pytest.mark.parametrize("detail", ["compact", "full"])
@pytest.mark.parametrize("usable", [True, False])
def test_scan_gap_warning_compares_raw_returned_prices_only(monkeypatch, scan_prices, detail, usable):
    scan_prices.update(AAA=[100, 100.15], BBB=[100, 100.14999999])
    bids = {"AAA": 100.300225, "BBB": 100.3}  # 0.15% and a little less above the last close
    monkeypatch.setattr(scan, "_build_market_scan_spread_row", lambda symbol, *a, **kw: (
        {"symbol": symbol.name, "bid": bids[symbol.name], "usable_for_live_trading": usable}, None,
    ))
    for offset in (0, 1):
        result = _get_market_scan()(limit=1, offset=offset, detail=detail)
        assert result["data"][0]["price_change_pct"] == .15
        warnings = " ".join(result.get("warnings", []))
        assert ("abs_live_price_change_pct" in warnings) == (usable and offset == 0)


def test_sampling_duration_uses_budget_clock_when_wall_clock_jumps(monkeypatch, scan_prices):
    from types import SimpleNamespace

    wall = iter([1700000000.125, 1700000060.375])
    elapsed = iter([1.0, 1.25])
    monkeypatch.setattr(scan, "broker_now_epoch", lambda: next(wall, 1700000061))
    monkeypatch.setattr(scan, "time", SimpleNamespace(perf_counter=lambda: next(elapsed, 2.0)))
    result = _get_symbols_top_markets()(rank_by="spread", universe="visible", scan_budget_seconds=0)
    window = result["sampling_window"]
    assert window["started_at"] == "2023-11-14T22:13:20.125Z"
    assert window["ended_at"] == "2023-11-14T22:14:20.375Z"
    assert window["duration_seconds"] == .25


def test_scan_sma_filter_compares_unrounded_average(scan_prices):
    scan_prices["AAA"] = [100.0000001, 100, 100.0000001]
    result = _get_market_scan()(symbols="AAA", sma_period=3, lookback=3, price_vs_sma="above")
    assert result["data"][0]["symbol"] == "AAA"


def test_scan_indicators_remain_scale_invariant_for_large_finite_prices(scan_prices):
    scan_prices["AAA"] = [1, 11, 1, 11, 1, 11]
    scan_prices["BBB"] = [value * 1e307 for value in scan_prices["AAA"]]
    result = _get_market_scan()(symbols="AAA,BBB", detail="full", rsi_length=4, sma_period=4)
    assert result["ranking_complete"]
    for row in result["data"]:
        assert row["rsi"] == 62.5
        assert row["sma_distance_pct"] == pytest.approx(100 * 5 / 6)
        assert row["sma_value"] == pytest.approx(6 if row["symbol"] == "AAA" else 6e307)


@pytest.mark.parametrize("option, winner", [("rsi_above", "AAA"), ("rsi_below", "BBB")])
def test_rsi_filters_exclude_equality_and_keep_unrounded_neighbors(scan_prices, option, winner):
    scan_prices.update(AAA=[100, 101, 100.0000001], BBB=[100, 101, 99.9999999], CCC=[100, 101, 100])
    result = _get_market_scan()(rsi_length=2, **{option: 50})
    assert [(row["symbol"], row["rsi"]) for row in result["data"]] == [(winner, 50)]
    equality = _get_market_scan()(symbols="CCC", rsi_length=2, **{option: "50"})
    assert equality["status"] == "no_matches" and equality["ranking_complete"]


def test_aliases_share_one_rank_and_keep_broker_spelling(scan_prices):
    from mtdata.core.radar import MarketRadarRequest, run_market_radar

    scan_prices["Euro.m"] = [100, 99]
    symbols = "EURO-M,BBB,EURO.M"
    result = _get_market_scan()(symbols=symbols)
    assert result["universe_size"] == result["count"] == 2
    assert result["symbol_aliases"] == {"EURO-M": "Euro.m", "EURO.M": "Euro.m"}
    radar = run_market_radar(MarketRadarRequest(symbols=symbols), call_section=lambda *a: result)
    assert [row["symbol"] for row in radar["rows"]] == ["Euro.m", "BBB"]
    assert "missing_symbols" not in radar


def test_scan_reports_all_unknown_names_to_watchlist_consumers(scan_prices):
    result = _get_market_scan()(symbols="UNKNOWN,NOSUCH")
    assert result["success"] is False
    assert result["details"]["missing_symbols"] == ["UNKNOWN", "NOSUCH"]


def test_compact_scan_preserves_quote_only_staleness_on_radar_pages(monkeypatch, scan_prices):
    from mtdata.core.radar import MarketRadarRequest, run_market_radar

    monkeypatch.setattr(scan, "_build_market_scan_spread_row", lambda s, *a, **kw: ({
        "symbol": s.name, "data_stale": s.name == "AAA", "usable_for_live_trading": s.name != "AAA",
        "usable_for_live_trading_basis": "submission_tick_freshness_required" if s.name == "AAA" else None,
    }, None))
    monkeypatch.setattr(scan, "_market_scan_bar_freshness_fields", lambda *a, **kw: {"bar_stale": False})
    radar = run_market_radar(
        MarketRadarRequest(symbols="AAA,BBB", limit=1),
        call_section=lambda _, kwargs: _get_market_scan()(**kwargs),
    )
    assert radar["stale_rows"] == radar["page_freshness"]["stale_rows"] == 1
    assert radar["page_freshness"]["stale_bar_rows"] == 0
    assert radar["rows"][0]["quote_usable_for_live_trading_basis"] == "submission_tick_freshness_required"


def test_scan_separates_exact_names_from_ambiguous_aliases(scan_prices):
    scan_prices["aaa"] = [100, 105]
    result = _get_market_scan()(symbols="AAA,aaa,AAA,Aaa,A-AA,NOPE")
    assert [row["symbol"] for row in result["data"]] == ["aaa", "AAA"]
    assert result["missing_symbols"] == ["NOPE"]
    assert result["ambiguous_symbols"] == {"Aaa": ["AAA", "aaa"], "A-AA": ["AAA", "aaa"]}
    assert result["partial_failure"] and not result["ranking_complete"]
    for names, partial in [("Aaa", True), ("BBB,Aaa", False)]:
        failed = _get_market_scan()(symbols=names, allow_partial=partial)
        assert failed["error_code"] == "ambiguous_symbols"
        assert failed["details"]["ambiguous_symbols"] == {"Aaa": ["AAA", "aaa"]}
        assert failed["details"]["missing_symbols"] == []


def test_disabled_exact_symbol_does_not_redirect_to_a_tradable_alias(monkeypatch, scan_prices):
    monkeypatch.setattr(scan.mt5, "symbols_get", lambda: [
        _make_symbol("aaa", trade_mode=0), _make_symbol("AAA"), _make_symbol("BBB"),
    ])
    result = _get_market_scan()(symbols="aaa,BBB")
    assert [row["symbol"] for row in result["data"]] == ["BBB"]
    assert result["ineligible_symbols"] == ["aaa"] and not result.get("missing_symbols")
    assert _get_market_scan()(symbols="aaa")["error_code"] == "ineligible_symbols"


@pytest.mark.parametrize("invalid", [None, True, "0", "disabled", "not full", 1.5, -1, 5])
def test_only_confirmed_trade_modes_enter_scans(monkeypatch, scan_prices, invalid):
    monkeypatch.setattr(scan.mt5, "SYMBOL_TRADE_MODE_DISABLED", None, raising=False)
    monkeypatch.setattr(scan.mt5, "symbols_get", lambda: [
        _make_symbol("AAA", trade_mode=invalid), _make_symbol("BBB", trade_mode="close only"),
    ])
    top = _get_symbols_top_markets()(universe="visible", rank_by="tick_volume")
    assert top["tradable_symbol_count"] == 1
    assert [row["symbol"] for row in top["data"]] == ["BBB"]
    result = _get_market_scan()(symbols="AAA,BBB")
    assert result["ineligible_symbols"] == ["AAA"]
    assert result["success"] and result["ranking_complete"] is False


@pytest.mark.parametrize("visibility", [None, "false", 2, False])
def test_unverified_visibility_and_activation_errors_are_local(monkeypatch, scan_prices, visibility):
    monkeypatch.setattr(scan.mt5, "symbols_get", lambda: [
        _make_symbol("AAA", visible=visibility), _make_symbol("BBB"),
    ])
    activations = []

    def fail(name, **kwargs):
        activations.append(name)
        raise RuntimeError("selection failed")

    monkeypatch.setattr(scan, "_symbol_ready_guard", fail)
    result = _get_market_scan()(symbols="AAA,BBB")
    assert result["success"] and result["failed_symbols"][0]["symbol"] == "AAA"
    top = _get_symbols_top_markets()(universe="all", rank_by="all")
    assert top["success"] and set(top["evaluation_failures"]) == {"volume", "spread", "price_change"}
    assert {row["symbol"] for row in top["data"]} == {"BBB"}
    assert activations == (["AAA", "AAA"] if visibility is False else [])


@pytest.mark.parametrize("usable", [False, None])
def test_live_leaderboard_requires_explicit_quote_readiness(scan_prices, monkeypatch, usable):
    monkeypatch.setattr(scan, "_build_market_scan_spread_row", lambda symbol, *a, **kw: (
        {"symbol": symbol.name, "bid": 199 if symbol.name == "AAA" else 102,
         "usable_for_live_trading": usable if symbol.name == "AAA" else True}, None,
    ))
    result = _get_symbols_top_markets()(rank_by="live_price_change", universe="visible")
    assert [row["symbol"] for row in result["data"]] == ["BBB"]
    assert result["ranking_complete"] is False
    assert result["evaluation_failures"]["price_change"]["count"] == 1
    del scan_prices["BBB"]
    failed = _get_symbols_top_markets()(rank_by="abs_live_price_change", universe="visible")
    assert failed["success"] is False
    assert failed["error_code"] == "market_scan_incomplete"


@pytest.mark.parametrize("order, offset, limit, complete", [
    ("desc", 1, 1, True), ("asc", 0, 1, True), ("desc", 0, 1, True),
])
def test_skipped_pages_and_signed_losers_do_not_imply_freshness_cuts(scan_prices, order, offset, limit, complete):
    scan_prices.update(AAA=[100, 90], BBB=[100, 101], CCC=[100, 100])
    result = _get_market_scan()(
        symbols="AAA,BBB,CCC", rank_by="price_change", rank_order=order, offset=offset, limit=limit,
    )
    assert result["ranking_complete"] is complete


def test_freshness_cut_is_compared_to_last_qualifying_mover(monkeypatch, scan_prices):
    scan_prices["CCC"] = [100, 100]
    monkeypatch.setattr(scan, "_build_market_scan_bar_row", lambda symbol, **kw: ({
        "symbol": symbol.name, "bar_stale": symbol.name == "CCC",
        "price_change_pct": {"AAA": 10, "BBB": 1, "CCC": 5}[symbol.name],
    }, None))
    result = _get_symbols_top_markets()(rank_by="price_change", universe="visible", limit=2)
    assert [row["symbol"] for row in result["data"]] == ["AAA", "BBB"]
    assert result["ranking_complete"] is False


def test_bar_leaders_are_independent_of_optional_quote_freshness(monkeypatch, scan_prices):
    monkeypatch.setattr(scan, "_build_market_scan_spread_row", lambda s, *a, **kw: ({
        "symbol": s.name, "data_stale": s.name == "BBB", "spread_valid": True, "spread_pct": .01,
    }, None))
    monkeypatch.setattr(scan, "_market_scan_completed_rates", lambda name, **kw: _make_bars(
        scan_prices[name], tick_volume=100 if name == "BBB" else 50,
    ))
    top = _get_symbols_top_markets()
    combined = top(rank_by="all", universe="visible", limit=1)
    assert [row["symbol"] for row in combined["data"]] == ["AAA", "BBB", "BBB", "BBB"]
    for metric in ("tick_volume", "price_change", "abs_price_change"):
        assert top(rank_by=metric, limit=1)["data"][0]["symbol"] == "BBB"


def test_exact_volume_order_and_freshness_displacement_across_rankings(monkeypatch, scan_prices):
    stale = False

    def history(name, **kwargs):
        bars = _make_bars(scan_prices[name])
        bars[-1]["tick_volume"] = 2**53 + int(name == "BBB")
        return bars

    monkeypatch.setattr(scan, "_market_scan_completed_rates", history)
    monkeypatch.setattr(scan, "_market_scan_bar_freshness_fields", lambda *a, symbol, **kw: {
        "bar_stale": stale and symbol.name == "BBB",
    })
    for stale in (False, True):
        for tool in (_get_market_scan(), _get_symbols_top_markets()):
            result = tool(rank_by="tick_volume", universe="visible", limit=1)
            assert result["data"][0]["symbol"] == ("AAA" if stale else "BBB")
            assert result["ranking_complete"] is not stale


@pytest.mark.parametrize("metric", ["gap_pct", "rsi", "spread_pct"])
def test_metric_precedence_discloses_displaced_candidates(monkeypatch, scan_prices, metric):
    monkeypatch.setattr(scan, "_build_market_scan_signal_row", lambda s, **kw: ({
        "bar_stale": s.name == "BBB", metric: 2 if s.name == "BBB" else 1, "spread_valid": True,
    }, None))
    result = _get_market_scan()(rank_by=metric, rank_order="desc", limit=1, quote_usable_only=False)
    assert result["data"][0]["symbol"] == "AAA"
    assert not result["ranking_complete"]


@pytest.mark.parametrize("invalid", [None, -1, True, 100.75])
def test_unobserved_tick_counts_do_not_enter_volume_rankings(monkeypatch, scan_prices, invalid):
    def history(symbol, **kwargs):
        bars = _make_bars(scan_prices[symbol])
        bars[-1].pop("real_volume")
        bars[-1]["tick_volume"] = invalid if symbol == "AAA" else 0
        return bars

    monkeypatch.setattr(scan, "_market_scan_completed_rates", history)
    top = _get_symbols_top_markets()
    volume = top(rank_by="tick_volume", universe="visible")
    assert volume["available_count"] == 1
    assert volume["data"][0]["symbol"] == "BBB"
    assert volume["evaluation_failures"]["volume"]["count"] == 1
    assert top(rank_by="price_change", universe="visible")["available_count"] == 2


@pytest.mark.parametrize("invalid", [None, False, -1, 0, float("inf"), 120])
@pytest.mark.parametrize("index", [-1, -2])
def test_unverified_closes_are_excluded_only_from_dependent_metrics(monkeypatch, scan_prices, invalid, index):
    def history(name, **kwargs):
        bars = _make_bars(scan_prices[name])
        if name == "AAA":
            bars[index].update(close=invalid, low=90, high=110)
        return bars

    monkeypatch.setattr(scan, "_market_scan_completed_rates", history)
    result = _get_symbols_top_markets()(rank_by="all", universe="visible")
    assert result["available_counts"]["highest_tick_volume"] == 2
    assert result["available_counts"]["highest_price_change_pct"] == 1
    assert set(result["evaluation_failures"]) == {"price_change"}
    assert result["ranking_complete"] is False
    movers = _get_market_scan()(symbols="AAA,BBB")
    assert [row["symbol"] for row in movers["data"]] == ["BBB"]
    assert movers["failed_symbols"][0]["symbol"] == "AAA"


def test_missing_open_does_not_erase_returns_or_fabricate_a_gap(monkeypatch, scan_prices):
    bars = _make_bars([100, 104])
    bars[-1].pop("open")
    monkeypatch.setattr(scan, "_market_scan_completed_rates", lambda *args, **kw: bars)
    assert _get_market_scan()(symbols="AAA")["data"][0]["price_change_pct"] == 4
    result = _get_market_scan()(symbols="AAA", preset="gap_down")
    assert not result["success"] and "Gap" in result["failed_symbols"][0]["reason"]


@pytest.mark.parametrize("bad", [{"close": 0}, {"low": 105}, {"high": 98}, {"close": -1}, {}])
def test_scan_indicators_never_bridge_invalid_observations(monkeypatch, scan_prices, bad):
    bars = _make_bars([100, 101, 102, 103, 104])
    if bad:
        bars[2].update(bad)
    else:
        bars[2].pop("close")
    monkeypatch.setattr(scan, "_market_scan_completed_rates", lambda *args, **kw: bars)
    result = _get_market_scan()(symbols="BBB", detail="full", rsi_length=2, sma_period=3)
    row = result["data"][0]
    assert row["rsi"] is row["sma_value"] is None
    assert row["price_change_pct"] == pytest.approx(100 / 103, abs=1e-6)


@pytest.fixture
def scan_pair(monkeypatch):
    rows = {
        "EURUSD": {"price_change_pct": 1.0, "time": "2025-01-03T21:00Z"},
        "BTCUSD": {"price_change_pct": -2.0, "time": "2025-01-04T02:00Z"},
    }
    monkeypatch.setattr(scan.mt5, "symbols_get", lambda *a, **kw: [_make_symbol(n) for n in rows])
    monkeypatch.setattr(scan, "_extract_group_path_util", lambda symbol: symbol.path)

    def spread(symbol, *args, **kwargs):
        return {"symbol": symbol.name, "bid": 1, "ask": 1.00001, "spread_pct": .001,
                "spread_valid": True, "usable_for_live_trading": True}, None

    def bar(symbol, **kwargs):
        return {"symbol": symbol.name, "tick_volume": 2000, "rsi": 20, "gap_pct": 3,
                "data_source": "H1_bars", **rows[symbol.name]}, None

    monkeypatch.setattr(scan, "_build_market_scan_spread_row", spread)
    monkeypatch.setattr(scan, "_build_market_scan_signal_row", bar)
    monkeypatch.setattr(scan, "_build_market_scan_bar_row", bar)
    return rows


@pytest.mark.parametrize("preset", list(scan._MARKET_SCAN_PRESETS))
def test_scan_explicit_rank_overrides_preset_for_both_spellings(scan_pair, preset):
    call = _get_market_scan()
    kwargs = {"symbols": ",".join(scan_pair), "preset": preset}
    default = call(**kwargs)
    assert default["rank_by"] == scan._MARKET_SCAN_PRESETS[preset]["rank_by"]
    if preset == "oversold":
        assert default["rank_order"] == "asc"
    for metric in ("abs_price_change_pct", "abs_price_change"):
        result = call(**kwargs, rank_by=metric, rank_order="desc")
        assert (result["rank_by"], result["rank_order"]) == ("abs_price_change_pct", "desc")


@pytest.mark.parametrize("detail", ["compact", "full"])
@pytest.mark.parametrize("offset, limit", [(0, 1), (1, 1), (0, 2)])
def test_rank_alignment_covers_filtered_universe_across_pages(scan_pair, detail, offset, limit):
    call = _get_market_scan()
    names = ",".join(scan_pair)
    result = call(symbols=names, offset=offset, limit=limit, detail=detail)
    assert result["bar_rank_comparable"] is False
    assert result["price_change_comparable"] is False
    assert result["ranking_complete"] is True
    assert call(symbols=names, min_price_change_pct=0)["bar_rank_comparable"] is True
    board = _get_symbols_top_markets()(rank_by="tick_volume", limit=limit, detail=detail)
    assert board["bar_rank_comparable"] is False


@pytest.mark.parametrize("metric, order", [
    ("abs_price_change_pct", "asc"), ("abs_price_change_pct", "desc"), ("price_change_pct", "desc"),
])
def test_freshness_displacement_distinguishes_signed_order_and_ties(scan_pair, metric, order):
    def ranked():
        return _get_market_scan()(symbols=",".join(scan_pair), rank_by=metric, rank_order=order, limit=1)

    assert ranked()["ranking_complete"] is True
    scan_pair["BTCUSD"].update(bar_stale=True, price_change_pct=1.0)
    assert ranked()["ranking_complete"] is True
    scan_pair["BTCUSD"]["price_change_pct"] = .5 if order == "asc" else 2.0
    assert ranked()["ranking_complete"] is False


@pytest.mark.parametrize("allow_partial", [False, True])
@pytest.mark.parametrize("failed", [0, 1, 2])
def test_scan_completeness_accounts_for_known_symbols_without_history(monkeypatch, allow_partial, failed):
    names = ["EURUSD", "GBPUSD"]
    monkeypatch.setattr(scan.mt5, "symbols_get", lambda *args, **kwargs: [_make_symbol(name) for name in names])
    monkeypatch.setattr(scan, "_build_market_scan_spread_row", lambda symbol, *args, **kwargs: ({"symbol": symbol.name, "bid": 1.1, "ask": 1.1002}, None))
    monkeypatch.setattr(scan, "_extract_group_path_util", lambda symbol: symbol.path)
    monkeypatch.setattr(scan, "_build_market_scan_signal_row", lambda symbol, **kwargs: (None, "Need at least two completed bars.") if symbol.name in names[:failed] else ({"price_change_pct": 1.0}, None))
    result = _get_market_scan()(symbols=",".join(names), lookback=4, allow_partial=allow_partial)
    assert result["success"] is (failed == 0 or (allow_partial and failed < 2))
    assert result["ranking_complete"] is (failed == 0)
    if failed:
        assert result["partial_failure"] is True
        assert len(result["failed_symbols"]) == failed
        assert all(item["reason"] for item in result["failed_symbols"])
        assert result["status"] == ("partial" if result["success"] else "failed")
        if not result["success"]:
            assert result["error_code"] == "market_scan_incomplete"


def test_normal_filter_exclusion_is_not_an_evaluation_failure(monkeypatch):
    monkeypatch.setattr(scan.mt5, "symbols_get", lambda *args, **kwargs: [_make_symbol("EURUSD")])
    monkeypatch.setattr(scan, "_build_market_scan_spread_row", lambda symbol, *args, **kwargs: ({"symbol": symbol.name, "bid": 1.1, "ask": 1.1002}, None))
    monkeypatch.setattr(scan, "_extract_group_path_util", lambda symbol: symbol.path)
    monkeypatch.setattr(scan, "_build_market_scan_signal_row", lambda *args, **kwargs: ({"price_change_pct": 1.0}, None))
    result = _get_market_scan()(symbols="EURUSD", min_price_change_pct=99, allow_partial=False)
    assert result["success"] is True
    assert result["status"] == "no_matches"
    assert result["ranking_complete"] is True


@pytest.mark.parametrize("rank_by", ["all", "spread", "tick_volume"])
@pytest.mark.parametrize("failed", [0, 1, 2])
def test_leaderboards_disclose_failed_evaluations(monkeypatch, rank_by, failed):
    names = ["EURUSD", "GBPUSD"]
    monkeypatch.setattr(scan.mt5, "SYMBOL_TRADE_MODE_DISABLED", 0, raising=False)
    monkeypatch.setattr(scan.mt5, "symbols_get", lambda *args, **kwargs: [_make_symbol(name) for name in names])
    def row(symbol, *args, **kwargs):
        if symbol.name in names[:failed]:
            return None, "Provider data unavailable."
        return {"symbol": symbol.name, "spread_pct": .01, "tick_volume": 100, "price_change_pct": 1}, None
    monkeypatch.setattr(scan, "_build_market_scan_spread_row", row)
    monkeypatch.setattr(scan, "_build_market_scan_bar_row", row)
    result = _get_symbols_top_markets()(rank_by=rank_by, universe="visible", scan_budget_seconds=0)
    assert result["success"] is (failed < 2)
    assert result["ranking_complete"] is (failed == 0)
    if failed:
        assert result["partial_failure"] is True
        assert result["evaluation_failures"]


@pytest.mark.parametrize("strict", [True, False])
def test_broker_exception_keeps_other_instruments_and_independent_metrics(monkeypatch, scan_prices, strict):
    def spread(symbol, *args, **kwargs):
        if symbol.name == "AAA":
            raise RuntimeError("temporary quote outage")
        return {"symbol": symbol.name, "spread_pct": .01}, None

    monkeypatch.setattr(scan, "_build_market_scan_spread_row", spread)
    result = _get_market_scan()(symbols="AAA,BBB", allow_partial=not strict)
    assert result["success"] is not strict and result["ranking_complete"] is False
    assert [row["symbol"] for row in result["data"]] == ["BBB"]
    assert [row["symbol"] for row in result["failed_symbols"]] == ["AAA"]
    leaders = _get_symbols_top_markets()(rank_by="all", universe="visible")
    assert leaders["success"] and not leaders["ranking_complete"]
    assert leaders["available_counts"]["lowest_spread"] == 1
    assert leaders["available_counts"]["highest_price_change_pct"] == 2
    assert set(leaders["evaluation_failures"]) == {"spread"}


@pytest.mark.parametrize("missing", [False, True])
def test_combined_leaderboard_counts_every_observed_source_time(monkeypatch, scan_prices, missing):
    scan_prices["CCC"] = [100, 99]
    clocks = {
        "AAA": "2023-11-14T23:13:20.001Z",
        "BBB": None if missing else "2023-11-14T23:13:20.002Z",
        "CCC": "2023-11-14T23:13:20.003Z",
    }
    monkeypatch.setattr(scan, "_build_market_scan_spread_row", lambda symbol, *a, **kw: (
        {"symbol": symbol.name, "tick_time": clocks[symbol.name], "spread_pct": .01}, None,
    ))
    leaders = _get_symbols_top_markets()(rank_by="all", universe="visible")
    assert "data_as_of" not in leaders
    assert leaders["data_time_alignment"] == {
        "status": "incomplete" if missing else "mixed",
        "comparable": False, "distinct_timestamps": 3 if missing else 4,
    }
    assert leaders["data_as_of_range"] == {
        "oldest": "2023-11-14T23:13:20Z", "newest": clocks["CCC"],
    }
