from types import SimpleNamespace

import pytest

from mtdata.analytics.execution_quality import analyze_execution_quality
from mtdata.analytics.requests import TradeExecutionQualityRequest

START = 1704110400


def _fill(ticket, **changes):
    return {
        "ticket": ticket, "order": 10, "type": 0, "symbol": "EURUSD",
        "price": 101, "volume": 0.25, "time": START + 3, **changes,
    }


def _analyze(deals, *, order=None, ticks=None, profit=1.0, **request):
    if ticks is None:
        # A populated chunk outside the quote window avoids empty-feed retries.
        ticks = [{"time": START + 30, "bid": 99, "ask": 100}]
    gateway = SimpleNamespace(
        history_deals_get=lambda *args: deals,
        history_orders_get=lambda *args: [{
            "ticket": 10, "type": 0, "price_open": 100, "volume_initial": 1, **(order or {}),
        }],
        symbol_info=lambda _: SimpleNamespace(point=0.01, digits=2),
        copy_ticks_range=lambda *args: ticks,
        order_calc_profit=lambda *args: profit,
        COPY_TICKS_ALL=0,
    )
    return analyze_execution_quality(TradeExecutionQualityRequest(**{
        "start": "2024-01-01T12:00:00Z", "end": "2024-01-01T12:00:10Z",
        "detail": "full", "benchmark": "order_price", "markout_seconds": [1], **request,
    }), gateway)


@pytest.mark.parametrize("millis", [None, 0, float("nan")])
def test_latest_fill_uses_seconds_when_milliseconds_are_unavailable(millis):
    result = _analyze([
        _fill(1, time_msc=millis),
        _fill(2, time_msc=START * 1000 + 2999),
    ], limit=1)
    assert [item["deal_ticket"] for item in result["items"]] == [1]
    assert result["sample"]["total_eligible"] == 2


def test_deal_window_applies_before_selection_and_order_completion():
    result = _analyze([
        _fill(1, time=START - 1), _fill(2, time=None),
        _fill(3, time_msc=START * 1000 + 9999), _fill(4, time_msc=START * 1000 + 10001),
    ], limit=1)
    assert result["items"][0]["deal_ticket"] == 3
    assert result["sample"]["sample_end"] == "2024-01-01T12:00:09.999000Z"
    assert not result["sample"]["truncated"]
    assert result["summary"]["partial_orders"] == 1
    assert result["summary"]["partial_fill_deals_evaluated"] == 1
    assert result["data_quality"]["skipped"]["invalid_timestamp"] == 1
    assert result["data_quality"]["skipped"]["outside_window"] == 2


def test_setup_after_fill_cannot_supply_an_arrival_quote_or_zero_latency():
    order = {"time_setup_msc": START * 1000 + 3001}
    ticks = [{"time_msc": order["time_setup_msc"], "bid": 104, "ask": 105}]
    result = _analyze([_fill(1)], order=order, ticks=ticks, benchmark="arrival_quote")
    assert result["summary"]["fills"] == 0
    assert result["data_quality"]["benchmark"]["arrival_quote_coverage"] == 0
    fallback = _analyze([_fill(1)], order=order, ticks=ticks)
    assert fallback["items"][0]["order_to_fill_duration_ms"] is None


def test_subsecond_arrival_quote_and_latency_have_the_same_time_basis():
    order = {"time_setup_msc": START * 1000 + 2999}
    ticks = [{"time_msc": order["time_setup_msc"], "bid": 99, "ask": 100}]
    result = _analyze([_fill(1)], order=order, ticks=ticks, benchmark="arrival_quote")
    fill, = result["items"]
    assert fill["benchmark_time"] == "2024-01-01T12:00:02.999000Z"
    assert fill["order_to_fill_duration_ms"] == 1


@pytest.mark.parametrize("price", [None, 0, float("inf"), "unavailable", True])
def test_order_price_benchmark_needs_the_submitted_price(price):
    result = _analyze([_fill(1)], order={"price_open": price, "price_current": 103})
    assert result["summary"]["fills"] == 0
    assert result["data_quality"]["skipped"]["unbenchmarked"] == 1


def test_bad_fill_price_cannot_displace_a_valid_observation_or_corrupt_shortfall():
    result = _analyze([_fill(1), _fill(2, price=float("nan"))], limit=1, profit=float("inf"))
    fill, = result["items"]
    assert fill["deal_ticket"] == 1
    assert "execution_shortfall_currency_estimate" not in fill
    assert result["summary"]["slippage_bps"]["mean"] == pytest.approx(100)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), "invalid", 0, None, True])
def test_missing_order_volume_does_not_imply_a_complete_fill(bad):
    result = _analyze([_fill(1), _fill(2, volume=bad)], order={"volume_initial": bad})
    assert result["summary"]["orders_evaluated_for_partial_fills"] == 0
    assert result["summary"]["partial_fill_pct"] is None
    assert result["summary"]["fills"] == 1
    assert result["items"][0]["deal_fill_ratio"] is None


@pytest.mark.parametrize("initial, sizes, partial", [
    (100, [99.99], 1),
    (1, [0.1] * 10, 0),
])
def test_partial_orders_tolerate_only_floating_point_residue(initial, sizes, partial):
    result = _analyze(
        [_fill(i + 1, volume=size) for i, size in enumerate(sizes)],
        order={"volume_initial": initial},
    )
    assert result["summary"]["partial_orders"] == partial


@pytest.mark.parametrize("bad", [{"commission": float("inf")}, {"fee": "invalid"}, {"fee": None}, {"fee": False}])
def test_unusable_costs_withhold_totals_but_preserve_priced_fills(bad):
    result = _analyze([_fill(1, commission=-2), _fill(2, **bad)])
    assert result["summary"]["fills"] == 2
    assert result["summary"]["commission_fee_net"]["mean"] == 2
    assert result["items"][1]["commission_fee_net_per_lot"] is None
    for row in [result["summary"], result["breakdowns"]["by_symbol"][0], result["breakdowns"]["by_symbol_side"][0]]:
        assert row["total_commission_fee_net"] is None
        assert row["total_commission_fee_gross_cost"] is None
    assert any("incomplete totals" in warning for warning in result["warnings"])


@pytest.mark.parametrize("kind", [0, "0", None, 99])
def test_ambiguous_or_market_order_type_cannot_bypass_arrival_quote_policy(kind):
    result = _analyze([_fill(1)], order={"type": kind}, benchmark="arrival_quote")
    assert result["summary"]["fills"] == 0
    assert result["data_quality"]["skipped"]["unbenchmarked"] == 1


def test_slippage_definitions_describe_observed_benchmarks():
    fallback = _analyze([_fill(1)], benchmark="arrival_quote", benchmark_fallback="order_price")
    assert fallback["summary"]["slippage_basis"] == "market_order_price_fallback_only"
    definitions = fallback["price_quality_definition"]
    assert definitions["market_fill_slippage_bps"] == "market_fill_vs_submitted_order_price"
    assert definitions["market_fill_vs_arrival_quote_bps"] == "not_applicable"

    pending = _analyze([_fill(1)], order={"type": 2}, benchmark="arrival_quote")
    assert pending["price_quality_definition"]["market_fill_slippage_bps"] == "not_applicable"


@pytest.mark.parametrize("magic", [True, "", "1.0", 1.0, float(2**63)])
def test_magic_filter_requires_an_exact_identifier(magic):
    with pytest.raises(ValueError):
        TradeExecutionQualityRequest(magic=magic)


def test_manual_execution_filter_matches_only_observed_zero_magic():
    result = _analyze([
        _fill(1), _fill(2, magic=False), _fill(3, magic=0.2), _fill(4, magic="bad"),
        _fill(5, magic="0"), _fill(6, magic=0),
    ], magic=0)
    assert [item["deal_ticket"] for item in result["items"]] == [5, 6]
    assert result["data_quality"]["skipped"]["filter"] == 4


@pytest.mark.parametrize("bad", [True, 0, 1.25, "malformed", None, 2**64])
def test_invalid_deal_tickets_do_not_displace_verified_fills(bad):
    result = _analyze([_fill("18446744073709551615"), _fill(bad, time=START + 4)], limit=1)
    assert result["items"][0]["deal_ticket"] == 2**64 - 1
    assert result["data_quality"]["skipped"]["invalid_ticket"] == 1
    assert result["summary"]["partial_fill_deals_evaluated"] == 1


@pytest.mark.parametrize("deal_order, order", [
    (10.1, {}), (10, {"ticket": 10.2}), (10, {"symbol": "GBPUSD"}),
    (10, {"ticket": "invalid"}), (True, {"ticket": 1}),
])
def test_unrelated_order_cannot_supply_a_price_or_completion_volume(deal_order, order):
    result = _analyze([_fill(1, order=deal_order)], order=order)
    assert result["summary"]["fills"] == 0
    assert result["summary"]["orders_evaluated_for_partial_fills"] == 0


def test_revised_deals_replace_earlier_prices_and_sizes_before_filters():
    result = _analyze([
        _fill(1, price=99, volume=0.75), _fill(2), _fill("1", order="10", price=102),
        _fill("2", time=START - 1),
    ])
    fill, = result["items"]
    assert (fill["deal_ticket"], fill["order_ticket"], fill["fill_price"]) == (1, 10, 102)
    assert result["data_quality"]["skipped"]["superseded"] == 2
    assert result["summary"]["partial_orders"] == 1
    assert result["summary"]["partial_fill_deals_evaluated"] == 1


def test_flags_cannot_supply_execution_prices_or_shortfall():
    result = _analyze([_fill(1), _fill(2, price=True)], profit=False)
    fill, = result["items"]
    assert fill["deal_ticket"] == 1
    assert "execution_shortfall_currency_estimate" not in fill


def test_extreme_fees_keep_representable_net_statistics_and_withhold_overflows():
    result = _analyze([_fill(i, commission=amount) for i, amount in enumerate(
        [-1e308, -1e308, 1e308, 1e308, -3.0], start=1,
    )])
    assert result["summary"]["total_commission_fee_net"] == 3
    assert result["summary"]["total_commission_fee_gross_cost"] is None
    assert result["summary"]["commission_fee_gross_cost"]["mean"] == pytest.approx(4e307)
    assert result["items"][0]["commission_fee_net_per_lot"] is None


def test_unrepresentable_slippage_cannot_displace_a_matched_fill():
    result = _analyze([_fill(1), _fill(2, price=1e308)], limit=1)
    assert result["items"][0]["deal_ticket"] == 1
    assert result["data_quality"]["skipped"]["unbenchmarked"] == 1
    assert result["data_quality"]["benchmark"]["source_counts"]["order_price"] == 1


def test_unrepresentable_markout_is_reported_as_missing():
    result = _analyze([_fill(1, price=1e-308)], ticks=[{"time": START + 4, "bid": 99, "ask": 101}])
    assert result["items"][0]["markout_bps"]["1"] is None
    assert result["summary"]["markout_bps"]["1"]["observations"] == 0
    assert result["data_quality"]["skipped"]["missing_markout"] == 1
