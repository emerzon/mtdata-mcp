"""What speaks against an order, and how the answer says so. The tools behind it are the real ones."""

from __future__ import annotations

import pytest

from mtdata.core._mcp_tools import _select_output_fields
from mtdata.core.cli.api import _result_exit_status
from mtdata.core.trading.ideas import run_trade_idea_compose
from mtdata.core.trading.ideas_requests import TradeIdeaComposeRequest
from tests._terminal import utc
from tests.trading._broker import BUY, SELL, place

from ._market import H1, add_bars, as_client, compose

NO_PLAN = {"order", "plans", "volume", "stop_loss", "take_profit", "prob_tp_first", "preview"}


@pytest.mark.parametrize("side", ["auto", "long", "short"])
@pytest.mark.parametrize("price, word", [(1.1 * 0.993, "fallen"), (1.1 * 1.007, "risen")])
def test_a_price_far_from_the_last_bar_ends_the_plan(market, side, price, word):
    """The old composer went long after a fall and short after a rise, because it compared an old range with the new price."""
    market.quote(round(price, 5), round(price + 0.0001, 5))

    answer = compose(direction=side)

    assert answer["blockers"] == ["price_moved_too_far"]
    assert f"The price has {word} 0.7% since the last complete bar" in answer["decision"]
    assert not NO_PLAN & answer.keys()


def test_a_usual_move_inside_the_bar_does_not_matter(market):
    market.quote(1.1022, 1.1023)

    assert compose(direction="long")["order_ready"] is True


def test_prices_without_a_trend_make_neither_side_look_good(market):
    """The old gate passed both sides, because it left out the trades that reach no exit, and the spread."""
    for plan in compose()["plans"]:
        reached = plan["prob_tp_first"] / (plan["prob_tp_first"] + plan["prob_sl_first"])
        assert reached < 0.5 < plan["breakeven_win_rate"]


@pytest.mark.parametrize("side", ["auto", "long"])
def test_costs_above_a_third_of_the_risk_speak_against_an_order(market, side):
    market.quote(1.1, 1.1016)

    answer = compose(direction=side)

    assert answer["blockers"] == ["costs_too_high"]
    assert "Costs take 4" in answer["decision"] and "The largest part is the spread, with 15 of 15" in answer["decision"]
    row = answer["plans"][0] if side == "auto" else answer
    assert row["cost_pct_of_risk"] > 100 / 3
    assert "volume" not in row and "order" not in answer


@pytest.mark.parametrize("request_, way_out", [({}, "A longer horizon or timeframe"), ({"stop_loss_pct": 0.3}, "A wider stop")])
def test_the_advice_on_costs_fits_the_request(market, request_, way_out):
    """A longer horizon does not move a stop whose distance was given."""
    market.quote(1.1, 1.1016)

    assert compose(**request_)["decision"].endswith(f"{way_out} makes them matter less.")


def test_levels_that_are_selected_alone_do_not_look_like_an_order(market):
    market.quote(1.1, 1.1016)

    answer = _select_output_fields(as_client(compose(direction="long")), "entry,stop_loss", tool_name="trade_idea_compose")

    assert answer["stop_loss"] < answer["entry"] and answer["order_ready"] is False


def test_costs_above_a_tenth_only_warn(market):
    answer = compose(direction="long", commission_bps_per_side=2.5)

    assert answer["order_ready"] is True
    warning, = answer["warnings"]
    assert warning["code"] == "high_costs"
    assert "Costs take 18% of the amount at risk. The largest part is the commission, with 5 of 6.3" in warning["message"]


def test_the_size_counts_the_commission_that_the_user_names(market):
    """It counted in the costs only: with 2.5 basis points, the stop would have cost 57 USD where 50 were allowed."""
    free, paid = (compose(direction="long", commission_bps_per_side=bps) for bps in (0, 2.5))
    entry, order = paid["entry"], paid["order"]
    lost = order["volume"] * 100_000 * (entry - order["stop_loss"] + 2 * 2.5 / 10_000 * entry)
    assert lost == pytest.approx(paid["risk_currency"], rel=0.001) and lost <= 50
    assert order["volume"] < free["order"]["volume"]


def test_a_quote_without_a_spread_is_as_good_as_any(market):
    market.quote(1.1, 1.1)

    answer = compose(direction="long", commission_bps_per_side=0)

    assert answer["order_ready"] is True
    assert answer["cost_pct_of_risk"] == pytest.approx(1.2, abs=0.2)  # The slippage is left.


def test_a_crossed_quote_is_no_basis(market):
    market.quote(1.1002, 1.1)

    answer = compose(direction="long")

    assert answer["blockers"] == ["invalid_market_quote"]
    assert not NO_PLAN & answer.keys()


def test_an_old_quote_is_no_basis(market):
    market.symbols["EURUSD"].last_quote = market.now - 600

    answer = compose()

    assert answer["blockers"] == ["quote_stale"]
    assert "Orders need one of the last 60 s" in answer["decision"]
    assert not NO_PLAN & answer.keys()


def test_a_closed_market_says_until_when(market):
    market.now = utc("2026-12-26 12:00")
    market.symbols["EURUSD"].last_quote = utc("2026-12-25 21:59")

    answer = compose(direction="long")

    assert answer["blockers"] == ["market_closed_weekend"]
    assert "closed for the weekend until 2026-12-27T22:00:00Z" in answer["decision"]


def test_bars_that_end_long_before_the_quote_are_no_basis(market):
    market.bars["EURUSD", H1]["time"] -= 6 * 3600

    answer = compose(direction="long")

    assert answer["blockers"] == ["bars_out_of_date"]
    assert not NO_PLAN & answer.keys()


@pytest.mark.parametrize("count, reason", [(0, "EURUSD"), (12, "There are 12 complete H1 bars")])
def test_without_enough_bars_there_are_no_distances(broker, count, reason):
    """The old composer took 0.4% and 0.6% for every symbol then."""
    if count:
        add_bars(broker, count=count)

    answer = compose(direction="long")

    assert answer["blockers"] == ["volatility_unavailable"]
    assert reason in answer["decision"]
    assert not NO_PLAN & answer.keys()


def test_a_small_account_learns_what_the_smallest_lot_risks(market):
    market.equity = 500.0

    answer = compose(direction="long")

    assert answer["blockers"] == ["risk_too_small_for_min_lot"]
    assert "The smallest lot risks 0.7" in answer["decision"] and "USD), and 0.5% is allowed" in answer["decision"]
    assert "volume" not in answer and answer["stop_loss"] < answer["entry"]


def test_open_and_waiting_trades_of_the_symbol_count_against_the_risk(market):
    alone = compose(direction="long")["order"]["volume"]
    market.open(BUY, 0.04, sl=1.0975)
    placed = place("EURUSD", 0.03, "BUY_LIMIT", price=1.095, stop_loss=1.09, take_profit=1.11)
    assert placed["success"] is True

    answer = compose(direction="long")

    # 10 USD of the position and 15 USD of the order leave half of the 50 USD.
    assert answer["order"]["volume"] == pytest.approx(alone / 2, abs=0.01)
    warning = next(row for row in answer["warnings"] if row["code"] == "open_risk_counted")
    assert "0.04 lots open and 0.03 lots waiting, which can lose 25.00 USD at their stops, 0.25%" in warning["message"]
    assert len({plan["volume"] for plan in compose()["plans"]}) == 1


def test_nothing_is_added_once_the_risk_is_used_up(market):
    market.open(SELL, 0.1, sl=1.106)

    answer = compose()

    assert answer["blockers"] == ["risk_used_up"]
    assert "0.59% of the equity. You allow 0.5%" in answer["decision"]
    assert all("volume" not in plan for plan in answer["plans"])


@pytest.mark.parametrize("state", ["open", "waiting"])
def test_nothing_is_added_to_a_trade_without_a_stop(market, state):
    if state == "open":
        market.open(BUY, 0.01)
    else:
        place("EURUSD", 0.01, "BUY_LIMIT", price=1.095, require_stop_loss=False)

    answer = compose(direction="long")

    assert answer["blockers"] == ["open_risk_unlimited"]
    assert f"0.01 lots {state}, and not all of these trades have a stop loss" in answer["decision"]


def test_a_stop_that_the_price_has_passed_is_not_called_a_missing_one(market):
    market.open(BUY, 0.01, 1.105, sl=1.101)

    answer = compose(direction="long")

    assert answer["blockers"] == ["open_risk_unclear"]
    assert "the price has passed the stop loss" in answer["decision"] and "trade_modify" not in answer["decision"]
    assert "volume" not in answer


def test_an_order_that_carries_out_a_stop_is_no_trade_without_a_stop(market):
    """For a moment, the terminal lists the order that closes the position. That one has no stop loss itself."""
    market.hit_stop(market.open(BUY, 0.02, 1.1005, sl=1.0999), takes=0.5)
    assert [order.sl for order in market.orders_get()] == [0.0]

    assert compose(direction="long")["blockers"] == ["open_risk_unclear"]

    market.wait(1.0)
    assert compose(direction="long")["order_ready"] is True


def test_without_equity_there_is_no_volume(market):
    market.open(BUY, 0.01, sl=1.09)
    market.equity = 0.0

    assert compose(direction="long")["blockers"] == ["invalid_account_equity"]


def test_open_trades_that_cannot_be_read_are_not_taken_for_none(market, monkeypatch):
    market.open(BUY, 0.04, sl=1.0975)
    read, failures = market.orders_get, [None]
    monkeypatch.setattr(market, "orders_get", lambda **filters: failures.pop() if failures else read(**filters))

    answer = compose()

    assert answer["blockers"] == ["orders_snapshot_unavailable"]
    assert all("volume" not in plan for plan in answer["plans"])


def test_trades_in_other_symbols_do_not_count(market):
    alone = compose(direction="long")["order"]["volume"]
    market.add("GBPUSD", price=1.25)
    market.open(BUY, 0.5, 1.25, symbol="GBPUSD")

    assert compose(direction="long")["order"]["volume"] == alone


def test_a_side_that_the_broker_does_not_allow(market):
    market.symbols["EURUSD"].trade_mode = market.SYMBOL_TRADE_MODE_LONGONLY

    refused, both = compose(direction="short"), compose()

    assert refused["order_ready"] is False
    assert "The broker allows only BUY orders for EURUSD." in refused["decision"]
    assert [plan["direction"] for plan in both["plans"]] == ["long"]
    assert any("only BUY orders" in warning["message"] for warning in both["warnings"])


def test_a_limit_that_only_one_side_has_reached_does_not_stop_the_other(market):
    market.symbols["EURUSD"].volume_limit = 0.05  # in one direction
    market.open(BUY, 0.05, sl=1.0995)

    refused, both = compose(direction="long"), compose()

    assert refused["blockers"] == ["volume_limit_exceeded"]
    long, short = both["plans"]
    assert "volume" not in long and short["volume"] == 0.05
    assert "blockers" not in both and both["decision"].startswith("No side is chosen")
    assert any("0.05 lots of EURUSD in one direction" in warning["message"] for warning in both["warnings"])


def test_the_volume_keeps_the_limit_for_the_risk_of_the_account(market, limits):
    """trade_risk_analyze once proposed a volume that trade_place refused."""
    limits(MAX_RISK_PCT_OF_EQUITY="0.1")
    answer = compose(direction="long", risk_pct=1)
    assert answer["order_ready"] is True
    assert 0.05 < answer["risk_pct"] <= 0.1


@pytest.mark.parametrize("side", ["auto", "long"])
def test_a_limit_that_makes_the_volume_smaller_is_named_once(market, limits, side):
    """The order looked as if it risked the 1% that was asked for."""
    limits(MAX_RISK_PCT_OF_EQUITY="0.1")

    warning, = [row for row in compose(direction=side, risk_pct=1)["warnings"] if row["code"] == "volume_limited"]

    assert warning["message"].startswith("The volume is 0.02 lots, although the risk would allow 0.26. At their stops, all")
    assert "MTDATA_TRADE_MAX_RISK_PCT_OF_EQUITY allows 0.1%" in warning["message"]


def test_each_side_names_its_own_limit(market):
    market.symbols["EURUSD"].volume_limit = 0.05  # in one direction
    market.open(BUY, 0.02, sl=1.0995)

    texts = [row["message"] for row in compose()["warnings"] if row["code"] == "volume_limited"]

    assert [text.split(",")[0] for text in texts] == ["The volume is 0.03 lots", "The volume is 0.05 lots"]
    assert texts[0].endswith("0.03 are left.") and texts[1].endswith("0.05 are left.")


def test_a_volume_without_a_limit_needs_no_explanation(market):
    assert "volume_limited" not in {row["code"] for row in compose(risk_pct=1)["warnings"]}


def test_a_refused_preview_gives_its_reasons_and_exit_status_1(market):
    market.symbols["EURUSD"].order_mode = 126  # Only pending orders

    answer = compose(direction="long")

    assert answer["order_ready"] is False
    assert answer["blockers"] == ["order_type_not_allowed"]
    assert answer["decision"].startswith("Stand down: ") and "does not take BUY orders" in answer["decision"]
    assert answer["preview"] == {"preview_ok": False}
    assert answer["volume"] > 0 and "order" not in answer
    assert _result_exit_status(answer) == 1


def test_an_order_needs_free_margin(market):
    market.leverage = 1

    answer = compose(direction="long", risk_pct=2)

    assert answer["blockers"] == ["insufficient_free_margin"]
    assert "margin" in answer["decision"] and "order" not in answer


def test_warnings_of_the_preview_are_passed_on(market, limits):
    """On an exempt demo account the limits stop nothing, but they would on a real one."""
    limits(MAX_RISK_PCT_OF_EQUITY="0.1", GUARDRAILS_IGNORE_ON_DEMO="1")

    answer = compose(direction="long")

    assert answer["order_ready"] is True
    assert "guardrails_would_block_live" in [warning["code"] for warning in answer["warnings"]]


@pytest.mark.parametrize("request_", [{}, {"direction": "long", "as_of": "2026-12-01"}])
def test_an_answer_without_a_preview_ends_with_exit_status_0(market, request_):
    answer = compose(**request_)

    assert "preview" not in answer
    assert _result_exit_status(answer) == 0


def test_without_a_terminal_there_is_an_error_and_no_judgement(market, monkeypatch):
    market.answers = False
    monkeypatch.setattr(market, "initialize", lambda *_args, **_settings: market.calls.append("initialize"))

    answer = compose(direction="long")

    assert (answer["success"], answer["error_code"]) == (False, "mt5_connection_error")
    assert "decision" not in answer
    assert market.calls.count("initialize") <= 2


def test_a_terminal_without_its_broker_can_only_look_back(market):
    """The answer said that the last quote is 0 s old, and that orders need one of the last 60 s."""
    market.connected = False

    now, then = compose(direction="long"), compose(direction="long", as_of="2026-12-01")

    assert (now["success"], now["error_code"]) == (False, "mt5_broker_connection_error")
    assert then["success"] is True and then["entry"] > 0


@pytest.mark.parametrize("as_of", [None, "2026-12-01"])
def test_a_wrong_clock_is_an_error_as_in_all_tools_that_need_bars(market, monkeypatch, as_of):
    """The answer was volatility_unavailable, for which the guide recommends another timeframe."""
    monkeypatch.setattr("mtdata.bootstrap.settings.mt5_config.server_tz_name", None)  # The quotes are 2 hours ahead.

    answer = compose(direction="long", as_of=as_of)

    assert (answer["success"], answer["error_code"]) == (False, "mt5_clock_error")
    assert "MT5_SERVER_TZ=" in answer["error"] and "decision" not in answer


def test_a_connection_that_breaks_during_the_plan_is_an_error_too(market, monkeypatch):
    monkeypatch.setattr("mtdata.core.trading.risk.trade_risk_analyze", lambda request: {
        "success": False, "error": "The terminal is gone.", "error_code": "mt5_connection_error",
    })

    answer = compose(direction="long")

    assert (answer["success"], answer["error_code"], answer["error"]) == (False, "mt5_connection_error", "The terminal is gone.")


def test_an_unknown_symbol_is_an_error(market):
    answer = compose("NOPE")

    assert (answer["success"], answer["error_code"]) == (False, "symbol_not_found")


@pytest.mark.parametrize("as_of, code", [("2099-01-01", "trade_idea_as_of_in_future"), ("soon", "trade_idea_invalid_as_of")])
def test_a_moment_that_is_not_in_the_past_is_refused(market, as_of, code):
    answer = run_trade_idea_compose(TradeIdeaComposeRequest(symbol="EURUSD", as_of=as_of))

    assert (answer["success"], answer["error_code"]) == (False, code)


def test_no_plan_ever_sends_an_order(market):
    for request in ({}, {"direction": "long"}, {"direction": "short", "detail": "full"}, {"as_of": "2026-12-01"}):
        compose(**request)

    assert market.sent == []
