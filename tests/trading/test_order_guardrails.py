"""Guardrails of live orders, checked against the account that the order goes to."""

from types import SimpleNamespace

import pytest

from mtdata.core.trading import trade_account_info
from tests.trading._broker import BUY, Broker, codes, modify, place, preview


@pytest.mark.parametrize("setting, order", [
    ({"SAFETY_REDUCE_ONLY": "true"}, {"order_type": "SELL"}),
    ({"MAX_VOLUME": "0.01", "GUARDRAILS_IGNORE_ON_DEMO": "true"}, {"order_type": "BUY"}),
])
def test_the_first_order_of_a_process_knows_the_account(monkeypatch, limits, setting, order):
    """Every command of the CLI is a new process. Its order was refused, because the limits were checked before
    anything had connected to the terminal: no position could be seen, and a demo account did not look like one."""
    broker = Broker(netting=True).add().install(monkeypatch)
    broker.open(BUY, 0.5)
    broker.answers = False
    limits(**setting)
    answer = place(**order, require_stop_loss=False)
    assert answer["success"] is True and len(broker.sent) == 1, answer


ORDERS = [{"stop_loss": 1.095}, {"order_type": "BUY_LIMIT", "price": 1.095, "stop_loss": 1.09}]


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("setting, rule, text", [
    ({"BLOCKED_SYMBOLS": "eurusd"}, "symbol_policy", "MTDATA_TRADE_BLOCKED_SYMBOLS has EURUSD, so mtdata takes no new risk in it."),
    ({"ALLOWED_SYMBOLS": "USDJPY"}, "symbol_policy", "MTDATA_TRADE_ALLOWED_SYMBOLS does not have EURUSD, so"),
    ({"MAX_VOLUME": "0.05"}, "symbol_policy", "MTDATA_TRADE_MAX_VOLUME allows 0.05 lots, the order has 0.1."),
    ({"MAX_VOLUME_BY_SYMBOL": "EURUSD:0.05"}, "symbol_policy", "MTDATA_TRADE_MAX_VOLUME_BY_SYMBOL allows 0.05 lots, the order has 0.1."),
    ({"MAX_VOLUME_BY_SYMBOL": "USDJPY:1"}, "symbol_policy", "MTDATA_TRADE_MAX_VOLUME_BY_SYMBOL does not have EURUSD, so"),
    ({"SAFETY_MAX_DEVIATION": "10"}, "safety_policy", "MTDATA_TRADE_SAFETY_MAX_DEVIATION allows 10 points, the order 30."),
    ({"SAFETY_REDUCE_ONLY": "1"}, "safety_policy", (
        "MTDATA_TRADE_SAFETY_REDUCE_ONLY is on, and on this account every order opens a position of its own. "
        "Close positions with trade_close.")),
    ({"MAX_RISK_PCT_OF_EQUITY": "0.4"}, "wallet_risk", "of the equity, and MTDATA_TRADE_MAX_RISK_PCT_OF_EQUITY allows 0.4%."),
    ({"MAX_RISK_PCT_OF_FREE_MARGIN": "0.4"}, "wallet_risk", "of the free margin, and MTDATA_TRADE_MAX_RISK_PCT_OF_FREE_MARGIN allows 0.4%."),
    ({"MAX_TOTAL_EXPOSURE_LOTS": "0.05"}, "account_risk", (
        "All positions and orders would have 0.1 lots together, and MTDATA_TRADE_MAX_TOTAL_EXPOSURE_LOTS allows 0.05.")),
    ({"MIN_MARGIN_LEVEL_PCT": "20000"}, "account_risk", "%, and MTDATA_TRADE_MIN_MARGIN_LEVEL_PCT wants at least 20000%."),
])
def test_every_kind_of_limit_stops_preview_and_live_order(broker, limits, order, setting, rule, text):
    """The answers said 'not in the configured allowlist' or 'safety limit', and nobody knew which setting that was."""
    limits(**setting)
    for answer in (preview(**order, deviation=30), place(**order, deviation=30)):
        assert (answer["success"], answer["guardrail_blocked"], answer["guardrail_rule"]) == (False, True, rule), answer
        assert text in answer["error"]
    assert not broker.sent


@pytest.mark.parametrize("setting, text", [
    ({"SAFETY_REQUIRE_STOP_LOSS": "1"}, "MTDATA_TRADE_SAFETY_REQUIRE_STOP_LOSS demands a stop loss for every order and position."),
    ({"MAX_RISK_PCT_OF_EQUITY": "1"}, "MTDATA_TRADE_MAX_RISK_PCT_OF_EQUITY cannot be checked without a stop loss."),
])
def test_a_missing_stop_is_refused_with_the_setting_that_needs_it(broker, limits, setting, text):
    limits(**setting)
    assert text in place(require_stop_loss=False)["error"]
    held = broker.open(BUY, 0.1, sl=1.09)
    assert text in modify(held, clear_stop_loss=True)["error"]


def test_what_has_no_stop_is_named_with_its_ticket(broker, limits):
    """The text named the symbol only, so with several positions in it nobody knew which one to protect."""
    broker.open(BUY, 0.1, sl=1.09)
    held = broker.open(BUY, 0.1)
    waiting = place(order_type="BUY_LIMIT", price=1.09, require_stop_loss=False)["order"]
    limits(MAX_RISK_PCT_OF_EQUITY="50")
    assert place(stop_loss=1.095)["violations"] == [
        f"Position {held} (EURUSD) has no stop loss, so its risk is not known. Set one with trade_modify.",
        f"Order {waiting} (EURUSD) has no stop loss, so its risk is not known. Set one with trade_modify, or cancel it.",
    ]


@pytest.mark.parametrize("known, reason", [
    (True, "MetaTrader does not say what a move of the price is worth"), (False, "MetaTrader does not describe the symbol"),
])
def test_a_risk_that_cannot_be_calculated_blocks_with_the_reason(broker, limits, monkeypatch, known, reason):
    broker.add("GBPUSD", price=1.3, trade_tick_size=0.0)
    held = broker.open(BUY, 0.1, 1.3, symbol="GBPUSD", sl=1.29)
    limits(MAX_RISK_PCT_OF_EQUITY="50")
    if not known:
        monkeypatch.setattr(broker, "symbol_info", lambda name, read=broker.symbol_info: read(name) if name == "EURUSD" else None)
    assert f"The risk of position {held} (GBPUSD) is not known: {reason}." in place(stop_loss=1.095)["error"]


def test_a_sum_of_lots_that_reaches_the_limit_exactly_is_allowed(broker, limits):
    """0.1 + 0.1 + 0.1 lots are 0.30000000000000004 for a computer, and were more than 0.3."""
    for _ in range(2):
        broker.open(BUY, 0.1, sl=1.09)
    limits(MAX_TOTAL_EXPOSURE_LOTS="0.3")
    assert place(stop_loss=1.095)["success"] is True
    assert "0.4 lots together" in place(stop_loss=1.095)["error"]


def test_the_kill_switch_stops_every_order(broker, limits, monkeypatch):
    monkeypatch.setenv("MTDATA_TRADING_ENABLED", "0")
    limits()
    for answer in (preview(stop_loss=1.095), place(stop_loss=1.095)):
        assert (answer["guardrail_rule"], answer["success"]) == ("trading_disabled", False)
        assert "Orders are switched off (MTDATA_TRADING_ENABLED=0). You can still close positions" in answer["error"]
    assert not broker.sent


def test_a_change_that_the_limits_refuse_does_not_count_as_sent(broker, limits, monkeypatch):
    """The answer names the position, and that passed for a sign that a request had gone out: order_sent=true."""
    held = broker.open(BUY, 0.1, sl=1.09)
    monkeypatch.setenv("MTDATA_TRADING_ENABLED", "0")
    limits()
    answer = modify(held, stop_loss=1.08)
    assert (answer["guardrail_rule"], answer["order_sent"]) == ("trading_disabled", False)
    assert not broker.sent


@pytest.mark.parametrize("waiting", [False, True])
def test_a_wider_stop_counts_once_against_the_limits(broker, limits, waiting):
    """What is changed is among the open positions and orders as well. With its old stop on top, it would be too much."""
    ticket = place(order_type="BUY_LIMIT", price=1.1, stop_loss=1.095)["order"] if waiting else broker.open(BUY, 0.1, sl=1.095)
    broker.quote(1.1001, 1.1002)
    limits(MAX_RISK_PCT_OF_EQUITY="0.9")
    assert modify(ticket, stop_loss=1.092)["success"] is True
    for dry_run in (True, False):  # The code is that of trade_place, and the text names the limit.
        answer = modify(ticket, stop_loss=1.09, dry_run=dry_run)
        assert (answer["success"], answer["error_code"], answer["guardrail_rule"]) == (
            False, "trade_guardrail_blocked", "wallet_risk",
        )
        assert "of the equity, and MTDATA_TRADE_MAX_RISK_PCT_OF_EQUITY allows 0.9%." in answer["error"]


@pytest.mark.parametrize("order", ORDERS)
def test_an_order_within_the_limits_goes_out(broker, limits, order):
    limits(MAX_VOLUME="0.1", MAX_RISK_PCT_OF_EQUITY="1.0", MAX_TOTAL_EXPOSURE_LOTS="0.1", SAFETY_REQUIRE_STOP_LOSS="true")
    assert preview(**order)["preview_ok"] is place(**order)["success"] is True
    assert "guardrails_not_configured" not in str(place(**order))


def test_a_symbol_that_is_not_on_the_list_gets_a_sample_of_it(broker, limits):
    limits(ALLOWED_SYMBOLS="USDJPY,GBPUSD")
    answer = place(stop_loss=1.095)
    assert (answer["error_code"], answer["allowed_symbols_sample"]) == ("symbol_not_in_allowlist", ["GBPUSD", "USDJPY"])
    assert answer["allowed_symbols_count"] == 2


@pytest.mark.parametrize("list_name, snapshot", [("orders_get", "orders"), ("positions_get", "positions")])
def test_a_list_that_cannot_be_read_stops_an_order_that_depends_on_it(broker, limits, monkeypatch, list_name, snapshot):
    limits(MAX_TOTAL_EXPOSURE_LOTS="5")
    monkeypatch.setattr(broker, list_name, lambda **_filters: None)
    answer = place(stop_loss=1.095)
    assert (answer["error_code"], answer["guardrail_blocked"]) == (f"{snapshot}_snapshot_unavailable", True)
    assert not broker.sent


def test_the_limits_count_at_the_price_after_a_requote(broker, limits):
    limits(MAX_RISK_PCT_OF_EQUITY="0.55")

    def requote(_request):
        broker.quote(1.101, 1.1011)
        return broker.TRADE_RETCODE_REQUOTE

    broker.replies = [requote]
    answer = place(stop_loss=1.095, deviation=500)
    assert answer["guardrail_rule"] == "wallet_risk" and len(broker.sent) == 1 and not broker.book


def test_a_stop_that_a_requote_has_overtaken_ends_the_order(broker):
    def requote(_request):
        broker.quote(1.094, 1.0941)
        return broker.TRADE_RETCODE_PRICE_CHANGED

    broker.replies = [requote]
    answer = place(stop_loss=1.095, deviation=500)
    assert (answer["error_code"], answer["order_accepted"]) == ("invalid_stop_loss", False)
    assert len(broker.sent) == 1 and not broker.book


STOPPING = [
    {"MAX_VOLUME": "0.3"}, {"MAX_TOTAL_EXPOSURE_LOTS": "0.8"}, {"SAFETY_REDUCE_ONLY": "1"}, {"MAX_RISK_PCT_OF_EQUITY": "1"},
    {"MIN_MARGIN_LEVEL_PCT": "1000"}, {"BLOCKED_SYMBOLS": "EURUSD"}, {"SWITCH": "off"},
]


@pytest.fixture
def unprotected(broker, limits, monkeypatch):
    """A position and a waiting order of 0.5 lots each, both without a stop, and then limits that both are beyond."""
    held = broker.open(BUY, 0.5)
    order = place(order_type="BUY_LIMIT", price=1.09, volume=0.5, require_stop_loss=False)["order"]

    def _set(setting):
        if setting == {"SWITCH": "off"}:
            monkeypatch.setenv("MTDATA_TRADING_ENABLED", "0")
        limits(**({} if "SWITCH" in setting else setting))
        return held, order
    return _set


@pytest.mark.parametrize("setting", STOPPING)
def test_the_first_stop_is_never_refused(broker, unprotected, setting):
    """The limits took the first stop of a waiting order for more risk, so the order stayed without one."""
    for ticket, stop in zip(unprotected(setting), (1.095, 1.085)):
        for dry_run in (True, False):
            answer = modify(ticket, stop_loss=stop, dry_run=dry_run)
            assert (answer["success"], answer["stop_change"]) == (True, "added"), answer
    assert (broker.positions[0].sl, broker.orders[0].sl) == (1.095, 1.085)


@pytest.mark.parametrize("setting", [{"SWITCH": "off"}, {"BLOCKED_SYMBOLS": "EURUSD"}, {"MAX_TOTAL_EXPOSURE_LOTS": "0.8"}])
def test_a_new_price_next_to_the_first_stop_minds_the_limits_as_a_new_order_does(unprotected, setting):
    """In two steps, first the stop and then the price, the limit on lots would stop it, too."""
    _held, order = unprotected(setting)
    assert modify(order, price=1.095, stop_loss=1.09)["guardrail_blocked"] is True


@pytest.mark.parametrize("also", [{"price": 1.112}, {"stop_limit_price": 1.106}, {"expiration": "2026-12-24 12:00"}])
def test_the_first_stop_next_to_another_change_minds_the_switch(broker, limits, monkeypatch, also):
    order = {"order_type": "BUY_STOP_LIMIT", "price": 1.11, "stop_limit_price": 1.105, "require_stop_loss": False}
    ticket = place(**order, expiration="2026-12-23 12:00")["order"]
    monkeypatch.setenv("MTDATA_TRADING_ENABLED", "0")
    limits()
    assert modify(ticket, **also, stop_loss=1.10)["guardrail_rule"] == "trading_disabled"
    assert modify(ticket, stop_loss=1.10, take_profit=1.13)["success"] is True


@pytest.mark.parametrize("exempt", ["0", "1"])
def test_the_switch_stops_every_change_that_raises_the_risk(broker, limits, monkeypatch, exempt):
    """On an exempt demo account, a stop could be widened and removed although the switch was off."""
    held = broker.open(BUY, 0.1, sl=1.09)
    monkeypatch.setenv("MTDATA_TRADING_ENABLED", "0")
    limits(GUARDRAILS_IGNORE_ON_DEMO=exempt)
    for change in ({"stop_loss": 1.08}, {"clear_stop_loss": True}):
        for dry_run in (True, False):
            answer = modify(held, dry_run=dry_run, **change)
            assert (answer["success"], answer["guardrail_rule"]) == (False, "trading_disabled")
    assert not broker.sent
    assert modify(held, stop_loss=1.095)["success"] is modify(held, take_profit=1.13)["success"] is True


@pytest.mark.parametrize("setting", [{"SAFETY_REQUIRE_STOP_LOSS": "1"}, {"MAX_RISK_PCT_OF_EQUITY": "50"}])
def test_a_target_can_be_set_where_a_stop_is_missing_but_no_stop_can_be_removed(broker, limits, setting):
    """The target was refused because the position had no stop, although it raises no risk."""
    held = broker.open(BUY, 0.1)
    limits(**setting)
    for dry_run in (True, False):
        answer = modify(held, take_profit=1.13, dry_run=dry_run)
        assert answer["success"] is True and codes(answer) == ["no_stop_loss"]
    assert modify(held, stop_loss=1.09)["success"] is True
    answer = modify(held, clear_stop_loss=True)
    assert (answer["success"], answer["error_code"]) == (False, "trade_guardrail_blocked")
    assert broker.book == [("BUY", 0.1, 1.09, 1.13)]


@pytest.mark.parametrize("waiting", [False, True])
def test_a_change_keeps_its_volume_so_caps_for_it_do_not_count(broker, limits, waiting):
    """A cap that was set later refused a wider stop, 'Volume 2.0 exceeds ...', though nobody had asked for volume."""
    order = {"order_type": "BUY_LIMIT", "price": 1.09, "volume": 0.5, "stop_loss": 1.085}
    ticket = place(**order)["order"] if waiting else broker.open(BUY, 0.5, sl=1.085)
    limits(MAX_VOLUME="0.1", SAFETY_MAX_VOLUME="0.1", MAX_VOLUME_BY_SYMBOL="EURUSD:0.1")
    assert modify(ticket, stop_loss=1.08)["success"] is True
    limits(MAX_VOLUME_BY_SYMBOL="USDJPY:0.1")  # It is also a list of the symbols that are allowed.
    assert modify(ticket, stop_loss=1.075)["error_code"] == "symbol_not_in_allowlist"


@pytest.mark.parametrize("demo", [True, False])
def test_limits_that_leave_out_demo_accounts_only_warn_there(broker, limits, demo):
    """The preview refused the order, the live order went out without a word, and both said that the limits were on."""
    broker.demo = demo
    held = broker.open(BUY, 0.1, sl=1.09)
    limits(MAX_VOLUME="0.05", BLOCKED_SYMBOLS="EURUSD", GUARDRAILS_IGNORE_ON_DEMO="1")
    answers = [preview(stop_loss=1.095, take_profit=1.12), place(stop_loss=1.095, take_profit=1.12)]
    answers += [modify(held, stop_loss=1.08, dry_run=dry_run) for dry_run in (True, False)]
    for answer in answers:
        assert (answer["success"], "guardrails_would_block_live" in codes(answer)) == (demo, demo), answer
        assert demo or answer["guardrail_blocked"] is True
    if demo:
        assert [answer.get("guardrails_enabled") for answer in answers] == [False, False, None, False]
        assert "guardrails_not_configured" not in str(answers)
        (said,) = [row["message"] for row in answers[1]["warnings"] if row["code"] == "guardrails_would_block_live"]
        assert "MTDATA_TRADE_GUARDRAILS_IGNORE_ON_DEMO" in said and "stop this order" in said
        shown = preview(stop_loss=1.095, detail="full")["guardrails_preview"]
        assert (shown["enabled"], shown["ignored_for_demo"], shown["would_block_live"]) == (False, True, True)
    limits(MAX_VOLUME="1", BLOCKED_SYMBOLS="", GUARDRAILS_IGNORE_ON_DEMO="1")
    answer = place(stop_loss=1.095, take_profit=1.12)
    assert (answer["guardrails_enabled"], "warnings" in answer) == (not demo, False)


def test_an_account_that_cannot_be_read_after_the_order_does_not_spoil_the_answer(broker, limits, monkeypatch):
    limits(MAX_VOLUME="1", GUARDRAILS_IGNORE_ON_DEMO="1")
    read = broker.account_info

    def fail(_request):
        monkeypatch.setattr(broker, "account_info", lambda: 1 / 0)

    broker.on_send = fail
    answer = place(stop_loss=1.095)
    monkeypatch.setattr(broker, "account_info", read)
    assert (answer["success"], answer["order_sent"], len(broker.sent)) == (True, True, 1)


@pytest.mark.parametrize("currency", ["EUR", "USD"])
def test_a_loss_is_named_in_the_currency_of_the_account(broker, limits, monkeypatch, currency):
    limits(MAX_FLOATING_LOSS="500")
    monkeypatch.setattr(broker, "account_info", lambda info=broker.account_info: SimpleNamespace(
        **{**vars(info()), "profit": -1_800.0, "currency": currency},
    ))
    assert f"have lost 1,800.00 {currency}, and MTDATA_TRADE_MAX_FLOATING_LOSS allows 500.00." in preview(stop_loss=1.095)["error"]


@pytest.mark.parametrize("held, volume, level", [(0.0, 8.0, "113.6"), (0.5, 7.5, "113.6"), (0.0, 3.1, "293.")])
@pytest.mark.parametrize("order", [{"stop_loss": 1.099}, {"order_type": "BUY_LIMIT", "price": 1.0999, "stop_loss": 1.0989}])
def test_the_margin_level_counts_with_the_new_order(broker, limits, held, volume, level, order):
    """The limit looked at the level before the order. On an account without positions, the first order passed whatever
    its size, and the limit only stopped the one after it."""
    if held:
        broker.open(BUY, held, sl=1.09)
    limits(MIN_MARGIN_LEVEL_PCT="300")
    for answer in (preview(volume=volume, **order), place(volume=volume, **order)):
        assert (answer["success"], answer["guardrail_rule"]) == (False, "account_risk"), answer
        assert f"the margin level is {level}" in answer["error"] and "300%" in answer["error"]
    assert not broker.sent
    assert place(volume=3.0 - held, **order)["success"] is True


def test_a_wider_stop_does_not_count_the_margin_of_its_position_twice(broker, limits):
    held = broker.open(BUY, 5.0, sl=1.095)
    limits(MIN_MARGIN_LEVEL_PCT="150")  # The level is 182%. With the same margin again, it would be 91%.
    assert modify(held, stop_loss=1.094)["success"] is True


@pytest.mark.parametrize("least, accepted", [("115", True), ("120", False)])
def test_a_pending_order_counts_with_its_margin_when_it_changes(broker, limits, least, accepted):
    """MetaTrader reserves no margin for it before it is filled."""
    ticket = place(order_type="BUY_LIMIT", price=1.08, volume=8.0, stop_loss=1.0795)["order"]
    limits(MIN_MARGIN_LEVEL_PCT=least)
    answer = modify(ticket, stop_loss=1.079)
    assert answer["success"] is accepted, answer
    assert accepted or "the margin level is 115.7%" in answer["error"]


def test_without_the_margin_of_the_order_the_present_level_counts(broker, limits, monkeypatch):
    limits(MIN_MARGIN_LEVEL_PCT="300")
    monkeypatch.setattr(broker, "order_calc_margin", lambda *_args: None)
    monkeypatch.setattr(broker, "account_info", lambda info=broker.account_info: SimpleNamespace(
        **{**vars(info()), "margin": 4000.0, "margin_free": 6000.0, "margin_level": 250.0},
    ) if broker.positions else info())
    answer = preview(stop_loss=1.095, detail="full")
    assert answer["preview_ok"] is True and "guardrails_incomplete" in codes(answer)
    assert answer["guardrails_preview"]["checks_not_performed"] == ["margin_level_after"]


def test_blocked_symbols_that_do_not_exist_are_named(broker, limits):
    """US500 on the list let an order for US500.cash pass, and nobody said so."""
    broker.add("US500.cash").add("XAUUSD")
    limits(BLOCKED_SYMBOLS="US500,XAUUSD,US500.CASH,EUR/USD")
    answer = trade_account_info(__cli_raw=True)
    assert [(row["code"], row["message"].split(",")[0]) for row in answer["warnings"]] == [
        ("blocked_symbol_not_listed", f"MTDATA_TRADE_BLOCKED_SYMBOLS has {name}") for name in ("US500", "EUR/USD")
    ]
    assert "US500.cash" in answer["warnings"][0]["message"]
    limits(BLOCKED_SYMBOLS="US500.cash,xauusd")
    assert "warnings" not in trade_account_info(__cli_raw=True)
