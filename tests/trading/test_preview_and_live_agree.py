"""The preview must say yes to exactly those orders that mtdata sends and that the settings of the broker allow."""

import itertools

import pytest

from tests.trading._broker import BUY, SELL, Broker, place, preview

ORDERS = {
    "BUY": {"stop_loss": 1.09, "take_profit": 1.12},
    "SELL": {"stop_loss": 1.12, "take_profit": 1.09},
    "BUY_LIMIT": {"price": 1.095, "stop_loss": 1.09, "take_profit": 1.12},
    "SELL_LIMIT": {"price": 1.105, "stop_loss": 1.12, "take_profit": 1.09},
    "BUY_STOP": {"price": 1.105, "stop_loss": 1.09, "take_profit": 1.12},
    "SELL_STOP": {"price": 1.095, "stop_loss": 1.12, "take_profit": 1.09},
    "BUY_STOP_LIMIT": {"price": 1.105, "stop_limit_price": 1.103, "stop_loss": 1.09, "take_profit": 1.12},
}
ACCOUNTS = {
    "hedging": lambda: Broker(),
    "hedging, short": lambda: opened(Broker(), SELL),
    "netting": lambda: Broker(netting=True),
    "netting, long": lambda: opened(Broker(netting=True), BUY),
    "netting, short": lambda: opened(Broker(netting=True), SELL),
    "netting, long, margin used up": lambda: opened(Broker(netting=True, equity=600.0), BUY),
    "hedging, margin used up": lambda: opened(Broker(equity=600.0), BUY),
}
SITUATIONS = {
    "quote of 25 s ago": {"last_quote": "2026-12-22 13:59:35"},
    "quote of 2 minutes ago": {"last_quote": "2026-12-22 13:58"},
    "no spread": {"ask": 1.1},
    "crossed": {"ask": 1.0999},
    "no ask": {"ask": 0.0},
    "no quote": {"price": 0.0, "ask": 0.0},
    "disabled": {"trade_mode": 0},
    "long only": {"trade_mode": 1},
    "short only": {"trade_mode": 2},
    "close only": {"trade_mode": 3},
    "no limit orders": {"order_mode": 127 - 2},
    "no stop orders": {"order_mode": 127 - 4},
    "volume limit": {"volume_limit": 0.55},
    "tiny volume limit": {"volume_limit": 0.05},
    "stops far away": {"trade_stops_level": 2000},
}


def opened(broker, side):
    broker.add()
    broker.open(side, 0.5, sl=1.09 if side == BUY else 1.12, tp=1.12 if side == BUY else 1.09)
    return broker


def compare(monkeypatch, account, settings, kind, volume=0.1, **order):
    broker = ACCOUNTS[account]().install(monkeypatch)
    opened_before = broker.positions
    broker.add(**settings)
    broker.positions = opened_before
    shown = preview(order_type=kind, volume=volume, **order)
    assert not broker.sent
    done = place(order_type=kind, volume=volume, **order)
    decision = f"{shown.get('blockers')} {shown.get('error')} / {done.get('error')} {done.get('retcode_name')}"
    assert shown["preview_ok"] is (done["success"] is True), decision
    assert shown["preview_ok"] is bool(broker.sent), decision
    return shown, done


@pytest.mark.parametrize("levels", ["with levels", "without levels"])
@pytest.mark.parametrize("account", ACCOUNTS)
def test_on_every_kind_of_account(monkeypatch, account, levels):
    """The preview approved orders that the live path refused on netting accounts, and refused closing sells."""
    for kind, volume in itertools.product(ORDERS, (0.1, 0.5, 0.8)):
        order = dict(ORDERS[kind], require_stop_loss=levels == "with levels")
        if levels == "without levels":
            order = {name: value for name, value in order.items() if name not in ("stop_loss", "take_profit")}
        compare(monkeypatch, account, {}, kind, volume, **order)


@pytest.mark.parametrize("situation", SITUATIONS)
def test_whatever_the_market_does_or_the_symbol_allows(monkeypatch, situation):
    """The preview called orders eligible that the settings of the symbol forbid."""
    for account, kind in itertools.product(("hedging", "netting, long"), ORDERS):
        order = {} if account != "hedging" and kind in ("BUY", "SELL") else ORDERS[kind]
        compare(monkeypatch, account, SITUATIONS[situation], kind, **order)


@pytest.mark.parametrize("kind, settings, code", [
    ("BUY", {"trade_mode": 0}, "symbol_trading_disabled"),
    ("SELL", {"trade_mode": 1}, "symbol_long_only"),
    ("BUY", {"trade_mode": 2}, "symbol_short_only"),
    ("BUY", {"trade_mode": 3}, "symbol_close_only"),
    ("BUY_LIMIT", {"order_mode": 127 - 2}, "order_type_not_allowed"),
    ("BUY", {"volume_limit": 0.05}, "volume_limit_exceeded"),
])
def test_what_the_symbol_forbids_has_a_name(monkeypatch, kind, settings, code):
    shown, done = compare(monkeypatch, "hedging", settings, kind, **ORDERS[kind])
    assert (shown["error_code"], done["error_code"], shown["blockers"]) == (code, code, [code])


def test_settings_that_a_broker_leaves_out_forbid_nothing(monkeypatch):
    settings = {"order_mode": 0, "expiration_mode": 0, "volume_limit": 0.0, "trade_mode": None}
    broker = Broker().add(**settings).install(monkeypatch)
    broker.strict = False
    for kind in ORDERS:
        assert preview(order_type=kind, **ORDERS[kind])["preview_ok"] is True


def test_a_refusal_names_every_reason(broker):
    """The live order named only the first reason, so each correction ended at the next one."""
    wrong = {"volume": 0.123, "stop_loss": 1.2, "take_profit": 1.0}
    for answer in (preview(**wrong), place(**wrong)):
        assert answer["blockers"] == ["invalid_volume", "invalid_stop_loss", "invalid_take_profit"]
        assert "0.12" in answer["error"] and "bid 1.1" in answer["error"] and "entry price 1.1001" in answer["error"]
