"""How the state of the margin is judged, and how far the account is from the broker closing its positions."""

from types import SimpleNamespace

import pytest

from mtdata.core.trading import trade_account_info
from mtdata.core.trading.safety import assess_margin_stress
from tests.trading._broker import BUY, Broker, place, preview, session

ORDER = {"normal": 0, "stressed": 1, "critical": 2}


def _account(level, *, call=100.0, stop_out=50.0, mode=0, equity=10_000.0):
    margin = equity / level * 100.0
    return type("Account", (), {
        "equity": equity, "margin": margin, "margin_free": equity - margin, "margin_level": level, "margin_so_mode": mode,
        "margin_so_call": call, "margin_so_so": stop_out,
    })


@pytest.mark.parametrize("level, levels, status, stop_out_at, loss, share", [
    (156.0, {"stop_out": 50.0}, "normal", 50.0, 6_794.87, 67.9),
    (156.0, {"stop_out": 100.0}, "normal", 100.0, 3_589.74, 35.9),
    (145.0, {"stop_out": 20.0}, "stressed", 20.0, 8_620.69, 86.2),
    (120.0, {"stop_out": 20.0}, "critical", 20.0, 8_333.33, 83.3),
    (170.0, {"call": 150.0, "stop_out": 100.0}, "critical", 100.0, 4_117.65, 41.2),
    (200.0, {"call": 150.0, "stop_out": 100.0}, "stressed", 100.0, 5_000.0, 50.0),
    (200.0, {"call": 7_000.0, "stop_out": 4_000.0, "mode": 1}, "stressed", 80.0, 6_000.0, 60.0),  # money, not percent
    (90.0, {"stop_out": 100.0}, "critical", 100.0, 0.0, 0.0),
])
def test_the_distance_to_the_stop_out_is_shown(level, levels, status, stop_out_at, loss, share):
    """156% was called healthy, whether the account could lose a third of its equity or two thirds."""
    result = assess_margin_stress(_account(level, **levels))
    assert result["status"] == status
    assert (result["stop_out_level_pct"], result["loss_to_stop_out"]) == (stop_out_at, loss)
    assert result["loss_to_stop_out_pct_of_equity"] == share
    assert len(result["reasons"]) == (status != "normal")


@pytest.mark.parametrize("call, stop_out", [(None, None), (0.0, 0.0), (30.0, 10.0), (100.0, 100.0), (150.0, 120.0)])
def test_no_broker_makes_the_bands_looser(call, stop_out):
    for level in range(50, 400, 5):
        status = assess_margin_stress(_account(level, call=call, stop_out=stop_out))["status"]
        least = "critical" if level <= 120 else "stressed" if level <= 150 else "normal"
        assert ORDER[status] >= ORDER[least], level


@pytest.mark.parametrize("free, status", [(1_000.0, "critical"), (2_500.0, "stressed"), (2_600.0, "normal")])
def test_open_profit_that_is_no_free_margin_does_not_make_the_bands_looser(broker, monkeypatch, free, status):
    """Some brokers leave it out. The level of 222% looks fine then, while next to nothing is left for another order."""
    account = {**vars(broker.account_info()), "profit": 6_000.0, "margin": 4_500.0, "margin_free": free, "margin_level": 222.2}
    monkeypatch.setattr(broker, "account_info", lambda: SimpleNamespace(**account))
    answer = trade_account_info(__cli_raw=True)
    assert (answer["account_risk_status"], answer["new_exposure_allowed"]) == (status, status != "critical")
    order = place(volume=0.01, stop_loss=1.095)
    assert order["success"] is (status != "critical")
    assert status != "critical" or order["blockers"] == ["critical_margin_stress"] and "used up" in order["error"]


def test_an_account_without_free_margin_names_its_level(broker):
    broker.margin = 11_000.0
    answer = place(volume=0.01, stop_loss=1.095)
    assert answer["blockers"][:2] == ["no_free_margin", "critical_margin_stress"] and "margin level is 90.91%" in answer["error"]


def test_without_positions_there_is_nothing_to_close():
    result = assess_margin_stress({"equity": 1_000.0, "margin": 0.0, "margin_free": 1_000.0, "margin_level": 0.0})
    assert result == {"status": "normal", "margin_level_pct": None, "reasons": []}


@pytest.mark.parametrize("netting, mode", [(False, "hedging"), (True, "netting")])
def test_account_and_session_say_how_much_can_be_lost(monkeypatch, netting, mode):
    broker = Broker(netting=netting).add().install(monkeypatch)
    broker.open(BUY, 5.0, sl=1.09)
    account = trade_account_info(__cli_raw=True)
    assert (account["account_risk_status"], account["margin_mode"]) == ("normal", mode)
    assert (account["stop_out_level_pct"], account["loss_to_stop_out"]) == (50.0, 7_250.0)
    assert account["loss_to_stop_out_pct_of_equity"] == 72.5
    answer = session()
    assert answer["account"]["margin_mode"] == mode
    assert answer["trade_ready"]["margin_stress"]["loss_to_stop_out"] == 7_250.0


def test_a_broker_that_calls_early_stops_new_orders_earlier(broker, monkeypatch):
    broker.open(BUY, 4.5, sl=1.099)  # The level is 202%.
    assert preview(volume=0.01, stop_loss=1.095)["preview_ok"] is True
    calls_at_170 = {"margin_so_call": 170.0, "margin_so_so": 100.0}
    monkeypatch.setattr(broker, "account_info", lambda info=broker.account_info: type(info())(**{**vars(info()), **calls_at_170}))
    answer = place(volume=0.01, stop_loss=1.095)
    assert answer["blockers"] == ["critical_margin_stress"] and not broker.sent
