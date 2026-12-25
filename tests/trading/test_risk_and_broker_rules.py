"""trade_risk_analyze only recommends a trade that trade_place would send."""

import pytest

from tests.trading._broker import BUY, SELL, place, preview


def analyze(risk_pct=1.0, **request):
    from mtdata.core.trading.requests import (
        FixedFractionSizing,
        TradeRiskAnalyzeRequest,
    )
    from mtdata.core.trading.risk import trade_risk_analyze

    if risk_pct:
        request["sizing"] = FixedFractionSizing(risk_pct=risk_pct)
    return trade_risk_analyze(request=TradeRiskAnalyzeRequest(symbol="EURUSD", detail="full", **request), __cli_raw=True)


@pytest.mark.parametrize("risk_pct", [1.0, None])
@pytest.mark.parametrize("direction, too_close, code, nearest", [
    ("long", {"stop_loss": 1.0995}, "invalid_stop_loss", "1.099."),
    ("long", {"stop_loss": 1.095, "take_profit": 1.1005}, "invalid_take_profit", "1.101."),
    ("short", {"stop_loss": 1.1006}, "invalid_stop_loss", "1.1011."),
    # From a pending entry
    ("long", {"entry": 1.09, "stop_loss": 1.0895}, "invalid_stop_loss", "1.089."),
])
def test_levels_too_close_for_the_broker_are_no_candidate(broker, risk_pct, direction, too_close, code, nearest):
    """The closer the stop, the larger the volume that came out: 1.66 lots here."""
    broker.symbols["EURUSD"].trade_stops_level = 100
    answer = analyze(risk_pct, direction=direction, **too_close)
    assert (answer["success"], answer["candidate_valid"], answer["error_code"]) == (False, False, code)
    assert nearest in answer["error"] and "100 points" in answer["error"]
    assert not (answer.get("position_sizing") or {}).get("suggested_volume")

    order = {"order_type": "BUY" if direction == "long" else "SELL", **too_close}
    if "entry" in order:
        order.update(order_type="BUY_LIMIT", price=order.pop("entry"))
    assert preview(**order)["error_code"] == code


@pytest.mark.parametrize("risk_pct", [1.0, None])
@pytest.mark.parametrize("request_", [
    {"direction": "long", "stop_loss": 0.005}, {"direction": "short", "stop_loss": 9.0},
    {"direction": "long", "stop_loss": 0.005, "entry": 1.05},
])
def test_a_distance_in_place_of_the_stop_price_gets_advice(broker, risk_pct, request_):
    """trade_place gave it, but also spoke of an argument that this tool does not have."""
    answer = analyze(risk_pct, **request_)
    assert (answer["success"], answer["error_code"]) == (False, "stop_loss_too_far")
    assert answer["remediation"] == "Give the price of the stop, not its distance."


def test_the_nearest_stop_that_the_broker_takes_is_a_candidate(broker):
    broker.symbols["EURUSD"].trade_stops_level = 100
    answer = analyze(direction="long", stop_loss=1.099)
    assert answer["candidate_valid"] is True
    assert place(volume=answer["position_sizing"]["suggested_volume"], stop_loss=1.099)["success"] is True


@pytest.mark.parametrize("mode, long_works, short_works", [
    ("FULL", True, True), ("LONGONLY", True, False), ("SHORTONLY", False, True), ("CLOSEONLY", False, False),
    ("DISABLED", False, False),
])
def test_only_directions_that_the_broker_allows_are_candidates(broker, mode, long_works, short_works):
    broker.symbols["EURUSD"].trade_mode = getattr(broker, f"SYMBOL_TRADE_MODE_{mode}")
    for direction, side, stop_loss, works in (("long", "BUY", 1.095, long_works), ("short", "SELL", 1.105, short_works)):
        answer = analyze(direction=direction, stop_loss=stop_loss)
        order = preview(order_type=side, stop_loss=stop_loss)
        assert answer["candidate_valid"] is order["success"] is works
        assert answer.get("error_code") == order.get("error_code")


def test_a_limit_for_the_total_volume_limits_the_size(broker):
    broker.symbols["EURUSD"].volume_limit = 0.5
    broker.open(BUY, 0.2, sl=1.09)
    broker.open(SELL, 0.4, sl=1.11)
    place(order_type="BUY_LIMIT", price=1.09, volume=0.1, stop_loss=1.08)
    answer = analyze(5.0, direction="long", stop_loss=1.095)
    size = answer["position_sizing"]
    assert (answer["candidate_valid"], size["suggested_volume"], size["volume_max"]) == (True, 0.2, 100.0)
    assert size["unconstrained_volume"] == 0.98  # What a risk of 5% would allow
    assert any("0.5 lots of EURUSD in one direction" in note and "0.2 are left" in note for note in size["sizing_notes"])
    assert preview(volume=0.21, stop_loss=1.095)["error_code"] == "volume_limit_exceeded"
    assert place(volume=0.2, stop_loss=1.095)["success"] is True

    answer = analyze(direction="long", stop_loss=1.095)
    assert (answer["candidate_valid"], answer["error_code"]) == (False, "volume_limit_exceeded")
    assert analyze(direction="short", stop_loss=1.105)["position_sizing"]["suggested_volume"] == 0.1
