"""Closes while the broker or another program changes the same position."""

from tests.trading._broker import BUY, close


def test_a_close_while_the_broker_carries_out_the_stop_waits_for_it(broker):
    """'Too close to the price, wait until it has moved', although the stop was closing the position at that moment."""
    ticket = broker.open(BUY, 0.1, sl=1.09)
    broker.hit_stop(ticket, takes=0.3)
    answer = close(ticket=ticket)
    assert (answer["success"], answer["result"], answer["position_volume_left"]) == (True, "already_closed", 0), answer
