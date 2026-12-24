"""Comments of orders. The MetaTrader5 package refuses requests with a comment of more than 29 characters."""

from tests.trading._broker import place

LEVELS = {"stop_loss": 1.095, "take_profit": 1.11}


def test_an_order_with_a_long_comment_is_sent(broker):
    """Comments of 30 or 31 characters passed the preview, and the live order ended with an unknown outcome."""
    answer = place(**LEVELS, comment="a comment of exactly 40 characters here!")
    assert answer["success"] is True
    assert broker.sent[0]["comment"] == answer["applied_comment"] == "a comment of exactly 40 chara"


def test_a_long_comment_does_not_cost_the_position_its_stop(broker):
    """Levels set in a request of their own took over the comment with a suffix. That was too long, and mtdata closed
    the position at once."""
    broker.takes_levels = False
    answer = place(**LEVELS, comment="24 characters are enough")
    assert answer["protection_status"] == "protected"
    assert broker.book == [("BUY", 0.1, 1.095, 1.11)]
