"""Comments of orders and closes. MetaTrader stores them as they are, but its package takes only 29 UTF-16 units."""

import pytest

from tests.trading._broker import BUY, Broker, close, codes, history, place, preview

LEVELS = {"stop_loss": 1.095, "take_profit": 1.11}


@pytest.mark.parametrize("comment", [
    "\u00dcbergang M\u00fcnchen", "EMA(20)/RSI:14 #7 [a] 100%", "\u7a81\u7834\u4e70\u5165", "a <b> & \"c\";  two blanks",
    "\U0001f600" * 14 + "x", "a comment of 29 characters...",
])
def test_a_comment_goes_out_as_it_was_written(broker, comment):
    """Umlauts, brackets and signs became blanks, and a Chinese comment was replaced by mtdata's own."""
    opened = place(**LEVELS, comment=comment)
    closed = close(ticket=opened["position_ticket"], comment=comment)
    assert [request["comment"] for request in broker.sent] == [row.comment for row in broker.deals] == [comment] * 2
    assert opened["success"] is closed["success"] is True
    assert "comment_changed" not in codes(opened) + codes(closed) + codes(preview(comment=comment, detail="full"))


@pytest.mark.parametrize("comment, applied", [
    ("a comment of exactly 40 characters here!", "a comment of exactly 40 chara"),
    ("\U0001f600" * 15, "\U0001f600" * 14),  # Each of them has two units, and none may be cut in two.
    ("two\r\nlines\tand\x00more\n", "two  lines and more"),
])
def test_a_comment_that_does_not_fit_is_changed_and_shown(broker, comment, applied):
    """Comments of 30 or 31 characters passed the preview, and the live order ended with an unknown outcome."""
    short, shown = (preview(**LEVELS, comment=comment, detail=detail) for detail in ("compact", "full"))
    opened = place(**LEVELS, comment=comment)
    closed = close(ticket=opened["position_ticket"], comment=comment)
    assert opened["success"] is closed["success"] is True
    assert [request["comment"] for request in broker.sent] == [applied] * 2 and shown["applied_comment"] == applied
    for answer in (short, shown, opened, closed):  # The short preview said nothing.
        (text,) = [row["message"] for row in answer["warnings"] if row["code"] == "comment_changed"]
        assert f"'{applied}'" in text


@pytest.mark.parametrize("detail", ["compact", "full"])
def test_a_changed_comment_leaves_the_other_warnings_as_they_are(broker, detail):
    """They became texts such as "{'code': 'no_take_profit', ...}", so a program that reacts to codes missed them."""
    plain = preview(stop_loss=1.095, detail=detail)["warnings"]
    changed = preview(stop_loss=1.095, comment="x" * 30, detail=detail)["warnings"]
    assert [row["code"] for row in plain] == ["no_take_profit"]
    assert changed[:-1] == plain and changed[-1]["code"] == "comment_changed"


def test_a_complete_comment_is_not_called_truncated(broker):
    """mtdata's own one for pending orders has 29 characters, and trade_history said comment_truncated=true."""
    ticket = place(order_type="BUY_LIMIT", price=1.09, stop_loss=1.08)["order"]
    broker.fill(ticket)
    (row,) = history(position_ticket=ticket, detail="full")["items"]
    assert row["comment"] == broker.sent[0]["comment"] and len(row["comment"]) == 29
    assert not any("comment_" in name for name in (*row, *row.get("raw", ())))


def test_a_long_comment_does_not_cost_the_position_its_stop(broker):
    """Levels set in a request of their own took over the comment with a suffix. That was too long, and mtdata closed
    the position at once."""
    broker.takes_levels = False
    answer = place(**LEVELS, comment="24 characters are enough")
    assert answer["protection_status"] == "protected"
    assert broker.book == [("BUY", 0.1, 1.095, 1.11)]


# --- a part of a position


@pytest.mark.parametrize("own", ["grid A level 3", "mtdata order 3f9a1c2b", "", "tab\there"])
def test_what_stays_open_keeps_its_comment(broker, own):
    """It read 'mtdata close' afterwards, so programs that know their positions by the comment did not find it any more."""
    ticket = broker.open(BUY, 0.3, comment=own)
    for dry_run in (True, False):
        answer = close(ticket=ticket, volume=0.1, dry_run=dry_run, detail="full")
        assert (answer["success"], answer["applied_comment"]) == (True, own) and "warnings" not in answer
    assert broker.positions[0].comment == broker.sent[0]["comment"] == own
    close(ticket=ticket)
    assert broker.sent[-1]["comment"] == "mtdata close"


def test_a_close_in_several_orders_keeps_the_comment_until_the_last_one(monkeypatch):
    """If the second order fails, the rest still carries it."""
    broker = Broker(equity=1e6).add(volume_max=5.0).install(monkeypatch)
    close(ticket=broker.open(BUY, 12.0, comment="grid A"))
    assert [request["comment"] for request in broker.sent] == ["grid A", "grid A", "mtdata close"]


def test_a_comment_for_a_part_is_that_of_the_rest_from_then_on(broker):
    ticket = broker.open(BUY, 0.3, comment="grid A level 3")
    for dry_run in (True, False):
        (warning,) = close(ticket=ticket, volume=0.1, comment="half off", dry_run=dry_run)["warnings"]
        assert warning["code"] == "position_comment_changed"
        assert f"position {ticket} gets the comment 'half off' instead of 'grid A level 3'" in warning["message"]
    assert broker.positions[0].comment == "half off"
    assert "warnings" not in close(ticket=ticket, volume=0.1, comment="half off")
    assert "warnings" not in close(ticket=ticket, comment="the end")


def test_a_comment_of_another_program_that_is_too_long_to_send_is_named(broker):
    """Programs inside MetaTrader can give a position 31 characters."""
    ticket = broker.open(BUY, 0.3, comment="x" * 31)
    for dry_run in (True, False):
        assert codes(close(ticket=ticket, volume=0.1, dry_run=dry_run)) == ["position_comment_changed"]
    assert broker.positions[0].comment == "x" * 29


def test_a_close_that_the_market_takes_only_in_part_names_the_new_comment(broker):
    broker.depth = 6.0
    answer = close(ticket=broker.open(BUY, 10.0, comment="grid A level 3"))
    assert answer["result"] == "partly_closed" and codes(answer) == ["position_comment_changed"]
