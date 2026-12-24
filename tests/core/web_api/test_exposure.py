"""GET /exposure: the user's own positions and orders on the chart."""


def _exposure(client):
    response = client.get("/api/v1/exposure", params={"symbol": "BTCUSD"})
    assert response.status_code == 200, response.text
    return response.json()


def test_rows_show_their_own_price_and_not_the_current_one(broker, client):
    """All lines of the chart lay on the quote, so nobody saw where he had entered or where an order waited."""
    broker.open(1, "BUY", 1_020.0, sl=1_000.0, tp=1_080.0)
    broker.open(2, "SELL", 1_090.0)
    broker.place(3, "BUY_LIMIT", 1_010.0)
    broker.place(4, "SELL_STOP", 1_005.0)
    answer = _exposure(client)
    assert [(row["ticket"], row["type"], row["price"]) for row in answer["positions"] + answer["pending"]] == [
        (1, "BUY", 1_020.0), (2, "SELL", 1_090.0), (3, "BUY_LIMIT", 1_010.0), (4, "SELL_STOP", 1_005.0),
    ]
    first, second = answer["positions"]
    assert (first["sl"], first["tp"]) == (1_000.0, 1_080.0)
    assert "sl" not in second and "tp" not in second


def test_only_a_stop_limit_order_has_a_second_price(broker, client):
    broker.place(1, "BUY_STOP_LIMIT", 1_095.0, limit_price=1_094.0)
    broker.place(2, "BUY_STOP", 1_095.0)
    both, one = _exposure(client)["pending"]
    assert (both["price"], both["stop_limit_price"]) == (1_095.0, 1_094.0)
    assert "stop_limit_price" not in one


def test_a_row_without_its_price_has_none(broker, client):
    """The current price is no stand-in for a price that the terminal does not name."""
    broker.open(1, "BUY", None)
    (row,) = _exposure(client)["positions"]
    assert row["ticket"] == 1 and "price" not in row


def test_large_tickets_arrive_exactly(broker, client):
    """JavaScript rounds numbers beyond 2**53, so they come as text as well."""
    ticket = 2**53 + 1
    broker.open(ticket, "BUY", 1_020.0)
    assert _exposure(client)["positions"][0]["ticket_exact"] == str(ticket)


def test_no_position_or_order_disappears_without_a_word(broker, client):
    """Only the 20 oldest of each were drawn, so the ones just opened were missing."""
    for number in range(1, 503):
        broker.open(number, "BUY", 1_020.0)
    for number in range(30):
        broker.place(1_000 + number, "BUY_LIMIT", 1_010.0)
    answer = _exposure(client)
    assert (len(answer["positions"]), answer["positions_total"]) == (500, 502)
    assert {row["ticket"] for row in answer["positions"]} == set(range(3, 503))
    assert len(answer["pending"]) == 30 and "pending_total" not in answer
