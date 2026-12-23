"""Past spreads are read from the first real tick of each requested time span."""

from types import SimpleNamespace

import pytest

from mtdata.services.data_service import fetch_first_quotes, ticks

HOUR = 3600
START = 1_704_067_200


class _Broker:
    COPY_TICKS_INFO = 7

    def __init__(self, quotes, **info):
        self.quotes = quotes
        self.asked = []
        self.info = SimpleNamespace(**{"name": "TEST", "visible": True, **info})

    def symbols_get(self):
        return [self.info]

    def symbol_info(self, name):
        return self.info if name == self.info.name else None

    def copy_ticks_from(self, symbol, start, count, flags):
        assert (symbol, count, flags) == (self.info.name, 1, self.COPY_TICKS_INFO)
        self.asked.append(start.timestamp())
        later = [quote for quote in self.quotes if quote[0] >= start.timestamp()]
        return [{"time": int(at), "time_msc": int(at * 1000), "bid": bid, "ask": ask} for at, bid, ask in later[:1]]


def _hours(count):
    return [(START + HOUR * i, START + HOUR * (i + 1)) for i in range(count)]


def _quoted(count, first=0):
    return [(START + HOUR * i + 2.5, 100.0, 100.0 + i) for i in range(first, count)]


def test_the_first_quote_of_each_span_is_returned():
    broker = _Broker([*_quoted(3), (START + 2 * HOUR + 60, 50.0, 60.0)])
    # A spread of zero is a real price at brokers that charge a commission instead.
    assert fetch_first_quotes("TEST", _hours(3), gateway=broker) == {
        START: (100.0, 100.0), START + HOUR: (100.0, 101.0), START + 2 * HOUR: (100.0, 102.0),
    }
    assert broker.asked == [START + 2 * HOUR, START + HOUR, START]


def test_a_quote_after_the_span_does_not_count():
    broker = _Broker([(START + HOUR, 100.0, 101.0)])
    assert fetch_first_quotes("TEST", _hours(1), gateway=broker) == {}
    assert fetch_first_quotes("TEST", [(START, START + HOUR + 1)], gateway=broker) == {START: (100.0, 101.0)}


@pytest.mark.parametrize("bid, ask", [(0.0, 101.0), (100.0, 0.0), (101.0, 100.0), (float("nan"), 101.0)])
def test_unusable_quotes_are_skipped(bid, ask):
    assert fetch_first_quotes("TEST", _hours(1), gateway=_Broker([(START + 1, bid, ask)])) == {}


def test_reading_stops_where_the_stored_ticks_begin():
    broker = _Broker(_quoted(100, first=90))
    assert len(fetch_first_quotes("TEST", _hours(100), gateway=broker)) == 10
    assert len(broker.asked) == 10 + ticks._MAX_MISSED_QUOTES


def _clock(monkeypatch, seconds_per_answer):
    now = [0.0]

    def monotonic():
        now[0] += seconds_per_answer / 2
        return now[0]

    monkeypatch.setattr(ticks, "time", SimpleNamespace(monotonic=monotonic))


def test_a_slow_answer_does_not_end_the_reading_if_it_holds_a_quote(monkeypatch):
    # A terminal that serves several programs at once is slow, but has the ticks.
    _clock(monkeypatch, 5.0)
    assert len(fetch_first_quotes("TEST", _hours(5), gateway=_Broker(_quoted(5)), time_limit_seconds=60.0)) == 5


def test_a_long_search_without_result_ends_the_reading(monkeypatch):
    _clock(monkeypatch, 5.0)
    broker = _Broker(_quoted(10, first=8))
    assert len(fetch_first_quotes("TEST", _hours(10), gateway=broker, time_limit_seconds=60.0)) == 2
    assert len(broker.asked) == 3


def test_reading_ends_at_the_time_limit(monkeypatch):
    _clock(monkeypatch, 1.0)
    quotes = fetch_first_quotes("TEST", _hours(50), gateway=_Broker(_quoted(50)), time_limit_seconds=8.0)
    assert 5 <= len(quotes) <= 10


def test_nothing_is_asked_without_spans_or_without_the_symbol():
    broker = _Broker(_quoted(3), name="OTHER")
    assert fetch_first_quotes("TEST", [], gateway=broker) == {}
    assert fetch_first_quotes("TEST", _hours(3), gateway=broker) == {}
    assert broker.asked == []


def test_public_symbol_names_are_understood():
    broker = _Broker(_quoted(1), name="EURUSD")
    assert fetch_first_quotes("EUR/USD", _hours(1), gateway=broker) == {START: (100.0, 100.0)}
