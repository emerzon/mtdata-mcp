"""Nobody is refused candles that are all there, whatever the time and the market."""

import numpy as np
import pytest

from ._market import CODES, SYMBOLS, codes, texts, times

SECONDS = {"M5": 300, "H1": 3600, "D1": 86_400}


@pytest.mark.parametrize("now", [
    "2026-12-18 21:59", "2026-12-18 22:01", "2026-12-19 12:00", "2026-12-20 21:59", "2026-12-20 22:07", "2026-12-20 23:07",
    "2026-12-21 00:30", "2026-12-21 14:29", "2026-12-21 14:36", "2026-12-21 22:30", "2026-12-21 23:01", "2026-12-22 12:00",
])
@pytest.mark.parametrize("timeframe", list(SECONDS))
def test_a_complete_history_is_never_refused_or_called_old(market, timeframe, now):
    """Weekend, first minutes of the week, break of an index, night and opening of a stock."""
    market = market(now)
    for symbol in SYMBOLS:
        opens = market.load(symbol, timeframe, 12)["time"]
        complete = opens[opens + SECONDS[timeframe] <= market.raw(market.now)][-1]

        answer = market.ask(symbol, timeframe, limit=1)

        assert answer.get("success") is True, (symbol, answer.get("error"))
        assert times(answer) == [f"{np.datetime64(int(complete - market.offset(market.now)), 's')}"[:16] + "Z"], symbol
        is_closed = market.symbols[symbol].last_quote is not None
        assert codes(answer) in ([], ["market_closed"] * is_closed), (symbol, texts(answer))
