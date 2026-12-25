"""The pattern tool on the made-up market of the candle tests: weekends, nights, a moving clock and a slow terminal."""

from __future__ import annotations

from mtdata.core.patterns import patterns_detect
from mtdata.core.patterns_requests import PatternsDetectRequest
from tests.services.candles import _market
from tests.services.candles._market import NOW


class Market(_market.Market):
    """``load(symbol, timeframe, days)`` gives a symbol bars, ``detect`` asks for its patterns, and ``reads`` lists what
    the terminal had to load."""

    def __init__(self, now: str = NOW, *loaded: tuple[str, float], symbol: str = "EURUSD"):
        super().__init__(now)
        self.symbol = symbol
        for timeframe, days in loaded:
            self.load(symbol, timeframe, days)

    def detect(self, **request) -> dict:
        """What the tool returns, before anything is left out of a short answer."""
        return patterns_detect(request=PatternsDetectRequest(**{"symbol": self.symbol, **request}), __cli_raw=True)
