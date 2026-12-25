"""A price history with known volatility, served the way MT5 serves it."""

from datetime import datetime, timezone
from unittest.mock import patch

import numpy as np
import pandas as pd

from mtdata.forecast import volatility as vol
from mtdata.shared.constants import TIMEFRAME_SECONDS
from mtdata.utils.utils import _parse_end_datetime, _parse_start_datetime

DAY = 86_400
MONDAY = 1_704_067_200  # 2024-01-01 00:00 UTC
STEPS = 50  # price changes inside each short bar

DIRECT_METHODS = (
    "adaptive", "ewma", "parkinson", "gk", "rs", "yang_zhang", "rolling_std", "realized_kernel", "har_rv",
)
GARCH_METHODS = ("garch", "egarch", "gjr_garch", "garch_t", "egarch_t", "gjr_garch_t", "figarch")
GENERAL_METHODS = ("arima", "sarima", "ets", "theta")


def waves(times):
    """Volatility that rises and falls over several days, as that of real markets does."""
    return 1e-3 * np.exp(0.8 * np.sin((times - MONDAY) / (3 * DAY)))


class PriceHistory:
    """A random walk in short bars, and the longer bars made from them.

    ``size`` is the standard deviation of a short bar's return: one number, or a function
    of the times at which the bars open. ``session`` holds the hours of opening and closing.
    """

    def __init__(self, days=60, *, seconds=300, size=1e-3, seed=1, weekends=True, session=(0, 24), warnings=()):
        times = MONDAY + np.arange(days * DAY // seconds) * seconds
        times = times[(times % DAY >= session[0] * 3_600) & (times % DAY < session[1] * 3_600)]
        if not weekends:
            times = times[(times - MONDAY) // DAY % 7 < 5]
        sizes = size(times) if callable(size) else np.full(len(times), size)
        moves = np.random.default_rng(seed).normal(0, 1 / np.sqrt(STEPS), (len(times), STEPS)) * sizes[:, None]
        path = np.cumsum(moves).reshape(moves.shape)
        opened = np.concatenate(([0.0], path[:-1, -1]))
        self.frame = pd.DataFrame({
            "time": times.astype(float),
            "open": opened,
            "high": np.maximum(opened, path.max(axis=1)),
            "low": np.minimum(opened, path.min(axis=1)),
            "close": path[:, -1],
        })
        self.frame.loc[:, "open":] = 100 * np.exp(self.frame.loc[:, "open":])
        self.warnings = list(warnings)
        self.calls = []

    def bars(self, timeframe):
        seconds, first = TIMEFRAME_SECONDS[timeframe], 3 * DAY if timeframe == "W1" else 0  # weeks start on Sunday
        opened = (self.frame["time"] - first) // seconds * seconds + first
        if timeframe == "MN1":
            months = pd.to_datetime(self.frame["time"], unit="s").dt.to_period("M").dt.start_time
            opened = (months - pd.Timestamp(0)) / pd.Timedelta(seconds=1)
        rules = {"open": "first", "high": "max", "low": "min", "close": "last"}
        return self.frame.groupby(opened).agg(rules).reset_index()

    def jump(self, bars, size, seed=6):
        """Add a jump of about ``size`` to the price before each of these short bars."""
        jumps = np.where(bars, np.random.default_rng(seed).normal(0, size, len(self.frame)), 0.0)
        self.frame.loc[:, "open":] = self.frame.loc[:, "open":].mul(np.exp(np.cumsum(jumps)), axis=0)

    def fetch(
        self, symbol, timeframe, need, as_of=None, *, start=None, end=None, include_incomplete=False, range_selection=None,
    ):
        """Stand in for the history loader: the newest bars, or with a start all bars of the period."""
        self.calls.append({"timeframe": timeframe, "need": need, "as_of": as_of, "start": start, "end": end})
        bars = self.bars(timeframe)
        cutoff = as_of or end
        if cutoff:
            closed = _parse_end_datetime(cutoff).replace(tzinfo=timezone.utc).timestamp()
            bars = bars[bars["time"] + TIMEFRAME_SECONDS[timeframe] <= closed]
        if start:
            bars = bars[bars["time"] >= _parse_start_datetime(start).replace(tzinfo=timezone.utc).timestamp()]
        bars = (bars if start and range_selection != "last_n" else bars.iloc[-need:]).reset_index(drop=True)
        bars.attrs["warnings"] = self.warnings
        return bars

    def forecast(self, timeframe="H1", horizon=1, method="adaptive", *, symbol="BTCUSD", **request):
        with patch.object(vol, "fetch_history_frame", self.fetch):
            return vol.forecast_volatility(symbol, timeframe, horizon, method, **request)

    def usual_volatility(self, *args, hour=None, forecasts=12, key="volatility_per_bar", **request):
        """Average forecast on several days, because a single one contains much chance.

        The forecasts start at different hours, or all at ``hour``.
        """
        last_day = int(self.frame["time"].iloc[-1] - MONDAY) // DAY
        variances = []
        for number in range(forecasts):
            opened = 5 * number % 24 if hour is None else hour
            now = MONDAY + (last_day - 3 * number) * DAY + opened * 3_600
            as_of = datetime.fromtimestamp(now, timezone.utc).isoformat()
            result = self.forecast(*args, as_of=as_of, **request)
            assert result["success"] is True, result
            variances.append(result[key] ** 2)
        return float(np.sqrt(np.mean(variances)))


def frame_forecast(frame, timeframe="H1", horizon=1, method="adaptive", *, symbol="BTCUSD", **request):
    """Forecast from exactly these bars."""
    with patch.object(vol, "fetch_history_frame", return_value=frame):
        return vol.forecast_volatility(symbol, timeframe, horizon, method, **request)
