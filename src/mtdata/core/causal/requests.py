"""What a caller may ask the tools for relations between markets."""

from __future__ import annotations

from typing import Annotated, Any, List, Literal, Optional

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

from mtdata.analytics.cointegration import FEWEST_BARS, MOST_TOGETHER
from mtdata.analytics.comovement import fewest_samples
from mtdata.shared.constants import MAX_HISTORY_BARS
from mtdata.shared.schema import DetailLiteral, SymbolsText, TimeframeLiteral
from mtdata.utils.coercion import exact_integer

_Count = Annotated[int, BeforeValidator(exact_integer)]
_Share = Annotated[float, Field(gt=0.0, lt=1.0)]
_Transform = Literal["log_return", "pct", "diff", "level", "log_level"]
_TRANSFORM = (
    "What to compare: changes from bar to bar as log_return, pct or diff, or prices as level or log_level. Prices of "
    "unrelated markets often look related, because both wander, so for them nothing is tested."
)
_METHOD = "pearson compares the sizes of moves, spearman only their ranks, so that outliers count less."
_REMOVED = {
    **dict.fromkeys(
        ("bootstrap_samples", "seed"),
        "was removed. The interval comes from a formula that allows for changing volatility, not from resampling",
    ),
    "normalize": "was removed. It never changed a result",
}


class RelationRequest(BaseModel):
    """Which bars to compare. All tools for relations take these."""

    model_config = ConfigDict(extra="forbid")

    symbols: Optional[SymbolsText] = None
    timeframe: TimeframeLiteral = "H1"
    window_bars: _Count = Field(
        500, ge=2, le=MAX_HISTORY_BARS,
        description=(
            "Bars that every two symbols share at least, if MetaTrader has them. All pairs are compared since the same "
            "time, so those with longer trading hours can share more."
        ),
    )
    start: Optional[str] = Field(
        None,
        description=(
            "Use no bars before this time (UTC). If the period has more than window_bars, only the last ones count, and "
            "a warning says so."
        ),
    )
    end: Optional[str] = Field(None, description="Use the bars until this time (UTC), as if it were now.")
    include_incomplete: bool = Field(False, description="Use the bar that is still forming, too.")
    detail: DetailLiteral = Field(
        "compact", description="compact shows the results, full also the numbers behind each of them."
    )

    @model_validator(mode="before")
    @classmethod
    def _removed_names(cls, values: Any) -> Any:
        for name in _REMOVED.keys() & values.keys() if isinstance(values, dict) else ():
            raise ValueError(f"{name} {_REMOVED[name]}.")
        return values

    @property
    def names(self) -> List[str]:
        """The symbols as the caller wrote them."""
        return [name for part in (self.symbols or "").replace(";", ",").split(",") if (name := part.strip())]

    @property
    def is_full(self) -> bool:
        return self.detail == "full"

    def seconds(self, pairs: int) -> float:
        """Roughly how long the tests of so many pairs take, if that depends on more than their number."""
        return 0.0


class BasketRequest(RelationRequest):
    """Compare every two symbols of a list or a group."""

    symbols: Optional[SymbolsText] = Field(
        None,
        description=(
            "MT5 symbols, as a list or separated by commas (e.g. EURUSD,GBPUSD). One symbol alone stands for all "
            "visible symbols of its group. Leave it out if you give a group."
        ),
    )
    group: Optional[str] = Field(
        None,
        description="Compare the visible symbols of this group instead, such as Forex\\Majors. A unique part is enough.",
    )
    limit: _Count = Field(50, ge=1, description="Most rows of one page.")
    offset: _Count = Field(0, ge=0, description="Rows to skip, for the next page.")
    allow_partial: bool = Field(
        False, description="Go on without symbols that have no usable bars, and name them. By default, the call fails."
    )

    @model_validator(mode="after")
    def _selection(self) -> "BasketRequest":
        if self.names and self.group:
            raise ValueError("Give either symbols or group, not both")
        if not self.names and not (self.group or "").strip():
            raise ValueError("Name symbols such as EURUSD,GBPUSD, or a group such as Forex\\Majors")
        return self


def _enough_bars(request: Any, needed: int, *because: str) -> None:
    if request.window_bars < needed:
        settings = " and ".join(f"{name}={getattr(request, name)}" for name in because)
        need = "needs" if len(because) == 1 else "need"
        raise ValueError(f"{settings} {need} a window_bars of at least {needed}, not {request.window_bars}")


class CorrelationMatrixRequest(BasketRequest):
    method: Literal["pearson", "spearman"] = Field("pearson", description=_METHOD)
    transform: _Transform = Field("log_return", description=_TRANSFORM)
    min_overlap: _Count = Field(30, ge=2, description="Leave out pairs with fewer samples.")

    @model_validator(mode="after")
    def _window(self) -> "CorrelationMatrixRequest":
        _enough_bars(self, self.min_overlap, "min_overlap")
        return self


class CrossCorrelationRequest(RelationRequest):
    symbols: SymbolsText = Field(description="Two MT5 symbols, as a list or separated by a comma (e.g. EURUSD,GBPUSD).")
    window_bars: _Count = Field(500, ge=10, le=MAX_HISTORY_BARS, description="Bars that both symbols share.")
    max_lag: _Count = Field(
        20, ge=0,
        description="Longest lead to look for, in bars. More lags need a stronger lead to stand out from chance.",
    )
    method: Literal["pearson", "spearman"] = Field("pearson", description=_METHOD)
    transform: _Transform = Field("log_return", description=_TRANSFORM)
    min_overlap: _Count = Field(50, ge=5, description="Leave out lags with fewer samples.")

    @model_validator(mode="after")
    def _window(self) -> "CrossCorrelationRequest":
        if len(self.names) != 2:
            raise ValueError("Name exactly two symbols, such as EURUSD,GBPUSD")
        _enough_bars(self, self.max_lag + self.min_overlap, "max_lag", "min_overlap")
        return self

    def seconds(self, pairs: int) -> float:
        """The second part is for a clear lag, which is tested next to as many past moves of the follower."""
        return self.window_bars * (1e-7 * self.max_lag + 2e-9 * self.max_lag**2)


class CausalDiscoverRequest(BasketRequest):
    max_lag: _Count = Field(5, ge=1, description="Test the last 1, 2, ... moves of a symbol up to this number.")
    significance: _Share = Field(
        0.05,
        description="Chance of finding at least one link where there is none, over all tested pairs and lags together.",
    )
    transform: Literal["log_return", "pct", "diff"] = Field(
        "log_return", description="How to measure the moves from bar to bar. For prices, use cointegration_test."
    )

    @model_validator(mode="after")
    def _window(self) -> "CausalDiscoverRequest":
        _enough_bars(self, fewest_samples(self.max_lag), "max_lag")
        return self

    def seconds(self, pairs: int) -> float:
        """There is a test in both directions for every number of lags, each slower than the one before."""
        return 2 * pairs * self.window_bars * (3.3e-9 * self.max_lag**3 + 7.5e-8 * self.max_lag**2)


class CointegrationTestRequest(BasketRequest):
    limit: Optional[Annotated[int, Field(ge=1), BeforeValidator(exact_integer)]] = Field(
        None, description="Most rows of one page. By default 10, and every row in the full answer."
    )
    transform: Literal["log_level", "level"] = Field(
        "log_level", description="Test the logs of prices (log_level) or the prices themselves (level)."
    )
    method: Literal["engle_granger", "johansen"] = Field(
        "engle_granger",
        description=f"engle_granger tests every pair, johansen the whole basket at once, {MOST_TOGETHER} symbols at most.",
    )
    trend: Literal["c", "ct", "ctt", "n"] = Field(
        "c",
        description=(
            "What the distance between the prices may do besides returning to a mean: c nothing, ct follow a straight "
            "trend, ctt a curved one (not with johansen). With n, that mean is zero."
        ),
    )
    k_ar_diff: _Count = Field(1, ge=0, description="Past moves that the Johansen test takes into account.")
    significance: _Share = Field(
        0.05,
        description=(
            "Chance of finding at least one relation where there is none, over all tested pairs together. johansen "
            "takes only 0.01, 0.05 or 0.1."
        ),
    )
    min_overlap: _Count = Field(
        80, ge=2,
        description=f"Leave out pairs with fewer shared bars. engle_granger needs at least {FEWEST_BARS}.",
    )

    @model_validator(mode="after")
    def _window(self) -> "CointegrationTestRequest":
        if self.method == "johansen":
            if self.trend == "ctt":
                raise ValueError("johansen takes a trend of n, c or ct")
            if self.significance not in (0.01, 0.05, 0.1):
                raise ValueError("johansen takes a significance of 0.01, 0.05 or 0.1")
        elif min(self.window_bars, self.min_overlap) < FEWEST_BARS:
            raise ValueError(f"window_bars and min_overlap must be at least {FEWEST_BARS} for engle_granger")
        _enough_bars(self, self.min_overlap, "min_overlap")
        return self

    @property
    def most_symbols(self) -> Optional[int]:
        return MOST_TOGETHER if self.method == "johansen" else None
