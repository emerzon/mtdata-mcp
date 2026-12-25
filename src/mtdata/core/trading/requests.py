from __future__ import annotations

import math
from contextlib import suppress
from typing import Annotated, Any, ClassVar, Dict, Literal, Optional, Union

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from ...analytics.return_scenarios import MAX_LOOKBACK
from ...shared.schema import DetailLiteral, TimeframeLiteral
from ...utils.barriers import normalize_trade_direction_alias
from ...utils.coercion import UNPARSED_BOOL, exact_integer, parse_strict_bool
from ...utils.time import MAX_TRADING_MINUTES_BACK
from . import validation
from .sizing import MAX_KELLY_R_MULTIPLE
from .time import ExpirationValue
from .validation import OrderTypeLiteral

MAGIC_NUMBER_DESCRIPTION = (
    "MT5 magic number: integer strategy/order identifier used to group EA or "
    "strategy trades. Accepted range is 0..18446744073709551615; zero is valid. "
    "Use as a filter for one strategy; omit for all magic numbers."
)
IDEMPOTENCY_KEY_DESCRIPTION = (
    "Any text that you use for this live request only. If the answer gets lost, repeat the request with the same key: "
    "within 24 hours, it does not trade twice, but says what the first one did and how things are now. After a clear "
    "refusal by the broker the same key sends again. A key belongs to one account. Previews ignore it."
)
HISTORY_MAGIC_NUMBER_DESCRIPTION = (
    "Only trades of one strategy, by its magic number. A deal counts for the strategy that opened its position, also if "
    "somebody closed it by hand or if it was opened before the period. Orders count by their own number. Zero stands for "
    "trades by hand; leave it out for all."
)


def _strict_trade_bool(value: Any) -> bool:
    parsed = parse_strict_bool(value)
    if parsed is UNPARSED_BOOL:
        raise ValueError("expected true or false")
    return bool(parsed)


StrictTradeBool = Annotated[bool, BeforeValidator(_strict_trade_bool)]


def _reject_numeric_flag(value: Any) -> Any:
    if isinstance(value, bool):
        raise ValueError("expected a number, not a boolean")
    return value


def _read_price(value: Any) -> float:
    """Say what a price looks like to whoever writes a comma, a percentage, or a distance in pips."""
    if not isinstance(value, bool):
        with suppress(TypeError, ValueError):
            return float(value)
    raise ValueError(f"must be a price such as 1.085, with a point, not {value!r}")


TradePrice = Annotated[float, BeforeValidator(_read_price)]
TradeAmount = Annotated[float, Field(allow_inf_nan=False), BeforeValidator(_reject_numeric_flag)]
# MetaTrader's package fails with larger numbers, and nobody knows then whether the order was sent.
TradeDeviation = Annotated[int, Field(ge=0, le=2**31 - 1), BeforeValidator(_reject_numeric_flag)]
TradeCount = Annotated[int, BeforeValidator(exact_integer)]
# Keep bounds on the numeric schema inside the pre-validator and optional union.
TradeHistoryMinutes = Annotated[int, Field(ge=1, le=MAX_TRADING_MINUTES_BACK), BeforeValidator(exact_integer)]
TradeLookback = Annotated[int, Field(ge=2, le=MAX_LOOKBACK), BeforeValidator(exact_integer)]
TradeVolume = Annotated[float, Field(gt=0.0, allow_inf_nan=False), BeforeValidator(_reject_numeric_flag)]


class FixedFractionSizing(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    method: Literal["fixed_fraction"] = "fixed_fraction"
    risk_pct: TradeAmount = Field(
        gt=0.0,
        le=100.0,
        description=(
            "Target account risk in percent (1 means 1%); must not "
            "exceed 100% of equity."
        ),
    )


class KellySizing(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    method: Literal["kelly"] = "kelly"
    win_rate: TradeAmount = Field(ge=0.0, le=1.0, description="Win probability as a fraction.")
    avg_win: TradeAmount = Field(
        gt=0.0,
        description=(
            "Average stake-normalized winning return (R-multiple), not "
            "account-currency PnL from trade_journal_analyze."
        ),
    )
    avg_loss: TradeAmount = Field(
        gt=0.0,
        description=(
            "Average stake-normalized losing return magnitude (R-multiple), not "
            "account-currency PnL from trade_journal_analyze. Losses that average "
            "more than 1R, the loss at the stop, reduce the risk in proportion."
        ),
    )
    fraction_multiplier: TradeAmount = Field(0.5, ge=0.0, description="Multiplier applied to raw Kelly.")
    max_risk_pct: TradeAmount = Field(
        2.0,
        gt=0.0,
        le=100.0,
        description=(
            "Maximum Kelly account risk in percent (1 means 1%); "
            "must not exceed 100% of equity."
        ),
    )

    @model_validator(mode="after")
    def _reject_currency_like_returns(self) -> "KellySizing":
        if self.avg_win > MAX_KELLY_R_MULTIPLE or self.avg_loss > MAX_KELLY_R_MULTIPLE:
            raise ValueError(
                "Kelly avg_win and avg_loss must be stake-normalized R-multiples "
                f"(each <= {MAX_KELLY_R_MULTIPLE:g}), not account-currency PnL. "
                "trade_journal_analyze summary.avg_win/avg_loss are currency "
                "amounts and cannot be copied here. Example: avg_win=1.2,avg_loss=1.0."
            )
        return self


RiskSizing = Annotated[Union[FixedFractionSizing, KellySizing], Field(discriminator="method")]


def _normalize_positive_ticket(value: Any) -> int:
    ticket = validation._parse_mt5_ticket(value)
    if ticket is None:
        raise ValueError("ticket is required")
    return ticket


def _normalize_magic(value: Any) -> int:
    magic = validation._parse_mt5_magic(value)
    if magic is None:
        raise ValueError("magic is required")
    return magic


MT5Ticket = Annotated[
    int,
    Field(ge=1, le=validation.MT5_UINT64_MAX),
    BeforeValidator(_normalize_positive_ticket),
]
MT5Magic = Annotated[
    int,
    Field(ge=0, le=validation.MT5_UINT64_MAX),
    BeforeValidator(_normalize_magic),
]


class _SideNormalizedRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    _directional_side: ClassVar[bool] = False

    @field_validator("side", mode="before", check_fields=False)
    @classmethod
    def _normalize_side(cls, value: Optional[str]) -> Optional[str]:
        normalized, error = validation._normalize_trade_side_filter(
            value,
            directional=cls._directional_side,
        )
        if error is not None:
            raise ValueError(error)
        return normalized


EXPIRATION_DESCRIPTION = (
    "When a pending order ends: '2 hours', a time, a date (its end), UTC epoch seconds, DAY for the end of the trading "
    "day, or GTC for never, which is the default."
)


class TradePlaceRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")
    # Two names of a broker can differ only in upper and lower case, so an order must not change the spelling.
    symbol_as_written: ClassVar[bool] = True

    symbol: str = Field(min_length=1)
    volume: TradeVolume = Field(
        description="Order size in lots (e.g. 0.01), not traded/tick volume.",
    )
    order_type: OrderTypeLiteral = Field(
        description=(
            "Order type: BUY/SELL for market orders, or "
            "BUY_LIMIT/BUY_STOP/BUY_STOP_LIMIT/SELL_LIMIT/SELL_STOP/"
            "SELL_STOP_LIMIT for pending orders."
        ),
    )
    price: Optional[TradePrice] = Field(
        default=None,
        description=(
            "Pending entry or stop-trigger price. Required for every pending order."
        ),
    )
    stop_limit_price: Optional[TradePrice] = Field(
        default=None,
        description=(
            "Limit price activated after the trigger for BUY_STOP_LIMIT or "
            "SELL_STOP_LIMIT. Required for stop-limit orders and invalid otherwise."
        ),
    )
    stop_loss: Optional[TradePrice] = None
    take_profit: Optional[TradePrice] = None
    expiration: Optional[ExpirationValue] = Field(default=None, description=EXPIRATION_DESCRIPTION)
    comment: Optional[str] = None
    magic: Optional[MT5Magic] = Field(
        default=None,
        description=(
            "MT5 magic number: integer strategy/order identifier used to group EA or "
            "strategy trades. Defaults to configured order_magic when omitted."
        ),
    )
    deviation: Optional[TradeDeviation] = Field(
        default=None,
        description=(
            "How many points the price of a market order may be worse than the quote. By default twice the current "
            "spread, and at least 20. Brokers with market execution ignore it."
        ),
    )
    dry_run: StrictTradeBool = Field(
        default=True,
        description=(
            "Preview the order without sending it to the broker. Defaults to "
            "true; set dry_run=false explicitly to place a live order. "
            "Accepts only true or false."
        ),
    )
    detail: Literal["compact", "standard", "full"] = Field(
        default="compact",
        description=(
            "compact shows what decides the order, and what became of a live one. standard and full add the quote, the "
            "account and the limits behind a preview, and full also how a live order was sent and checked."
        ),
    )
    require_stop_loss: StrictTradeBool = Field(
        default=True,
        description=(
            "Refuse an order without a stop_loss. Set it to false only for an order that really shall have none. "
            "A position that is opened without the stop or target of its order is always closed again."
        ),
    )
    idempotency_key: Optional[str] = Field(
        default=None,
        description=IDEMPOTENCY_KEY_DESCRIPTION,
    )

    @model_validator(mode="before")
    @classmethod
    def _name_the_new_switch(cls, values: Any) -> Any:
        if isinstance(values, dict) and "require_sl_tp" in values:
            raise ValueError(
                "require_sl_tp is now called require_stop_loss, and nothing was sent. It is true by default and demands "
                "only a stop_loss. require_stop_loss=false places an order without one."
            )
        return values

    @field_validator("order_type", mode="before")
    @classmethod
    def _normalize_order_type(cls, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        return value.strip().upper().replace("-", "_").replace(" ", "_")


class TradeModifyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    ticket: MT5Ticket
    detail: DetailLiteral = Field(
        default="compact",
        description="Response detail level for modify previews and result payloads.",
    )
    price: Optional[TradePrice] = None
    stop_limit_price: Optional[TradePrice] = Field(
        default=None,
        description=(
            "New limit leg for a stop-limit pending order. When omitted, an existing "
            "stop-limit order preserves its broker price_stoplimit value."
        ),
    )
    stop_loss: Optional[TradePrice] = Field(
        default=None,
        description=(
            "New stop-loss price. Zero is rejected; pass clear_stop_loss=true "
            "to remove an existing stop."
        ),
    )
    take_profit: Optional[TradePrice] = Field(
        default=None,
        description=(
            "New take-profit price. Zero is rejected; pass clear_take_profit=true "
            "to remove an existing take-profit."
        ),
    )
    clear_stop_loss: StrictTradeBool = Field(
        default=False,
        description=(
            "Explicitly remove stop-loss protection from the ticket. "
            "Accepts only true or false."
        ),
    )
    clear_take_profit: StrictTradeBool = Field(
        default=False,
        description=(
            "Explicitly remove take-profit protection from the ticket. "
            "Accepts only true or false."
        ),
    )
    expiration: Optional[ExpirationValue] = None
    dry_run: StrictTradeBool = Field(
        default=True,
        description=(
            "Preview the modification without sending it to the broker. Defaults "
            "to true; set dry_run=false explicitly to modify a live order or "
            "position. Accepts only true or false."
        ),
    )
    idempotency_key: Optional[str] = Field(
        default=None,
        description=IDEMPOTENCY_KEY_DESCRIPTION,
    )


class TradeCloseRequest(_SideNormalizedRequest):
    _directional_side: ClassVar[bool] = True
    # As in trade_place: a close must never reach the positions of another symbol.
    symbol_as_written: ClassVar[bool] = True

    ticket: Optional[MT5Ticket] = None
    target: Literal["positions", "pending", "all_exposure"] = Field(
        default="positions",
        description=(
            "Object class to act on. positions closes open positions only; "
            "pending cancels pending orders only; all_exposure cancels the orders, "
            "closes the positions, and then checks that nothing is left."
        ),
    )
    detail: DetailLiteral = Field(
        default="compact",
        description="Response detail level for close previews and result payloads.",
    )
    close_all: StrictTradeBool = Field(
        default=False,
        description=(
            "Select the whole account when ticket, symbol, and magic are omitted. "
            "Symbol or magic already defines a matching bulk scope. "
            "Accepts only true or false."
        ),
    )
    symbol: Optional[str] = Field(default=None, min_length=1)
    side: Optional[Literal["BUY", "SELL"]] = Field(
        default=None,
        description=(
            "Restrict open-position targets by side. BUY/LONG selects long "
            "positions; SELL/SHORT selects short positions. It does not filter "
            "pending orders. For all_exposure also specify symbol, magic, or close_all."
        ),
    )
    magic: Optional[MT5Magic] = Field(default=None, description=MAGIC_NUMBER_DESCRIPTION)
    volume: Optional[TradeVolume] = Field(
        default=None,
        description="Partial close volume in lots. Requires ticket.",
    )
    dry_run: StrictTradeBool = Field(
        default=True,
        description=(
            "Preview the close request without sending it to the broker. Defaults "
            "to true; set dry_run=false explicitly to close positions or cancel "
            "pending orders selected by target. Accepts only true or false."
        ),
    )
    confirm_close_all: StrictTradeBool = Field(
        default=False,
        description=(
            "Required for any ticketless live bulk operation, including symbol- "
            "or magic-scoped requests and target=all_exposure. "
            "Accepts only true or false."
        ),
    )
    pnl_filter: Literal["all", "profit", "loss"] = Field(
        default="all",
        description="Restrict matching positions to those in profit or in loss, with swap included.",
    )
    close_priority: Optional[
        Literal["loss_first", "profit_first", "largest_first"]
    ] = Field(
        default=None,
        description=(
            "When multiple positions match, choose close order by loss_first, "
            "profit_first (both with swap), or largest_first."
        ),
    )
    comment: Optional[str] = None
    deviation: Optional[TradeDeviation] = Field(
        default=None,
        description=(
            "How many points the price may be worse than the quote. By default twice the current spread, and at least "
            "20, counted anew for each try. Brokers with market execution ignore it."
        ),
    )
    idempotency_key: Optional[str] = Field(
        default=None,
        description=IDEMPOTENCY_KEY_DESCRIPTION,
    )

    @field_validator("symbol", mode="before")
    @classmethod
    def _reject_numeric_ticket_as_symbol(cls, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        text = value.strip()
        if text.isdigit() and len(text) >= 6:
            raise ValueError(
                f"{text} looks like a position ticket, not a symbol. "
                "Use --ticket to close by ticket."
            )
        return text

    @property
    def profit_only(self) -> bool:
        return self.pnl_filter == "profit"

    @property
    def loss_only(self) -> bool:
        return self.pnl_filter == "loss"


class TradeHistoryRequest(_SideNormalizedRequest):
    symbol_as_written: ClassVar[bool] = True

    history_kind: Literal["deals", "orders"] = Field(
        default="deals",
        description=(
            "Trade history type. deals = executed fills with P&L for journals; "
            "orders = order lifecycle events for audit/reconciliation."
        ),
    )
    detail: DetailLiteral = Field(
        default="compact",
        description=(
            "Response detail level. Compact returns a page of rows; "
            "summary returns period aggregates without rows; full adds the raw MT5 attributes."
        ),
    )
    start: Optional[str] = None
    end: Optional[str] = None
    symbol: Optional[str] = None
    magic: Optional[MT5Magic] = Field(
        default=None,
        description=HISTORY_MAGIC_NUMBER_DESCRIPTION,
    )
    side: Optional[str] = Field(
        default=None,
        description=(
            "For deal history, buy/sell filters execution fill direction while "
            "long/short filters derived position direction. Order history accepts "
            "buy/sell only."
        ),
    )
    position_ticket: Optional[MT5Ticket] = None
    deal_ticket: Optional[MT5Ticket] = None
    order_ticket: Optional[MT5Ticket] = None
    minutes_back: Optional[TradeHistoryMinutes] = Field(
        default=None,
        description=(
            "History lookback in minutes. Defaults to 10080 minutes (7 days) "
            "when start, end, and minutes_back are omitted. Maximum is "
            f"{MAX_TRADING_MINUTES_BACK} minutes (20 years)."
        ),
    )
    limit: TradeCount = Field(
        default=20,
        ge=1,
        le=500,
        description=(
            "Maximum rows returned per page. Defaults to 20; the safety cap is "
            "500. Use cursor pagination for larger result sets."
        ),
    )
    cursor: Optional[str] = Field(
        default=None,
        description=(
            "Opaque keyset continuation token from pagination.next_cursor. "
            "Reuse it with the same history kind, filters, time controls, and order."
        ),
    )
    order: Literal["desc", "asc"] = Field(
        default="desc",
        description="History time order. desc returns newest activity first.",
    )

    @model_validator(mode="after")
    def _reject_position_side_for_orders(self) -> "TradeHistoryRequest":
        if self.history_kind == "orders" and self.side in {"LONG", "SHORT"}:
            raise ValueError(
                "LONG/SHORT side filters require history_kind='deals' "
                "because order history has no derived position side. "
                "Use side=buy or side=sell for order direction."
            )
        if self.history_kind == "orders" and self.deal_ticket is not None:
            raise ValueError("deal_ticket is only for history_kind='deals'. Use order_ticket or position_ticket.")
        return self


class TradeJournalAnalyzeRequest(_SideNormalizedRequest):
    symbol_as_written: ClassVar[bool] = True

    detail: DetailLiteral = Field(
        default="compact",
        description=(
            "compact shows the result of the whole period. standard adds a table by symbol, summary also one by side. "
            "full adds the reasons of closing, the best and worst positions, and the closing deals."
        ),
    )
    start: Optional[str] = None
    end: Optional[str] = None
    symbol: Optional[str] = None
    magic: Optional[MT5Magic] = Field(
        default=None,
        description=HISTORY_MAGIC_NUMBER_DESCRIPTION,
    )
    side: Optional[str] = Field(
        default=None,
        description=(
            "long or short selects positions of this direction, buy or sell the closing deals of this direction. "
            "A sale closes a long position."
        ),
    )
    position_ticket: Optional[MT5Ticket] = None
    deal_ticket: Optional[MT5Ticket] = None
    minutes_back: Optional[TradeHistoryMinutes] = Field(
        default=None,
        description=(
            "How many minutes back the journal reaches. It is 43200 (30 days) if start, end, and minutes_back are "
            f"left out, and at most {MAX_TRADING_MINUTES_BACK} (20 years)."
        ),
    )
    limit: TradeCount = Field(
        default=50,
        ge=1,
        description="Most closing deals in items, which only detail=full has. The statistics always cover all of them.",
    )
    breakdown_limit: TradeCount = Field(
        default=10, ge=1, description="Most groups in each breakdown. The rest is added up in a last row, other.",
    )
    min_sample: TradeCount = Field(
        default=30,
        ge=1,
        description="With fewer closed positions than this, the assessment asks for more of them.",
    )
    check_only: bool = Field(
        default=False,
        description="Only count the closed positions and compare the number with min_sample.",
    )


class TradeRiskAnalyzeRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    symbol: Optional[str] = None
    detail: DetailLiteral = Field(
        default="compact",
        description=(
            "Response detail level. Compact keeps sizing/action fields; full "
            "includes broker volume diagnostics and incomplete-sizing context."
        ),
    )
    sizing: Optional[RiskSizing] = Field(
        default=None,
        description=(
            "Optional fixed-fraction or Kelly position-sizing inputs. Kelly "
            "avg_win and avg_loss are stake-normalized R-multiples "
            f"(each <= {MAX_KELLY_R_MULTIPLE:g}), not account-currency PnL "
            "from trade_journal_analyze."
        ),
    )
    strict_risk: bool = Field(
        default=True,
        description=(
            "When true, return suggested_volume=0.0 if the broker minimum "
            "volume would exceed the requested sizing risk."
        ),
    )
    include_pending: bool = Field(
        default=True,
        description=(
            "Include contingent stop-loss risk from pending orders in portfolio "
            "risk totals when enough order price/SL metadata is available."
        ),
    )
    direction: Optional[Literal["long", "short"]] = None
    entry: Optional[TradeAmount] = Field(
        default=None,
        description=(
            "Proposed entry price. When omitted with symbol and stop_loss, "
            "trade_risk_analyze resolves it from the live tick: ask for long, "
            "bid for short, or mid when direction is not specified."
        ),
    )
    stop_loss: Optional[TradeAmount] = None
    take_profit: Optional[TradeAmount] = None

    @field_validator("sizing", mode="before")
    @classmethod
    def _default_fixed_fraction_sizing(cls, value: Any) -> Any:
        if isinstance(value, dict) and "method" not in value and "risk_pct" in value:
            return {"method": "fixed_fraction", **value}
        return value

    @field_validator("direction", mode="before")
    @classmethod
    def _normalize_direction(cls, value: Optional[str]) -> Optional[str]:
        return normalize_trade_direction_alias(value)

    @property
    def desired_risk_pct(self) -> Optional[float]:
        return self.sizing.risk_pct if isinstance(self.sizing, FixedFractionSizing) else None

    @property
    def sizing_method(self) -> str:
        return self.sizing.method if self.sizing is not None else "fixed_fraction"

    @property
    def kelly_metrics(self) -> Optional[Dict[str, float]]:
        if not isinstance(self.sizing, KellySizing):
            return None
        return {
            "win_rate": self.sizing.win_rate,
            "avg_win_return": self.sizing.avg_win,
            "avg_loss_return": self.sizing.avg_loss,
        }

    @property
    def kelly_win_rate(self) -> Optional[float]:
        return self.sizing.win_rate if isinstance(self.sizing, KellySizing) else None

    @property
    def kelly_avg_win(self) -> Optional[float]:
        return self.sizing.avg_win if isinstance(self.sizing, KellySizing) else None

    @property
    def kelly_avg_loss(self) -> Optional[float]:
        return self.sizing.avg_loss if isinstance(self.sizing, KellySizing) else None

    @property
    def kelly_fraction_multiplier(self) -> float:
        return self.sizing.fraction_multiplier if isinstance(self.sizing, KellySizing) else 0.5

    @property
    def kelly_max_risk_pct(self) -> float:
        return self.sizing.max_risk_pct if isinstance(self.sizing, KellySizing) else 2.0


class TradeVarCvarRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    symbol: Optional[str] = Field(
        default=None,
        description=(
            "Optional scope: calculate VaR/CVaR for currently open positions in this "
            "symbol. Omit it for the full open portfolio."
        ),
    )
    # Risk limits count per day. In 14 markets, the loss of the next day was above the 95% VaR in 4.7% and above the 99%
    # VaR in 1.0% of 12,500 cases.
    timeframe: TimeframeLiteral = Field(
        default="D1",
        description="Bars to learn from, and the unit of horizon_bars. By default, the holding period is one day.",
    )
    lookback: Optional[TradeLookback] = Field(
        None,
        description=(
            "Past bars to learn from. By default eight weeks, but at least 2,000 and at most "
            f"{MAX_LOOKBACK:,}. With several symbols, only bars they share count."
        ),
    )
    horizon_bars: TradeCount = Field(
        1,
        ge=1,
        le=60,
        description=(
            "Holding period in bars of the timeframe, one by default. The answer says how long "
            "these bars are likely to last, because a night or weekend can be part of them."
        ),
    )
    include_incomplete: bool = Field(
        default=False,
        description=(
            "Include the current forming candle in return history. Defaults to false "
            "so VaR/CVaR uses completed bars only."
        ),
    )
    confidence: float = Field(
        0.95,
        gt=0.5,
        lt=1.0,
        description=(
            "VaR/CVaR tail confidence. Use a fraction such as 0.95 or 0.99. "
            "Values must satisfy 0.5 < confidence < 1."
        ),
    )
    method: Literal[
        "filtered_historical", "historical", "parametric", "cornish_fisher", "ewma"
    ] = Field(
        default="filtered_historical",
        description=(
            "Tail-risk method: filtered_historical (past moves replayed at the volatility "
            "expected now, given recent bars and the time of day), historical (past moves "
            "as they were), parametric (Gaussian), cornish_fisher (Gaussian adjusted for "
            "skew and fat tails), or ewma (historical with more weight on recent bars)."
        ),
    )
    ewma_decay: float = Field(
        0.997,
        gt=0.0,
        lt=1.0,
        description=(
            "Only for method=ewma: how much a bar counts compared with the next one. Higher values retain more history."
        ),
    )
    min_observations: TradeCount = Field(
        50,
        ge=2,
        description=(
            "Fewest past observations to accept. Below it the tool returns an error. "
            "Separately, sample_quality checks whether enough independent observations "
            "lie in the tail for the requested confidence."
        ),
    )
    detail: DetailLiteral = Field(
        default="compact",
        description=(
            "compact returns the risk summary. full adds the settings, the checks of the sample, and tables of positions, "
            "symbols, and worst observations."
        ),
    )

    @model_validator(mode="after")
    def _reject_unused_decay(self) -> "TradeVarCvarRequest":
        # Some clients send all defaults.
        if self.method != "ewma" and self.ewma_decay != type(self).model_fields["ewma_decay"].default:
            raise ValueError(f"ewma_decay applies only to method=ewma; omit it for {self.method}.")
        return self


class TradeStressTestRequest(BaseModel):
    shocks: Optional[Dict[str, float]] = Field(
        default=None,
        description=(
            "Per-symbol percentage price shocks, for example {'EURUSD': -2.0}. "
            "Use '*' as a fallback shock for symbols without an explicit entry. "
            "Each shock must be finite and greater than -100. A total wipeout "
            "is not representable at -100 because that would imply a zero or "
            "negative price; use a near-total shock such as -99.99 instead. "
            "Omit when shock_pct is set."
        ),
        json_schema_extra={
            "additionalProperties": {
                "type": "number",
                "exclusiveMinimum": -100,
            }
        },
    )
    shock_pct: Optional[float] = Field(
        default=None,
        description=(
            "Uniform percentage shock applied to every open position. "
            "Equivalent to shocks={'*': shock_pct}."
        ),
    )
    include_unshocked: bool = False
    detail: DetailLiteral = "compact"

    @field_validator("shocks", mode="before")
    @classmethod
    def _validate_shocks(cls, value: Any) -> Any:
        if value is None:
            return None
        if not isinstance(value, dict) or not value:
            raise ValueError("shocks must contain at least one symbol or '*' fallback.")
        normalized: Dict[str, float] = {}
        for raw_symbol, raw_shock in value.items():
            if not isinstance(raw_symbol, str) or not raw_symbol.strip():
                raise ValueError("shock symbols must be non-empty strings.")
            symbol = raw_symbol.strip().upper()
            if symbol in normalized:
                raise ValueError(f"Duplicate shock symbol after normalization: {symbol}.")
            if isinstance(raw_shock, bool):
                raise ValueError(f"Invalid shock value {raw_shock!r} for symbol {symbol}.")
            if isinstance(raw_shock, str):
                text = raw_shock.strip()
                if text.endswith("%"):
                    text = text[:-1].strip()
                raw_shock = text
            try:
                shock = float(raw_shock)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(
                    f"Invalid shock value {raw_shock!r} for symbol {symbol}. "
                    "Use a numeric percent like -2 or -2%."
                ) from exc
            if not math.isfinite(shock) or shock <= -100.0:
                raise ValueError("shock percentages must be finite and greater than -100.")
            normalized[symbol] = shock
        return normalized

    @field_validator("shock_pct")
    @classmethod
    def _validate_shock_pct(cls, value: Optional[float]) -> Optional[float]:
        if value is None:
            return None
        if not math.isfinite(value) or value <= -100.0:
            raise ValueError("shock_pct must be finite and greater than -100.")
        return value

    @model_validator(mode="before")
    @classmethod
    def _promote_uniform_shock(cls, values: Any) -> Any:
        if not isinstance(values, dict):
            return values
        shocks = values.get("shocks")
        shock_pct = values.get("shock_pct")
        if shocks not in (None, {}) and shock_pct is not None:
            raise ValueError("Pass shocks or shock_pct, not both.")
        if shocks not in (None, {}):
            return values
        if shock_pct is None:
            raise ValueError(
                "Provide shocks as a symbol-to-percent mapping or shock_pct "
                "for a uniform portfolio shock."
            )
        promoted = dict(values)
        promoted["shocks"] = {"*": shock_pct}
        return promoted


class TradeGetOpenRequest(_SideNormalizedRequest):
    _directional_side: ClassVar[bool] = True
    symbol_as_written: ClassVar[bool] = True

    symbol: Optional[str] = None
    ticket: Optional[MT5Ticket] = None
    side: Optional[Literal["BUY", "SELL"]] = Field(
        default=None,
        description="Optional direction filter. Accepts buy/sell or long/short.",
    )
    magic: Optional[MT5Magic] = Field(default=None, description=MAGIC_NUMBER_DESCRIPTION)
    pnl_filter: Literal["all", "profit", "loss"] = Field(
        default="all",
        description="Restrict open positions to those in profit or in loss, with swap included.",
    )
    close_priority: Optional[
        Literal["loss_first", "profit_first", "largest_first"]
    ] = Field(
        default=None,
        description=(
            "Order matching open positions as trade_close would process them: "
            "loss_first, profit_first, or largest_first."
        ),
    )
    limit: TradeCount = Field(
        default=50,
        ge=1,
        le=500,
        description=(
            "Maximum rows returned per page. Defaults to 50; the safety cap is 500."
        ),
    )
    cursor: Optional[str] = Field(
        default=None,
        description=(
            "Opaque snapshot continuation token from pagination.next_cursor. "
            "Reuse it with the same filters."
        ),
    )
    detail: DetailLiteral = Field(
        default="compact",
        description=(
            "Response detail level. Use full to include echoed request metadata "
            "while preserving the standard read envelope."
        ),
    )

    @property
    def profit_only(self) -> bool:
        return self.pnl_filter == "profit"

    @property
    def loss_only(self) -> bool:
        return self.pnl_filter == "loss"


class TradeGetPendingRequest(_SideNormalizedRequest):
    _directional_side: ClassVar[bool] = True
    symbol_as_written: ClassVar[bool] = True

    symbol: Optional[str] = None
    ticket: Optional[MT5Ticket] = None
    side: Optional[Literal["BUY", "SELL"]] = Field(
        default=None,
        description="Optional order direction filter. Accepts buy/sell or long/short.",
    )
    order_type: Optional[
        Literal[
            "BUY_LIMIT",
            "SELL_LIMIT",
            "BUY_STOP",
            "SELL_STOP",
            "BUY_STOP_LIMIT",
            "SELL_STOP_LIMIT",
        ]
    ] = Field(
        default=None,
        description=(
            "Optional pending order type filter: buy_limit, sell_limit, "
            "buy_stop, sell_stop, buy_stop_limit, or sell_stop_limit."
        ),
    )
    magic: Optional[MT5Magic] = Field(default=None, description=MAGIC_NUMBER_DESCRIPTION)
    limit: TradeCount = Field(
        default=50,
        ge=1,
        le=500,
        description=(
            "Maximum rows returned per page. Defaults to 50; the safety cap is 500."
        ),
    )
    cursor: Optional[str] = Field(
        default=None,
        description=(
            "Opaque snapshot continuation token from pagination.next_cursor. "
            "Reuse it with the same filters."
        ),
    )
    detail: DetailLiteral = Field(
        default="compact",
        description=(
            "Response detail level. Use full to include echoed request metadata "
            "while preserving the standard read envelope."
        ),
    )

    @field_validator("order_type", mode="before")
    @classmethod
    def _normalize_order_type(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        text = str(value).strip().upper()
        if not text:
            return None
        allowed = {
            "BUY_LIMIT",
            "SELL_LIMIT",
            "BUY_STOP",
            "SELL_STOP",
            "BUY_STOP_LIMIT",
            "SELL_STOP_LIMIT",
        }
        if text not in allowed:
            raise ValueError(
                "order_type must be one of: " + ", ".join(sorted(allowed))
            )
        return text


class TradeSessionContextRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    symbol_as_written: ClassVar[bool] = True

    symbol: str = Field(min_length=1)
    detail: DetailLiteral = "compact"
    include_account: bool = True
