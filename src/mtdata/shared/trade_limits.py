"""The limits that the user sets for all orders. docs/ENV_VARS.md explains each of them."""

from __future__ import annotations

import os
import re
from difflib import get_close_matches
from typing import Annotated, Any, Optional

from pydantic import Field, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

_PREFIX = "MTDATA_TRADE_"
_SWITCH = "MTDATA_TRADING_ENABLED"
TRADE_SETTING = re.compile(r"MTDATA_TRAD(?:E|ING)_\w+")

_Limit = Annotated[float, Field(ge=0, allow_inf_nan=False)]  # Zero allows nothing.
_Names = Annotated[list[str], NoDecode]


class TradeLimits(BaseSettings):
    """All limits at one moment. What is not given comes from the variable with its name, such as MTDATA_TRADE_MAX_VOLUME."""

    model_config = SettingsConfigDict(env_prefix=_PREFIX, frozen=True, populate_by_name=True)

    trading_enabled: bool = Field(True, validation_alias=_SWITCH)
    guardrails_enabled: bool = False  # Alone, it limits nothing.
    guardrails_ignore_on_demo: bool = False
    allowed_symbols: _Names = []
    blocked_symbols: _Names = []
    max_volume: Optional[_Limit] = None
    max_volume_by_symbol: Annotated[dict[str, _Limit], NoDecode] = {}
    safety_max_volume: Optional[_Limit] = None
    safety_require_stop_loss: bool = False
    safety_max_deviation: Optional[Annotated[int, Field(ge=0)]] = None
    safety_reduce_only: bool = False
    min_margin_level_pct: Optional[_Limit] = None
    max_floating_loss: Optional[_Limit] = None
    max_total_exposure_lots: Optional[_Limit] = None
    max_risk_pct_of_equity: Optional[_Limit] = None
    max_risk_pct_of_balance: Optional[_Limit] = None
    max_risk_pct_of_free_margin: Optional[_Limit] = None
    problem: Optional[str] = None  # Why trading is blocked, if a setting could not be read.
    unknown_settings: _Names = []  # What to say about names that mtdata does not know.

    @model_validator(mode="before")
    @classmethod
    def _drop_blanks(cls, values: dict[str, Any]) -> dict[str, Any]:
        return {name: value for name, value in values.items() if not isinstance(value, str) or value.strip()}

    @field_validator("allowed_symbols", "blocked_symbols", mode="before")
    @classmethod
    def _split_names(cls, value: Any) -> Any:
        return [name.strip().upper() for name in value.split(",") if name.strip()] if isinstance(value, str) else value

    @field_validator("max_volume_by_symbol", mode="before")
    @classmethod
    def _split_caps(cls, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        pairs = [re.split("[:=]", part, maxsplit=1) for part in value.split(",") if part.strip()]
        if not all(len(pair) == 2 and pair[0].strip() for pair in pairs):
            raise ValueError("write it like EURUSD:0.5,BTCUSD:0.03")
        return {name.strip().upper(): cap.strip() for name, cap in pairs}

    @property
    def rules(self) -> list[str]:
        """The limits that are set, by the names of their settings without MTDATA_TRADE_."""
        return [name for name in self.model_dump(exclude_defaults=True) if name not in _NO_LIMITS]

    @property
    def risk_caps(self) -> dict[str, float]:
        """How many percent of equity, balance, and free margin all trades together may lose at their stops."""
        caps = {basis: getattr(self, f"max_risk_pct_of_{basis}") for basis in ("equity", "balance", "free_margin")}
        return {basis: cap for basis, cap in caps.items() if cap is not None}

    def is_enabled(self) -> bool:
        return not self.trading_enabled or bool(self.rules)


_NO_LIMITS = {"trading_enabled", "guardrails_enabled", "guardrails_ignore_on_demo", "problem", "unknown_settings"}
TRADE_SETTINGS = {_SWITCH, f"{_PREFIX}IDEMPOTENCY_DB", f"{_PREFIX}IDEMPOTENCY_TTL_SECONDS"} | {
    _PREFIX + name.upper() for name in TradeLimits.model_fields if name not in ("trading_enabled", "problem", "unknown_settings")
}


def read_trade_limits() -> TradeLimits:
    """Read all limits from the environment. Raises ValueError with the name of a setting that cannot be read."""
    if not os.environ.get(_SWITCH, "1").strip():
        raise ValueError(f"{_SWITCH} is blank. Set 1 to allow orders or 0 to block them, or remove it.")
    unknown = [name for name in sorted(os.environ) if TRADE_SETTING.fullmatch(name) and name not in TRADE_SETTINGS]
    try:
        return TradeLimits(problem=None, unknown_settings=[describe_unknown_setting(name) for name in unknown])
    except ValidationError as exc:
        error = exc.errors()[0]
        field = str(error["loc"][0])
        name = field if field in TRADE_SETTINGS else _PREFIX + field.upper()
        reason = error["msg"].removeprefix("Value error, ")
        raise ValueError(f"Invalid {name}={os.environ.get(name)!r}: {reason}.") from None


def describe_unknown_setting(name: str) -> str:
    """Point out a name that is most likely a limit with a typing error."""
    similar = get_close_matches(name.removeprefix(_PREFIX), [known.removeprefix(_PREFIX) for known in TRADE_SETTINGS], 1)
    known = similar and next(known for known in TRADE_SETTINGS if known.removeprefix(_PREFIX) == similar[0])
    return f"{name} is no setting of mtdata, so it limits nothing. " + (
        f"Did you mean {known}?" if known else "docs/ENV_VARS.md lists the limits."
    )
