"""The limits that the user sets for all orders, and their magic number. docs/ENV_VARS.md explains each setting."""

from __future__ import annotations

import os
import re
from difflib import get_close_matches
from typing import Annotated, Any, Optional

from pydantic import (
    Field,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

_PREFIX = "MTDATA_TRADE_"
TRADING_SWITCH, _MAGIC = "MTDATA_TRADING_ENABLED", "MTDATA_ORDER_MAGIC"
# Whatever looks like a setting for orders, also with a typing error, such as MTDATA_TRADE_MAX-VOLUME.
ORDER_SETTING = re.compile(r"MTDATA_(?:TRAD|ORDER)[^\s=:]*")
# Names of the past, and what to say about them.
_OLD_NAMES = {
    f"{_PREFIX}SAFETY_MAX_VOLUME": f"is now called {_PREFIX}MAX_VOLUME. It still counts, but please rename it.",
    f"{_PREFIX}GUARDRAILS_ENABLED": "has no effect: each limit counts as soon as it is set. You can remove it.",
}

_Limit = Annotated[float, Field(ge=0, allow_inf_nan=False)]  # Zero allows nothing.
_Names = Annotated[list[str], NoDecode]


class TradeLimits(BaseSettings):
    """All limits at one moment. What is not given comes from the variable with its name, such as MTDATA_TRADE_MAX_VOLUME."""

    model_config = SettingsConfigDict(env_prefix=_PREFIX, frozen=True)

    trading_enabled: bool = Field(True, validation_alias=TRADING_SWITCH)
    guardrails_ignore_on_demo: bool = False
    allowed_symbols: _Names = []
    blocked_symbols: _Names = []
    safety_max_volume: Optional[_Limit] = None  # The old name of the next one, which holds the smaller of both.
    max_volume: Optional[_Limit] = None
    max_volume_by_symbol: Annotated[dict[str, _Limit], NoDecode] = {}
    safety_require_stop_loss: bool = False
    safety_max_deviation: Optional[Annotated[int, Field(ge=0)]] = None
    safety_reduce_only: bool = False
    min_margin_level_pct: Optional[_Limit] = None
    max_floating_loss: Optional[_Limit] = None
    max_total_exposure_lots: Optional[_Limit] = None
    max_risk_pct_of_equity: Optional[_Limit] = None
    max_risk_pct_of_balance: Optional[_Limit] = None
    max_risk_pct_of_free_margin: Optional[_Limit] = None
    order_magic: Annotated[int, Field(ge=0, lt=2**64)] = Field(234000, validation_alias=_MAGIC)
    problem: Optional[str] = None  # Why trading is blocked, if a setting could not be read.
    wrong_names: _Names = []  # What to say about settings that have no effect, or another name now.

    @model_validator(mode="before")
    @classmethod
    def _strip(cls, values: dict[str, Any]) -> dict[str, Any]:
        """A blank value counts as not set. ``set NAME=1 && program`` on Windows leaves a space after the 1."""
        values = {name: value.strip() if isinstance(value, str) else value for name, value in values.items()}
        return {name: value for name, value in values.items() if value != ""}

    @field_validator("allowed_symbols", "blocked_symbols", mode="before")
    @classmethod
    def _split_names(cls, value: Any) -> list[str]:
        names = value.split(",") if isinstance(value, str) else value
        return [name.strip().upper() for name in names if name.strip()]

    @field_validator("max_volume_by_symbol", mode="before")
    @classmethod
    def _split_caps(cls, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        pairs = [re.split("[:=]", part, maxsplit=1) for part in value.split(",") if part.strip()]
        if not all(len(pair) == 2 and pair[0].strip() for pair in pairs):
            raise ValueError("write it like EURUSD:0.5,BTCUSD:0.03")
        return {name.strip().upper(): cap.strip() for name, cap in pairs}

    @field_validator("max_volume")
    @classmethod
    def _mind_the_old_name(cls, value: Optional[float], others: ValidationInfo) -> Optional[float]:
        return min((cap for cap in (value, others.data.get("safety_max_volume")) if cap is not None), default=None)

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


_NO_LIMITS = {"trading_enabled", "guardrails_ignore_on_demo", "safety_max_volume", "order_magic", "problem", "wrong_names"}
ORDER_SETTINGS = {f"{_PREFIX}IDEMPOTENCY_DB", f"{_PREFIX}IDEMPOTENCY_TTL_SECONDS"} | {
    str(field.validation_alias or _PREFIX + name.upper()) for name, field in TradeLimits.model_fields.items()
    if name not in ("problem", "wrong_names")
}


def read_trade_limits() -> TradeLimits:
    """Read all limits from the environment. Raises ValueError with the name of a setting that cannot be read."""
    if not os.environ.get(TRADING_SWITCH, "1").strip():
        raise ValueError(f"{TRADING_SWITCH} is blank. Set 1 to allow orders or 0 to block them, or remove it.")
    given = [name for name, value in sorted(os.environ.items()) if value.strip() and ORDER_SETTING.fullmatch(name)]
    for name in given:
        # What follows an open quote can be the password, so the value is not shown.
        if name in ORDER_SETTINGS and "\n" in os.environ[name].strip():
            raise ValueError(f"{name} has more than one line. Close its quote.")
    wrong = [name for name in given if name in _OLD_NAMES or name not in ORDER_SETTINGS]
    try:
        return TradeLimits(problem=None, wrong_names=[describe_wrong_name(name) for name in wrong])
    except ValidationError as exc:
        error = exc.errors()[0]
        field = str(error["loc"][0])
        name = field if field in ORDER_SETTINGS else _PREFIX + field.upper()
        reason = error["msg"].removeprefix("Value error, ")
        raise ValueError(f"Invalid {name}={os.environ.get(name)!r}: {reason}.") from None


def describe_wrong_name(name: str) -> str:
    """Point out a name that is most likely a limit with a typing error, or one of the past."""
    if name in _OLD_NAMES:
        return f"{name} {_OLD_NAMES[name]}"
    similar = get_close_matches(name, ORDER_SETTINGS, 1, cutoff=0.83)  # Below, it takes MAX_LOTS for MAX_FLOATING_LOSS.
    return f"{name} is no setting of mtdata, so it has no effect. " + (
        f"Did you mean {similar[0]}?" if similar else "docs/ENV_VARS.md lists the limits."
    )
