"""Configuration settings for MetaTrader5 MCP Server."""

import logging
import os
import struct
import threading
import warnings
from datetime import datetime, timezone
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Any, NamedTuple, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from ..shared.trade_limits import (
    ORDER_SETTING,
    ORDER_SETTINGS,
    TRADING_SWITCH,
    TradeLimits,
    describe_wrong_name,
    read_trade_limits,
)
from ..utils.coercion import parse_bool_like
from .env import (
    OUR_SETTINGS,
    SETTING_WITH_SIGN,
    find_env_file,
    get_bool_env,
    get_float_env,
    get_int_env,
    names_that_do_not_count,
)

try:
    from dateutil import tz as dateutil_tz  # type: ignore
except Exception:
    dateutil_tz = None  # optional

try:
    import tzlocal  # type: ignore
except Exception:
    tzlocal = None  # optional

_WARNED_STATIC_OFFSET_OVERRIDE = False
_ENV_LOADED = False
_ENV_LOAD_LOCK = threading.Lock()
_LOGGER = logging.getLogger(__name__)


# The clock of most forex brokers. Their day ends at 17:00 in New York, so it is UTC+2, and UTC+3 while
# New York has summer time. No IANA zone does that: Athens changes its clocks on other days.
NEW_YORK_PLUS_7 = "America/New_York+7"


class InvalidTimezoneConfiguration(ValueError):
    """Raised when an explicitly configured timezone is invalid."""


class _ZoneFromRule(ZoneInfo):
    """A zone that is in no database, but can be copied and pickled like any other.

    pickle and copy ask __reduce_ex__ first. __reduce__ has to keep refusing, because pandas 3 asks it
    whether the zone can be loaded by its name.
    """

    def __reduce_ex__(self, _protocol: int) -> tuple:
        return load_timezone, (self.key,)


@lru_cache(maxsize=1)
def _new_york_plus_7() -> ZoneInfo:
    """Build the zone from its POSIX rule, so that datetime and pandas use it like any other."""
    name = b"EET\0"
    header = struct.pack(">4sc15x6l", b"TZif", b"2", 0, 0, 0, 0, 1, len(name))
    block = header + struct.pack(">lBB", 7200, 0, 0) + name
    return _ZoneFromRule.from_file(BytesIO(block + block + b"\nEET-2EEST,M3.2.0/9,M11.1.0/9\n"), key=NEW_YORK_PLUS_7)


def load_timezone(name: str) -> ZoneInfo:
    """Return an IANA zone or America/New_York+7. Raises what ZoneInfo raises for unknown names."""
    return _new_york_plus_7() if name.casefold() == NEW_YORK_PLUS_7.casefold() else ZoneInfo(name)


def _zoneinfo_from_name(name: Optional[str]):
    if not name:
        return None
    try:
        return load_timezone(str(name))
    except (ZoneInfoNotFoundError, Exception):
        return None


def _validated_timezone_name(name: str, raw: Optional[str]) -> Optional[str]:
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        return load_timezone(text).key
    except (ZoneInfoNotFoundError, ValueError) as exc:
        expected = f"{NEW_YORK_PLUS_7!r}, the clock of most forex brokers, or " if name == "MT5_SERVER_TZ" else ""
        raise InvalidTimezoneConfiguration(
            f"Invalid {name}={raw!r}; expected {expected}an installed IANA timezone "
            "such as 'America/Chicago' or 'Europe/Athens'."
        ) from exc


def _detect_local_client_tz():
    """Best-effort local timezone detection for unset client timezone config."""
    if tzlocal is not None:
        try:
            tz = tzlocal.get_localzone()
            if tz is not None:
                return tz
        except Exception:
            pass
    if dateutil_tz is not None:
        try:
            if os.name == "nt" and hasattr(dateutil_tz, "tzwinlocal"):
                tz = dateutil_tz.tzwinlocal()
                if tz is not None:
                    return tz
        except Exception:
            pass
        try:
            tz = dateutil_tz.tzlocal()
            if tz is not None:
                return tz
        except Exception:
            pass
    try:
        return datetime.now().astimezone().tzinfo
    except Exception:
        return None


def _suppress_noisy_third_party_logs() -> None:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    for logger_name, level in (
        ("numba.cuda.cudadrv.driver", logging.WARNING),
        ("absl", logging.ERROR),
        ("huggingface_hub", logging.WARNING),
        ("timesfm", logging.WARNING),
        ("timesfm_2p5_torch", logging.WARNING),
        ("timesfm3", logging.WARNING),
        ("torch", logging.WARNING),
        ("torchao", logging.ERROR),
        ("torch.distributed", logging.ERROR),
        ("torch.distributed.elastic.multiprocessing.redirects", logging.ERROR),
        ("torch._dynamo", logging.ERROR),
        ("transformers", logging.WARNING),
        ("lightgbm", logging.ERROR),
        ("lightning", logging.ERROR),
        ("pytorch_lightning", logging.ERROR),
    ):
        try:
            noisy_logger = logging.getLogger(logger_name)
            noisy_logger.setLevel(level)
            noisy_logger.propagate = False
        except Exception:
            pass
    try:
        from pydantic_settings.sources.utils import IncompleteFieldDefinitionWarning

        warnings.filterwarnings(
            "ignore",
            message=(
                r"Field 'lifespan' has an incomplete definition: its annotation "
                r"contains an unresolved forward reference.*"
            ),
            category=IncompleteFieldDefinitionWarning,
            module=r"pydantic_settings\.sources\.utils",
        )
        warnings.filterwarnings(
            "ignore",
            message=r".*Redirects are currently not supported in Windows or MacOs.*",
            category=UserWarning,
        )
        # statsmodels 0.15 announces what adfuller and kpss return from 0.16 on. pyproject.toml keeps 0.16 out.
        warnings.filterwarnings(
            "ignore",
            message=r"\w+ currently returns a plain tuple",
            category=FutureWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message=(
                r'Field name "json" in "[^"]+Arguments" shadows an attribute '
                r'in parent "ArgModelBase"'
            ),
            category=UserWarning,
            module=r"pydantic\._internal\._fields",
        )
    except Exception:
        pass


_suppress_noisy_third_party_logs()


def _env_optional_int(name: str) -> Optional[int]:
    raw = os.getenv(name)
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        return int(text)
    except (TypeError, ValueError):
        _LOGGER.warning("Invalid %s=%r; ignoring configured login.", name, raw)
        return None


def _env_strict_optional_int(name: str) -> Optional[int]:
    raw = os.getenv(name)
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        return int(text)
    except (TypeError, ValueError):
        raise ValueError(f"Invalid {name}={raw!r}; expected an integer.") from None


def _env_login() -> Optional[int]:
    try:
        return _env_strict_optional_int("MT5_LOGIN")
    except ValueError:
        # The value is not shown: whoever mixed up the lines has written the password here.
        raise ValueError("Invalid MT5_LOGIN; expected the number of the account, digits only.") from None


def _env_offset_minutes() -> int:
    minutes = _env_strict_optional_int("MT5_TIME_OFFSET_MINUTES") or 0
    if abs(minutes) > 14 * 60:
        raise ValueError(f"Invalid MT5_TIME_OFFSET_MINUTES={minutes}; no clock is more than 14 hours (840) from UTC.")
    return minutes


class _LostLine(NamedTuple):
    """A line of the settings file that does not set what it seems to set. No text may quote it: it can hold the password."""

    number: int
    names: list[str]  # of the settings in it
    holder: Optional[str] = None  # the one whose value holds the others, because a line break is missing
    has_sign: bool = True

    def describe(self, path: Path) -> str:
        if len(self.names) > 1:
            return f"Line {self.number} of {path} holds {' and '.join(self.names)}. Give each of them a line of its own."
        quotes = ", and close every open quote in or above this line" if self.has_sign else ""
        return f"Line {self.number} of {path} cannot be read. Write {self.names[0]}=VALUE{quotes}."


def _lost_lines(path: Path) -> list[_LostLine]:
    """Lines that name a setting for orders without "=" or below an open quote, and those that hold more than one setting."""
    from dotenv.parser import parse_stream

    found = []
    with path.open(encoding="utf-8") as stream:
        if "\0" in stream.read():  # That is valid UTF-8, but none of the names in this part would be known.
            raise OSError("A part of it is UTF-16. Windows PowerShell writes that with >> and Out-File.")
        stream.seek(0)
        for part in parse_stream(stream):
            lines = list(enumerate(part.original.string.splitlines(), part.original.line))
            if part.key and not part.error and part.value is not None and "\n" not in part.value:
                if others := SETTING_WITH_SIGN.findall(part.value):
                    found.append(_LostLine(lines[-1][0], [part.key, *others], part.key))
                continue
            for number, line in lines if part.error or part.key else ():
                text = line.partition(" #")[0]
                names = [*SETTING_WITH_SIGN.findall(text), *ORDER_SETTING.findall(text)]
                if not text.startswith("#") and (len(set(names)) > 1 or ORDER_SETTING.search(text)):
                    found.append(_LostLine(number, list(dict.fromkeys(names)), has_sign="=" in text))
    return found


# A program does not start with a wrong value of these. Tokens and passwords stay as they are, however long: without
# them, a server could be open to everybody.
_NEEDED_TO_START = {"MT5_LOGIN", "MT5_SERVER_TZ", "MT5_TIME_OFFSET_MINUTES", "CLIENT_TZ", "MT5_CLIENT_TZ"}
_SECRETS = ("_PASSWORD", "_TOKEN", "_KEY")
_KEY_STORE = {"MTDATA_TRADE_IDEMPOTENCY_DB", "MTDATA_TRADE_IDEMPOTENCY_TTL_SECONDS"}  # It is opened only once.


class _SettingsFile:
    """The settings file that this process has read, if there is one, and what changes in it later.

    Variables of the process itself count more than those in the file. ``own`` are their names. One that is blank does not
    count, except the switch for trading: it blocks orders then.
    """

    def __init__(self, path: Optional[Path]) -> None:
        self.path = path
        self.own = {name for name, value in os.environ.items() if value.strip() or name == TRADING_SWITCH}
        self.stamp = self.look()
        self.filled = False
        self.left_out: dict[str, Optional[str]] = {}  # Lines in a file of the working folder that do not count.
        self.was_off = False  # Whether the file said at the last look that trading is off.
        self.switched_off = False  # Whether that came after the start.

    def look(self) -> Any:
        """What shows whether the file has changed: its time and size. A program without a file looks for a new one."""
        self.path = self.path or find_env_file()
        if self.path is None:
            return None
        try:
            now = os.stat(self.path)
        except OSError:
            return "gone"
        return now.st_mtime_ns, now.st_size

    def read(self) -> tuple[dict[str, Optional[str]], list[_LostLine]]:
        """The values in the file, and its lines that lose a setting. Raises ValueError if the file cannot be read."""
        from dotenv import dotenv_values

        try:
            lost, values = _lost_lines(self.path), dotenv_values(self.path)
        except (OSError, UnicodeDecodeError) as exc:
            raise ValueError(f"The settings in {self.path} could not be read; save the file as UTF-8. {exc}") from None
        if os.name == "nt":  # Names of variables have no small letters there.
            values = {name.upper(): value for name, value in values.items()}
        self.left_out = {name: values[name] for name in names_that_do_not_count(self.path, values)}
        values = {name: value for name, value in values.items() if name not in self.left_out}
        # A switch that somebody has written in a way that cannot be read is off, too.
        off = any(TRADING_SWITCH in line.names for line in lost) or (
            TRADING_SWITCH in values and parse_bool_like(str(values[TRADING_SWITCH] or "")) is not True
        )
        self.switched_off = off and (self.switched_off or not self.was_off)
        self.filled, self.was_off = bool(values), off
        holders = {line.holder for line in lost}
        return {name: value for name, value in values.items() if name not in holders or name.endswith(_SECRETS)}, lost

    def judge(self, lost: list[_LostLine], limits: Any) -> None:
        """Raise ValueError because of lost settings for orders, unless the process has them itself.

        A name with a typing error only gets a warning.
        """
        lost = [
            line for line in lost
            if not self.own.issuperset(line.names) or self.switched_off and TRADING_SWITCH in line.names
        ]
        if problems := [line.describe(self.path) for line in lost if len(line.names) > 1 or line.names[0] in ORDER_SETTINGS]:
            raise ValueError(" ".join(problems))
        limits.wrong_names.extend(describe_wrong_name(line.names[0]) for line in lost)

    def read_limits_again(self, stamp: Any) -> TradeLimits:
        """The limits for orders after a change of the file. Raises ValueError with what cannot be read."""
        if stamp == "gone" or stamp[1] == 0 and self.filled:  # An editor may be writing it at this moment.
            raise ValueError(f"The settings in {self.path} are gone. If you want none any more, restart mtdata.")
        values, lost = self.read()
        known = {name for name in {*values, *os.environ} if ORDER_SETTING.fullmatch(name)}
        for name in known - self.own - _KEY_STORE:
            if values.get(name) is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = values[name]
        limits = read_trade_limits()
        self.judge(lost, limits)
        # Whoever switches trading off in the file while programs run wants to stop them, whatever these were told.
        return limits.model_copy(update={"trading_enabled": False}) if self.switched_off else limits


class TradeGuardrailsRuntimeConfig:
    """The trade limits in use, with the attributes of TradeLimits. A reload replaces all of them at once."""

    __slots__ = ("_file", "_limits", "_lock")

    def __init__(self) -> None:
        self._file: Optional[_SettingsFile] = None  # None as long as this process has not read its settings
        self._lock = threading.Lock()
        self._limits = TradeLimits.model_construct()
        try:
            self.reload_from_env()
        except ValueError as exc:
            self.activate_fail_closed(str(exc))

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._limits, name)

    def snapshot(self) -> TradeLimits:
        """The limits of this moment, which a reload does not change."""
        return self._limits

    def reload_from_env(self) -> None:
        self._limits = read_trade_limits()

    def renew(self) -> None:
        """Read the limits again if the settings file has changed. Call this before each order; it costs one os.stat.

        Orders are blocked as long as the file cannot be read.
        """
        file = self._file
        if file is None or file.look() == file.stamp:
            return
        with self._lock:
            if (stamp := file.look()) == file.stamp:
                return
            before = self._limits
            try:
                self._limits = file.read_limits_again(stamp)
            except Exception as exc:
                self.activate_fail_closed(str(exc))
                return
            finally:
                file.stamp = stamp  # Until now, others wait here for the new limits, too.
            if self._limits != before:
                counting = "Orders are switched off." if not self._limits.trading_enabled else (
                    f"These limits count now: {', '.join(self._limits.rules) or 'none'}."
                )
                _LOGGER.warning("The settings for orders in %s have changed. %s", file.path, counting)
                for text in self._limits.wrong_names:
                    _LOGGER.warning(text)

    def activate_fail_closed(self, problem: str) -> None:
        """Block all orders, because a limit that cannot be read must not be taken for no limit."""
        _LOGGER.error("Orders are blocked. %s", problem)
        self._limits = TradeLimits.model_construct(trading_enabled=False, problem=problem)


def load_environment(*, force: bool = False) -> bool:
    """Read the settings once when a program starts: process variables, and what a `.env` file adds to them.

    Raises ValueError with the name of the file or the variable if mtdata could work on a wrong account or with a
    wrong clock. A trade limit that cannot be read blocks all orders instead.
    """
    global _ENV_LOADED
    with _ENV_LOAD_LOCK:
        if _ENV_LOADED and not force:
            return False

        loaded = False
        file, lost = _SettingsFile(find_env_file()), []
        if file.path is not None:
            from dotenv import load_dotenv

            if not file.path.is_file():
                raise ValueError(f"MTDATA_ENV_FILE names no file: {file.path}")
            values, lost = file.read()
            file.switched_off = False  # At the start, the process may say that trading is on, although the file does not.
            holders = {line.holder for line in lost if line.holder} - file.left_out.keys()
            if file.left_out and any(name.startswith(OUR_SETTINGS) for name in (*values, *file.left_out)):
                _LOGGER.warning(
                    "%s was found only because mtdata was started in its folder or below, so these lines do not count: %s. "
                    "If the file is yours, name it in MTDATA_ENV_FILE.", file.path, ", ".join(file.left_out),
                )
            if force:
                file.own -= values.keys() | holders
            for line in lost:
                if line.holder in _NEEDED_TO_START - file.own:
                    raise ValueError(line.describe(file.path))
            # Clients pass a blank text for what the user has left out of a form. It must not hide a limit or the account
            # in the file.
            kept = {name: os.environ.get(name) for name in file.left_out}
            for name, value in (values | file.left_out).items():
                if value and name in os.environ and name not in file.own:
                    del os.environ[name]
            loaded = load_dotenv(file.path, override=force)
            for name, value in kept.items():  # only now, because a limit can refer to one of them, such as ${SIZE}
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
            for name in holders - values.keys() - file.own:
                os.environ.pop(name, None)

        embeddings_obj = globals().get("news_embeddings_config")
        if embeddings_obj is not None:
            try:
                embeddings_obj.reload_from_env()
            except Exception as exc:
                _LOGGER.warning("Failed to reload news embeddings configuration from environment: %s", exc)
        guardrails_obj = globals().get("trade_guardrails_config")
        if guardrails_obj is not None:
            guardrails_obj._file = file
            try:
                guardrails_obj.reload_from_env()
                file.judge(lost, guardrails_obj)
            except Exception as exc:
                guardrails_obj.activate_fail_closed(str(exc))
            for text in guardrails_obj.wrong_names:
                _LOGGER.warning(text)
        options_obj = globals().get("options_data_config")
        if options_obj is not None:
            try:
                options_obj.reload_from_env()
            except Exception as exc:
                _LOGGER.warning("Failed to reload options data configuration from environment: %s", exc)
        config_obj = globals().get("mt5_config")
        if config_obj is not None:
            try:
                config_obj.reload_from_env(warn_if_timezone_missing=True)
            except ValueError:
                raise
            except Exception as exc:
                _LOGGER.warning("Failed to reload MT5 configuration from environment: %s", exc)
        _ENV_LOADED = True
        return loaded

class MT5Config:
    """MetaTrader5 connection configuration."""

    def __init__(self, *, warn_if_timezone_missing: bool = True, strict: bool = True):
        self.problem: Optional[str] = None  # A setting that cannot be read. mtdata does not connect with it.
        self.login: Optional[str] = None
        self._login_value: Optional[int] = None
        self.password: Optional[str] = None
        self.server: Optional[str] = None
        self.timeout = 30
        self.server_tz_name: Optional[str] = None
        self.server_tz_detected = False  # The stored bars showed it, because nothing is set.
        self.client_tz_name: Optional[str] = None
        self.time_offset_minutes = 0
        self.broker_time_check_enabled = False
        self.broker_time_check_ttl_seconds = 60
        try:
            self.reload_from_env(warn_if_timezone_missing=warn_if_timezone_missing)
        except ValueError:
            if strict:
                raise

    def reload_from_env(self, *, warn_if_timezone_missing: bool = True) -> None:
        client_env_name = (
            "CLIENT_TZ"
            if str(os.getenv("CLIENT_TZ") or "").strip()
            else "MT5_CLIENT_TZ"
        )
        try:
            server_tz_name = _validated_timezone_name("MT5_SERVER_TZ", os.getenv("MT5_SERVER_TZ"))
            client_tz_name = _validated_timezone_name(client_env_name, os.getenv(client_env_name))
            login = _env_login()
            offset_minutes = _env_offset_minutes()
        except ValueError as exc:
            self.problem = str(exc)
            raise
        self.problem = None
        self.login = os.getenv("MT5_LOGIN")
        self._login_value = login
        self.password = os.getenv("MT5_PASSWORD")
        self.server = os.getenv("MT5_SERVER")
        self.terminal_path = os.getenv("MT5_TERMINAL_PATH", "").strip().strip('"') or None
        timeout_raw = os.getenv("MT5_TIMEOUT")
        timeout = get_int_env("MT5_TIMEOUT", 30)
        if timeout <= 0 or timeout > 3600:
            _LOGGER.warning(
                "MT5_TIMEOUT=%r must be between 1 and 3600 seconds; using default 30.",
                timeout_raw,
            )
            timeout = 30
        self.timeout = timeout
        self.server_tz_name, self.server_tz_detected = server_tz_name, False
        self.client_tz_name = client_tz_name
        self.time_offset_minutes = offset_minutes
        self.broker_time_check_enabled = get_bool_env("MTDATA_BROKER_TIME_CHECK", default=False)
        ttl_raw = os.getenv("MTDATA_BROKER_TIME_CHECK_TTL_SECONDS")
        ttl_seconds = get_int_env("MTDATA_BROKER_TIME_CHECK_TTL_SECONDS", 60)
        if ttl_seconds < 0:
            _LOGGER.warning(
                "MTDATA_BROKER_TIME_CHECK_TTL_SECONDS=%r is negative; clamping to 0.",
                ttl_raw,
            )
        self.broker_time_check_ttl_seconds = max(0, ttl_seconds)

    def get_login(self) -> Optional[int]:
        """Get login as integer if available"""
        return self._login_value
    
    def get_password(self) -> Optional[str]:
        """Get password"""
        return self.password
    
    def get_server(self) -> Optional[str]:
        """Get server name"""
        return self.server
    
    def credential_state(self) -> str:
        """What the settings say about the account: ``none``, ``complete``, ``no_password``, ``partial`` or ``invalid``.

        Without a password, mtdata never logs in, but works only with the account that login and server name.
        """
        if self.problem:
            return "invalid"
        account = self.get_login() is not None, bool(str(self.server or "").strip())
        if all(account):
            return "complete" if self.password else "no_password"
        return "partial" if any(account) or self.password else "none"

    def get_timeout_milliseconds(self) -> int:
        """Return the documented seconds setting in MT5's millisecond unit."""
        return int(self.timeout) * 1000

    def get_time_offset_seconds(self, at_time: Optional[datetime] = None) -> int:
        """Return the broker session/calendar offset relative to UTC in seconds.

        Positive value means MT5 server time is ahead of UTC (UTC+X).
        The MT5 adapter also uses this offset at its boundary only when it has
        detected a terminal that exposes server-clock rather than UTC epochs.

        When ``at_time`` is provided and ``MT5_SERVER_TZ`` is configured, resolve the
        offset for that specific instant so historical DST transitions are respected.
        Naive datetimes are interpreted as UTC instants.
        """
        if self.time_offset_minutes != 0:
            global _WARNED_STATIC_OFFSET_OVERRIDE
            if self.server_tz_name and not _WARNED_STATIC_OFFSET_OVERRIDE:
                _WARNED_STATIC_OFFSET_OVERRIDE = True
                _LOGGER.warning(
                    "MT5_TIME_OFFSET_MINUTES overrides MT5_SERVER_TZ; static offsets do not adjust for DST. "
                    "Prefer MT5_SERVER_TZ alone for DST-aware session/calendar calculations."
                )
            return int(self.time_offset_minutes) * 60
            
        tz = self.get_server_tz()
        if tz is not None:
            try:
                reference_time = at_time
                if reference_time is None:
                    reference_time = datetime.now(timezone.utc)
                elif reference_time.tzinfo is None or reference_time.utcoffset() is None:
                    reference_time = reference_time.replace(tzinfo=timezone.utc)
                else:
                    reference_time = reference_time.astimezone(timezone.utc)
                offset = reference_time.astimezone(tz).utcoffset()
                if offset is None:
                    return 0
                return int(offset.total_seconds())
            except Exception:
                pass

        return 0

    def get_server_tz(self):
        """Return a ZoneInfo timezone for the MT5 server, if configured."""
        return _zoneinfo_from_name(self.server_tz_name)

    def get_client_tz(self):
        """Return the client timezone from config or local autodetection."""
        if self.client_tz_name:
            return _zoneinfo_from_name(self.client_tz_name)
        return _detect_local_client_tz()


class NewsEmbeddingsConfig:
    """Optional embedding reranking configuration for unified news."""

    def __init__(self) -> None:
        self.enabled = False
        self.model_name = "Qwen/Qwen3-Embedding-0.6B"
        # In 100 random draws of 60 headlines, the scores of 8 rows changed no page. Those of 50 changed 76 default pages.
        self.top_n = 50
        self.weight = 1.0
        self.truncate_dim: Optional[int] = None
        self.cache_size = 256
        self.hf_token_env_var = "HF_TOKEN"
        self.reload_from_env()

    def reload_from_env(self) -> None:
        self.enabled = get_bool_env("MTDATA_NEWS_EMBEDDINGS_ENABLED", default=False)
        self.model_name = (
            os.getenv("MTDATA_NEWS_EMBEDDINGS_MODEL", "Qwen/Qwen3-Embedding-0.6B").strip()
            or "Qwen/Qwen3-Embedding-0.6B"
        )
        self.top_n = max(1, get_int_env("MTDATA_NEWS_EMBEDDINGS_TOP_N", 50))
        self.weight = max(0.0, get_float_env("MTDATA_NEWS_EMBEDDINGS_WEIGHT", 1.0))
        self.truncate_dim = _env_optional_int("MTDATA_NEWS_EMBEDDINGS_TRUNCATE_DIM")
        if self.truncate_dim is not None and self.truncate_dim <= 0:
            _LOGGER.warning(
                "MTDATA_NEWS_EMBEDDINGS_TRUNCATE_DIM=%r is not positive; disabling truncation.",
                self.truncate_dim,
            )
            self.truncate_dim = None
        self.cache_size = max(0, get_int_env("MTDATA_NEWS_EMBEDDINGS_CACHE_SIZE", 256))
        self.hf_token_env_var = (
            os.getenv("MTDATA_NEWS_EMBEDDINGS_HF_TOKEN_ENV_VAR", "HF_TOKEN").strip() or "HF_TOKEN"
        )


class OptionsDataConfig:
    """Options data provider configuration."""

    def __init__(self) -> None:
        self.provider = "auto"
        self.api_key: Optional[str] = None
        self.base_url: Optional[str] = None
        self.reload_from_env()

    def reload_from_env(self) -> None:
        provider = os.getenv("MTDATA_OPTIONS_PROVIDER", "").strip().lower() or "auto"
        if provider not in {"auto", "yahoo", "tradier"}:
            _LOGGER.warning(
                "Invalid MTDATA_OPTIONS_PROVIDER=%r; using yahoo.",
                provider,
            )
        api_key = (
            os.getenv("MTDATA_OPTIONS_API_KEY")
            or os.getenv("TRADIER_TOKEN")
            or os.getenv("TRADIER_API_KEY")
        )
        self.provider = provider
        self.api_key = api_key.strip() if isinstance(api_key, str) and api_key.strip() else None
        self.base_url = (
            os.getenv("MTDATA_OPTIONS_BASE_URL", "https://api.tradier.com/v1").strip()
            or "https://api.tradier.com/v1"
        )


# Global configuration instances. Entry points call `load_environment()` explicitly. A wrong process variable does not
# stop the import, but it keeps mtdata from the terminal, or blocks orders if it is a trade limit.
mt5_config = MT5Config(warn_if_timezone_missing=False, strict=False)
news_embeddings_config = NewsEmbeddingsConfig()
trade_guardrails_config = TradeGuardrailsRuntimeConfig()
options_data_config = OptionsDataConfig()
