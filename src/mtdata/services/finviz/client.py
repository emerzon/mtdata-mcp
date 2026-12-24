"""The way to every Finviz page: sets up the library, keeps what was read for a minute, and respects pauses."""

import copy
import datetime
import math
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial, wraps
from typing import Any, Callable, Iterator, List, TypeVar

import requests
from cachetools import TTLCache, cached
from cachetools.keys import hashkey

from ...bootstrap.env import get_float_env, get_int_env
from . import dates
from .errors import FinvizRateLimited, FinvizUnreadable, response_of

FINVIZ_HTTP_TIMEOUT = get_float_env("FINVIZ_HTTP_TIMEOUT", 15)
FINVIZ_PAGE_LIMIT_MAX = get_int_env("FINVIZ_PAGE_LIMIT_MAX", 500)
# What finvizfinance found out: Finviz's limit takes about a minute to clear.
_PAUSE_SECONDS = 60
_closed_until = 0.0
# The data are 15 to 20 minutes old anyway.
_pages: TTLCache = TTLCache(maxsize=256, ttl=60)
_pages_lock = threading.Lock()
_download_times: ContextVar[List[datetime.datetime]] = ContextVar("finviz_download_times")

_Load = TypeVar("_Load", bound=Callable[..., Any])


class _NewYorkDate(datetime.date):
    """Finviz writes "Today" for the day in New York, but the library takes the day of the computer."""

    @classmethod
    def today(cls) -> datetime.date:
        return dates.finviz_now().date()


def _prepare_library() -> None:
    """Set up the library. The timeout belongs to the running thread, so this is done before every page."""
    import finvizfinance.quote as quote
    import finvizfinance.util as util

    if not hasattr(util, "perf_frame"):  # came with the pages of November 2026
        raise ImportError("finvizfinance is too old for the present pages")
    # Its five retries would hold a tool call for a minute when Finviz blocks. Two wait 8 seconds at most.
    util.MAX_RETRIES, util.BACKOFF_CAP = 2, 4.0
    # Asking again within a pause that Finviz wants only makes it longer.
    util.RETRY_STATUS = {500, 502, 503, 504}
    util.set_timeout(FINVIZ_HTTP_TIMEOUT)
    util.date = quote.date = _NewYorkDate


def _load_page(load: Callable[..., Any], *args: Any) -> Any:
    global _closed_until
    pause = _closed_until - time.monotonic()
    if pause > 0:
        raise FinvizRateLimited(math.ceil(pause))
    _prepare_library()
    try:
        return load(*args)
    except requests.RequestException as exc:
        response = response_of(exc)
        if response is None or response.status_code != 429:
            raise
        wanted = response.headers.get("Retry-After", "")
        seconds = (int(wanted) if wanted.isdigit() else 0) or _PAUSE_SECONDS
        _closed_until = time.monotonic() + seconds
        raise FinvizRateLimited(seconds) from exc
    except ValueError as exc:
        # The tools check their parameters before, so this is a date, a number or JSON that cannot be read.
        raise FinvizUnreadable(str(exc)) from exc


def finviz_page(load: _Load) -> _Load:
    """Mark a function that loads and reads one Finviz page.

    What it returns is kept for a minute. It must raise if the page is not the expected one, because errors are not kept.
    """

    @cached(_pages, key=partial(hashkey, load.__name__), lock=_pages_lock)
    def loaded(*args: Any) -> tuple[Any, datetime.datetime]:
        return _load_page(load, *args), dates.finviz_now()

    @wraps(load)
    def read(*args: Any) -> Any:
        content, downloaded_at = loaded(*args)
        _download_times.get([]).append(downloaded_at)
        return copy.deepcopy(content)  # callers may change what they get

    return read  # type: ignore[return-value]


@contextmanager
def download_times() -> Iterator[List[datetime.datetime]]:
    """Collect when the pages that are read inside the block were downloaded."""
    times: List[datetime.datetime] = []
    token = _download_times.set(times)
    try:
        yield times
    finally:
        _download_times.reset(token)
