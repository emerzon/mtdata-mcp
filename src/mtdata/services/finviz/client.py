"""The way to every Finviz page: sets up the library, and stays closed while Finviz wants a pause."""

import math
import time
from functools import wraps
from typing import Any, Callable, TypeVar

import requests

from ...bootstrap.env import get_float_env, get_int_env
from .errors import FinvizRateLimited, response_of

FINVIZ_HTTP_TIMEOUT = get_float_env("FINVIZ_HTTP_TIMEOUT", 15)
FINVIZ_PAGE_LIMIT_MAX = get_int_env("FINVIZ_PAGE_LIMIT_MAX", 500)
# What finvizfinance found out: Finviz's limit takes about a minute to clear.
_PAUSE_SECONDS = 60
_closed_until = 0.0

_Load = TypeVar("_Load", bound=Callable[..., Any])


def _prepare_library() -> None:
    """Set up the library. The timeout belongs to the running thread, so this is done before every page."""
    import finvizfinance.util as util

    if not hasattr(util, "perf_frame"):  # came with the pages of November 2026
        raise ImportError("finvizfinance is too old for the present pages")
    # Its five retries would hold a tool call for a minute when Finviz blocks. Two wait 8 seconds at most.
    util.MAX_RETRIES, util.BACKOFF_CAP = 2, 4.0
    # Asking again within a pause that Finviz wants only makes it longer.
    util.RETRY_STATUS = {500, 502, 503, 504}
    util.set_timeout(FINVIZ_HTTP_TIMEOUT)


def finviz_page(load: _Load) -> _Load:
    """Mark a function that loads and reads one Finviz page."""

    @wraps(load)
    def read(*args: Any) -> Any:
        global _closed_until
        pause = _closed_until - time.monotonic()
        if pause > 0:
            raise FinvizRateLimited(math.ceil(pause))
        _prepare_library()
        try:
            return load(*args)
        except requests.HTTPError as exc:
            response = response_of(exc)
            if response is None or response.status_code != 429:
                raise
            wanted = response.headers.get("Retry-After", "")
            seconds = int(wanted) if wanted.isdigit() else _PAUSE_SECONDS
            _closed_until = time.monotonic() + seconds
            raise FinvizRateLimited(seconds) from exc

    return read  # type: ignore[return-value]
