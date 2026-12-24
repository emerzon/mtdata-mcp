"""Settings of finvizfinance, the library that loads and reads all Finviz pages."""

from ...bootstrap.env import get_float_env, get_int_env

FINVIZ_HTTP_TIMEOUT = get_float_env("FINVIZ_HTTP_TIMEOUT", 15)
FINVIZ_PAGE_LIMIT_MAX = get_int_env("FINVIZ_PAGE_LIMIT_MAX", 500)


def prepare_library() -> None:
    """Set up the library for the running thread. The timeout belongs to a thread, so call it before every page."""
    import finvizfinance.util as util

    # Its five retries would hold a tool call for a minute when Finviz blocks. Two wait 8 seconds at most.
    util.MAX_RETRIES, util.BACKOFF_CAP = 2, 4.0
    util.set_timeout(FINVIZ_HTTP_TIMEOUT)
