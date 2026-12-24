"""Turns a failed Finviz request into an answer that says what happened and what to do."""

from typing import Any, Dict, Optional

import requests

# error code: (what happened, whether a retry can help, what to do)
_ANSWERS: Dict[str, tuple[str, bool, str]] = {
    "finviz_symbol_not_found": (
        "Symbol not found: Finviz has no page for {symbol}.",
        False,
        "Check the ticker. Finviz covers US listings only and writes share classes like BRK-B.",
    ),
    "finviz_no_data": ("{detail}", False, "The page was read, so a retry gives the same answer."),
    "finviz_invalid_parameter": ("{detail}", False, "Correct the parameter and try again."),
    "finviz_rate_limited": (
        "Finviz wants a pause of {seconds} seconds before the next request.",
        True,
        "Retry when retry_after_seconds have passed.",
    ),
    "finviz_provider_blocked": (
        "Finviz refuses automated requests from this computer at the moment.",
        True,
        "Wait a few minutes before the next request.",
    ),
    "finviz_timeout": (
        "Finviz did not answer in time.",
        True,
        "Try again later. FINVIZ_HTTP_TIMEOUT sets how long a request may take.",
    ),
    "finviz_connection_error": (
        "Finviz could not be reached.",
        True,
        "Check the internet connection and the firewall, then try again.",
    ),
    "finviz_upstream_error": ("Finviz answered with a server error (HTTP {status}).", True, "Try again in a few minutes."),
    "finviz_unauthorized": (
        "Finviz wants a login for this page (HTTP 401).",
        False,
        "mtdata reads public pages only. Use another section, view or tool.",
    ),
    "finviz_endpoint_moved": (
        "Finviz has no page at this address any more (HTTP 404).",
        False,
        "Finviz has moved the page. Update mtdata and its packages: pip install -e .",
    ),
    "finviz_parse_error": (
        "The Finviz page could not be read: access is blocked, or the page has changed.",
        False,
        "Try again later. If that does not help, Finviz has changed its pages: update mtdata and its packages "
        "(pip install -e .).",
    ),
    "dependency_missing": (
        "Finviz pages can only be read with finvizfinance 1.7.1 or newer.",
        False,
        "Update the packages of mtdata: pip install -e .",
    ),
    "finviz_unavailable": ("The Finviz page could not be loaded.", True, "Try again later."),
}


class FinvizUnreadable(Exception):
    """Something on the page has another form than expected."""


class FinvizNoData(Exception):
    """The page was read, but lists nothing of the wanted kind."""


class FinvizUnknownTicker(Exception):
    """Finviz has no page for the ticker."""


class FinvizRateLimited(Exception):
    """Finviz wants a pause."""

    def __init__(self, seconds: int) -> None:
        super().__init__(f"Finviz wants a pause of {seconds} seconds")
        self.seconds = seconds


def response_of(exc: BaseException) -> Optional[requests.Response]:
    """The answer behind an HTTP error. The library raises an error of its own, whose cause has the answer."""
    for error in (exc, exc.__cause__):
        response = getattr(error, "response", None)
        if response is not None:
            return response
    return None


def _error_code(exc: Exception, status: Optional[int], *, company: bool) -> str:
    if isinstance(exc, FinvizNoData):
        return "finviz_no_data"
    if isinstance(exc, FinvizRateLimited):
        return "finviz_rate_limited"
    if isinstance(exc, FinvizUnknownTicker) or (status == 404 and company):
        return "finviz_symbol_not_found"
    if isinstance(exc, ImportError):
        return "dependency_missing"
    if status is not None:
        known = {401: "finviz_unauthorized", 403: "finviz_provider_blocked", 404: "finviz_endpoint_moved"}
        return known.get(status, "finviz_upstream_error" if status >= 500 else "finviz_unavailable")
    # The library's error for a request that timed out three times is an HTTPError, too.
    if isinstance(exc, requests.Timeout) or isinstance(exc.__cause__, requests.Timeout):
        return "finviz_timeout"
    if isinstance(exc, requests.HTTPError):
        return "finviz_provider_blocked"
    # Its error for a page without the expected parts is an AttributeError, KeyError and TypeError at once.
    if isinstance(exc, (FinvizUnreadable, AttributeError, LookupError, TypeError)):
        return "finviz_parse_error"
    if isinstance(exc, requests.RequestException):
        return "finviz_connection_error"
    return "finviz_invalid_parameter" if isinstance(exc, ValueError) else "finviz_unavailable"


def finviz_failure(exc: Exception, *, symbol: Optional[str] = None, **context: Any) -> Dict[str, Any]:
    """Build the answer for a failed request. ``symbol`` is the ticker whose page was asked for."""
    response = response_of(exc)
    status = None if response is None else response.status_code
    code = _error_code(exc, status, company=symbol is not None)
    message, retryable, remediation = _ANSWERS[code]
    seconds = getattr(exc, "seconds", None)
    out: Dict[str, Any] = {
        "success": False,
        "error": message.format(symbol=symbol, seconds=seconds, status=status, detail=exc),
        "error_code": code,
        "retryable": retryable,
        "remediation": remediation,
        "provider": "finviz",
        "symbol": symbol,
        "retry_after_seconds": seconds,
        **context,
    }
    return {key: value for key, value in out.items() if value is not None}
