"""What belongs to one request: its identifier, and whether its client still waits for the answer."""

from __future__ import annotations

import asyncio
import math
import re
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator, Optional
from uuid import uuid4

_REQUEST_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}\Z")
_REQUEST_ID: ContextVar[Optional[str]] = ContextVar(
    "mtdata_request_id",
    default=None,
)


# Programs and assistants give up on a call after 60 seconds or less, and few of them say so.
ORDER_WAIT_LIMIT_SECONDS = 30.0


class CallAbandoned(BaseException):
    """Ends a call that its client does not wait for any more.

    Like asyncio.CancelledError it is no Exception, so that no handler of failures takes it for one.
    """


class _LoopWatch:
    """Knows when the event loop of a server stood still.

    While MetaTrader is busy, its package lets no other thread of Python run. What came in meanwhile is read afterwards,
    so a call can be older than it looks, and its cancellation may not have been read yet.
    """

    _TICK, _LATE, _CATCHING_UP = 0.25, 0.5, 1.0

    def __init__(self) -> None:
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._ticked, self._stopped, self._woke = math.inf, 0.0, -math.inf

    def _tick(self, loop: asyncio.AbstractEventLoop) -> None:
        if loop is not self._loop:
            return
        now = time.monotonic()
        if now - self._ticked > self._LATE:
            self._stopped, self._woke = self._ticked, now
        self._ticked = now
        loop.call_later(self._TICK, self._tick, loop)

    def arrival(self) -> float:
        """The earliest moment at which a call that begins now can have come."""
        now = time.monotonic()
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:  # The command line has none.
            return now
        if loop is not self._loop:
            self._loop, self._ticked, self._woke = loop, now, -math.inf
            self._tick(loop)
        if now - self._ticked > self._LATE:
            return self._ticked
        return self._stopped if now - self._woke < self._CATCHING_UP else now

    def is_behind(self) -> bool:
        """Whether the loop may still have to read what came in while it stood still."""
        now = time.monotonic()
        return now - self._ticked > self._LATE or now - self._woke < self._CATCHING_UP


_loop_watch = _LoopWatch()


class ClientCall:
    """One call of a client, which can give up on it. Only MCP clients can say so."""

    def __init__(self, *, over_mcp: bool) -> None:
        self.over_mcp = over_mcp
        self.read, self.arrived = time.monotonic(), _loop_watch.arrival()
        self.cancelled = threading.Event()
        self.only_protects = False
        self.reached_broker = False


_CLIENT_CALL: ContextVar[Optional[ClientCall]] = ContextVar("mtdata_client_call", default=None)


def begin_client_call(*, over_mcp: bool = True) -> ClientCall:
    """Bind a new call to the current context, and to the threads that get a copy of it."""
    call = ClientCall(over_mcp=over_mcp)
    _CLIENT_CALL.set(call)
    return call


def called_by_mcp_client() -> bool:
    call = _CLIENT_CALL.get()
    return call is not None and call.over_mcp


def mark_as_protective() -> None:
    """Call this for a close, or a change that raises no risk. Such a request does no harm if it goes out late.

    Over HTTP and on the command line, somebody may wait for just that. An assistant repeats it.
    """
    if call := _CLIENT_CALL.get():
        call.only_protects = True


def confirm_first_order() -> None:
    """Call this right before a request goes to the broker. It raises if the client may have given up.

    Only the first request of a call is held back here. Later ones repeat one that the broker refused, set the stop of
    a position that is open already, or close it. A close of several asks cancelled_after_first_order before each.
    """
    call = _CLIENT_CALL.get()
    if call is None or call.reached_broker:
        return
    if call.over_mcp and _loop_watch.is_behind():
        call.cancelled.wait(0.2)  # Time for the server to read what came in meanwhile, such as a cancellation.
    if call.cancelled.is_set():
        raise CallAbandoned("The client cancelled the call before anything was sent to the broker.")
    # What came during a pause of the server can be as old as the pause, or new. An order counts as old then, but nobody
    # must wait longer to get out.
    waited = time.monotonic() - (call.read if call.only_protects else call.arrived)
    if waited > ORDER_WAIT_LIMIT_SECONDS and (call.over_mcp or not call.only_protects):
        raise CallAbandoned(
            f"Nothing was sent to the broker. The call had to wait {waited:.0f} s for MetaTrader or for other calls, "
            "and by now the price may have moved."
        )
    call.reached_broker = True


def cancelled_after_first_order() -> bool:
    """Whether the client has cancelled the call since its first request went to the broker."""
    call = _CLIENT_CALL.get()
    return call is not None and call.reached_broker and call.cancelled.is_set()


def pause(seconds: float) -> None:
    """Sleep, but end the call as soon as its client cancels it."""
    call = _CLIENT_CALL.get()
    if call is None or not call.over_mcp:
        time.sleep(seconds)  # On Windows, Ctrl+C interrupts this, but no wait for an event.
    elif call.cancelled.wait(min(seconds, threading.TIMEOUT_MAX)):
        raise CallAbandoned("The client cancelled the call.")


def current_request_id() -> Optional[str]:
    """Return the identifier bound to the current request, if any."""
    return _REQUEST_ID.get()


def normalize_request_id(value: object) -> Optional[str]:
    """Accept a bounded, log-safe caller request identifier."""
    text = str(value or "").strip()
    if not text or _REQUEST_ID_PATTERN.fullmatch(text) is None:
        return None
    return text


@contextmanager
def request_id_scope(request_id: str) -> Iterator[str]:
    """Bind an identifier for envelopes and logs emitted in this context."""
    normalized = normalize_request_id(request_id)
    if normalized is None:
        raise ValueError("request_id must be 1-128 log-safe characters")
    token = _REQUEST_ID.set(normalized)
    try:
        yield normalized
    finally:
        _REQUEST_ID.reset(token)


@contextmanager
def ensure_request_id_scope() -> Iterator[str]:
    """Reuse the active request identifier or bind one for this invocation."""
    existing = current_request_id()
    if existing is not None:
        yield existing
        return
    with request_id_scope(uuid4().hex[:12]) as generated:
        yield generated
