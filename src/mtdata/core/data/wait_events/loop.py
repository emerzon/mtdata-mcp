"""The wait itself: look, sleep until the next look, and answer."""

from __future__ import annotations

import math
import time
from contextlib import ExitStack, suppress
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from mtdata.core.data.requests import WaitEventRequest
from mtdata.core.data.wait_events.account import (
    ACCOUNT_EVENT_TYPES,
    LEVEL_EVENTS_BY_REASON,
    AccountNews,
    Event,
    OtherAccount,
    tickets_of,
)
from mtdata.core.data.wait_events.boundary import closed_candles
from mtdata.core.data.wait_events.market import (
    DISTANCE_EVENTS,
    LEVEL_EVENTS,
    LevelWatcher,
    NoTrades,
    WindowWatcher,
    check_source,
    near_events,
    needed_history,
)
from mtdata.core.data.wait_events.ticks import SymbolTicks, TooManyTicks
from mtdata.core.mt5_gateway import mt5_connection_error
from mtdata.core.trading.time import market_closure
from mtdata.core.trading.validation import (
    snapshot_unavailable_error,
    ticket_not_found_error,
)
from mtdata.shared.error_envelope import build_error_payload
from mtdata.shared.request_context import pause
from mtdata.utils.freshness import QUOTE_LIVE_SECONDS, QUOTE_STALE_SECONDS
from mtdata.utils.market_metadata import build_tick_freshness_context
from mtdata.utils.mt5 import (
    broker_now,
    newest_quote_epoch,
    resolve_broker_symbol_name,
    symbol_candle_price_basis,
)
from mtdata.utils.quote import (
    enforce_quote_execution_readiness,
    positive_quote_value,
    tick_epoch,
)
from mtdata.utils.symbol import symbol_suggestions_from_gateway
from mtdata.utils.time import (
    _broker_calendar_timezone,
    format_datetime_utc,
    format_epoch_utc,
    format_observation_utc,
    next_timeframe_bar_close_epoch,
    present,
    timeframe_bar_open_epoch,
)

_LOOK_SECONDS = 0.5
_SLEEP_SECONDS = 60.0
_CHECK_SECONDS = 10.0
_GIVE_UP_SECONDS = 10.0
_SUCCESS = {"matched", "already_satisfied", "boundary_reached", "completed"}


def run_wait_event_loop(request: WaitEventRequest, *, gateway: Any) -> Dict[str, Any]:
    with ExitStack() as cleanup:
        return _Wait(request, gateway, cleanup).run()


class _Wait:
    def __init__(self, request: WaitEventRequest, gateway: Any, cleanup: ExitStack) -> None:
        self.request = request.model_copy()  # Symbols get the spelling of the broker, for this wait only.
        self.gateway = gateway
        self.cleanup = cleanup
        self.needs_terminal = bool(request.watch_for or request.symbol or request.symbols)
        self.began = time.monotonic()
        self.started = self.now()  # connects first, which can take seconds
        self.connected = time.monotonic()
        self.account: Optional[AccountNews] = None
        self.ticks: Optional[Dict[str, SymbolTicks]] = None
        self.looks = 0
        self.newest_quote: Optional[float] = None
        self.quote_arrived = -math.inf
        self.specs = self._watchers()
        self.closes: Optional[float] = None
        self.ends: Optional[float] = None
        if request.timeframe:
            self.closes = self._end_of_the_candle(self.started.timestamp(), request.timeframe)
            self.ends = self.closes + min((spec.buffer_seconds for spec in request.end_on), default=1.0)

    def _watchers(self) -> List[Any]:
        """Return what to watch for, each with its symbol. In a basket, a watcher without a symbol watches all. A ticket
        says itself which symbol is meant.
        """
        basket = {symbol.upper(): symbol for symbol in self.request.symbols or ()}
        specs = [
            spec.model_copy(update={"symbol": basket.get(str(symbol).upper(), symbol)})
            for spec in self.request.watch_for
            for symbol in (
                [spec.symbol] if spec.symbol or any(tickets_of(spec)) else self.request.symbols or [self.request.symbol]
            )
        ]
        for spec in specs:
            if spec.symbol is None and spec.type not in ACCOUNT_EVENT_TYPES and not any(tickets_of(spec)):
                raise ValueError(f"{spec.type} needs a symbol, either its own or the one of the wait.")
        return specs

    def _end_of_the_candle(self, now: float, timeframe: str) -> float:
        opened = timeframe_bar_open_epoch(now, timeframe)
        if self.needs_terminal and now - opened < QUOTE_LIVE_SECONDS:
            # A PC clock that is some seconds fast shows the next candle too early. The quotes still belong to the last one.
            if now - QUOTE_LIVE_SECONDS <= newest_quote_epoch() < opened:
                return opened
        return next_timeframe_bar_close_epoch(now, timeframe)

    def now(self) -> datetime:
        return broker_now() if self.needs_terminal else present()  # A timer needs no terminal.

    @property
    def waited(self) -> float:
        return time.monotonic() - self.began

    def run(self) -> Dict[str, Any]:
        if self.closes is None and not self.specs:
            self._sleep(lambda: self.request.max_wait_seconds - self.waited)
            return self._answer("completed")
        if self.needs_terminal:
            of_account = any(spec.type in {*ACCOUNT_EVENT_TYPES, *DISTANCE_EVENTS} for spec in self.specs)
            problem = (
                mt5_connection_error(self.gateway, needs_account=of_account) or self._note_account() or self._find_symbols()
            )
            if problem:
                return problem
            closures = self._closures()
            if closures is not None:
                return self._market_closed(closures)
        if self.specs:
            try:
                return self._watch()
            except OtherAccount as change:
                return self._answer(
                    "error", error=f"{change} So this wait cannot tell what happens to your orders and positions.",
                    error_code="account_changed", remediation=(
                        "Do not take them for closed. If you did not expect another account, stop and tell the user."
                    ),
                )
        self._sleep(lambda: self.ends - self.now().timestamp())
        return self._at_the_end_of_the_candle()

    @staticmethod
    def _sleep(left: Callable[[], float]) -> None:
        """Sleep in steps, because Windows can set the PC clock meanwhile."""
        while (seconds := left()) > 0:
            pause(min(seconds, max(_SLEEP_SECONDS, seconds / 2)))

    # --- symbols

    def _symbols(self) -> List[str]:
        """The symbols whose candles and quotes the answer shows."""
        if self.request.symbols:
            return list(self.request.symbols)
        named = {self.request.symbol} - {None} or {spec.symbol for spec in self.specs} - {None}
        return list(named) if len(named) == 1 else []

    def _note_account(self) -> Optional[Dict[str, Any]]:
        """Look at orders and positions before anything else. What MetaTrader shows now is no news, whatever the clocks say.
        """
        try:
            self.account = AccountNews(self.gateway, self.specs, self.started)
        except Exception as exc:
            for spec in self.specs:
                if spec.symbol is None and spec.type in DISTANCE_EVENTS:
                    return snapshot_unavailable_error(
                        self.gateway, snapshot="positions" if spec.type == "stop_threat" else "orders",
                        context="tell the symbol of a ticket", reason=str(exc),
                    )
            return None  # The wait looks again twice a second.
        return self._check_tickets()

    def _check_tickets(self) -> Optional[Dict[str, Any]]:
        """Refuse a ticket that never was. Watchers of a distance need the symbol of theirs."""
        for spec in self.specs:
            for ticket in filter(None, tickets_of(spec)):
                symbol = self.account.symbols.get(ticket)
                if symbol is None:
                    return ticket_not_found_error(
                        ticket, checked_scopes=["positions", "pending_orders", "history"],
                        note="It is not in the history of the account either.",
                    )
                if spec.type in DISTANCE_EVENTS:
                    spec.symbol = spec.symbol or symbol
        return None

    def _find_symbols(self) -> Optional[Dict[str, Any]]:
        """Give all symbols the names that the broker uses, and switch hidden ones on for the time of the wait."""
        asked = {self.request.symbol, *(self.request.symbols or ()), *(spec.symbol for spec in self.specs)} - {None}
        names: Dict[str, str] = {}
        for symbol in sorted(asked):
            name = names[symbol] = resolve_broker_symbol_name(symbol, gateway=self.gateway)
            info = self.gateway.symbol_info(name)
            if info is None:
                return build_error_payload(
                    f"MetaTrader does not know the symbol {symbol}.", code="symbol_not_found", operation="wait_event",
                    details={"symbol": symbol, "did_you_mean": symbol_suggestions_from_gateway(self.gateway, symbol)},
                )
            if not info.visible:
                self.cleanup.callback(self._hide, name)
            if not self.gateway.symbol_select(name, True):
                return build_error_payload(
                    f"MetaTrader knows {name}, but cannot show it in Market Watch.", code="wait_event_symbol_unavailable",
                    operation="wait_event", details={"symbol": name},
                    remediation="Remove some symbols from Market Watch, or look at the journal of the terminal.",
                )
        self.request.symbol = names.get(self.request.symbol)
        if self.request.symbols:
            self.request.symbols = list(dict.fromkeys(names[symbol] for symbol in self.request.symbols))
        for spec in self.specs:
            spec.symbol = names.get(spec.symbol)
        return None

    def _hide(self, symbol: str) -> None:
        with suppress(Exception):
            self.gateway.symbol_select(symbol, False)

    def _closures(self) -> Optional[Dict[str, Dict[str, Any]]]:
        """Return why no price can come before the wait ends, if nothing else could end it either."""
        end = self.closes or self.started.timestamp() + (self.request.max_wait_seconds or 0.0)
        if any(spec.type in ACCOUNT_EVENT_TYPES for spec in self.specs):
            return None
        symbols = {spec.symbol for spec in self.specs} | (set(self._symbols()) if self.closes else set())
        closures = self._closed(symbols, self.started, until=end)
        for symbol in closures if self.specs else ():
            # The usual trading hours may not fit this symbol.
            quoted = tick_epoch(self.gateway.symbol_info_tick(symbol)) or 0.0
            if self.started.timestamp() - quoted <= QUOTE_STALE_SECONDS:
                return None
        return closures if len(closures) == len(symbols) else None

    @staticmethod
    def _closed(symbols: Any, at: datetime, *, until: float) -> Dict[str, Dict[str, Any]]:
        """Return the markets that are closed at one time and stay so until another."""
        closures = {symbol: market_closure(symbol, at) for symbol in symbols}
        return {
            symbol: closure for symbol, closure in closures.items()
            if closure and datetime.fromisoformat(closure["assumed_closure_end"]).timestamp() >= until
        }

    # --- looking

    def _watch(self) -> Dict[str, Any]:
        """Look twice a second until something happens or the time is over.

        MetaTrader fails now and then, for example while it reconnects. The wait goes on then, and the next look covers
        the gap. Only if the failures last, nobody knows any more what has happened.
        """
        failing_since = checked = None
        looked = self.started
        while True:
            self.looks += 1
            now = self.now()
            is_over = self._is_over(now)
            try:
                if checked is None or failing_since or time.monotonic() - checked >= _CHECK_SECONDS:
                    self.gateway.ensure_connection()
                    # Another program may have hidden a symbol, and then MetaTrader has no new quotes of it.
                    for symbol in {spec.symbol for spec in self.specs} - {None}:
                        self.gateway.symbol_select(symbol, True)
                    checked = time.monotonic()
                events, status = self._look(now)
            except OtherAccount:
                raise
            except TooManyTicks as exc:
                return self._answer("error", error=str(exc), error_code="wait_event_tick_retention_cap")
            except NoTrades as exc:
                return self._answer("error", error=str(exc), error_code="wait_event_invalid_watch_spec")
            except Exception as exc:
                failing_since = failing_since or time.monotonic()
                if time.monotonic() - failing_since >= _GIVE_UP_SECONDS:
                    return self._gave_up(exc, looked)
            else:
                failing_since, looked = None, now
                if is_over and self.ends is not None:
                    return self._at_the_end_of_the_candle(events)
                if events:
                    return self._answer(status, events=events)
                ends = [self.account.ended(spec) for spec in self.specs]
                if all(ends):
                    return self._ended(ends)
                if problem := self._check_tickets():  # if the first look at them failed
                    return problem
                if is_over:
                    return self._timeout()
            left = self._left(now)
            pause(min(left, _LOOK_SECONDS) if left > 0 else _LOOK_SECONDS)

    def _left(self, now: datetime) -> float:
        """Seconds until the wait is over."""
        return self.request.max_wait_seconds - self.waited if self.ends is None else self.ends - now.timestamp()

    def _is_over(self, now: datetime) -> bool:
        if self._left(now) > 0:
            return False
        return self.ends is None or self._has_passed(self.closes, now)

    def _has_passed(self, epoch: float, now: datetime) -> bool:
        """Do not trust the PC clock alone. A candle that is read too early has a wrong close.

        Without a quote from after it, the PC clock counts ten seconds later, but only if nothing is quoted any more: a
        quote that has just arrived with an earlier time shows that the PC clock is fast.
        """
        if not self.needs_terminal:
            return True
        quoted = newest_quote_epoch()
        if self.newest_quote not in (None, quoted):
            self.quote_arrived = time.monotonic()
        self.newest_quote = quoted
        is_quiet = time.monotonic() - self.quote_arrived >= QUOTE_LIVE_SECONDS
        return quoted >= epoch or is_quiet and now.timestamp() >= epoch + QUOTE_LIVE_SECONDS

    def _look(self, now: datetime) -> tuple[List[Event], str]:
        """Return what has happened since the last look. Everything is read first, so that a failed read loses nothing."""
        if self.ticks is None:
            self._begin(now)
            return self._existing(now.timestamp()), "already_satisfied"
        self.account.read(now)
        for ticks in self.ticks.values():
            ticks.read(now.timestamp())
        at = min(now.timestamp(), math.inf if self.ends is None else self.ends)
        found = self._found(self.account.news(), at)
        if not found:
            for ticks in self.ticks.values():
                ticks.trim(at)
        return found, "matched"

    def _begin(self, now: datetime) -> None:
        """Note what is there at the start."""
        if self.account is None:  # The first read has failed. So some of what MetaTrader shows by now is news.
            self.account = AccountNews(self.gateway, self.specs, self.started, late=True)
        ticks, needs = {}, {}
        for spec in self.specs:
            if spec.type not in ACCOUNT_EVENT_TYPES:
                needs.setdefault(spec.symbol, []).append(needed_history(spec))
        for symbol, needed in needs.items():
            ticks[symbol] = SymbolTicks(
                self.gateway, symbol, started=self.started.timestamp(), ago=time.monotonic() - self.connected,
                now=now.timestamp(), until=self.ends, seconds=max(seconds for seconds, _ in needed),
                count=max(count for _, count in needed),
            )
        for spec in self.specs:
            if spec.symbol in ticks:
                check_source(spec, ticks[spec.symbol])
        self.watchers = [
            LevelWatcher(spec, _chart_basis(self.gateway.symbol_info(spec.symbol))) if spec.type in LEVEL_EVENTS
            else WindowWatcher(spec)
            for spec in self.specs
        ]
        self.ticks = ticks

    def _existing(self, at: float) -> List[Event]:
        """Return what is true already. Without accept_preexisting that is only a stop or an order that is close by."""
        accept = self.request.accept_preexisting
        found = []
        for spec, watcher in zip(self.specs, self.watchers):
            ticks = self.ticks.get(spec.symbol)
            if spec.type in ACCOUNT_EVENT_TYPES:
                found += [event for event in self.account.existing() if accept and event.fits(spec)]
            elif spec.type in DISTANCE_EVENTS:
                found += self._near(spec, at)
            elif spec.type in LEVEL_EVENTS:
                found += [watcher.start(ticks, accept_existing=accept)]
            else:
                event = watcher.start(ticks, at)
                found += [event] if accept else []
        return [event for event in found if event]

    def _found(self, news: List[Event], at: float) -> List[Event]:
        """Return the events that the watchers wait for, in the order of the watchers."""
        fresh = {symbol: ticks.news() for symbol, ticks in self.ticks.items()}
        found = []
        for spec, watcher in zip(self.specs, self.watchers):
            if spec.type in ACCOUNT_EVENT_TYPES:
                found += [event for event in news if event.fits(spec)]
            elif spec.type in DISTANCE_EVENTS:
                found += self._near(spec, at)
            elif spec.type in LEVEL_EVENTS:
                found += [watcher.look(*fresh[spec.symbol])]
            else:
                found += [watcher.look(self.ticks[spec.symbol], at)]
        return [event for event in found if event]

    def _near(self, spec: Any, at: float) -> List[Event]:
        rows = self.account.open_positions if spec.type == "stop_threat" else self.account.open_orders
        return near_events(spec, rows, self.ticks[spec.symbol], at)

    # --- answers

    def _answer(
        self, status: str, *, events: Sequence[Event] = (), symbol: Optional[str] = None, **facts: Any,
    ) -> Dict[str, Any]:
        """Say what ended the wait. core.output_profiles leaves the last part out of the short answer."""
        symbols = self._symbols()
        event = events[0] if events else None
        symbol = event.symbol if event else symbols[0] if len(symbols) == 1 and not self.request.symbols else None
        answer: Dict[str, Any] = {"success": status in _SUCCESS, "status": status}
        if self.specs and status in _SUCCESS:
            answer["matched"] = event is not None
        if event:
            answer["event"] = event.type
        answer.update(symbol=symbol, symbols=self.request.symbols, timeframe=self.request.timeframe)
        answer.update(_event_facts(event) if event else {})
        answer.update(facts)
        answer["waited_seconds"] = round(self.waited, 1)
        observed = self.now()
        answer.update(self._quote(symbol, observed) if symbol else {})
        answer.update(
            started_at_utc=format_datetime_utc(self.started, timespec="milliseconds"),
            observed_at_utc=format_datetime_utc(observed, timespec="milliseconds"),
        )
        if self.specs:
            answer.update(
                polls=self.looks,
                criteria={
                    "watch_for": [spec.model_dump(exclude_none=True) for spec in self.specs],
                    "accept_preexisting": self.request.accept_preexisting,
                },
                events=[{"event": other.type, "symbol": other.symbol, **_event_facts(other)} for other in events],
            )
        return {name: value for name, value in answer.items() if value is not None}

    def _quote(self, symbol: str, observed: datetime) -> Dict[str, Any]:
        tick = None
        with suppress(Exception):
            tick = self.gateway.symbol_info_tick(symbol)
        bid, ask = (positive_quote_value(getattr(tick, name, None)) for name in ("bid", "ask"))
        quoted = tick_epoch(tick) if tick is not None else None
        if quoted is None:
            return {}
        freshness = build_tick_freshness_context(symbol, tick_epoch=quoted, now_epoch=observed.timestamp())
        enforce_quote_execution_readiness(freshness, bid=bid, ask=ask)
        return {"bid": bid, "ask": ask, "quote_time": format_observation_utc(quoted), **freshness}

    def _at_the_end_of_the_candle(self, events: Sequence[Event] = ()) -> Dict[str, Any]:
        self._sleep(lambda: 0.0 if self._has_passed(self.closes, self.now()) else 0.2)
        symbols = self._symbols()
        facts: Dict[str, Any] = {"boundary_utc": format_epoch_utc(self.closes)}
        if symbols:
            with suppress(Exception):  # Hours may have passed since the last look.
                self.gateway.ensure_connection()
            candles, failures = closed_candles(
                symbols, self.request.timeframe, self.closes, gateway=self.gateway,
                closures=self._closed(symbols, self.started, until=self.closes),
            )
            if self.request.symbols:
                facts["closed_candles"] = candles
            elif candles:
                facts["closed_candle"] = {name: value for name, value in candles[0].items() if name != "symbol"}
            if failures:
                facts.update(candle_failures=failures, partial_failure=True)
        zone = _broker_calendar_timezone(_utc(self.closes))
        facts["boundary_broker_time"] = _utc(self.closes).astimezone(zone).isoformat()
        if self.specs:
            # Reading the candle takes a second or two. The next wait cannot tell what happens to orders and positions
            # meanwhile, because it has happened before.
            try:
                self.account.read(self.now())
                news = self.account.news()
                events = [*events, *(event for spec in self.specs for event in news if event.fits(spec))]
            except OtherAccount:
                raise
            except Exception:  # The candle is there all the same.
                pass
        return self._answer("matched" if events else "boundary_reached", events=events, **facts)

    def _timeout(self) -> Dict[str, Any]:
        limit = self.request.max_wait_seconds
        facts: Dict[str, Any] = {
            "max_wait_seconds": limit,
            "error": f"None of the watched events happened within {limit:g} s.",
            "error_code": "wait_event_timeout",
            "remediation": (
                "Look at positions, orders and prices before you wait again, because a wait reports only what happens "
                "after its start."
            ),
        }
        now = self.now()
        closed = self._closed({spec.symbol for spec in self.specs} - {None}, now, until=now.timestamp())
        if closed:
            facts.update(_describe_closures(closed))
            facts["error"] += f" {facts.pop('closed_text')}"
        return self._answer("timeout", **facts)

    def _ended(self, ends: List[Event]) -> Dict[str, Any]:
        """Say what has become of the order or position that the first watcher names. No event can come any more."""
        end, facts = ends[0], _event_facts(ends[0])
        watched = [spec.type for spec, other in zip(self.specs, ends) if other == end]
        state, reason, at = facts.get("state"), facts.get("reason"), facts.get("event_time_utc")
        if end.type == "order_ended":
            status, names = "order_ended", ("order_ticket", "state", "event_time_utc", "filled_volume")
            how = {"expired": "has expired", "partly_filled": "was only partly filled"}.get(state, f"was {state}")
            text = f"Order {end.order} {how}"
            events = {"order_filled", "position_opened"} if state == "filled" else {"order_cancelled"}
        else:
            status, names = "position_ended", ("position_ticket", "reason", "event_time_utc", "price", "profit")
            text = f"Position {facts['position_ticket']} was closed"
            events = {"position_closed", LEVEL_EVENTS_BY_REASON.get(reason)}
        text += (f" at {at}" if at else "") + (f" ({reason})" if reason else "")
        was_before = end.at is None or end.at <= self.started.timestamp() + 1.0  # Clocks can be a moment behind.
        why = "before this wait began" if was_before and events & {*watched} else f"so there will be no {watched[0]}"
        return self._answer(
            status, error=f"{text}, {why}.", error_code=f"wait_event_{status}",
            remediation="Look at your orders and positions before you wait again.",
            **{name: facts.get(name) for name in names},
        )

    def _market_closed(self, closures: Mapping[str, Dict[str, Any]]) -> Dict[str, Any]:
        facts = _describe_closures(closures)
        text = facts.pop("closed_text")
        return self._answer(
            "market_closed", error=f"{text} No price can come before this wait would end.", error_code="market_closed",
            remediation="Wait again after the market has opened.", **facts,
        )

    def _gave_up(self, problem: Exception, looked: datetime) -> Dict[str, Any]:
        last_error = None
        with suppress(Exception):
            last_error = self.gateway.last_error()
        since = format_datetime_utc(looked)
        return self._answer(
            "error", error=f"MetaTrader has failed to answer for {_GIVE_UP_SECONDS:.0f} s: {problem}",
            error_code="wait_event_read_failed", mt5_error=str(last_error) if last_error else None, last_look_utc=since,
            remediation=f"Nobody has watched since {since}. Look at positions and orders, then wait again.",
        )


def _utc(epoch: float) -> datetime:
    return datetime.fromtimestamp(epoch, tz=timezone.utc)


def _chart_basis(info: Any) -> str:
    """Return the price that the candles of a symbol are made of."""
    return "last" if symbol_candle_price_basis(info) == "last_trade" else "bid"


def _event_facts(event: Event) -> Dict[str, Any]:
    at = {} if event.at is None else {"event_time_utc": format_observation_utc(event.at)}
    return {**at, **{name: value for name, value in event.facts.items() if value is not None}}


def _describe_closures(closures: Mapping[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Name the closed markets, and the first time at which one of them opens again."""
    symbol, first = min(closures.items(), key=lambda item: item[1]["assumed_closure_end"])
    names = ", ".join(sorted(closures))
    return {
        "market_status": "closed",
        "market_status_reason": first["market_status_reason"],
        "assumed_closure_end": first["assumed_closure_end"],
        "closed_text": f"{names} {'is' if len(closures) == 1 else 'are'} closed until {first['assumed_closure_end']}.",
    }
