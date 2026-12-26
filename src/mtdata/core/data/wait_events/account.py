"""What happens to the orders and positions of an account during a wait."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from types import SimpleNamespace
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

from mtdata.utils.coercion import round_significant
from mtdata.utils.mt5 import Account, AccountChange, MT5ConnectionError, known_account
from mtdata.utils.mt5_enums import (
    deal_entry_action,
    decode_mt5_enum_label,
    trade_direction,
)
from mtdata.utils.quote import positive_quote_value
from mtdata.utils.time import PC_CLOCK_WARNING_SECONDS

# Deals and finished orders reach the terminal later than the time that they carry, and the PC clock can be wrong. So a
# wait always reads this much around it, and what counts is a number that was not there before.
_BEFORE_START = timedelta(minutes=10)
_AFTER_NOW = timedelta(days=1)

_READS = {
    "order_created": {"past_orders", "orders"},
    "order_filled": {"deals", "past_orders", "orders"},
    "order_cancelled": {"past_orders"},
    "pending_near_fill": {"orders"},
    "position_opened": {"positions"},
    "position_closed": {"deals", "positions"},
    "position_reduced": {"deals", "positions"},
    "tp_hit": {"deals", "positions"},
    "sl_hit": {"deals", "positions"},
    "stop_threat": {"positions"},
}
# What is read, and the time that shows when it happened. The past comes first, so that the lists of what is open are at
# least as new as the deals.
_CLOCKS = {"deals": "time", "past_orders": "time_done", "orders": "time_setup", "positions": "time"}
_ORDER_EVENTS = {"order_created", "order_filled", "order_cancelled", "pending_near_fill"}
ACCOUNT_EVENT_TYPES = frozenset(_READS) - {"pending_near_fill", "stop_threat"}  # Those two also need a price.

_FINAL_STATES = {
    "ORDER_STATE_CANCELED": "cancelled", "ORDER_STATE_CANCELLED": "cancelled", "ORDER_STATE_EXPIRED": "expired",
    "ORDER_STATE_REJECTED": "rejected", "ORDER_STATE_FILLED": "filled",
    "ORDER_STATE_PARTIAL": "partly_filled",  # The rest found no price at once and was cancelled.
}
_REASONS = {"SL": "stop_loss", "TP": "take_profit", "SO": "stop_out"}
LEVEL_EVENTS_BY_REASON = {"stop_loss": "sl_hit", "take_profit": "tp_hit"}


class NoAnswer(RuntimeError):
    """MetaTrader has returned nothing at all. An empty list would be an answer."""


class OtherAccount(RuntimeError):
    """Somebody has logged in to another account. What the terminal lists now says nothing about the first one."""


@dataclass
class Event:
    """Something that has happened: what a watcher can ask for, and ``facts`` for the answer."""

    type: str
    symbol: str
    at: Optional[float]  # UTC seconds, None if nothing shows the time
    facts: Dict[str, Any]
    side: Optional[str] = None
    magic: Optional[int] = None
    order: Optional[int] = None
    positions: FrozenSet[int] = frozenset()  # Ticket and identifier. The identifier is the number of the opening order.

    def fits(self, spec: Any) -> bool:
        orders = {None, self.order} if self.type in _ORDER_EVENTS else {None, self.order, *self.positions}
        return (
            self.type == spec.type
            and str(spec.symbol or self.symbol).upper() == self.symbol.upper()
            and spec.side in (None, self.side)
            and spec.magic in (None, self.magic)
            and spec.order_ticket in orders
            and spec.position_ticket in {None, *self.positions}
        )


def tickets_of(spec: Any) -> Tuple[Optional[int], Optional[int]]:
    """Return the numbers of the order and of the position that a watcher names."""
    order, position = (getattr(spec, name, None) for name in ("order_ticket", "position_ticket"))
    return (order, position) if spec.type in _ORDER_EVENTS else (None, position or order)


def _moment(row: Any, name: str) -> Optional[float]:
    """Read a time of a row in seconds, with its milliseconds if it has them."""
    millis = positive_quote_value(getattr(row, f"{name}_msc", None))
    return millis / 1000 if millis else positive_quote_value(getattr(row, name, None))


def side_of(row: Any) -> Optional[str]:
    """Return buy or sell for an order, a deal or a position."""
    is_deal = hasattr(row, "entry")
    return (trade_direction(row.type, orders=not is_deal) or "").lower() or None


def _volume(value: float) -> float:
    """Volumes have at most eight decimals. Sums and differences can have more."""
    return round(float(value), 8)


def _until(read: Any, epoch: float) -> Any:
    """Leave out what has happened later."""
    return SimpleNamespace(**{
        kind: [row for row in rows if (_moment(row, _CLOCKS[kind]) or 0.0) <= epoch] for kind, rows in vars(read).items()
    })


def _average_price(deals: List[Any]) -> Optional[float]:
    volume = sum(deal.volume for deal in deals)
    return round_significant(sum(deal.price * deal.volume for deal in deals) / volume, 10) if volume else None


class AccountNews:
    """Follows orders and positions, and tells what has changed since the last look."""

    def __init__(self, gateway: Any, specs: List[Any], started: datetime, *, late: bool = False) -> None:
        """Note what there is at the start of the wait. If this answer comes ``late``, what has happened since then is new."""
        self._gateway = gateway
        self._started = started
        self._reads = {name for spec in specs for name in _READS.get(spec.type, ())}
        self._watched = {spec.order_ticket for spec in specs if getattr(spec, "order_ticket", None)}
        if any(ticket for spec in specs for ticket in tickets_of(spec)):
            self._reads = set(_CLOCKS)  # to learn whatever becomes of it
        self._numbers: Dict[str, set] = {"deals": set(), "past_orders": set()}
        self._orders: Dict[int, Any] = {}
        self._fills: Dict[int, List[Any]] = {}
        self._filled: Dict[int, float] = {}
        self._positions: Dict[tuple, Any] = {}
        self._largest: Dict[tuple, float] = {}
        self._opened_volume: Dict[tuple, float] = {}
        self._exits: Dict[tuple, List[Any]] = {}
        self._told: Dict[tuple, int] = {}
        self._closed: set = set()
        self._ends: Dict[int, Event] = {}
        self._unexplained: set = set()
        self._account: Optional[Account] = None

        self.read(started)
        first, self.open_orders, self.open_positions = self._answer, self._answer.orders, self._answer.positions
        gone = self._look_up(specs)
        if late:
            first, gone = (_until(read, started.timestamp()) for read in (first, gone))
        deals, past_orders = self._new(gone)
        self._orders = {row.ticket: row for row in (*first.past_orders, *past_orders, *first.orders)}
        for row in first.orders:
            self._filled[row.ticket] = _volume(row.volume_initial - row.volume_current)
        self._positions = {self._identity(row): row for row in first.positions}
        self._largest = {identity: row.volume for identity, row in self._positions.items()}
        self._filled_before = {deal.order for deal in (*first.deals, *deals)} & {
            ticket for ticket, row in self._orders.items() if self._final_state(row) == "filled"
        }
        self._new(first)
        self._past = self._events(deals, past_orders, first)
        # For a position that is still open, only the exits from now on count.
        self._exits = {identity: exits for identity, exits in self._exits.items() if identity not in self._positions}

    def _look_up(self, specs: List[Any]) -> Any:
        """Read the deals and orders behind the tickets that the watchers name, unless they are open. ``symbols`` gets every
        ticket that MetaTrader knows. They can be years old, because it needs no dates to find them.
        """
        orders = {row.ticket: row.symbol for row in self.open_orders}
        positions = {number: row.symbol for row in self.open_positions for number in (row.ticket, row.identifier)}
        self.symbols, gone = {**orders, **positions}, SimpleNamespace(deals=[], past_orders=[])
        for spec in specs:
            # An order that waits now can be a position later. If the position is open already, its order says since when.
            open_now = orders if spec.type == "position_opened" else {**orders, **positions}
            for ticket, there in zip(tickets_of(spec), (orders, open_now)):
                if ticket is None or ticket in there:
                    continue
                deals = self._ask("deals", ticket=ticket)
                for position in {ticket, *(deal.position_id for deal in deals)}:
                    deals += self._ask("deals", position=position)
                past_orders = self._ask("past_orders", ticket=ticket)
                self.symbols.update((ticket, row.symbol) for row in (*deals, *past_orders))
                gone.deals += deals
                gone.past_orders += past_orders
        return gone

    def existing(self) -> List[Event]:
        """Tell of what was there at the start, or had happened to the named tickets, as if it had just come."""
        waiting = filter(self._waits_for_a_price, self.open_orders)
        return [
            *(self._order_event("order_created", row, _moment(row, "time_setup")) for row in waiting),
            *(self._opened(row) for row in self.open_positions), *self._past,
        ]

    def ended(self, spec: Any) -> Optional[Event]:
        """Return the end of the order or position that a watcher names, if what it waits for cannot happen any more."""
        order, position = tickets_of(spec)
        is_open = any(position in (row.ticket, row.identifier) for row in self.open_positions)
        if position in self._ends and not is_open:
            return self._ends[position]
        row = self._orders.get(order or position)
        state = None if row is None else self._final_state(row)
        if state is None:
            return None
        if state == "filled" and (
            spec.type == "order_filled" and order not in self._filled_before
            or order is None and not (spec.type == "position_opened" and is_open)
        ):
            return None  # Its deal or its position is still on its way, or the position goes on.
        return self._order_event("order_ended", row, _moment(row, "time_done"), state=state)

    def news(self) -> List[Event]:
        """Compare what was read with the last look."""
        read = self._answer
        self.open_orders, self.open_positions = read.orders, read.positions
        deals, past_orders = self._new(read)
        return self._events(deals, past_orders, read)

    def read(self, now: datetime) -> None:
        """Ask MetaTrader. Nothing is compared yet, so no event gets lost if this or a later read fails."""
        past = (self._started - _BEFORE_START, now + _AFTER_NOW)
        windows = {"deals": past, "past_orders": past, "orders": (), "positions": ()}
        self._answer = SimpleNamespace(**{
            kind: self._ask(kind, *windows[kind]) if kind in self._reads else [] for kind in _CLOCKS
        })
        if self._reads:
            self._check_account()

    def _check_account(self) -> None:
        """Make sure that all of this was read from the account on which the wait began."""
        account, first = known_account(self._gateway.account_info()), self._account
        if first is None:
            self._account = account
        elif account is None:
            raise NoAnswer("MetaTrader shows no account at the moment.")
        elif not account.is_same(first):
            raise OtherAccount(str(AccountChange(first, account)))

    def _ask(self, kind: str, *window: datetime, **number: int) -> List[Any]:
        names = {"deals": "history_deals_get", "past_orders": "history_orders_get"}
        try:
            rows = getattr(self._gateway, names.get(kind, f"{kind}_get"))(*window, **number)
        except MT5ConnectionError as exc:  # The settings name another account than the one that is logged in now.
            raise OtherAccount(str(exc)) from None
        if rows is None:
            raise NoAnswer(f"MetaTrader did not return the {kind.replace('_', ' ')}.")
        return list(rows)

    def _new(self, read: Any) -> tuple[List[Any], List[Any]]:
        """Keep the deals and finished orders with a number that is new. An order can come again with another state."""
        fresh = []
        for name in ("deals", "past_orders"):
            known = self._numbers[name]
            rows = {
                number: row for row in getattr(read, name)
                if (number := (row.ticket, getattr(row, "state", None))) not in known
            }
            known.update(rows)
            fresh.append(sorted(rows.values(), key=lambda row: _moment(row, _CLOCKS[name]) or 0.0))
        return fresh[0], fresh[1]

    def _events(self, deals: List[Any], past_orders: List[Any], read: Any) -> List[Event]:
        trades = [deal for deal in deals if trade_direction(deal.type)]  # Others move money, not volume.
        return [*self._order_events(trades, past_orders, read.orders), *self._position_events(trades, read.positions)]

    # --- orders

    def _type_name(self, row: Any) -> str:
        name = decode_mt5_enum_label(self._gateway, row.type, prefix="ORDER_TYPE_") or str(row.type)
        return name.upper().replace(" ", "_")

    def _order_event(self, kind: str, row: Any, at: Optional[float], **facts: Any) -> Event:
        side = side_of(row)
        return Event(
            kind, row.symbol, at, side=side, magic=row.magic, order=row.ticket, facts={
                "order_ticket": row.ticket, "order_type": self._type_name(row), "side": side,
                "volume": row.volume_initial, "filled_volume": _volume(row.volume_initial - row.volume_current) or None,
                "price": row.price_open, **facts,
            },
        )

    def _order_events(self, deals: List[Any], past_orders: List[Any], orders: List[Any]) -> List[Event]:
        # An old order can also end between the first two reads. Only its age shows that it is not a new one.
        oldest = self._started.timestamp() - PC_CLOCK_WARNING_SECONDS
        created = [
            row for row in (*orders, *(row for row in past_orders if (_moment(row, "time_setup") or 0.0) >= oldest))
            if row.ticket not in self._orders and self._waits_for_a_price(row)
        ]
        self._orders.update((row.ticket, row) for row in (*past_orders, *orders))
        events = [self._order_event("order_created", row, _moment(row, "time_setup")) for row in created]
        events += self._fill_events(deals, orders)
        for row in past_orders:
            state = self._final_state(row)
            if state not in (None, "filled"):
                events.append(self._order_event("order_cancelled", row, _moment(row, "time_done"), state=state))
        return events

    def _final_state(self, row: Any) -> Optional[str]:
        """Name the state in which an order has ended. MetaTrader writes CANCELED, others CANCELLED."""
        if not _moment(row, "time_done"):
            return None  # An open order can be partly filled, too.
        for name, state in _FINAL_STATES.items():
            if row.state in (name, getattr(self._gateway, name, name)):
                return state
        return None

    def _waits_for_a_price(self, order: Any) -> bool:
        """Tell pending orders from market orders. A stop loss closes a position with one of those."""
        return self._type_name(order).endswith(("_LIMIT", "_STOP"))

    def _fill_events(self, deals: List[Any], orders: List[Any]) -> List[Event]:
        """Tell which orders are filled completely. A pending order can also close or turn a position."""
        for deal in deals:
            order = self._orders.get(deal.order)
            is_awaited = deal.order in self._watched or order and self._waits_for_a_price(order)
            if is_awaited or deal_entry_action(deal.entry) == "open":
                self._fills.setdefault(deal.order, []).append(deal)
                self._filled[deal.order] = _volume(self._filled.get(deal.order, 0.0) + deal.volume)
        events, still_open = [], {row.ticket for row in orders}
        for ticket, fills in list(self._fills.items()):
            order = self._orders.get(ticket)
            if order is not None and (ticket in still_open or self._filled[ticket] < order.volume_initial):
                continue  # The rest is still to come.
            del self._fills[ticket]
            last = fills[-1]
            events.append(Event(
                "order_filled", last.symbol, _moment(last, "time"), side=side_of(last), magic=last.magic, order=ticket,
                positions=frozenset({last.position_id}), facts={
                    "order_ticket": ticket, "deal_ticket": last.ticket, "position_ticket": last.position_id,
                    "side": side_of(last), "volume": self._filled[ticket] if order is None else order.volume_initial,
                    "price": _average_price(fills),
                },
            ))
        return events

    # --- positions

    @staticmethod
    def _identity(row: Any) -> tuple:
        """A position keeps its identifier for life, while its ticket can change when the broker charges the swap.

        On a netting account a larger opposite order turns the position. The old side is gone then, so it is another one.
        """
        return row.identifier, side_of(row)

    def _opened(self, row: Any) -> Event:
        side = side_of(row)
        return Event(
            "position_opened", row.symbol, _moment(row, "time"), side=side, magic=row.magic,
            positions=frozenset({row.ticket, row.identifier}), facts={
                "position_ticket": row.ticket, "side": side, "volume": row.volume, "price": row.price_open,
                "sl": row.sl or None, "tp": row.tp or None,
            },
        )

    def _position_events(self, deals: List[Any], positions: List[Any]) -> List[Event]:
        found = {self._identity(row): row for row in positions}
        events = []
        for deal in deals:
            action = deal_entry_action(deal.entry)
            if action == "open":
                identity = (deal.position_id, side_of(deal))
                self._opened_volume[identity] = self._opened_volume.get(identity, 0.0) + deal.volume
            elif action:
                # A sell closes a buy position.
                identity = (deal.position_id, {"buy": "sell", "sell": "buy"}[side_of(deal)])
                self._exits.setdefault(identity, []).append(deal)
                kind = LEVEL_EVENTS_BY_REASON.get(self._reason(deal))
                if kind:
                    events.append(self._exit(kind, identity, [deal], deal.volume, left=self._left(identity, found)))
        for identity, row in found.items():
            if identity not in self._positions:
                events.append(self._opened(row))
                self._positions[identity] = row
                self._closed.discard(identity)
        for identity in {**self._positions, **self._exits}:
            events += self._closing(identity, found.get(identity))
        return events

    def _left(self, identity: tuple, found: Dict[tuple, Any]) -> float:
        """Return what is left of a position. Its deals can come before the terminal takes them from the position."""
        row, before = found.get(identity), self._positions.get(identity)
        volume = row.volume if row is not None else 0.0
        if before is None:
            return volume
        new = self._exits[identity][self._told.get(identity, 0):]
        return _volume(max(0.0, min(volume, before.volume - sum(deal.volume for deal in new))))

    def _closing(self, identity: tuple, row: Any) -> List[Event]:
        """Compare a position with the last look: is a part of it gone, or all of it?"""
        before, exits = self._positions.get(identity), self._exits.get(identity, [])
        if before is None:
            closed = _volume(sum(deal.volume for deal in exits))
            if identity in self._closed or closed < _volume(self._opened_volume.get(identity, 0.0)):
                return []  # It is known already, or the list of positions does not show yet what is left.
            self._closed.add(identity)  # It was opened and closed between two looks.
            return [self._exit("position_closed", identity, exits, closed)]
        volume = row.volume if row is not None else 0.0
        self._largest[identity] = max(volume, before.volume, self._largest.get(identity, 0.0))
        if volume >= before.volume:
            self._positions[identity] = row
            self._unexplained.discard(identity)
            return []
        new = exits[self._told.get(identity, 0):]
        if not new and identity not in self._unexplained:
            # The deal is still on its way, or this answer of the terminal was incomplete. The next look will show it.
            self._unexplained.add(identity)
            return []
        self._unexplained.discard(identity)
        if row is not None:
            event = self._exit("position_reduced", identity, new, _volume(before.volume - volume), left=volume)
            self._positions[identity], self._told[identity] = row, len(exits)
            return [event]
        event = self._exit("position_closed", identity, exits, self._largest.pop(identity))
        self._closed.add(identity)
        for notes in (self._positions, self._exits, self._told):
            notes.pop(identity, None)
        return [event]

    def _exit(
        self, kind: str, identity: tuple, deals: List[Any], closed: float, *, left: Optional[float] = None,
    ) -> Event:
        identifier, side = identity
        position = self._positions.get(identity)
        row, ticket = (deals[-1], identifier) if position is None else (position, position.ticket)
        facts = {"position_ticket": ticket, "position_side": side, "closed_volume": closed, "remaining_volume": left}
        at = None
        if deals:
            at = _moment(deals[-1], "time")
            facts |= {
                "price": _average_price(deals), "profit": round(sum(deal.profit for deal in deals), 2),
                "reason": self._reason(deals[-1]), "deal_ticket": deals[-1].ticket,
            }
        event = Event(
            kind, row.symbol, at, side=side, magic=row.magic, order=deals[-1].order if deals else None,
            positions=frozenset({ticket, identifier}), facts=facts,
        )
        if kind == "position_closed":
            self._ends.update(dict.fromkeys({*event.positions, *(deal.order for deal in deals)}, event))
        return event

    def _reason(self, deal: Any) -> Optional[str]:
        """Say who or what made a deal: stop_loss, take_profit, stop_out, client, expert and so on."""
        name = decode_mt5_enum_label(self._gateway, deal.reason, prefix="DEAL_REASON_")
        return _REASONS.get(name, name.lower()) if name else None
