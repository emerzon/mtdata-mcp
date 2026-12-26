"""Idempotency keys of trade_place, trade_modify and trade_close: a repeated request must not trade twice."""

from __future__ import annotations

import copy
import json
import logging
import sqlite3
import time
from contextlib import suppress
from functools import lru_cache
from itertools import takewhile
from typing import Any, Callable, Dict, List, Optional

from mtdata.bootstrap.settings import trade_guardrails_config
from mtdata.core.trading.book import EndCall, find_open, in_words
from mtdata.core.trading.common import account_context_id
from mtdata.core.trading.gateway import trading_connection_error, watch_sent_requests
from mtdata.core.trading.idempotency import (
    TradeIdempotencyStoreProtocol,
    create_default_idempotency_store,
)
from mtdata.core.trading.use_cases.common import (
    _add_warning,
    _attach_trade_correlation,
    _has_submission_evidence,
    _log_trade_correlation,
)
from mtdata.core.trading.validation import snapshot_unavailable_error
from mtdata.shared.error_envelope import build_error_payload, normalize_error_payload
from mtdata.shared.execution_logging import infer_result_success
from mtdata.utils.mt5 import (
    Account,
    accept_account,
    account_change,
    broker_now_epoch,
    moved_during_call,
    on_one_account,
)
from mtdata.utils.quote import positive_quote_value
from mtdata.utils.time import format_epoch_utc

logger = logging.getLogger("mtdata.core.trading.use_cases")

WHERE_TO_LOOK = "Look at trade_get_open, trade_get_pending and trade_history before you send it again."
_STORE_ERRORS = (sqlite3.Error, OSError)
_NOUNS = {"trade_place": "order", "trade_modify": "change", "trade_close": "close"}
# What the answer to a repeated request takes over from the first one. States such as "protected" can have changed since,
# so they are only in original_outcome, which detail=full shows.
_LASTING_FIELDS = (
    "error_code", "ambiguous", "order_type", "side", "filled_volume", "price", "ticket", "order", "deal", "result",
    "closed_volume", "net_pnl", "closed_count", "cancelled_count", "new_price", "new_stop_loss", "new_take_profit",
)
# What an answer says about the call itself. The account follows after it, before what the request was about.
_ABOUT_THE_CALL = {
    "success", "error", "error_code", "request_id", "operation", "preview_ok", "dry_run", "would_send_order", "order_sent",
    "blockers", "message", "remediation",
}
# Nobody knows whether the first call still runs. After a minute, one look for its order is enough.
_STILL_YOUNG_SECONDS = 60.0


@lru_cache(maxsize=1)
def shared_store() -> TradeIdempotencyStoreProtocol:
    """The store that all programs share. It is made with the first request, not before: the Web API loads the tools
    first, and then the settings file, which can name another store."""
    return create_default_idempotency_store()


def run_once_per_key(
    request: Any,
    run: Callable[[], Dict[str, Any]],
    *,
    operation: str,
    store: Optional[TradeIdempotencyStoreProtocol] = None,
    gateway: Any = None,
    correlation_id: Optional[str] = None,
    mark: Optional[str] = None,
    find_order: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run a trade tool, but not again with a key that has already traded.

    The key is reserved before anything is sent. It keeps the answer if the broker accepted the request, or may have,
    and is free again after a clear refusal. Whatever goes wrong after the send, a retry is not sent.

    ``mark`` is what tells a new order from all others. If the first answer got lost, ``find_order`` looks for the order.

    All requests of a call go to one account, which the answer names.
    """
    key = _Key(request, operation, shared_store() if store is None else store, gateway, mark, find_order)
    with watch_sent_requests() as sent, on_one_account() as call:
        answer = key.reserve()
        if answer is not None:
            answer = {"success": False, **answer, "order_sent": False, "dry_run": False}
        else:
            try:
                answer = run()
            except Exception as exc:
                if any(sent):
                    logger.exception("event=trade_answer_lost operation=%s correlation_id=%s", operation, correlation_id)
                elif not (key.live and moved_during_call()):  # With MT5_LOGIN, another account cannot even be read.
                    key.settle({}, traded=False)
                    raise
                answer = {"error": str(exc)}
            except BaseException as exc:  # Ctrl-C, for example.
                if any(sent):
                    exc.add_note(f"An order may have been carried out. {WHERE_TO_LOOK}")
                else:
                    key.settle({}, traded=False)
                raise
            if any(sent) and answer.get("error") and not _has_submission_evidence(answer):
                answer = _unknown_outcome(answer, operation)
            if answer.get("ambiguous") and key.name and find_order is not None:
                answer["remediation"] = (
                    f"{answer.get('remediation') or WHERE_TO_LOOK} Or repeat the request with the same idempotency_key in a "
                    "moment: nothing is sent then, but mtdata looks for the order again."
                )
        if key.live and (moved := moved_during_call()):
            answer = _on_two_accounts(answer, str(moved), sent=any(sent))
    if answer.get("error"):
        answer = normalize_error_payload(
            answer, default_code=f"{operation}_error", request_id=correlation_id, operation=operation,
        )
    answer = _name_the_account(answer, call.account, live=key.live)
    answer = _attach_trade_correlation(key.annotate(answer), correlation_id=correlation_id)
    key.settle(answer, traded=any(sent) or _says_that_it_traded(answer))
    _log_trade_correlation(operation=operation, result=answer)
    return answer


class _Key:
    """The key of one live request, from before the send until its outcome is stored. Previews use none."""

    def __init__(
        self, request: Any, operation: str, store: TradeIdempotencyStoreProtocol, gateway: Any, mark: Optional[str] = None,
        find_order: Optional[Callable[..., Dict[str, Any]]] = None,
    ) -> None:
        self.name = str(getattr(request, "idempotency_key", None) or "").strip()
        self.live = not getattr(request, "dry_run", False)
        self.request, self.operation, self.store, self.gateway = request, operation, store, gateway
        self.mark, self.find_order = mark, find_order
        self.signature = _signature(request, operation) if self.name and self.live else None
        self.stored_name = self.name
        self.reserved = False

    def reserve(self) -> Optional[Dict[str, Any]]:
        """Reserve the key, or return the answer to a request that must not be sent."""
        if not self.name or not self.live:
            return None
        if self.gateway is not None:
            # A rehearsal on a demo account must not hide the order on the real one.
            problem = trading_connection_error(self.gateway)
            account = self.gateway.account_info() if problem is None else None
            account_id = account_context_id(getattr(account, "login", None), getattr(account, "server", None))
            if account_id is None:
                return problem or snapshot_unavailable_error(
                    self.gateway, snapshot="account", context="tell which account the idempotency_key belongs to",
                )
            self.stored_name = f"{account_id}:{self.name}"
        try:
            # Keys stored by earlier versions name no account. They count for every account until they expire.
            used = self.store.check(self.name) or self.store.reserve(
                self.stored_name, request_signature=self.signature, mark=self.mark,
            )
        except _STORE_ERRORS as exc:
            return {**_store_problem(exc), "store": str(getattr(self.store, "path", ""))}
        self.reserved = used is None
        return None if used is None else self._answer_from(used)

    def _answer_from(self, used: Dict[str, Any]) -> Dict[str, Any]:
        """The answer to a request whose key was used before. Nothing is sent for it."""
        first = used.get("original_outcome")
        first = first if isinstance(first, dict) else {"ambiguous": True}
        created = used.get("created_at")
        # The store has the time of the PC clock, which can be wrong. The answers have that of the broker, which is only known
        # to a second if no quote has just come. So this one repeats the time that the first answer has named, if it has.
        began = round(created + broker_now_epoch() - time.time(), 3) if created else None
        since = first.get("sent_at") or format_epoch_utc(began)
        story = f"The first request{f' ({since})' if since else ''}"
        if conflict := self._conflict(used, first, since, story):
            return conflict
        order: Dict[str, Any] = {}
        if used.get("in_progress") or _is_undecided(first):
            order = self._look_for_the_order(used.get("mark"), began or 0.0)
        if found := order.pop("outcome", None):
            with suppress(*_STORE_ERRORS):  # The next request with this key looks for the order again then.
                self._store(found, used.get("mark"), for_others=True)
            return self._answer_again(found, f"{story} got no clear answer, but it {_in_words(found)}", {})
        if used.get("in_progress"):
            return {
                "error": (
                    f"The first request with this idempotency_key{f' started at {since} and' if since else ''} has not ended: it "
                    f"is still running, or was interrupted. Nothing was sent now.{self._state(first, order)}"
                ),
                "error_code": "idempotency_request_in_progress",
                "remediation": f"Ask again in a moment. If this stays so: {_look_yourself(order)}", **order,
            }
        return self._answer_again(first, f"{story} {_in_words(first)}", order)

    def _conflict(
        self, used: Dict[str, Any], first: Dict[str, Any], since: Optional[str], story: str,
    ) -> Optional[Dict[str, Any]]:
        """The answer if the key was used for something else."""
        owner, changed = _differences(used.get("request_signature"), self.signature)
        if owner:
            number = f" (ticket {ticket})" if (ticket := _ticket(first)) else ""
            return {
                "error": f"This idempotency_key belongs to the {owner} request{f' of {since}' if since else ''}{number}. "
                "Nothing was sent.",
                "error_code": "idempotency_key_conflict",
                "remediation": f"Give this {_NOUNS.get(self.operation, 'request')} a key of its own.",
            }
        if not changed:
            return None
        what = ", ".join(f"{name} was {old} and is now {new}" for name, (old, new) in changed.items())
        return {
            "error": (
                f"This idempotency_key was already used for a different trade request: {what}. Nothing was sent. {story} "
                f"{_in_words(first)}"
            ),
            "error_code": "idempotency_key_conflict",
            "remediation": "Use a new idempotency_key only if you want this order in addition to the first one.",
        }

    def _answer_again(self, first: Dict[str, Any], story: str, order: Dict[str, Any]) -> Dict[str, Any]:
        """What the first request did, and what has become of it by now."""
        success = infer_result_success(first)
        answer = {
            "success": success, "duplicate": True, "sent_by_this_call": False,
            "message" if success else "error": f"Not sent again. {story}{self._state(first, order)}",
            **{name: first[name] for name in _LASTING_FIELDS if first.get(name) is not None}, **order,
        }
        if answer.get("ticket"):
            answer.pop("order", None)
        if _is_undecided(first):
            answer["remediation"] = _look_yourself(order)
        elif not success:
            left = {name: self._still_there(first.get(name), kind) for name, kind in (
                ("positions_left", "positions"), ("pending_orders_left", "orders"),
            )}
            answer.update({name: tickets for name, tickets in left.items() if tickets})
            answer["remediation"] = (
                "Close what is left by its ticket, or repeat the request with a new idempotency_key." if any(left.values())
                else f"{first.get('remediation') or ''} A new try needs a new idempotency_key.".strip()
            )
        # That a trade went out without guardrails is no news about this call, which sent nothing.
        if warnings := [row for row in first.get("warnings") or () if "guardrails_not_configured" not in str(row)]:
            answer["warnings"] = warnings
        if first.get("correlation_id"):
            answer["original_correlation_id"] = first["correlation_id"]
        if getattr(self.request, "detail", None) == "full":
            answer["original_outcome"] = copy.deepcopy(first)
        return answer

    def _look_for_the_order(self, mark: Optional[str], began: float) -> Dict[str, Any]:
        """The comment and magic number of the first order, and as ``outcome`` what became of it, if it can be found."""
        if self.find_order is None:
            return {}
        try:
            return self.find_order(mark=mark, since=began, once=broker_now_epoch() - began > _STILL_YOUNG_SECONDS)
        except Exception:  # The answer that nobody knows the outcome is still right.
            logger.exception("event=order_not_looked_up key=%s", self.name)
            return {}

    def _state(self, first: Dict[str, Any], order: Dict[str, Any]) -> str:
        """What has become of the ticket by now, in a sentence that follows another one. Empty if nobody knows.

        ``order`` is what tells the order from others if mtdata has looked for it, and did not find it.
        """
        unknown = " mtdata does not find its order." if order else ""
        ticket = _ticket(first) or getattr(self.request, "ticket", None)
        if self.gateway is None or not ticket:
            return unknown
        try:
            purpose = f"tell what has become of {ticket}"
            position = find_open(self.gateway, "positions", ticket, purpose=purpose, by_identifier=True)
            if position is not None:
                stop = positive_quote_value(position.sl)
                text = in_words(self.gateway, "positions", position)
                return f" P{text[1:]} is open now, {f'with the stop loss {stop}' if stop else 'without a stop loss'}."
            waiting = find_open(self.gateway, "orders", ticket, purpose=purpose)
            if waiting is not None:
                return f" P{in_words(self.gateway, 'orders', waiting)[1:]} is still waiting."
            from mtdata.core.trading.account import (
                lookup_trade_ticket_history,  # which needs the use cases
            )

            for kind in ("positions", "orders"):
                if past := lookup_trade_ticket_history(ticket, kind):
                    return f" {past[1]}"
        except EndCall:
            pass
        except Exception:  # Whatever fails here, the user has to know that nothing was sent again.
            logger.exception("event=ticket_not_looked_up ticket=%s", ticket)
        return unknown

    def _still_there(self, tickets: Any, kind: str) -> List[int]:
        """Those of the tickets that are open or waiting now. All of them if the terminal does not say."""
        if not tickets or self.gateway is None:
            return list(tickets or ())
        with suppress(EndCall):
            return [
                ticket for ticket in tickets
                if find_open(self.gateway, kind, ticket, purpose="tell what is still there") is not None
            ]
        return list(tickets)

    def annotate(self, answer: Dict[str, Any]) -> Dict[str, Any]:
        if not self.name:
            return answer
        notes = {
            "idempotency_key": self.name,
            "idempotency_scope": getattr(self.store, "scope", "unknown"),
            "idempotency_durable": bool(getattr(self.store, "durable", False)),
        }
        if answer.get("dry_run") or answer.get("no_action"):
            notes.update(idempotency_durable=False, idempotency_applies="live_only")
        return {**answer, **notes}

    def settle(self, answer: Dict[str, Any], *, traded: bool) -> None:
        """Store the answer if the broker did something, or may have. Otherwise free the key for the next attempt."""
        if not self.reserved:
            return
        self.reserved = False
        try:
            if traded:
                self._store(answer, self.mark)
            else:
                self.store.release(self.stored_name, request_signature=self.signature)
        except _STORE_ERRORS as exc:  # The key stays reserved, so a retry is refused.
            logger.exception("event=idempotency_store_failed key=%s", self.name)
            _add_warning(
                answer, "idempotency_key_not_stored",
                f"This answer could not be stored under the idempotency_key ({exc}). A retry with the key will be refused.",
            )

    def _store(self, answer: Dict[str, Any], mark: Optional[str], **options: Any) -> None:
        answer = copy.deepcopy(answer) | ({"mark": mark} if mark else {})
        self.store.record(self.stored_name, answer, request_signature=self.signature, **options)


def _on_two_accounts(answer: Dict[str, Any], moved: str, *, sent: bool) -> Dict[str, Any]:
    """The answer to a live call during which somebody has logged in to another account."""
    if not sent:
        return {
            **answer, "success": False, "error": f"{moved} Nothing was sent.", "error_code": "account_changed",
            "remediation": "If you did not expect that, stop and tell the user.", "order_sent": answer.get("order_sent", False),
        }
    return {
        **answer, "success": False, "error_code": "account_changed", "error": (
            f"{moved} That happened during this call. Its requests went to the first account, and what has become of them "
            f"there could not be checked to the end. {answer.get('error') or ''}"
        ).strip(), "remediation": "Look at your positions and orders on the first account before you send anything again.",
    }


def _name_the_account(answer: Dict[str, Any], account: Optional[Account], *, live: bool) -> Dict[str, Any]:
    """Say on which account this was. Once a preview has shown it to a client, live requests go out there, too."""
    if account is None:
        return answer
    head = dict(takewhile(lambda item: item[0] in _ABOUT_THE_CALL, answer.items()))
    answer = {**head, "account": str(account), **answer}
    if (change := account_change()) is not None and answer.get("error_code") != "account_changed":
        _add_warning(answer, "account_changed", str(change))
    if not live:
        accept_account(account)
    return answer


def _store_problem(exc: Exception) -> Dict[str, Any]:
    if getattr(exc, "sqlite_errorcode", 0) & 0xFF in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
        return {
            "error": "Another program is using the store of the idempotency keys. Nothing was sent.",
            "error_code": "idempotency_store_unavailable", "retryable": True,
            "remediation": "Try again in a moment. Do not remove the file: it keeps orders from being sent twice.",
        }
    return {
        "error": f"The store of the idempotency keys cannot be used ({exc}). Nothing was sent.",
        "error_code": "idempotency_store_unavailable",
        "remediation": "Repair or remove this file, or set MTDATA_TRADE_IDEMPOTENCY_DB to another one.",
    }


def _signature(request: Any, operation: str) -> str:
    """What makes a request the same as an earlier one. How much detail the answer has does not matter."""
    wanted = {"operation": operation, **request.model_dump(mode="json", exclude={"idempotency_key", "detail"})}
    if "order_type" in wanted and wanted.get("magic") is None:
        trade_guardrails_config.renew()  # The order gets the number that is in the settings file now.
        wanted["magic"] = trade_guardrails_config.order_magic
    return json.dumps(wanted, sort_keys=True, separators=(",", ":"))


def _differences(first: Optional[str], now: Optional[str]) -> tuple[Optional[str], Dict[str, tuple[Any, Any]]]:
    """The tool that the key belongs to, if it is another one, or else the values that have changed.

    Earlier versions did not store the tool. That is no difference.
    """
    before, after = (json.loads(text) if text else None for text in (first, now))
    if before is None or after is None:
        return None, {}
    if before.get("operation", after["operation"]) != after["operation"]:
        return before["operation"], {}
    names = sorted((before.keys() | after.keys()) - {"detail", "operation"})
    return None, {name: (before.get(name), after.get(name)) for name in names if before.get(name) != after.get(name)}


def _is_undecided(first: Dict[str, Any]) -> bool:
    """Whether the broker could still carry out the first request when its answer came."""
    return bool(first.get("ambiguous")) or first.get("execution_status") == "queued"


def _ticket(first: Dict[str, Any]) -> Any:
    return first.get("position_ticket") or first.get("ticket") or first.get("order")


def _in_words(first: Dict[str, Any]) -> str:
    """What became of the first request, to follow 'The first request'."""
    if first.get("ambiguous"):
        return "has no known outcome."
    number = f" (ticket {ticket})" if (ticket := _ticket(first)) else ""
    if lots := first.get("filled_volume") or first.get("closed_volume"):
        price = f" at {first['price']}" if first.get("price") else ""
        done = f"{'filled' if first.get('filled_volume') else 'closed'} {lots:g} lots{price}{number}."
        return done if infer_result_success(first) else f"{done} It ended with: {first.get('error')}"
    if infer_result_success(first):
        return f"was carried out{number}."
    return f"ended with: {first.get('error') or first.get('execution_status') or 'no success'}"


def _look_yourself(order: Dict[str, Any]) -> str:
    what = f" for an order with the comment '{order['comment']}' and the magic number {order['magic']}" if order else ""
    return (
        f"Look{what} in trade_get_open, trade_get_pending and trade_history. If the first request was not carried out, send it "
        "with a new idempotency_key."
    )


def _unknown_outcome(answer: Dict[str, Any], operation: str) -> Dict[str, Any]:
    """The answer if something failed in mtdata after the broker had accepted a request, or may have."""
    return {
        **answer,
        **build_error_payload(
            f"The request went to the broker, but its answer could not be processed ({answer['error']}). "
            "It may have been carried out.",
            code="order_send_ambiguous",
            operation=operation,
            remediation=WHERE_TO_LOOK,
        ),
        "success": False,
        "ambiguous": True,
        "order_sent": True,
        "execution_status": "unverified",
    }


def _says_that_it_traded(answer: Dict[str, Any]) -> bool:
    return not (answer.get("dry_run") or answer.get("no_action")) and bool(
        answer.get("ambiguous") or infer_result_success(answer)
    )
