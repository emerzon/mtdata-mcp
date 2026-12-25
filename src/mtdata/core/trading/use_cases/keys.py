"""Idempotency keys of trade_place, trade_modify and trade_close: a repeated request must not trade twice."""

from __future__ import annotations

import copy
import json
import logging
import sqlite3
from functools import lru_cache
from typing import Any, Callable, Dict, Optional

from mtdata.bootstrap.settings import trade_guardrails_config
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
from mtdata.utils.time import format_epoch_utc

logger = logging.getLogger("mtdata.core.trading.use_cases")

WHERE_TO_LOOK = "Look at trade_get_open, trade_get_pending and trade_history before you send it again."
_STORE_ERRORS = (sqlite3.Error, OSError)
# What a repeated request says first about the answer to the first one. The whole answer is in original_outcome.
_DECISIVE_FIELDS = (
    "error", "error_code", "ambiguous", "retcode_name", "execution_status", "order_status", "result", "requested_volume",
    "filled_volume", "unfilled_volume", "price", "ticket", "position_ticket", "order", "deal", "protection_status",
    "closed_volume", "position_volume_left", "net_pnl", "closed_count", "cancelled_count", "positions_left",
    "pending_orders_left", "new_price", "new_stop_loss", "new_take_profit", "order_sent",
)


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
) -> Dict[str, Any]:
    """Run a trade tool, but not again with a key that has already traded.

    The key is reserved before anything is sent. It keeps the answer if the broker accepted the request, or may have,
    and is free again after a clear refusal. Whatever goes wrong after the send, a retry is not sent.
    """
    key = _Key(request, shared_store() if store is None else store, gateway)
    with watch_sent_requests() as sent:
        answer = key.reserve()
        if answer is None:
            try:
                answer = run()
            except Exception as exc:
                if not any(sent):
                    key.settle({}, traded=False)
                    raise
                logger.exception("event=trade_answer_lost operation=%s correlation_id=%s", operation, correlation_id)
                answer = {"error": str(exc)}
            except BaseException as exc:  # Ctrl-C, for example.
                if any(sent):
                    exc.add_note(f"An order may have been carried out. {WHERE_TO_LOOK}")
                else:
                    key.settle({}, traded=False)
                raise
            if any(sent) and answer.get("error") and not _has_submission_evidence(answer):
                answer = _unknown_outcome(answer, operation)
    if answer.get("error"):
        answer = normalize_error_payload(
            answer, default_code=f"{operation}_error", request_id=correlation_id, operation=operation,
        )
    answer = _attach_trade_correlation(key.annotate(answer), correlation_id=correlation_id)
    key.settle(answer, traded=any(sent) or _says_that_it_traded(answer))
    _log_trade_correlation(operation=operation, result=answer)
    return answer


class _Key:
    """The key of one live request, from before the send until its outcome is stored. Previews use none."""

    def __init__(self, request: Any, store: TradeIdempotencyStoreProtocol, gateway: Any) -> None:
        self.name = str(getattr(request, "idempotency_key", None) or "").strip()
        self.live = not getattr(request, "dry_run", False)
        self.store, self.gateway = store, gateway
        self.signature = _signature(request) if self.name and self.live else None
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
            used = self.store.check(self.name) or self.store.reserve(self.stored_name, request_signature=self.signature)
        except _STORE_ERRORS as exc:
            return {
                "success": False,
                "error": f"The store of the idempotency keys cannot be used ({exc}). Nothing was sent.",
                "error_code": "idempotency_store_unavailable",
                "store": str(getattr(self.store, "path", "")),
                "remediation": "Repair or remove this file, or set MTDATA_TRADE_IDEMPOTENCY_DB to another one.",
            }
        self.reserved = used is None
        return None if used is None else self._answer_from(used)

    def _answer_from(self, used: Dict[str, Any]) -> Dict[str, Any]:
        first = used.get("original_outcome")
        first = first if isinstance(first, dict) else {"ambiguous": True}
        since = format_epoch_utc(used.get("created_at")) if used.get("created_at") else None
        story = f"The first request{f' ({since})' if since else ''} {_in_words(first)}"
        changed = _changes(used.get("request_signature"), self.signature)
        if changed:
            what = ", ".join(f"{name} was {old} and is now {new}" for name, (old, new) in changed.items())
            return {
                "success": False,
                "error": (
                    f"This idempotency_key was already used for a different trade request: {what}. Nothing was sent. {story}"
                ),
                "error_code": "idempotency_key_conflict",
                "remediation": "Use a new idempotency_key only if you want this order in addition to the first one.",
            }
        if used.get("in_progress"):
            return {
                "success": False,
                "error": (
                    "A request with this idempotency_key is still running, or was interrupted after it may have reached "
                    f"the broker. Nothing was sent now. {WHERE_TO_LOOK}"
                ),
                "error_code": "idempotency_request_in_progress",
                "remediation": "Use a new idempotency_key only if the first request was not carried out.",
            }
        again = {name: first[name] for name in _DECISIVE_FIELDS if first.get(name) is not None}
        # That a trade went out without guardrails is no news about this call, which sent nothing.
        if warnings := [row for row in first.get("warnings") or () if "guardrails_not_configured" not in str(row)]:
            again["warnings"] = warnings
        return {
            "success": infer_result_success(first),
            "duplicate": True,
            "sent_by_this_call": False,
            "message": f"Not sent again. {story}",
            **again,
            "original_outcome": copy.deepcopy(first),
        }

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
                self.store.record(self.stored_name, copy.deepcopy(answer), request_signature=self.signature)
            else:
                self.store.release(self.stored_name, request_signature=self.signature)
        except _STORE_ERRORS as exc:  # The key stays reserved, so a retry is refused.
            logger.exception("event=idempotency_store_failed key=%s", self.name)
            _add_warning(
                answer, "idempotency_key_not_stored",
                f"This answer could not be stored under the idempotency_key ({exc}). A retry with the key will be refused.",
            )


def _signature(request: Any) -> str:
    """What makes a request the same as an earlier one. How much detail the answer has does not matter."""
    wanted = request.model_dump(mode="json", exclude={"idempotency_key", "detail"})
    if "order_type" in wanted and wanted.get("magic") is None:
        wanted["magic"] = trade_guardrails_config.order_magic
    return json.dumps(wanted, sort_keys=True, separators=(",", ":"))


def _changes(first: Optional[str], now: Optional[str]) -> Dict[str, tuple[Any, Any]]:
    before, after = (json.loads(text) if text else None for text in (first, now))
    if before is None or after is None:
        return {}
    names = sorted((before.keys() | after.keys()) - {"detail"})
    return {name: (before.get(name), after.get(name)) for name in names if before.get(name) != after.get(name)}


def _in_words(first: Dict[str, Any]) -> str:
    """What became of the first request, to follow 'The first request'."""
    if first.get("ambiguous"):
        return f"has no known outcome. {WHERE_TO_LOOK}"
    ticket = first.get("position_ticket") or first.get("ticket") or first.get("order")
    number = f" (ticket {ticket})" if ticket else ""
    if lots := first.get("filled_volume") or first.get("closed_volume"):
        price = f" at {first['price']}" if first.get("price") else ""
        return f"{'filled' if first.get('filled_volume') else 'closed'} {lots:g} lots{price}{number}."
    if infer_result_success(first):
        return f"was carried out{number}."
    return f"ended with: {first.get('error') or first.get('execution_status') or 'no success'}"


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
