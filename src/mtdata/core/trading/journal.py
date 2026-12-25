"""trade_journal_analyze: what closed positions brought, and whether luck alone explains it."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from ...utils.coercion import coerce_finite_float, round_finite
from ...utils.journal_costs import DEAL_MONEY_FIELDS, EntryCostPool, deal_net_pnl
from ...utils.journal_stats import (
    chance_of_a_lucky_group,
    describe_results,
    judge_results,
)
from ...utils.mt5 import account_currency_from_gateway
from ...utils.mt5_enums import trade_direction
from . import validation
from .book import EndCall
from .requests import TradeHistoryRequest, TradeJournalAnalyzeRequest
from .use_cases.history import PastTrades, plain_records, read_past_trades

# With one or two closed positions a day, 7 days hold 7 to 14 of them, and 30 days the 30 that min_sample asks for.
_DEFAULT_DAYS = 30
_FILTERS = ("symbol", "magic", "position_ticket", "deal_ticket")
_EXITS = ("close", "close_by", "reverse")
_RANKED = 5
_BASIS = "Win rate, averages and expectancy count positions from opening to closing. Sums cover the closing deals of the period."
_UNITS = {
    "volume": "broker_lot",
    "win_rate": "fraction",
    "win_rate_pct": "percent of closed positions",
    **dict.fromkeys(("expectancy", "avg_win", "avg_loss", "best_trade", "worst_trade"), "account currency per closed position"),
    **dict.fromkeys(
        (
            "net_pnl", "other_charges", "net_pnl_after_charges", "gross_profit", "gross_loss", "profit", "commission",
            "swap", "fee", "entry_costs", "exit_net_pnl",
        ),
        "account currency",
    ),
}


@dataclass
class _Trade:
    """A position from its opening until nothing is left of it. A reversal ends one trade and starts another."""

    exits: List[Dict[str, Any]]  # its closing deals in the period, the oldest first
    parts: List[Dict[str, Any]]  # the same, and those before the period
    net: float  # of all parts
    ended: Optional[bool]  # False if a part is still open, None if it counts in another group


def analyze_journal(request: TradeJournalAnalyzeRequest, *, gateway: Any) -> Dict[str, Any]:
    wanted = {name: getattr(request, name) for name in ("start", "end", "minutes_back", *_FILTERS)}
    try:
        past = read_past_trades(TradeHistoryRequest(**wanted), gateway=gateway, default_days=_DEFAULT_DAYS)
    except EndCall as end:
        return end.answer
    digits = past.digits
    rows = _deals(past)
    still_open = _follow_positions(rows, digits)
    closings, warnings = _closings(rows, request, digits)
    exits = [row for row in closings if row["counts"]]
    positions: Dict[Any, List[Dict[str, Any]]] = {}
    for row in exits if request.deal_ticket else closings:
        positions.setdefault(row["_trade"], []).append(row)
    trades = [
        _Trade(counted, parts, _sum((row["net_pnl"] for row in parts), digits), key not in still_open)
        for key, parts in positions.items() if (counted := [row for row in parts if row["counts"]])
    ]
    ended = [trade for trade in trades if trade.ended]
    answer: Dict[str, Any] = {"success": True, **past.period.describe()}
    side = validation._trade_side_filter_metadata(request.side, history_kind="deals")
    if side is not None:
        answer["side_filter"] = side
    if past.symbol:
        answer["symbol"] = past.symbol
        if past.symbol.casefold() != request.symbol.casefold():
            answer["symbol_input"] = request.symbol
    if request.magic is not None:
        answer["magic"] = request.magic
    if request.check_only:
        return {
            **answer, "check_only": True, "closed_positions": len(ended), "closed_deals": len(exits),
            "min_sample": request.min_sample, "enough_positions": len(ended) >= request.min_sample,
        }
    if not exits:
        answer["message"] = "No position was closed in this period, not even a part of one."
    currency = account_currency_from_gateway(gateway)
    summary = _metrics(trades, digits)
    if past.charges and any(getattr(request, name) is not None for name in ("side", *_FILTERS)):
        listed = ", ".join(f"{kind} {amount:.{digits}f}" for kind, amount in past.charges.items())
        warnings.append(
            f"In this period, the broker also booked for the whole account: {listed}. Nothing says to which trades "
            "these amounts belong, so they are not in this answer."
        )
    elif past.charges:
        summary["other_charges"] = past.charges
        summary["net_pnl_after_charges"] = _sum([summary["net_pnl"], *past.charges.values()], digits)
    answer.update(
        currency=currency,
        summary=summary,
        assessment=judge_results([trade.net for trade in ended], recommended=request.min_sample),
        basis=_BASIS,
        units=dict(_UNITS),
    )
    if exits:
        answer["entry_cost_coverage"] = coverage = _cost_coverage(exits, digits)
        if missing := coverage["exit_deals_without_entry_cost_coverage"]:
            warnings.append(
                f"The costs of opening are not known for {missing} of {len(exits)} closing deals. "
                "Their net_pnl holds only the costs of closing."
            )
    answer.update(_breakdowns(trades, request, digits))
    if warnings:
        answer["warnings"] = warnings
    if request.detail == "full":
        answer.update(_lists(exits, ended, request.limit))
    return answer


def _sum(amounts: Iterable[float], digits: int) -> float:
    return round(math.fsum(amounts), digits)


# --- the deals


def _deals(past: PastTrades) -> List[Dict[str, Any]]:
    """The deals of the period, and those of the same positions before it, in the order in which they happened."""
    if past.message:
        return []
    import pandas as pd

    rows = pd.concat([past.rows, past.others]).sort_values(["__milliseconds", "__ticket"], kind="stable")
    records = plain_records(rows)
    for row in records:
        row["_action"] = validation._trade_history_action(row, history_kind="deals")
        row["_position"] = validation._safe_int_ticket(row.get("position_id"))
    return records


def _follow_positions(rows: List[Dict[str, Any]], digits: int) -> Set[Tuple[int, int]]:
    """Tell for each closing deal to which trade it belongs, and what the opening of that part had cost.

    Returns the trades of which a part is still open at the end.
    """
    pools: Dict[int, EntryCostPool] = {}
    reversals: Dict[int, int] = {}
    for index, row in enumerate(rows):
        position, action = row["_position"], row["_action"]
        if position is None:
            row["_trade"] = ("deal", index)
        if position is None or row.get("timestamp_anomaly") is True or action not in ("open", *_EXITS):
            continue
        pool = pools.setdefault(position, EntryCostPool(digits))
        row["_trade"] = position, reversals.setdefault(position, 0)
        invalid = row.get("invalid_money_fields") or ()
        if action == "open":
            if {"commission", "fee"}.intersection(invalid):
                pool.complete = False
            else:
                pool.add(row.get("volume"), row.get("commission"), row.get("fee"))
            continue
        size = coerce_finite_float(row.get("volume"))
        if action == "reverse" and pool.complete and size is not None and 0 < float(pool.volume) < size and not invalid:
            # Only a part of this deal closes the old position. The rest of it, and of its costs, opens the new one.
            closed = float(pool.volume)
            row["_entry_costs"] = pool.take(closed)
            pool.add(size, row.get("commission"), row.get("fee"))
            own = pool.take(closed)
            if own is not None:
                row.update(volume=closed, commission=own[0], fee=own[1])
        else:
            row["_entry_costs"] = pool.take(size)
        reversals[position] += action == "reverse"
    return {
        (position, reversals[position]) for position, pool in pools.items() if pool.complete and float(pool.volume) > 1e-8
    }


def _closings(
    rows: List[Dict[str, Any]], request: TradeJournalAnalyzeRequest, digits: int,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """All closing deals with their results, and what had to be left out. ``counts`` marks those that were asked for."""
    closings, future, unknown = [], 0, 0
    for row in rows:
        if row["_action"] not in _EXITS or not row.get("symbol"):
            continue
        direction = trade_direction(row.get("type"))
        row["side"] = {"BUY": "short", "SELL": "long"}.get(direction, "unknown")  # A sale closes a long position.
        row["counts"] = row["matches"] and request.side in (None, direction, row["side"].upper())
        if row.get("timestamp_anomaly") is True:
            future += row["counts"]
            continue
        net = deal_net_pnl(row, require_profit=True)
        if net is None:
            unknown += row["counts"]
            continue
        costs = row.get("_entry_costs")
        row["exit_net_pnl"] = round(net, digits)
        row["entry_costs"] = _sum(costs, digits) if costs is not None else None
        row["net_pnl"] = _sum([row["exit_net_pnl"], row["entry_costs"] or 0.0], digits)
        for name in DEAL_MONEY_FIELDS:
            row[name] = round_finite(row.get(name), digits, on_invalid="none")
        row["exit_trigger"] = row.get("exit_trigger") or "Unspecified"
        closings.append(row)
    warnings = []
    if stop_outs := sum(row["counts"] and row["exit_trigger"] == "SO" for row in closings):
        warnings.append(f"{stop_outs} closing deal(s) were stop-outs: the broker closed positions because margin ran out.")
    if future:
        warnings.append(f"{future} closing deal(s) with a time in the future are left out.")
    if unknown:
        warnings.append(f"{unknown} closing deal(s) are left out, because MetaTrader gives no valid profit or costs for them.")
    return closings, warnings


def _cost_coverage(exits: List[Dict[str, Any]], digits: int) -> Dict[str, Any]:
    costs = [row["_entry_costs"] for row in exits if row.get("_entry_costs") is not None]
    return {
        "status": "complete" if len(costs) == len(exits) else "partial" if costs else "unavailable",
        "exit_deals": len(exits),
        "exit_deals_without_entry_cost_coverage": len(exits) - len(costs),
        "entry_costs_included": _sum((value for pair in costs for value in pair), digits),
    }


# --- the answer


def _metrics(trades: List[_Trade], digits: int) -> Dict[str, Any]:
    """Counts and averages of positions, and the sums of their closing deals."""
    deals = [row["net_pnl"] for trade in trades for row in trade.exits]
    ended = [trade.net for trade in trades if trade.ended]
    found = describe_results(ended)
    profit, loss = _sum((net for net in deals if net > 0), digits), _sum((-net for net in deals if net < 0), digits)
    win_rate, win_range, average_range = found["win_rate"], found["win_rate_range"], found["expectancy_range"]
    out: Dict[str, Any] = {"closed_positions": len(ended), "closed_deals": len(deals)}
    if still_open := sum(trade.ended is False for trade in trades):
        out["partly_closed_positions"] = still_open
    out.update(
        wins=found["wins"], losses=found["losses"], flats=found["flats"], consecutive_losses=_losses_in_a_row(trades),
        win_rate=round(win_rate, 4) if ended else None,
        win_rate_pct=round(win_rate * 100.0, 2) if ended else None,
        win_rate_pct_range=[round(share * 100.0, 1) for share in win_range] if ended else None,
        net_pnl=_sum(deals, digits), gross_profit=profit, gross_loss=loss,
        profit_factor=round(profit / loss, 4) if loss else None,
        expectancy=round_finite(found["expectancy"], digits + 2, on_invalid="none"),
        expectancy_range=[round(value, digits) for value in average_range] if average_range else None,
        avg_win=round_finite(found["avg_win"], digits, on_invalid="none"),
        avg_loss=round_finite(found["avg_loss"], digits, on_invalid="none"),
        best_trade=found["best"], worst_trade=found["worst"],
    )
    return out


def _losses_in_a_row(trades: List[_Trade]) -> int:
    """How many of the positions that were closed last lost money, without another one between them."""
    latest_first = sorted(
        (trade for trade in trades if trade.ended), reverse=True,
        key=lambda trade: (trade.exits[-1]["__milliseconds"], trade.exits[-1]["__ticket"]),
    )
    return next((count for count, trade in enumerate(latest_first) if trade.net >= 0), len(latest_first))


def _breakdowns(trades: List[_Trade], request: TradeJournalAnalyzeRequest, digits: int) -> Dict[str, Any]:
    names = {"standard": ("symbol",), "summary": ("symbol", "side"), "full": ("symbol", "side", "exit_trigger")}
    tables, most = {}, 0
    for name in names.get(request.detail, ()):
        groups: Dict[str, List[_Trade]] = {}
        for trade in trades:  # Parts can be closed for different reasons. The position counts for the last one.
            deals: Dict[str, List[Dict[str, Any]]] = {}
            for row in trade.exits:
                deals.setdefault(row[name], []).append(row)
            for label, exits in deals.items():
                last = exits[-1] is trade.exits[-1]
                groups.setdefault(label, []).append(replace(trade, exits=exits, ended=trade.ended if last else None))
        rows = [{name: label, **_metrics(group, digits)} for label, group in groups.items()]
        rows.sort(key=lambda row: (-abs(row["net_pnl"]), -row["closed_deals"], str(row[name])))
        shown, rest = rows[:request.breakdown_limit], rows[request.breakdown_limit:]
        if request.detail != "full":
            fields = (name, "closed_positions", "closed_deals", "win_rate_pct", "net_pnl", "expectancy")
            shown = [{key: row[key] for key in fields} for row in shown]
        if rest:
            shown.append({
                name: "other", "groups": len(rest), "closed_positions": sum(row["closed_positions"] for row in rest),
                "closed_deals": sum(row["closed_deals"] for row in rest),
                "net_pnl": _sum((row["net_pnl"] for row in rest), digits),
            })
        tables[f"by_{name}"] = shown
        most = max(most, len(rows))
    if not tables:
        return {}
    out: Dict[str, Any] = {"breakdowns": tables}
    if most > 1:
        out["breakdowns_note"] = (
            f"Among {most} groups, at least one looks good or bad by luck alone in about "
            f"{chance_of_a_lucky_group(most):.0%} of cases."
        )
    return out


def _lists(exits: List[Dict[str, Any]], trades: List[_Trade], limit: int) -> Dict[str, Any]:
    ranked = sorted(trades, key=lambda trade: trade.net)
    out: Dict[str, Any] = {
        "items": [_exit_row(row) for row in exits[::-1][:limit]], "item_schema": "trade_journal_analyzed_exit.v4",
        "best_trades": [_trade_row(trade) for trade in ranked[::-1][:_RANKED] if trade.net > 0],
        "worst_trades": [_trade_row(trade) for trade in ranked[:_RANKED] if trade.net < 0],
    }
    if len(exits) > limit:
        out["items_omitted"] = len(exits) - limit
    return out


def _exit_row(row: Dict[str, Any]) -> Dict[str, Any]:
    out = {
        "deal_ticket": row.get("ticket"), "order_ticket": row.get("order"), "position_ticket": row["_position"],
        "symbol": row["symbol"], "fill_time": row.get("time"), "side": row["side"], "exit_trigger": row["exit_trigger"],
        **{name: row[name] for name in ("net_pnl", "exit_net_pnl", "entry_costs", *DEAL_MONEY_FIELDS)},
        "volume": row.get("volume"), "magic": row.get("attributed_magic"),
    }
    if row.get("deal_magic") != row.get("attributed_magic"):
        out["deal_magic"] = row.get("deal_magic")
    return {name: value for name, value in out.items() if value is not None}


def _trade_row(trade: _Trade) -> Dict[str, Any]:
    last = trade.exits[-1]
    out = {
        "position_ticket": last["_position"], "deal_ticket": None if last["_position"] else last.get("ticket"),
        "symbol": last["symbol"], "side": last["side"], "fill_time": last.get("time"), "exit_trigger": last["exit_trigger"],
        "closed_deals": len(trade.parts), "net_pnl": trade.net,
    }
    return {name: value for name, value in out.items() if value is not None}
