"""trade_journal_analyze: what closed positions brought, and whether luck alone explains it."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Set, Tuple

from ...utils.coercion import coerce_finite_float, round_finite
from ...utils.journal_costs import EntryCostPool, deal_net_pnl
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
_BASIS = "Win rate, averages and expectancy count positions from opening to closing. Sums cover all closing deals."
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

    exits: List[Dict[str, Any]] = field(default_factory=list)  # its closing deals that count, the oldest first
    ended: bool = True

    @property
    def net(self) -> float:
        return round(math.fsum(row["net_pnl"] for row in self.exits), 2)


def analyze_journal(request: TradeJournalAnalyzeRequest, *, gateway: Any) -> Dict[str, Any]:
    wanted = {name: getattr(request, name) for name in ("start", "end", "minutes_back", *_FILTERS)}
    try:
        past = read_past_trades(TradeHistoryRequest(**wanted), gateway=gateway, default_days=_DEFAULT_DAYS)
    except EndCall as end:
        return end.answer
    rows = _deals(past)
    still_open = _follow_positions(rows)
    exits, warnings = _exits(rows, request)
    numbered: Dict[Any, _Trade] = {}
    for row in exits:
        numbered.setdefault(row["_trade"], _Trade(ended=row["_trade"] not in still_open)).exits.append(row)
    trades = list(numbered.values())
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
    summary = _metrics(trades)
    if past.charges and any(getattr(request, name) is not None for name in ("side", *_FILTERS)):
        listed = ", ".join(f"{kind} {amount:.2f}" for kind, amount in past.charges.items())
        warnings.append(
            f"In this period, the broker also booked for the whole account: {listed}. Nothing says to which trades "
            "these amounts belong, so they are not in this answer."
        )
    elif past.charges:
        summary["other_charges"] = past.charges
        summary["net_pnl_after_charges"] = round(summary["net_pnl"] + math.fsum(past.charges.values()), 2)
    answer.update(
        currency=currency,
        summary=summary,
        assessment=judge_results([trade.net for trade in ended], recommended=request.min_sample),
        basis=_BASIS,
        units=dict(_UNITS),
    )
    if exits:
        answer["entry_cost_coverage"] = coverage = _cost_coverage(exits)
        if missing := coverage["exit_deals_without_entry_cost_coverage"]:
            warnings.append(
                f"The costs of opening are not known for {missing} of {len(exits)} closing deals. "
                "Their net_pnl holds only the costs of closing."
            )
    answer.update(_breakdowns(trades, request))
    if warnings:
        answer["warnings"] = warnings
    if request.detail == "full":
        answer.update(_lists(exits, ended, request.limit))
    return answer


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


def _follow_positions(rows: List[Dict[str, Any]]) -> Set[Tuple[int, int]]:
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
        pool = pools.setdefault(position, EntryCostPool())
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


def _exits(rows: List[Dict[str, Any]], request: TradeJournalAnalyzeRequest) -> Tuple[List[Dict[str, Any]], List[str]]:
    """The closing deals that count, with their results, and what had to be left out."""
    exits, future, unknown = [], 0, 0
    for row in rows:
        if not row["matches"] or row["_action"] not in _EXITS or not row.get("symbol"):
            continue
        direction = trade_direction(row.get("type"))
        row["side"] = {"BUY": "short", "SELL": "long"}.get(direction, "unknown")  # A sale closes a long position.
        if request.side is not None and request.side not in (direction, row["side"].upper()):
            continue
        if row.get("timestamp_anomaly") is True:
            future += 1
            continue
        net = deal_net_pnl(row, require_profit=True)
        if net is None:
            unknown += 1
            continue
        costs = row.get("_entry_costs")
        row["exit_net_pnl"] = round(net, 2)
        row["entry_costs"] = round(math.fsum(costs), 2) if costs is not None else None
        row["net_pnl"] = round(row["exit_net_pnl"] + (row["entry_costs"] or 0.0), 2)
        row["exit_trigger"] = row.get("exit_trigger") or "Unspecified"
        exits.append(row)
    warnings = []
    if stop_outs := sum(row["exit_trigger"] == "SO" for row in exits):
        warnings.append(f"{stop_outs} closing deal(s) were stop-outs: the broker closed positions because margin ran out.")
    if future:
        warnings.append(f"{future} closing deal(s) with a time in the future are left out.")
    if unknown:
        warnings.append(f"{unknown} closing deal(s) are left out, because MetaTrader gives no valid profit or costs for them.")
    return exits, warnings


def _cost_coverage(exits: List[Dict[str, Any]]) -> Dict[str, Any]:
    costs = [row["_entry_costs"] for row in exits if row.get("_entry_costs") is not None]
    return {
        "status": "complete" if len(costs) == len(exits) else "partial" if costs else "unavailable",
        "exit_deals": len(exits),
        "exit_deals_without_entry_cost_coverage": len(exits) - len(costs),
        "entry_costs_included": round(math.fsum(value for pair in costs for value in pair), 2),
    }


# --- the answer


def _metrics(trades: List[_Trade]) -> Dict[str, Any]:
    """Counts and averages of positions, and the sums of their closing deals."""
    deals = [row["net_pnl"] for trade in trades for row in trade.exits]
    ended = [trade.net for trade in trades if trade.ended]
    found = describe_results(ended)
    profit, loss = math.fsum(net for net in deals if net > 0), math.fsum(-net for net in deals if net < 0)

    def rounded(values: Any, digits: int, factor: float = 1.0) -> Any:
        return None if values is None else [round(value * factor, digits) for value in values]

    out: Dict[str, Any] = {"closed_positions": len(ended), "closed_deals": len(deals)}
    if len(ended) < len(trades):
        out["partly_closed_positions"] = len(trades) - len(ended)
    out.update(
        wins=found["wins"], losses=found["losses"], flats=found["flats"],
        win_rate=round_finite(found["win_rate"], 4, on_invalid="none"),
        win_rate_pct=round_finite((found["win_rate"] or 0.0) * 100.0, 2) if ended else None,
        win_rate_pct_range=rounded(found["win_rate_range"], 1, 100.0),
        net_pnl=round(math.fsum(deals), 2), gross_profit=round(profit, 2), gross_loss=round(loss, 2),
        profit_factor=round(profit / loss, 4) if loss else None,
        expectancy=round_finite(found["expectancy"], 4, on_invalid="none"),
        expectancy_range=rounded(found["expectancy_range"], 2),
        avg_win=round_finite(found["avg_win"], 2, on_invalid="none"),
        avg_loss=round_finite(found["avg_loss"], 2, on_invalid="none"),
        best_trade=found["best"], worst_trade=found["worst"],
    )
    return out


def _breakdowns(trades: List[_Trade], request: TradeJournalAnalyzeRequest) -> Dict[str, Any]:
    names = {"standard": ("symbol",), "summary": ("symbol", "side"), "full": ("symbol", "side", "exit_trigger")}
    tables, most = {}, 0
    for name in names.get(request.detail, ()):
        groups: Dict[str, List[_Trade]] = {}
        for trade in trades:
            groups.setdefault(trade.exits[-1][name], []).append(trade)
        rows = [{name: label, **_metrics(group)} for label, group in groups.items()]
        rows.sort(key=lambda row: (-abs(row["net_pnl"]), -row["closed_deals"], str(row[name])))
        shown, rest = rows[:request.breakdown_limit], rows[request.breakdown_limit:]
        if request.detail != "full":
            fields = (name, "closed_positions", "closed_deals", "win_rate_pct", "net_pnl", "expectancy")
            shown = [{key: row[key] for key in fields} for row in shown]
        if rest:
            shown.append({
                name: "other", "groups": len(rest), "closed_positions": sum(row["closed_positions"] for row in rest),
                "closed_deals": sum(row["closed_deals"] for row in rest),
                "net_pnl": round(math.fsum(row["net_pnl"] for row in rest), 2),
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
        **{name: row[name] for name in ("net_pnl", "exit_net_pnl", "entry_costs")},
        **{name: round_finite(row.get(name), 2, on_invalid="none") for name in ("profit", "commission", "swap", "fee")},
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
        "closed_deals": len(trade.exits), "net_pnl": trade.net,
    }
    return {name: value for name, value in out.items() if value is not None}
