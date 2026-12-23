"""Canonical path-level barrier outcome classification."""

from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np


@dataclass(frozen=True)
class BarrierPathOutcomes:
    """Mutually exclusive first-hit outcomes for simulated price paths."""

    first_tp: np.ndarray
    first_sl: np.ndarray
    wins: np.ndarray
    losses: np.ndarray
    ties: np.ndarray
    unresolved: np.ndarray
    time_in_trade: np.ndarray
    horizon: int


@dataclass(frozen=True)
class BarrierPathPayoffs:
    """Gross and net payoff vectors in optimizer distance units."""

    gross: np.ndarray
    net: np.ndarray
    terminal_unresolved: np.ndarray
    realized_loss_units: np.ndarray
    active: np.ndarray
    # Average fill distances behind the payoffs. They equal the barrier distances
    # unless exits fill beyond the level, and drive every reward/risk metric.
    mean_win: float
    mean_loss: float


def evaluate_barrier_path_outcomes(
    paths: np.ndarray,
    *,
    tp_trigger: float,
    sl_trigger: float,
    direction: Literal["long", "short"],
    extra_tp_hits: Optional[np.ndarray] = None,
    extra_sl_hits: Optional[np.ndarray] = None,
) -> BarrierPathOutcomes:
    """Classify TP-first, SL-first, same-step, and unresolved paths.

    ``extra_*_hits`` allows intra-step detectors such as a Brownian bridge to
    contribute crossings while preserving one canonical first-hit policy.
    """
    eval_paths = np.asarray(paths, dtype=float)
    if eval_paths.ndim != 2:
        raise ValueError("Barrier paths must be a two-dimensional array.")
    sims_total, horizon = eval_paths.shape
    if sims_total <= 0 or horizon <= 0:
        raise ValueError("Barrier paths must contain at least one path and one step.")

    if direction == "long":
        hit_tp = eval_paths >= float(tp_trigger)
        hit_sl = eval_paths <= float(sl_trigger)
    elif direction == "short":
        hit_tp = eval_paths <= float(tp_trigger)
        hit_sl = eval_paths >= float(sl_trigger)
    else:
        raise ValueError("Barrier direction must be 'long' or 'short'.")

    for name, extra, target in (
        ("extra_tp_hits", extra_tp_hits, hit_tp),
        ("extra_sl_hits", extra_sl_hits, hit_sl),
    ):
        if extra is None:
            continue
        extra_arr = np.asarray(extra, dtype=bool)
        if extra_arr.shape != target.shape:
            raise ValueError(
                f"{name} must have shape {target.shape}, got {extra_arr.shape}."
            )
        target |= extra_arr

    return classify_hit_masks(hit_tp, hit_sl)


def first_hit_steps(hits: np.ndarray) -> np.ndarray:
    """Zero-based step of each path's first hit, or the horizon when it never hits."""
    first = hits.argmax(axis=1)
    first[~hits.any(axis=1)] = hits.shape[1]
    return first


def classify_hit_masks(hit_tp: np.ndarray, hit_sl: np.ndarray) -> BarrierPathOutcomes:
    """Classify complete masks, including mutually exclusive joint-bridge exits."""
    return classify_first_hits(first_hit_steps(hit_tp), first_hit_steps(hit_sl), hit_tp.shape[1])


def classify_first_hits(first_tp: np.ndarray, first_sl: np.ndarray, horizon: int) -> BarrierPathOutcomes:
    """Classify paths from their first TP and SL steps."""
    wins = first_tp < first_sl
    losses = first_sl < first_tp
    ties = (first_tp == first_sl) & (first_tp < horizon)
    unresolved = ~(wins | losses | ties)
    time_in_trade = np.minimum(np.minimum(first_tp, first_sl) + 1, horizon)
    return BarrierPathOutcomes(
        first_tp=first_tp,
        first_sl=first_sl,
        wins=wins,
        losses=losses,
        ties=ties,
        unresolved=unresolved,
        time_in_trade=time_in_trade,
        horizon=int(horizon),
    )


def price_unit(
    mode: str, *, entry_price: float, tick_size: Optional[float], pip_size: Optional[float],
) -> float:
    """Price change represented by one barrier distance unit."""
    unit = {"pct": float(entry_price) / 100.0, "pips": pip_size, "ticks": tick_size}[mode]
    unit = float(unit or 0.0)
    if not np.isfinite(unit) or unit <= 0.0:
        name = {"pct": "entry_price", "pips": "pip_size", "ticks": "tick_size"}[mode]
        raise ValueError(f"{name} must be positive and finite in {mode} mode.")
    return unit


def barrier_path_payoffs(
    paths: np.ndarray,
    outcomes: BarrierPathOutcomes,
    *,
    entry_price: float,
    reward: float,
    risk: float,
    direction: Literal["long", "short"],
    mode: Literal["pct", "ticks", "pips"],
    tick_size: Optional[float],
    pip_size: Optional[float] = None,
    cost_per_trade: float,
    same_bar_policy: Literal["sl_first", "tp_first", "neutral"],
    gap_aware_stops: bool = False,
    fill_at_close: bool = False,
) -> BarrierPathPayoffs:
    """Build path-level payoffs from the price at which each exit fills.

    Paths observed only at bar closes notice a crossing after the price has moved
    past the level, and miss touches that reverse within the bar. Filling such
    exits at the level counts the missed touches as free and gives a fair game a
    positive EV, mostly for tight stops with distant targets. ``fill_at_close``
    values both exits at the close that revealed them, which keeps it fair.

    ``gap_aware_stops`` is the conservative alternative: targets fill at their
    level like a limit order, while stops take the adverse crossing price.
    """
    eval_paths = np.asarray(paths, dtype=float)
    side = 1.0 if direction == "long" else -1.0
    unit = price_unit(mode, entry_price=entry_price, tick_size=tick_size, pip_size=pip_size)

    def moves(rows: np.ndarray, steps: np.ndarray) -> np.ndarray:
        return side * (eval_paths[rows, steps] - float(entry_price)) / unit

    win_like, loss_like = outcomes.wins, outcomes.losses
    if same_bar_policy == "tp_first":
        win_like = win_like | outcomes.ties
    elif same_bar_policy == "sl_first":
        loss_like = loss_like | outcomes.ties

    realized_win = np.full(eval_paths.shape[0], float(reward), dtype=float)
    if fill_at_close and not gap_aware_stops:
        rows = np.flatnonzero(win_like)
        realized_win[rows] = np.maximum(float(reward), moves(rows, outcomes.first_tp[rows]))
    realized_loss = np.full(eval_paths.shape[0], float(risk), dtype=float)
    if fill_at_close or gap_aware_stops:
        rows = np.flatnonzero(loss_like)
        realized_loss[rows] = np.maximum(float(risk), -moves(rows, outcomes.first_sl[rows]))

    gross = np.zeros(eval_paths.shape[0], dtype=float)
    gross[win_like] = realized_win[win_like]
    gross[loss_like] = -realized_loss[loss_like]
    terminal_unresolved = np.where(
        outcomes.unresolved, side * (eval_paths[:, -1] - float(entry_price)) / unit, 0.0,
    )
    gross[outcomes.unresolved] = terminal_unresolved[outcomes.unresolved]
    return BarrierPathPayoffs(
        gross=gross,
        net=gross - max(0.0, float(cost_per_trade)),
        terminal_unresolved=terminal_unresolved,
        realized_loss_units=realized_loss,
        active=win_like | loss_like,
        mean_win=float(realized_win[win_like].mean()) if win_like.any() else float(reward),
        mean_loss=float(realized_loss[loss_like].mean()) if loss_like.any() else float(risk),
    )


def kelly_fractions(
    prob_win: float, prob_loss: float, *, mean_win: float, mean_loss: float, cost: float = 0.0,
) -> tuple[float, float]:
    """Kelly score per order, and per resolved trade, from average net fills."""
    active = prob_win + prob_loss
    if active <= 0:
        return 0.0, 0.0
    net_win, net_loss = mean_win - max(0.0, cost), mean_loss + max(0.0, cost)
    # When costs consume the whole target every resolved outcome loses. Score it
    # as a certain loss so that it can never outrank a profitable pair.
    kelly = prob_win - prob_loss * net_loss / net_win if net_win > 0 else -active
    return float(kelly), float(kelly / active)
