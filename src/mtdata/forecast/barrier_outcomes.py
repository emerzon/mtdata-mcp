"""What trading TP/SL pairs brings, however their outcomes were found."""

from dataclasses import dataclass, fields
from typing import Optional, Sequence

import numpy as np

# Trades cannot lose more than this share of the position's value.
_LARGEST_LOSS = 0.999999
# Fewer hits than this say nothing about when they happen.
_FEWEST_HITS = 1e-9


def _median_bar(by_bar: np.ndarray) -> np.ndarray:
    """Bar by whose end half of all hits have happened."""
    total = by_bar[:, -1]
    bars = (by_bar >= total[:, None] / 2).argmax(axis=1) + 1.0
    return np.where(total > _FEWEST_HITS, bars, np.nan)


def mean_bar(by_bar: np.ndarray) -> np.ndarray:
    """Average bar in which a level is reached, among the trades that reach it."""
    total = by_bar[:, -1]
    with np.errstate(divide="ignore", invalid="ignore"):
        bars = np.diff(by_bar, prepend=0.0, axis=1) @ np.arange(1.0, by_bar.shape[1] + 1) / total
    return np.where(total > _FEWEST_HITS, bars, np.nan)


@dataclass(frozen=True)
class PairOutcomes:
    """One element per pair. Results are fractions of the position's value, after costs."""

    prob_tp: np.ndarray
    prob_sl: np.ndarray
    # Share of trades that have reached a level by the end of each bar; one row per pair.
    tp_by_bar: np.ndarray
    sl_by_bar: np.ndarray
    # Average result, its square, and what trades closed at the horizon add to both.
    ev: np.ndarray
    square: np.ndarray
    ev_open: np.ndarray
    square_open: np.ndarray
    # Average gain at TP and average loss at SL.
    win: np.ndarray
    loss: np.ndarray
    # Average log growth of an account that puts its whole value into every trade.
    growth: np.ndarray
    # Average bars during which the trend works for or against the trade.
    exposure: np.ndarray
    # Standard errors of a simulation, zero for exact results.
    ev_error: np.ndarray
    prob_error: np.ndarray

    @property
    def prob_open(self) -> np.ndarray:
        return np.maximum(0.0, 1 - self.prob_tp - self.prob_sl)

    def metrics(self) -> dict[str, np.ndarray]:
        """Everything a pair can be ranked by or limited to."""
        resolved = self.prob_tp + self.prob_sl
        any_exit = self.tp_by_bar + self.sl_by_bar
        bars = 1 + (1 - any_exit[:, :-1]).sum(axis=1)
        # A target that does not even pay the costs gains nothing.
        gained, lost = self.prob_tp * np.maximum(self.win, 0), self.prob_sl * self.loss
        with np.errstate(divide="ignore", invalid="ignore"):
            ev_cond = np.where(resolved > 0, (self.ev - self.ev_open) / resolved, 0.0)
            square_cond = (self.square - self.square_open) / resolved
            breakeven = np.where(self.win > 0, self.loss / (self.win + self.loss), 1.0)
            return {
                "prob_tp_first": self.prob_tp,
                "prob_sl_first": self.prob_sl,
                "prob_no_hit": self.prob_open,
                "prob_resolve": resolved,
                "ev": self.ev,
                "ev_from_timeouts": self.ev_open,
                "ev_per_bar": self.ev / bars,
                # Position value per unit of equity that grows an account fastest:
                # average result over average squared result, the usual approximation.
                "kelly": np.where(self.square > 0, self.ev / self.square, 0.0),
                "utility": self.growth,
                "edge": self.prob_tp - self.prob_sl,
                "ev_cond": ev_cond,
                "kelly_cond": np.where(square_cond > 0, ev_cond / square_cond, 0.0),
                "profit_factor": np.where(lost > 0, gained / lost, np.where(gained > 0, np.inf, 0.0)),
                "breakeven_win_rate": breakeven,
                "edge_vs_breakeven": np.where(resolved > 0, self.prob_tp / resolved - breakeven, 0.0),
                "mean_bars_in_trade": bars,
                "t_hit_tp_median": _median_bar(self.tp_by_bar),
                "t_hit_sl_median": _median_bar(self.sl_by_bar),
                "t_hit_resolve_median": _median_bar(any_exit),
                "t_hit_resolve_mean": mean_bar(any_exit),
            }


def log_growth(results: np.ndarray) -> np.ndarray:
    return np.log1p(np.maximum(results, -_LARGEST_LOSS))


def combine_outcomes(members: Sequence[PairOutcomes], weights: Optional[Sequence[float]] = None) -> PairOutcomes:
    """Average the members of an ensemble by weight, or take the middle of them."""
    shares = np.ones(len(members)) if weights is None else np.asarray(weights, dtype=float)
    shares = shares / shares.sum()

    def combined(name: str) -> np.ndarray:
        values = np.stack([getattr(member, name) for member in members])
        if name.endswith("_error"):
            # Errors of separate simulations are independent and partly cancel.
            return np.sqrt(np.tensordot(shares**2, values**2, axes=1))
        return np.median(values, axis=0) if weights is None else np.tensordot(shares, values, axes=1)

    return PairOutcomes(**{field.name: combined(field.name) for field in fields(PairOutcomes)})
